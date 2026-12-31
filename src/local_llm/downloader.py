"""Resumable GGUF download with atomic state and reuse of existing files.

Mature tools were evaluated first:
- huggingface_hub is not installed on the system Python, and huggingface.co is
  not reachable from this machine.
- aria2c and the Hugging Face CLI are not installed.
- curl and wget can fetch bytes, but they do not manage multi-shard GGUF
  identity, atomic state, or reuse of the already deployed files.

The project therefore keeps a small standard-library downloader and fixes the
integrity problems of the V1 scripts.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from local_llm.config import ModelConfig, ModelFile

CHUNK = 32 * 1024 * 1024
WORKERS = 8
MAX_CHUNK_ATTEMPTS = 8
MAX_PASSES = 3
RETRY_SLEEP = True
USER_AGENT = "ps03-local-llm-download"


class DownloadError(RuntimeError):
    pass


def file_complete(item: ModelFile) -> bool:
    """Existing deployed files are reused when size and GGUF magic match.

    A preallocated file of the final size is not treated as complete unless the
    header is GGUF. New downloads never write the final name until checks pass.
    """
    if not item.path.is_file() or item.path.stat().st_size != item.size:
        return False
    with item.path.open("rb") as handle:
        return handle.read(4) == b"GGUF"


def verification_level(item: ModelFile, checked_hash: bool = False) -> str:
    if not file_complete(item):
        return "incomplete"
    if item.sha256 and item.sha256_trusted and checked_hash:
        return "trusted-sha256"
    if item.sha256 and checked_hash:
        return "local-sha256"
    if item.sha256 and not item.sha256_trusted:
        return "size+magic; local sha256 recorded but not treated as upstream trusted"
    if item.sha256 and item.sha256_trusted:
        return "size+magic; trusted sha256 present but not checked this run"
    return "size+magic; no trusted sha256"


def sha256_file(path: Path, block: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(block)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def model_ready(model: ModelConfig) -> bool:
    return all(file_complete(item) for item in model.files)


def inspect_model(model: ModelConfig, verify_hash: bool = False) -> list[dict]:
    reports = []
    for item in model.files:
        checked = False
        if verify_hash and item.sha256 and file_complete(item):
            actual = sha256_file(item.path)
            checked = True
            if actual != item.sha256:
                raise DownloadError(f"hash mismatch for {item.path.name}: {actual}")
        reports.append({
            "path": str(item.path),
            "ready": file_complete(item),
            "verification": verification_level(item, checked_hash=checked),
            "sha256_trusted": item.sha256_trusted,
        })
    return reports


def download_model(
    model: ModelConfig,
    verify_hash: bool = False,
    proxy: str | None = None,
) -> None:
    for item in model.files:
        download_file(item, verify_hash=verify_hash, proxy=proxy)
    if not model_ready(model):
        raise DownloadError(f"model {model.id} is not complete after download")


def download_file(item: ModelFile, verify_hash: bool = False, proxy: str | None = None) -> None:
    if file_complete(item):
        if verify_hash and item.sha256:
            actual = sha256_file(item.path)
            if actual != item.sha256:
                raise DownloadError(f"hash mismatch for {item.path.name}: {actual}")
        print(f"already complete: {item.path}", flush=True)
        print(f"verification: {verification_level(item, checked_hash=bool(verify_hash and item.sha256))}", flush=True)
        return
    if not item.url:
        raise DownloadError(f"no download url for {item.path}")
    item.path.parent.mkdir(parents=True, exist_ok=True)
    partial = item.path.with_name(item.path.name + ".partial")
    with download_lock(item.path):
        if file_complete(item):
            print(f"already complete: {item.path}", flush=True)
            return
        _download_ranges(item, partial, proxy=proxy)
        _finalize(item, partial, verify_hash=verify_hash)
    print(f"done {item.path}", flush=True)


def _opener(proxy: str | None):
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    else:
        # Default bypasses the process proxy. This machine injects a local
        # proxy that is often not running.
        handler = urllib.request.ProxyHandler({})
    return urllib.request.build_opener(handler)


def _parse_content_range(header: str) -> tuple[int, int, int | None]:
    if not header.lower().startswith("bytes "):
        raise DownloadError(f"invalid Content-Range: {header}")
    spec = header.split(" ", 1)[1]
    range_part, _, total_part = spec.partition("/")
    start_text, _, end_text = range_part.partition("-")
    try:
        start = int(start_text)
        end = int(end_text)
    except ValueError as exc:
        raise DownloadError(f"invalid Content-Range: {header}") from exc
    total = None if total_part in {"", "*"} else int(total_part)
    return start, end, total


def _fetch_range(url: str, start: int, end: int, proxy: str | None, expected_size: int) -> tuple[bytes, str]:
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT},
    )
    with _opener(proxy).open(request, timeout=180) as response:
        if getattr(response, "status", None) != 206:
            raise DownloadError(f"expected 206, got {getattr(response, 'status', None)}")
        content_range = response.headers.get("Content-Range", "")
        got_start, got_end, total = _parse_content_range(content_range)
        if got_start != start or got_end != end:
            raise DownloadError(
                f"Content-Range {content_range} does not match requested bytes={start}-{end}"
            )
        if total is not None and total != expected_size:
            raise DownloadError(f"Content-Range total {total} != expected size {expected_size}")
        etag = response.headers.get("ETag", "")
        data = response.read()
    if len(data) != end - start + 1:
        raise DownloadError(f"short read {len(data)} != {end - start + 1}")
    return data, etag


def _state_paths(partial: Path) -> tuple[Path, Path]:
    return partial.with_suffix(partial.suffix + ".json"), partial.with_suffix(partial.suffix + ".json.tmp")


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def load_state(item: ModelFile, partial: Path) -> bytearray:
    state_path, _ = _state_paths(partial)
    nparts = (item.size + CHUNK - 1) // CHUNK
    if not state_path.is_file():
        return bytearray(nparts)
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DownloadError(f"download state is corrupt: {state_path}") from exc
    if payload.get("url") != item.url or int(payload.get("size", -1)) != item.size:
        raise DownloadError(f"download state does not match {item.path.name}")
    if item.revision and payload.get("revision") not in {None, "", item.revision}:
        raise DownloadError(f"download revision changed for {item.path.name}")
    done = payload.get("done")
    if not isinstance(done, list) or len(done) != nparts:
        raise DownloadError(f"download state length mismatch: {state_path}")
    flags = bytearray(nparts)
    for index, flag in enumerate(done):
        # A chunk marked in-progress did not finish. Recover it as pending.
        flags[index] = 1 if int(flag) == 1 else 0
        # 2 means the previous process died while the chunk was in flight.
        # 3 means the chunk failed in an earlier pass.
    if partial.exists() and partial.stat().st_size != item.size:
        return bytearray(nparts)
    return flags


def save_state(item: ModelFile, partial: Path, done: bytearray) -> None:
    state_path, _ = _state_paths(partial)
    atomic_write_json(state_path, {
        "url": item.url,
        "size": item.size,
        "chunk": CHUNK,
        "path": str(item.path),
        "revision": item.revision,
        "done": list(done),
    })


@contextmanager
def download_lock(path: Path):
    lock_path = path.with_name(path.name + ".lock")
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _download_ranges(item: ModelFile, partial: Path, proxy: str | None) -> None:
    size = item.size
    state_path, _ = _state_paths(partial)
    if partial.exists() and not state_path.is_file():
        # A leftover partial without state cannot be trusted.
        partial.unlink()
    if not partial.exists() or partial.stat().st_size != size:
        with partial.open("wb") as handle:
            handle.truncate(size)
    done = load_state(item, partial)
    lock = threading.Lock()
    started = time.time()
    print(f"download {item.path.name} ({size / 1e9:.2f} GB)", flush=True)

    def worker() -> None:
        while True:
            with lock:
                index = next((i for i, flag in enumerate(done) if flag == 0), None)
                if index is None:
                    return
                done[index] = 2
            start = index * CHUNK
            end = min(size - 1, start + CHUNK - 1)
            ok = False
            last_error = None
            for attempt in range(MAX_CHUNK_ATTEMPTS):
                try:
                    data, _etag = _fetch_range(item.url, start, end, proxy, size)
                    with partial.open("r+b") as handle:
                        handle.seek(start)
                        handle.write(data)
                    with lock:
                        done[index] = 1
                        save_state(item, partial, done)
                    ok = True
                    break
                except Exception as exc:  # noqa: BLE001 - retry transient CDN errors
                    last_error = exc
                    if RETRY_SLEEP:
                        time.sleep(min(30, 2 ** attempt))
            if not ok:
                with lock:
                    # Keep the failure out of this pass so workers cannot spin forever.
                    done[index] = 3
                    save_state(item, partial, done)
                print(f"part {index} failed after {MAX_CHUNK_ATTEMPTS} attempts: {last_error}", flush=True)

    def reporter(threads: list[threading.Thread]) -> None:
        while any(thread.is_alive() for thread in threads):
            time.sleep(0.2 if not RETRY_SLEEP else 5)
            with lock:
                have = sum(
                    min(size, (i + 1) * CHUNK) - i * CHUNK
                    for i, flag in enumerate(done)
                    if flag == 1
                )
            elapsed = max(time.time() - started, 0.001)
            speed = have / elapsed
            remain = (size - have) / speed if speed else 0
            print(
                f"{item.path.name}  {have / 1e9:.2f}/{size / 1e9:.2f} GB  "
                f"{speed / 1e6:.1f} MB/s  eta {remain / 60:.0f} min",
                flush=True,
            )

    for _ in range(MAX_PASSES):
        if all(flag == 1 for flag in done):
            break
        with lock:
            for index, flag in enumerate(done):
                if flag == 3:
                    done[index] = 0
            save_state(item, partial, done)
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
        for thread in threads:
            thread.start()
        reporter(threads)
        for thread in threads:
            thread.join()

    if any(flag != 1 for flag in done):
        raise DownloadError(f"incomplete after {MAX_PASSES} passes: {item.path.name}")


def _finalize(item: ModelFile, partial: Path, verify_hash: bool) -> None:
    if not partial.is_file() or partial.stat().st_size != item.size:
        raise DownloadError(f"partial file size mismatch: {partial}")
    with partial.open("rb") as handle:
        magic = handle.read(4)
    if magic != b"GGUF":
        raise DownloadError(f"bad magic in {partial.name}: {magic!r}")
    if item.sha256 and (verify_hash or item.sha256_trusted):
        actual = sha256_file(partial)
        if actual != item.sha256:
            raise DownloadError(f"hash mismatch for {item.path.name}: {actual}")
    elif item.sha256:
        print(
            f"verification: size+magic; sha256 recorded locally for {item.path.name}, not checked",
            flush=True,
        )
    else:
        print(f"verification: size+magic; no trusted sha256 for {item.path.name}", flush=True)
    partial.replace(item.path)
    state_path, tmp_path = _state_paths(partial)
    state_path.unlink(missing_ok=True)
    tmp_path.unlink(missing_ok=True)
    partial_state = item.path.with_name(item.path.name + ".partial.json")
    partial_state.unlink(missing_ok=True)
