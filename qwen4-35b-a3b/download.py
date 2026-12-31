#!/usr/bin/env python3
"""Resume the two UD-Q5_K_XL shards from the HF mirror."""

import sys
import time
import threading
import urllib.request
from pathlib import Path

DEST_DIR = Path(__file__).resolve().parent
CHUNK = 32 * 1024 * 1024
WORKERS = 8
FILES = [
    (
        "https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
        "UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
        DEST_DIR / "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
        27838636640,
    ),
    (
        "https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
        "UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf",
        DEST_DIR / "Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf",
        15360344256,
    ),
]


def fetch_range(url: str, start: int, end: int) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end}", "User-Agent": "qwen4-download"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=180) as response:
        if getattr(response, "status", None) != 206:
            raise RuntimeError(f"expected 206, got {getattr(response, 'status', None)}")
        data = response.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f"short read {len(data)} != {end - start + 1}")
    return data


def download_one(url: str, dest: Path, size: int) -> int:
    parts_path = dest.with_suffix(dest.suffix + ".parts")
    nparts = (size + CHUNK - 1) // CHUNK
    if not dest.exists() or dest.stat().st_size != size:
        with dest.open("wb") as handle:
            handle.truncate(size)
    if parts_path.exists() and parts_path.stat().st_size == nparts:
        done = bytearray(parts_path.read_bytes())
    else:
        done = bytearray(nparts)
    if all(flag == 1 for flag in done):
        print(f"already complete: {dest.name}", flush=True)
        return 0

    lock = threading.Lock()
    started = time.time()
    print(f"download {dest.name} ({size / 1e9:.2f} GB)", flush=True)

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
            for attempt in range(8):
                try:
                    data = fetch_range(url, start, end)
                    with dest.open("r+b") as handle:
                        handle.seek(start)
                        handle.write(data)
                    with lock:
                        done[index] = 1
                        parts_path.write_bytes(done)
                    ok = True
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 7:
                        print(f"part {index} failed: {exc}", flush=True)
                    time.sleep(min(30, 2 ** attempt))
            if not ok:
                with lock:
                    done[index] = 0

    def reporter(threads) -> None:
        while any(thread.is_alive() for thread in threads):
            time.sleep(10)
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
                f"{dest.name}  {have / 1e9:.2f}/{size / 1e9:.2f} GB  "
                f"{speed / 1e6:.1f} MB/s  eta {remain / 60:.0f} min",
                flush=True,
            )

    for _ in range(3):
        if all(flag == 1 for flag in done):
            break
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
        for thread in threads:
            thread.start()
        reporter(threads)
        for thread in threads:
            thread.join()

    if any(flag != 1 for flag in done):
        print(f"incomplete: {dest.name}", flush=True)
        return 1
    with dest.open("rb") as handle:
        magic = handle.read(4)
    if magic != b"GGUF":
        print(f"bad magic in {dest.name}: {magic!r}", flush=True)
        return 1
    parts_path.unlink(missing_ok=True)
    print(f"done {dest.name}", flush=True)
    return 0


def main() -> int:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    for url, dest, size in FILES:
        status = download_one(url, dest, size)
        if status != 0:
            return status
    print("both shards ready", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
