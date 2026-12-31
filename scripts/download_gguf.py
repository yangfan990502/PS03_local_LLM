#!/usr/bin/env python3
"""Resumable multi-connection download of the Q6_K GGUF via hf-mirror."""

import os
import sys
import time
import threading
import urllib.request
from pathlib import Path

SRC = (
    "https://hf-mirror.com/bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF"
    "/resolve/main/DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf"
)
DEST = Path(__file__).resolve().parents[1] / "models" / "DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf"
SIZE = 26886154400
CHUNK = 32 * 1024 * 1024
WORKERS = 8

PARTS = DEST.with_suffix(DEST.suffix + ".parts")


def fetch_range(start: int, end: int) -> bytes:
    req = urllib.request.Request(
        SRC,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "deepseek-locate-download",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        status = getattr(resp, "status", None)
        if status != 206:
            raise RuntimeError(f"expected 206, got {status}")
        data = resp.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f"short read {len(data)} != {end - start + 1}")
    return data


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    nparts = (SIZE + CHUNK - 1) // CHUNK
    if not DEST.exists() or DEST.stat().st_size != SIZE:
        with open(DEST, "wb") as handle:
            handle.truncate(SIZE)

    if PARTS.exists() and PARTS.stat().st_size == nparts:
        done = bytearray(PARTS.read_bytes())
    else:
        done = bytearray(nparts)

    pending = [i for i, flag in enumerate(done) if flag != 1]
    if not pending:
        print(f"already complete: {DEST}", flush=True)
        return 0

    lock = threading.Lock()
    downloaded = sum(1 for flag in done if flag == 1) * CHUNK
    downloaded = min(downloaded, SIZE)
    started = time.time()
    last_print = started
    errors = []
    stop = False

    def worker() -> None:
        nonlocal downloaded, last_print
        while not stop:
            with lock:
                idx = next((i for i, flag in enumerate(done) if flag == 0), None)
                if idx is None:
                    return
                done[idx] = 2
            start = idx * CHUNK
            end = min(SIZE - 1, start + CHUNK - 1)
            ok = False
            for attempt in range(6):
                try:
                    data = fetch_range(start, end)
                    with open(DEST, "r+b") as handle:
                        handle.seek(start)
                        handle.write(data)
                    with lock:
                        done[idx] = 1
                        PARTS.write_bytes(done)
                        downloaded += len(data)
                    ok = True
                    break
                except Exception as exc:  # noqa: BLE001 - retry transient CDN errors
                    if attempt == 5:
                        errors.append(f"part {idx}: {exc}")
                    time.sleep(min(30, 2 ** attempt))
            if not ok:
                with lock:
                    done[idx] = 0

    def reporter() -> None:
        nonlocal last_print
        while any(t.is_alive() for t in threads):
            time.sleep(5)
            with lock:
                have = sum((min(SIZE, (i + 1) * CHUNK) - i * CHUNK) for i, flag in enumerate(done) if flag == 1)
            elapsed = max(time.time() - started, 0.001)
            speed = have / elapsed
            remain = (SIZE - have) / speed if speed > 0 else 0
            print(
                f"{have / 1e9:.2f}/{SIZE / 1e9:.2f} GB  "
                f"{speed / 1e6:.1f} MB/s  eta {remain / 60:.0f} min",
                flush=True,
            )

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
    for thread in threads:
        thread.start()
    reporter()
    for thread in threads:
        thread.join()

    # One more pass for parts that failed on the last attempt of every worker.
    if any(flag != 1 for flag in done):
        errors.clear()
        retry = [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
        for thread in retry:
            thread.start()
        for thread in retry:
            thread.join()

    if any(flag != 1 for flag in done) or errors:
        print("download incomplete", *errors, sep="\n", flush=True)
        return 1

    with open(DEST, "rb") as handle:
        magic = handle.read(4)
    if magic != b"GGUF":
        print(f"bad magic: {magic!r}", flush=True)
        return 1
    print(f"done {DEST}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
