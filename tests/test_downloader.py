import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from local_llm.config import ModelFile
from local_llm import downloader
from local_llm.downloader import (
    DownloadError,
    download_file,
    file_complete,
    load_state,
    save_state,
)


PAYLOAD = b"GGUF" + bytes(range(64))


class RangeHandler(BaseHTTPRequestHandler):
    fail_forever = False
    hits = 0

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_GET(self):
        type(self).hits += 1
        if type(self).fail_forever:
            self.send_error(503)
            return
        header = self.headers.get("Range", "")
        if not header.startswith("bytes="):
            self.send_error(400)
            return
        start_text, end_text = header.split("=", 1)[1].split("-", 1)
        start = int(start_text)
        end = int(end_text)
        data = PAYLOAD[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(PAYLOAD)}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class DownloaderTests(unittest.TestCase):
    def setUp(self):
        RangeHandler.fail_forever = False
        RangeHandler.hits = 0
        downloader.RETRY_SLEEP = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/model.gguf"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        downloader.RETRY_SLEEP = True

    def test_complete_file_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(b"GGUF" + b"\x00" * 12)
            item = ModelFile(path=path, size=16, sha256="", url="http://127.0.0.1:1/missing")
            self.assertTrue(file_complete(item))
            download_file(item)
            self.assertEqual(path.read_bytes()[:4], b"GGUF")
            self.assertEqual(RangeHandler.hits, 0)

    def test_preallocated_size_without_magic_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(b"\x00" * 16)
            item = ModelFile(path=path, size=16, sha256="", url="")
            self.assertFalse(file_complete(item))

    def test_wrong_size_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(b"GGUF")
            item = ModelFile(path=path, size=16, sha256="", url="")
            self.assertFalse(file_complete(item))

    def test_existing_file_reused_without_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(PAYLOAD)
            item = ModelFile(path=path, size=len(PAYLOAD), sha256="", url=self.url)
            download_file(item)
            self.assertEqual(RangeHandler.hits, 0)
            self.assertFalse(path.with_name(path.name + ".partial").exists())

    def test_range_download_renames_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            item = ModelFile(path=path, size=len(PAYLOAD), sha256="", url=self.url)
            download_file(item)
            self.assertTrue(file_complete(item))
            self.assertEqual(path.read_bytes(), PAYLOAD)
            self.assertFalse(path.with_name(path.name + ".partial").exists())

    def test_in_progress_chunks_are_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            partial = path.with_name(path.name + ".partial")
            item = ModelFile(path=path, size=len(PAYLOAD), sha256="", url=self.url)
            partial.write_bytes(b"\x00" * len(PAYLOAD))
            save_state(item, partial, bytearray([2]))
            done = load_state(item, partial)
            self.assertEqual(list(done), [0])

    def test_atomic_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            partial = path.with_name(path.name + ".partial")
            item = ModelFile(path=path, size=len(PAYLOAD), sha256="", url=self.url)
            save_state(item, partial, bytearray([1]))
            state = json.loads(partial.with_name(partial.name + ".json").read_text(encoding="utf-8"))
            self.assertEqual(state["url"], self.url)
            self.assertEqual(state["done"], [1])

    def test_finite_retry_exits(self):
        RangeHandler.fail_forever = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            item = ModelFile(path=path, size=len(PAYLOAD), sha256="", url=self.url)
            with self.assertRaises(DownloadError):
                download_file(item)
            self.assertFalse(path.exists())

    def test_bad_content_range_is_rejected(self):
        original = RangeHandler.do_GET

        def bad_range(handler):
            header = handler.headers.get("Range", "")
            start_text, end_text = header.split("=", 1)[1].split("-", 1)
            start = int(start_text)
            end = int(end_text)
            data = PAYLOAD[start : end + 1]
            handler.send_response(206)
            handler.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(PAYLOAD)}")
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)

        RangeHandler.do_GET = bad_range
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.gguf"
                item = ModelFile(path=path, size=len(PAYLOAD), sha256="", url=self.url)
                with self.assertRaises(DownloadError):
                    download_file(item)
                self.assertFalse(path.exists())
        finally:
            RangeHandler.do_GET = original

    def test_partial_without_state_is_restarted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            partial = path.with_name(path.name + ".partial")
            partial.write_bytes(b"\x00" * len(PAYLOAD))
            item = ModelFile(path=path, size=len(PAYLOAD), sha256="", url=self.url)
            download_file(item)
            self.assertEqual(path.read_bytes(), PAYLOAD)

    def test_trusted_hash_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            item = ModelFile(
                path=path,
                size=len(PAYLOAD),
                sha256="00" * 32,
                url=self.url,
                sha256_trusted=True,
            )
            with self.assertRaises(DownloadError):
                download_file(item, verify_hash=True)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
