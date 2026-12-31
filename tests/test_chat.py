import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from local_llm.chat import ChatError, stream_reply


class ChatHandler(BaseHTTPRequestHandler):
    chunks = []

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in type(self).chunks:
            self.wfile.write(chunk)
            self.wfile.flush()


class ChatTests(unittest.TestCase):
    def test_unreachable_server_has_clear_error(self):
        with self.assertRaises(ChatError) as caught:
            stream_reply(
                "http://127.0.0.1:1",
                [{"role": "user", "content": "hi"}],
                False,
                False,
                {"temperature": 0.6, "top_p": 0.95},
            )
        self.assertIn("连不上本地服务", str(caught.exception))

    def test_split_sse_frames_are_parsed(self):
        event = {
            "choices": [{"delta": {"reasoning_content": "think", "content": "ok"}}],
        }
        payload = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
        ChatHandler.chunks = [payload[:12], payload[12:30], payload[30:]]
        server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            reasoning, content = stream_reply(
                f"http://127.0.0.1:{server.server_address[1]}",
                [{"role": "user", "content": "hi"}],
                False,
                False,
                {"temperature": 0.6, "top_p": 0.95, "model": "demo"},
            )
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(reasoning, "think")
        self.assertEqual(content, "ok")


if __name__ == "__main__":
    unittest.main()
