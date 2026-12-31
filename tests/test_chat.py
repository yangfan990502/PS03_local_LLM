import unittest

from local_llm.chat import ChatError, stream_reply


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


if __name__ == "__main__":
    unittest.main()
