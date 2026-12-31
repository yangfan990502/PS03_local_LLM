import unittest

from local_llm.config import load_runtime, resolve_runtime
from local_llm.runtime import RuntimeError_, docker_args, stop


class RuntimeTests(unittest.TestCase):
    def test_deepseek_command_keeps_v1_model_args(self):
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        args = docker_args(cfg)
        self.assertIn("127.0.0.1:8080:8080", args)
        self.assertIn("ps03.local_llm=true", args)
        self.assertIn("/models/DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf", args)
        self.assertEqual(args[args.index("-c") + 1], "16384")
        self.assertEqual(args[args.index("-ngl") + 1], "99")
        self.assertEqual(args[args.index("--temp") + 1], "0.6")
        self.assertNotIn("--jinja", args)
        self.assertNotIn("--reasoning-effort", args)

    def test_qwen_command_keeps_v1_model_args(self):
        cfg = load_runtime("rtx4090", "qwen4-35b-a3b")
        args = docker_args(cfg)
        self.assertIn("--jinja", args)
        self.assertEqual(args[args.index("--reasoning-effort") + 1], "high")
        self.assertEqual(args[args.index("-c") + 1], "32768")
        self.assertEqual(args[args.index("--top-k") + 1], "20")
        self.assertEqual(args[args.index("--min-p") + 1], "0.0")
        self.assertTrue(any(item.endswith("qwen4-35b-a3b:/models:ro") for item in args))

    def test_cli_port_override_changes_publish(self):
        cfg = resolve_runtime("rtx4090", "deepseek-r1-32b", {"port": 8091})
        args = docker_args(cfg)
        self.assertIn("127.0.0.1:8091:8080", args)

    def test_refuses_unmanaged_stop_name(self):
        with self.assertRaises(RuntimeError_):
            stop(name="myedge-qwen4-35b-a3b")


if __name__ == "__main__":
    unittest.main()
