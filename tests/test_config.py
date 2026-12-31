import unittest

from local_llm.config import (
    ConfigError,
    load_device,
    load_model,
    load_runtime,
    parse_toml,
    repo_root,
    resolve_runtime,
)


class ConfigTests(unittest.TestCase):
    def test_parse_multiline_array(self):
        data = parse_toml(
            """
            [files]
            paths = [
                "a.gguf",
                "b.gguf",
            ]
            sizes = [1, 2]
            """
        )
        self.assertEqual(data["files"]["paths"], ["a.gguf", "b.gguf"])
        self.assertEqual(data["files"]["sizes"], [1, 2])

    def test_rtx4090_device(self):
        device = load_device("rtx4090")
        self.assertEqual(device.cuda_arch, "89")
        self.assertEqual(device.bind_host, "127.0.0.1")
        self.assertEqual(device.port, 8080)
        self.assertEqual(device.image, "deepseek-locate/llama.cpp:server-cuda")
        self.assertTrue(device.verified)
        self.assertEqual(device.allowed_bind_hosts, ["127.0.0.1", "::1"])

    def test_5070_is_template_only(self):
        with self.assertRaises(ConfigError):
            load_device("rtx5070ti")

    def test_agx_has_no_active_profile(self):
        with self.assertRaises(ConfigError):
            load_device("agx")

    def test_existing_model_paths_and_fields(self):
        root = repo_root()
        deepseek = load_model("deepseek-r1-32b")
        qwen = load_model("qwen4-35b-a3b")
        self.assertEqual(deepseek.primary_file, (root / "models" / "DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf").resolve())
        self.assertEqual(len(qwen.files), 2)
        self.assertEqual(qwen.mount_dir, (root / "qwen4-35b-a3b").resolve())
        self.assertEqual(deepseek.context, 16384)
        self.assertEqual(qwen.context, 32768)
        self.assertFalse(deepseek.jinja)
        self.assertEqual(deepseek.reasoning_effort, "")
        self.assertTrue(qwen.jinja)
        self.assertEqual(qwen.reasoning_effort, "high")
        self.assertEqual(qwen.top_k, 20)
        self.assertFalse(deepseek.files[0].sha256_trusted)
        self.assertEqual(deepseek.source_repo, "bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF")

    def test_qwen_params_are_not_applied_to_deepseek(self):
        deepseek = load_runtime("rtx4090", "deepseek-r1-32b")
        self.assertIsNone(deepseek.top_k)
        self.assertIsNone(deepseek.min_p)
        self.assertFalse(deepseek.model.jinja)

    def test_cli_overrides_model_and_device(self):
        cfg = resolve_runtime("rtx4090", "deepseek-r1-32b", {"context": 8192, "port": 8090})
        self.assertEqual(cfg.context, 8192)
        self.assertEqual(cfg.port, 8090)
        self.assertEqual(cfg.bind_host, "127.0.0.1")

    def test_model_cannot_override_bind_security(self):
        with self.assertRaises(ConfigError):
            resolve_runtime("rtx4090", "deepseek-r1-32b", {"bind_host": "0.0.0.0"})

    def test_runtime_merge(self):
        cfg = load_runtime("rtx4090", "qwen4-35b-a3b")
        self.assertEqual(cfg.container_name, "local-llm-qwen4-35b-a3b")
        self.assertEqual(cfg.base_url, "http://127.0.0.1:8080")
        self.assertTrue(cfg.model.jinja)
        effective = cfg.effective()
        self.assertEqual(effective["publish"], "127.0.0.1:8080:8080")
        self.assertEqual(effective["reasoning_effort"], "high")


if __name__ == "__main__":
    unittest.main()
