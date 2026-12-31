import tempfile
import unittest
from pathlib import Path

from local_llm.config import (
    ConfigError,
    format_http_host,
    load_device,
    load_model,
    load_runtime,
    parse_toml,
    publish_spec,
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

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(ConfigError):
            parse_toml("[model]\ncontext = 1\ncontext = 2\n")

    def test_duplicate_table_is_rejected(self):
        with self.assertRaises(ConfigError):
            parse_toml("[model]\nid = \"a\"\n[model]\nid = \"b\"\n")

    def test_unsupported_value_type_is_rejected(self):
        with self.assertRaises(ConfigError):
            parse_toml("[model]\nmeta = {a = 1}\n")

    def test_rtx4090_device(self):
        device = load_device("rtx4090")
        self.assertEqual(device.cuda_arch, "89")
        self.assertEqual(device.bind_host, "127.0.0.1")
        self.assertEqual(device.port, 8080)
        self.assertEqual(device.image, "deepseek-locate/llama.cpp:server-cuda13.2-sm89")
        self.assertTrue(device.verified)
        self.assertEqual(device.allowed_bind_hosts, ["127.0.0.1", "::1"])
        self.assertEqual(device.model_root, repo_root().resolve())
        self.assertEqual(device.llama_commit, "4f9c6e7bfd87267bc80fee13132d0c6227ccf247")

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
        self.assertEqual(deepseek.parallel, 4)
        self.assertTrue(deepseek.kv_unified)
        self.assertEqual(deepseek.resources.min_vram_mib, 32000)
        self.assertEqual(qwen.resources.min_vram_mib, 30000)

    def test_qwen_params_are_not_applied_to_deepseek(self):
        deepseek = load_runtime("rtx4090", "deepseek-r1-32b")
        self.assertIsNone(deepseek.top_k)
        self.assertIsNone(deepseek.min_p)
        self.assertFalse(deepseek.model.jinja)

    def test_cli_overrides_model_and_device(self):
        cfg = resolve_runtime("rtx4090", "deepseek-r1-32b", {"port": 8090})
        self.assertEqual(cfg.port, 8090)
        self.assertEqual(cfg.bind_host, "127.0.0.1")
        self.assertEqual(cfg.context, 16384)

    def test_cli_parallel_override_requires_matching_budget(self):
        with self.assertRaises(ConfigError):
            resolve_runtime("rtx4090", "deepseek-r1-32b", {"parallel": 1})
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        args = cfg.llama_args()
        self.assertEqual(args[args.index("-np") + 1], "4")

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
        self.assertEqual(effective["pass_reasoning_scope"], "client history; not a llama-server flag")
        self.assertIn("-np", effective["llama_args"])
        self.assertIn("-ctk", effective["llama_args"])

    def test_ipv6_loopback_url_and_publish(self):
        self.assertEqual(format_http_host("::1"), "[::1]")
        self.assertEqual(publish_spec("::1", 8080), "[::1]:8080:8080")
        cfg = resolve_runtime("rtx4090", "deepseek-r1-32b", {"bind_host": "::1"})
        self.assertEqual(cfg.base_url, "http://[::1]:8080")

    def test_illegal_sampling_and_cache_are_rejected(self):
        with self.assertRaises(ConfigError):
            resolve_runtime("rtx4090", "deepseek-r1-32b", {"top_p": 1.5})
        with self.assertRaises(ConfigError):
            resolve_runtime("rtx4090", "deepseek-r1-32b", {"cache_type_k": "q3_k"})

    def test_budget_mismatch_is_rejected(self):
        with self.assertRaises(ConfigError):
            resolve_runtime("rtx4090", "deepseek-r1-32b", {"context": 8192})

    def test_unknown_model_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs" / "models").mkdir(parents=True)
            (root / "configs" / "models" / "demo.toml").write_text(
                """
                [model]
                id = "demo"
                name = "demo"
                quant = "Q4"
                context = 16
                mystery = 1
                [files]
                paths = ["a.gguf"]
                sizes = [4]
                [sampling]
                temperature = 0.1
                top_p = 0.9
                """,
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_model("demo", root)

    def test_unverified_device_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs" / "devices").mkdir(parents=True)
            (root / "configs" / "devices" / "lab.toml").write_text(
                """
                [device]
                name = "lab"
                architecture = "x86_64"
                gpu = "none"
                compute_capability = "0"
                cuda_arch = "89"
                cuda_version = "13.2"
                verified = false
                [runtime]
                backend = "llama.cpp"
                image = "example"
                """,
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_device("lab", root)


if __name__ == "__main__":
    unittest.main()
