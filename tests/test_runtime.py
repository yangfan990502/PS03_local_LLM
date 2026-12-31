import unittest
from dataclasses import replace
from unittest.mock import patch

from local_llm.config import load_runtime, resolve_runtime
from local_llm.runtime import RuntimeError_, docker_args, start, status, stop, vram_budget_mib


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
        self.assertEqual(args[args.index("-np") + 1], "4")
        self.assertIn("--kv-unified", args)
        self.assertEqual(args[args.index("-ctk") + 1], "f16")
        self.assertEqual(args[args.index("-ctv") + 1], "f16")
        self.assertNotIn("--jinja", args)
        self.assertNotIn("--reasoning-effort", args)
        self.assertNotIn("pass_reasoning", args)

    def test_qwen_command_keeps_v1_model_args(self):
        cfg = load_runtime("rtx4090", "qwen4-35b-a3b")
        args = docker_args(cfg)
        self.assertIn("--jinja", args)
        self.assertEqual(args[args.index("--reasoning-effort") + 1], "high")
        self.assertEqual(args[args.index("-c") + 1], "32768")
        self.assertEqual(args[args.index("--top-k") + 1], "20")
        self.assertEqual(args[args.index("--min-p") + 1], "0.0")
        self.assertEqual(args[args.index("-np") + 1], "4")
        self.assertTrue(any(item.endswith("qwen4-35b-a3b:/models:ro") for item in args))

    def test_parallel_and_kv_change_start_command(self):
        base = load_runtime("rtx4090", "deepseek-r1-32b")
        changed = replace(base, parallel=2, cache_type_k="q8_0", cache_type_v="q8_0")
        base_args = docker_args(base)
        changed_args = docker_args(changed)
        self.assertEqual(base_args[base_args.index("-np") + 1], "4")
        self.assertEqual(changed_args[changed_args.index("-np") + 1], "2")
        self.assertEqual(changed_args[changed_args.index("-ctk") + 1], "q8_0")
        self.assertEqual(changed_args[changed_args.index("-ctv") + 1], "q8_0")
        self.assertNotEqual(base_args, changed_args)

    def test_effective_matches_start_args(self):
        cfg = load_runtime("rtx4090", "qwen4-35b-a3b")
        args = docker_args(cfg)
        for item in cfg.effective()["llama_args"]:
            self.assertIn(item, args)
        self.assertEqual(cfg.effective()["parallel"], 4)
        self.assertEqual(cfg.effective()["cache_type_k"], "f16")

    def test_cli_port_override_changes_publish(self):
        cfg = resolve_runtime("rtx4090", "deepseek-r1-32b", {"port": 8091})
        args = docker_args(cfg)
        self.assertIn("127.0.0.1:8091:8080", args)

    def test_vram_budget_comes_from_model_config(self):
        deepseek = load_runtime("rtx4090", "deepseek-r1-32b")
        qwen = load_runtime("rtx4090", "qwen4-35b-a3b")
        self.assertEqual(vram_budget_mib(deepseek), (32000, "measured-conservative"))
        self.assertEqual(vram_budget_mib(qwen), (30000, "measured-conservative"))

    def test_refuses_unmanaged_stop_name(self):
        with patch("local_llm.runtime.docker_available", return_value=True), patch(
            "local_llm.runtime.container_state",
            return_value={
                "name": "myedge-qwen4-35b-a3b",
                "exists": True,
                "running": True,
                "labels": {},
                "status": "RUNNING",
            },
        ):
            with self.assertRaises(RuntimeError_):
                stop(name="myedge-qwen4-35b-a3b")

    def test_same_name_unmanaged_container_is_not_removed(self):
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        with patch("local_llm.runtime.docker_available", return_value=True), patch(
            "local_llm.runtime.container_state",
            return_value={
                "name": cfg.container_name,
                "exists": True,
                "running": True,
                "labels": {},
                "status": "RUNNING",
            },
        ), patch("local_llm.runtime._docker") as docker:
            with self.assertRaises(RuntimeError_):
                start(cfg)
            docker.assert_not_called()

    def test_prefix_alone_does_not_authorize_stop(self):
        with patch("local_llm.runtime.docker_available", return_value=True), patch(
            "local_llm.runtime.container_state",
            return_value={
                "name": "local-llm-not-ours",
                "exists": True,
                "running": True,
                "labels": {"owner": "someone-else"},
                "status": "RUNNING",
            },
        ):
            with self.assertRaises(RuntimeError_):
                stop(name="local-llm-not-ours")

    def test_repeat_start_skips_vram_budget(self):
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        running = {
            "name": cfg.container_name,
            "exists": True,
            "running": True,
            "image": cfg.image,
            "labels": {
                "ps03.local_llm": "true",
                "ps03.model": cfg.model.id,
                "ps03.device": cfg.device.name,
                "ps03.config": cfg.config_digest(),
            },
            "status": "RUNNING",
        }
        with patch("local_llm.runtime.docker_available", return_value=True), patch(
            "local_llm.runtime.container_state", return_value=running
        ), patch("local_llm.runtime.wait_healthy", return_value=0.1), patch(
            "local_llm.runtime.preflight"
        ) as preflight:
            load_s = start(cfg)
            self.assertEqual(load_s, 0.0)
            preflight.assert_not_called()

    def test_running_container_is_not_ready_without_health(self):
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        with patch(
            "local_llm.runtime.container_state",
            return_value={
                "name": cfg.container_name,
                "exists": True,
                "running": True,
                "labels": {"ps03.local_llm": "true"},
                "status": "RUNNING",
            },
        ), patch("local_llm.runtime.healthy", return_value=False):
            from local_llm.runtime import lifecycle_status

            self.assertEqual(lifecycle_status(cfg), "STARTING")

    def test_stop_failure_is_reported(self):
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        with patch("local_llm.runtime.docker_available", return_value=True), patch(
            "local_llm.runtime.container_state",
            return_value={
                "name": cfg.container_name,
                "exists": True,
                "running": True,
                "labels": {"ps03.local_llm": "true"},
                "status": "RUNNING",
            },
        ), patch(
            "local_llm.runtime._docker",
            return_value=type("R", (), {"returncode": 1, "stderr": "stop failed", "stdout": ""})(),
        ):
            with self.assertRaises(RuntimeError_):
                stop(cfg)

    def test_docker_failure_is_not_stopped(self):
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        with patch("local_llm.runtime.docker_available", return_value=False):
            payload = status(cfg)
            self.assertEqual(payload["lifecycle"], "UNKNOWN")

    def test_start_failure_only_cleans_created_container(self):
        cfg = load_runtime("rtx4090", "deepseek-r1-32b")
        absent = {"name": cfg.container_name, "exists": False, "running": False, "status": "STOPPED"}
        created = {
            "name": cfg.container_name,
            "exists": True,
            "running": True,
            "labels": {"ps03.local_llm": "true"},
            "status": "RUNNING",
        }
        calls = []

        def fake_docker(command):
            calls.append(command)
            if command[:2] == ["docker", "run"]:
                return type("R", (), {"returncode": 0, "stderr": "", "stdout": "id"})()
            return type("R", (), {"returncode": 0, "stderr": "", "stdout": ""})()

        with patch("local_llm.runtime.docker_available", return_value=True), patch(
            "local_llm.runtime.container_state", side_effect=[absent, created]
        ), patch("local_llm.runtime.preflight", return_value={"ok": True, "errors": []}), patch(
            "local_llm.runtime.wait_healthy", side_effect=TimeoutError("timeout")
        ), patch("local_llm.runtime._docker", side_effect=fake_docker), patch(
            "local_llm.runtime.logs", return_value="failed log"
        ):
            with self.assertRaises(TimeoutError):
                start(cfg)
        self.assertTrue(any(cmd[:3] == ["docker", "rm", "-f"] for cmd in calls))
        self.assertTrue(all(cfg.container_name in cmd for cmd in calls if cmd[:2] == ["docker", "rm"]))


if __name__ == "__main__":
    unittest.main()
