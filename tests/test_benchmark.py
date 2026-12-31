import unittest

from local_llm.benchmark import functional_tests, summarize


class BenchmarkTests(unittest.TestCase):
    def test_summarize_formal_runs(self):
        runs = [
            {
                "fixed_question": {"ttft_s": 0.10, "first_content_s": 0.40},
                "fixed_length": {"decode_tok_s": 30.0},
                "prefill": {"prompt_tok_s": 2000.0},
                "multi_turn": {"remembered": True},
                "vram": {"used_mib": 31000},
            },
            {
                "fixed_question": {"ttft_s": 0.12, "first_content_s": 0.50},
                "fixed_length": {"decode_tok_s": 32.0},
                "prefill": {"prompt_tok_s": 2200.0},
                "multi_turn": {"remembered": True},
                "vram": {"used_mib": 31100},
            },
        ]
        summary = summarize(runs)
        self.assertAlmostEqual(summary["ttft_s"], 0.11)
        self.assertAlmostEqual(summary["first_content_s"], 0.45)
        self.assertAlmostEqual(summary["decode_tok_s"], 31.0)
        self.assertAlmostEqual(summary["prefill_tok_s"], 2100.0)
        self.assertTrue(summary["multi_turn_ok"])
        self.assertEqual(summary["peak_vram_mib"], 31100)

    def test_json_requires_city_and_weather(self):
        from local_llm.config import load_runtime
        from unittest.mock import patch

        cfg = load_runtime("rtx4090", "deepseek-r1-32b")

        def fake_post(base_url, payload, timeout=180):
            text = payload["messages"][0]["content"]
            if "JSON" in text:
                return {"choices": [{"message": {"content": "{\"city\":\"Paris\"}"}}]}
            if "weather" in text.lower() or "Paris" in text:
                return {"choices": [{"message": {"content": "no tool"}}]}
            return {"choices": [{"message": {"content": "323 def add hello GPU"}}]}

        with patch("local_llm.benchmark.post", side_effect=fake_post), patch(
            "local_llm.benchmark.run_tool_test",
            return_value={"status": "unverified"},
        ):
            results = functional_tests(cfg)
        self.assertFalse(results["json"]["ok"])
        self.assertTrue(results["json"]["city_ok"])
        self.assertFalse(results["json"]["weather_ok"])


if __name__ == "__main__":
    unittest.main()
