"""Repeatable performance and functional benchmark against a local server."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from local_llm.builder import LLAMA_COMMIT, image_id
from local_llm.config import RuntimeConfig, repo_root
from local_llm.health import opener
from local_llm.runtime import gpu_memory, logs, start, stop

FIXED_QUESTION = "1+1等于几？只回答数字。"
FIXED_LENGTH_PROMPT = "请写一段关于本地模型部署的说明，不要提前结束。"
MULTI_TURN_FIRST = "我的代号是青竹。只回复：记住了"
MULTI_TURN_SECOND = "我的代号是什么？只回答代号本身。"

MOCK_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return a simulated weather report for a city. No network call.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two integers and return the sum.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    },
]


def prefill_text(tag: str) -> str:
    return (
        f"本地部署记录 {tag}。"
        "这台工作站使用 RTX 4090 和 llama.cpp，在 Docker 中做 CUDA 推理。"
        "请根据上文继续写。"
    ) * 24


def post(base_url: str, payload: dict, timeout: float = 180) -> dict:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    try:
        with opener().open(request, timeout=timeout) as response:
            data = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    data["_wall_s"] = time.time() - started
    return data


def stream_ttft(base_url: str, payload: dict, timeout: float = 180) -> dict:
    payload = dict(payload)
    payload["stream"] = True
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    started = time.time()
    first = None
    first_content = None
    text = []
    reasoning = []
    timings = None
    with opener().open(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            obj = json.loads(chunk)
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reasoning_content") or delta.get("content"):
                if first is None:
                    first = time.time() - started
            if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                reasoning.append(delta["reasoning_content"])
            if isinstance(delta.get("content"), str) and delta["content"]:
                if first_content is None:
                    first_content = time.time() - started
                text.append(delta["content"])
    return {
        "ttft_s": first,
        "first_content_s": first_content,
        "wall_s": time.time() - started,
        "content": "".join(text),
        "reasoning": "".join(reasoning),
        "timings": timings,
        "client_measured": True,
    }


def sampling_of(cfg: RuntimeConfig) -> dict:
    payload = {
        "model": cfg.model.id,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
    }
    if cfg.top_k is not None:
        payload["top_k"] = cfg.top_k
    if cfg.min_p is not None:
        payload["min_p"] = cfg.min_p
    return payload


def one_suite(cfg: RuntimeConfig, tag: str) -> dict:
    sampling = sampling_of(cfg)
    model_field = {"model": cfg.model.id}
    question = {
        "messages": [{"role": "user", "content": FIXED_QUESTION}],
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
        **model_field,
    }
    fixed = stream_ttft(cfg.base_url, question)
    length = post(cfg.base_url, {
        "messages": [{"role": "user", "content": FIXED_LENGTH_PROMPT}],
        "max_tokens": 128,
        "cache_prompt": False,
        **sampling,
        **model_field,
    })
    prefill = post(cfg.base_url, {
        "messages": [{"role": "user", "content": prefill_text(tag)}],
        "max_tokens": 16,
        "cache_prompt": False,
        **sampling,
        **model_field,
    })
    first = post(cfg.base_url, {
        "messages": [{"role": "user", "content": MULTI_TURN_FIRST}],
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
        **model_field,
    })
    first_msg = first["choices"][0]["message"]
    assistant = {"role": "assistant", "content": first_msg.get("content") or ""}
    if cfg.model.pass_reasoning and first_msg.get("reasoning_content"):
        assistant["reasoning_content"] = first_msg["reasoning_content"]
    second = post(cfg.base_url, {
        "messages": [
            {"role": "user", "content": MULTI_TURN_FIRST},
            assistant,
            {"role": "user", "content": MULTI_TURN_SECOND},
        ],
        "max_tokens": 512,
        "cache_prompt": False,
        **sampling,
        **model_field,
    })
    usage = length.get("usage") or {}
    timings = length.get("timings") or {}
    prefill_timings = prefill.get("timings") or {}
    length_msg = length["choices"][0]["message"]
    second_msg = second["choices"][0]["message"]
    second_content = (second_msg.get("content") or "").strip()
    second_reasoning = second_msg.get("reasoning_content") or ""
    remembered = "青竹" in second_content or "青竹" in second_reasoning
    mem = gpu_memory()
    return {
        "tag": tag,
        "fixed_question": {
            "content": fixed["content"].strip(),
            "reasoning_chars": len(fixed["reasoning"]),
            "ttft_s": fixed["ttft_s"],
            "first_content_s": fixed["first_content_s"],
            "wall_s": fixed["wall_s"],
            "client_ttft_s": fixed["ttft_s"],
            "server_timings": fixed["timings"],
        },
        "fixed_length": {
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "decode_tok_s": timings.get("predicted_per_second"),
            "server_timings": timings,
            "client_wall_s": length["_wall_s"],
            "content_chars": len(length_msg.get("content") or ""),
            "reasoning_chars": len(length_msg.get("reasoning_content") or ""),
        },
        "prefill": {
            "prompt_tokens": (prefill.get("usage") or {}).get("prompt_tokens"),
            "prompt_tok_s": prefill_timings.get("prompt_per_second"),
            "prompt_ms": prefill_timings.get("prompt_ms"),
            "cache_n": prefill_timings.get("cache_n"),
            "server_timings": prefill_timings,
        },
        "multi_turn": {
            "first_content": (first_msg.get("content") or "").strip(),
            "second_content": second_content,
            "remembered": remembered,
        },
        "vram": mem,
    }


def summarize(runs: list[dict]) -> dict:
    def avg(path):
        values = []
        for run in runs:
            cursor = run
            for key in path:
                cursor = cursor[key]
            if cursor is not None:
                values.append(float(cursor))
        return sum(values) / len(values) if values else None

    return {
        "ttft_s": avg(["fixed_question", "ttft_s"]),
        "first_content_s": avg(["fixed_question", "first_content_s"]),
        "decode_tok_s": avg(["fixed_length", "decode_tok_s"]),
        "prefill_tok_s": avg(["prefill", "prompt_tok_s"]),
        "multi_turn_ok": all(run["multi_turn"]["remembered"] for run in runs),
        "peak_vram_mib": max(run["vram"]["used_mib"] for run in runs),
    }


def _message_text(message: dict) -> str:
    return ((message.get("content") or "") + "\n" + (message.get("reasoning_content") or "")).strip()


def functional_tests(cfg: RuntimeConfig) -> dict:
    sampling = sampling_of(cfg)
    results = {}

    chinese = post(cfg.base_url, {
        "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
    })
    chinese_text = _message_text(chinese["choices"][0]["message"])
    results["chinese_qa"] = {"ok": bool(chinese_text), "preview": chinese_text[:160]}

    english = post(cfg.base_url, {
        "messages": [{"role": "user", "content": "Answer in one short English sentence: what is a GPU?"}],
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
    })
    english_text = _message_text(english["choices"][0]["message"])
    results["english_qa"] = {"ok": bool(english_text), "preview": english_text[:160]}

    math = post(cfg.base_url, {
        "messages": [{"role": "user", "content": "What is 17*19? Reply with the number only."}],
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
    })
    math_text = _message_text(math["choices"][0]["message"])
    results["math"] = {"ok": "323" in math_text, "preview": math_text[:160]}

    code = post(cfg.base_url, {
        "messages": [{"role": "user", "content": "Write a Python function add(a, b) that returns a+b."}],
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
    })
    code_text = _message_text(code["choices"][0]["message"])
    results["code"] = {"ok": "def add" in code_text, "preview": code_text[:160]}

    json_reply = post(cfg.base_url, {
        "messages": [{"role": "user", "content": "Return only JSON with keys city and weather. city is Paris."}],
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
    })
    json_text = (json_reply["choices"][0]["message"].get("content") or "").strip()
    parsed = None
    try:
        start_idx = json_text.find("{")
        end_idx = json_text.rfind("}")
        parsed = json.loads(json_text[start_idx : end_idx + 1]) if start_idx >= 0 and end_idx > start_idx else None
    except json.JSONDecodeError:
        parsed = None
    city_ok = isinstance(parsed, dict) and str(parsed.get("city", "")).lower() == "paris"
    weather_ok = isinstance(parsed, dict) and bool(str(parsed.get("weather", "")).strip())
    results["json"] = {
        "ok": city_ok and weather_ok,
        "city_ok": city_ok,
        "weather_ok": weather_ok,
        "preview": json_text[:160],
        "parsed": parsed,
        "raw": json_text,
    }

    results["tools"] = run_tool_test(cfg, sampling)
    return results


def run_tool_test(cfg: RuntimeConfig, sampling: dict) -> dict:
    try:
        first = post(cfg.base_url, {
            "messages": [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}],
            "tools": MOCK_TOOLS,
            "tool_choice": "auto",
            "max_tokens": 256,
            "cache_prompt": False,
            **sampling,
        })
    except RuntimeError as exc:
        return {"status": "unsupported", "detail": str(exc)}
    message = first["choices"][0]["message"]
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        text = _message_text(message)
        if "tool" in text.lower() or not text:
            return {"status": "unverified", "detail": "model did not emit a tool call", "preview": text[:160]}
        return {"status": "failed", "detail": "no tool call", "preview": text[:160]}
    call = tool_calls[0]
    name = ((call.get("function") or {}).get("name")) or call.get("name")
    raw_args = ((call.get("function") or {}).get("arguments")) or call.get("arguments") or "{}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError:
        args = {}
    selected_ok = name == "get_weather"
    args_ok = isinstance(args, dict) and "paris" in str(args.get("city", "")).lower()
    tool_result = {"city": "Paris", "weather": "simulated sunny, 18C"}
    follow = post(cfg.base_url, {
        "messages": [
            {"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."},
            message,
            {
                "role": "tool",
                "tool_call_id": call.get("id", "call_0"),
                "content": json.dumps(tool_result),
            },
        ],
        "tools": MOCK_TOOLS,
        "max_tokens": 256,
        "cache_prompt": False,
        **sampling,
    })
    follow_text = _message_text(follow["choices"][0]["message"])
    understood = "sunny" in follow_text.lower() or "18" in follow_text
    status = "passed" if selected_ok and args_ok and understood else "failed"
    return {
        "status": status,
        "selected": name,
        "arguments": args,
        "selected_ok": selected_ok,
        "args_ok": args_ok,
        "understood_tool_result": understood,
        "preview": follow_text[:160],
    }


def environment(cfg: RuntimeConfig) -> dict:
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    mem = subprocess.run(["free", "-m"], check=True, text=True, capture_output=True).stdout
    offload = []
    try:
        text = logs(cfg.container_name)
        offload = [line for line in text.splitlines() if "offload" in line.lower() or "CUDA0" in line]
    except Exception:
        offload = []
    return {
        "device": cfg.device.name,
        "gpu": smi,
        "image": cfg.image,
        "image_id": image_id(cfg.image),
        "llama_cpp_commit": LLAMA_COMMIT,
        "model": cfg.model.name,
        "quant": cfg.model.quant,
        "file_sizes": [item.size for item in cfg.model.files],
        "context": cfg.context,
        "kv_cache": {"cache_type_k": cfg.model.cache_type_k, "cache_type_v": cfg.model.cache_type_v},
        "n_gpu_layers": cfg.n_gpu_layers,
        "parallel": cfg.parallel,
        "kv_unified": cfg.kv_unified,
        "offload_log": offload,
        "memory": mem,
        "effective": cfg.effective(),
        "llama_args": cfg.llama_args(),
    }


def day_dir() -> Path:
    path = repo_root() / "benchmarks" / time.strftime("%Y-%m-%d")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_report(directory: Path, env: dict, model_results: dict) -> None:
    lines = [
        f"# Benchmark {directory.name}",
        "",
        "## Environment",
        "",
        "```json",
        json.dumps(env, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    for model_id, result in model_results.items():
        lines.extend([
            f"## {model_id}",
            "",
            "```json",
            json.dumps(result.get("summary"), ensure_ascii=False, indent=2),
            "```",
            "",
            "Functional:",
            "",
            "```json",
            json.dumps(result.get("functional"), ensure_ascii=False, indent=2),
            "```",
            "",
        ])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(cfg: RuntimeConfig, runs: int = 3, keep_running: bool = False, functional: bool = True) -> dict:
    load_s = start(cfg, log_dir=repo_root() / "logs")
    env = environment(cfg)
    env["load_s"] = load_s
    warmup = one_suite(cfg, "warmup")
    formal = [one_suite(cfg, f"run{i}") for i in range(1, runs + 1)]
    functional_result = functional_tests(cfg) if functional else {"status": "unverified", "detail": "functional tests skipped"}
    result = {
        "device": cfg.device.name,
        "model": cfg.model.id,
        "load_s": load_s,
        "environment": env,
        "vram_loaded": warmup["vram"],
        "warmup": warmup,
        "runs": formal,
        "summary": summarize(formal),
        "functional": functional_result,
        "commands": [
            f"python -m local_llm benchmark --device {cfg.device.name} --model {cfg.model.id}",
        ],
    }
    if not keep_running:
        stop(cfg)
        time.sleep(2)
        result["vram_after_stop"] = gpu_memory()
    directory = day_dir()
    (directory / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    path = directory / f"{cfg.model.id}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    existing = {}
    for item in directory.glob("*.json"):
        if item.name == "environment.json":
            continue
        existing[item.stem] = json.loads(item.read_text(encoding="utf-8"))
    write_report(directory, env, existing)
    result["output"] = str(path)
    return result
