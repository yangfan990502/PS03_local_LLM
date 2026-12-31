"""Unified command line for local model download, serve, chat, and bench."""

from __future__ import annotations

import argparse
import json
import sys

from local_llm.benchmark import run_benchmark
from local_llm.builder import build_image
from local_llm.chat import chat_loop
from local_llm.config import (
    ConfigError,
    list_devices,
    list_models,
    load_device,
    load_model,
    resolve_runtime,
)
from local_llm.doctor import main as doctor_main
from local_llm.downloader import DownloadError, download_model, inspect_model, model_ready
from local_llm.health import healthy
from local_llm.runtime import RuntimeError_, logs, start, status, stop


def add_device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="rtx4090")


def add_runtime_overrides(parser: argparse.ArgumentParser) -> None:
    add_device(parser)
    parser.add_argument("--port", type=int)
    parser.add_argument("--bind-host")
    parser.add_argument("--image")
    parser.add_argument("--context", type=int)


def overrides_of(args: argparse.Namespace) -> dict:
    return {
        "port": getattr(args, "port", None),
        "bind_host": getattr(args, "bind_host", None),
        "image": getattr(args, "image", None),
        "context": getattr(args, "context", None),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-llm", description="本地大模型部署与运行")
    add_device(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="检查 Docker、GPU、镜像和模型文件")
    add_device(doctor)

    listed = sub.add_parser("list-models", help="列出模型和设备配置")
    add_device(listed)
    sub.add_parser("list", help="列出模型和设备配置")

    download = sub.add_parser("download", help="下载模型；完整文件会跳过")
    download.add_argument("--model", required=True)
    download.add_argument("--verify", action="store_true")
    download.add_argument("--proxy")

    build = sub.add_parser("build", help="构建或复用 CUDA 镜像")
    add_device(build)
    build.add_argument("--rebuild", action="store_true")
    build.add_argument("--recipe", choices=["reuse", "legacy", "nvidia"], default="reuse")

    start_cmd = sub.add_parser("start", help="启动一个模型服务")
    add_runtime_overrides(start_cmd)
    start_cmd.add_argument("--model", required=True)

    stop_cmd = sub.add_parser("stop", help="停止本工程管理的模型服务")
    add_runtime_overrides(stop_cmd)
    stop_cmd.add_argument("--model")

    status_cmd = sub.add_parser("status", help="查看服务状态")
    add_runtime_overrides(status_cmd)
    status_cmd.add_argument("--model")

    health_cmd = sub.add_parser("health", help="检查 API 是否可用")
    add_runtime_overrides(health_cmd)
    health_cmd.add_argument("--model")

    log_cmd = sub.add_parser("logs", help="查看本工程模型服务日志")
    add_runtime_overrides(log_cmd)
    log_cmd.add_argument("--model", required=True)
    log_cmd.add_argument("--tail", type=int, default=200)

    chat = sub.add_parser("chat", help="终端多轮对话")
    add_runtime_overrides(chat)
    chat.add_argument("--model", required=True)
    chat.add_argument("--no-think", action="store_true")
    chat.add_argument("--proxy")

    bench = sub.add_parser("benchmark", help="按固定协议做性能测试")
    add_runtime_overrides(bench)
    bench.add_argument("--model", required=True)
    bench.add_argument("--runs", type=int, default=3)
    bench.add_argument("--keep-running", action="store_true")
    bench.add_argument("--skip-functional", action="store_true")
    bench_alias = sub.add_parser("bench", help="benchmark 的别名")
    add_runtime_overrides(bench_alias)
    bench_alias.add_argument("--model", required=True)
    bench_alias.add_argument("--runs", type=int, default=3)
    bench_alias.add_argument("--keep-running", action="store_true")
    bench_alias.add_argument("--skip-functional", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return dispatch(args)
    except (ConfigError, DownloadError, RuntimeError_, TimeoutError) as exc:
        print(exc, file=sys.stderr)
        return 1


def _runtime(args: argparse.Namespace):
    if not args.model:
        raise ConfigError("this command needs --model")
    return resolve_runtime(args.device, args.model, overrides_of(args))


def dispatch(args: argparse.Namespace) -> int:
    if args.command == "doctor":
        return doctor_main(args.device)

    if args.command in {"list", "list-models"}:
        print("devices:", ", ".join(list_devices()) or "(none)")
        print("models:", ", ".join(list_models()) or "(none)")
        print("templates: rtx5070ti.example (unverified)")
        print("agx: not configured in this round")
        return 0

    if args.command == "download":
        model = load_model(args.model)
        download_model(model, verify_hash=args.verify, proxy=args.proxy)
        print(json.dumps(inspect_model(model, verify_hash=args.verify), ensure_ascii=False, indent=2))
        return 0

    if args.command == "build":
        device = load_device(args.device)
        build_image(device, rebuild=args.rebuild, recipe=args.recipe)
        return 0

    if args.command == "start":
        cfg = _runtime(args)
        if not model_ready(cfg.model):
            raise RuntimeError_(f"model is not ready: {args.model}")
        load_s = start(cfg)
        print(f"started {cfg.model.id} at {cfg.base_url} in {load_s:.2f}s")
        return 0

    if args.command == "stop":
        cfg = resolve_runtime(args.device, args.model, overrides_of(args)) if args.model else None
        stop(cfg)
        print("stopped")
        return 0


    if args.command == "status":
        cfg = resolve_runtime(args.device, args.model, overrides_of(args)) if args.model else None
        print(json.dumps(status(cfg), ensure_ascii=False, indent=2))
        return 0

    if args.command == "health":
        if args.model:
            cfg = _runtime(args)
            url = cfg.base_url
        else:
            device = load_device(args.device)
            url = f"http://{device.bind_host}:{device.port}"
        ok = healthy(url)
        print("ok" if ok else "unavailable")
        return 0 if ok else 1

    if args.command == "logs":
        cfg = _runtime(args)
        print(logs(cfg.container_name, tail=args.tail))
        return 0

    if args.command == "chat":
        cfg = _runtime(args)
        sampling = {
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "min_p": cfg.min_p,
            "model": cfg.model.id,
        }
        return chat_loop(
            cfg.base_url,
            cfg.model.name,
            sampling,
            show_thinking=not args.no_think,
            context=cfg.context,
            pass_reasoning=cfg.model.pass_reasoning,
            proxy=args.proxy,
        )

    if args.command in {"benchmark", "bench"}:
        cfg = _runtime(args)
        result = run_benchmark(
            cfg,
            runs=args.runs,
            keep_running=args.keep_running,
            functional=not args.skip_functional,
        )
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
        print(json.dumps(result["functional"], ensure_ascii=False, indent=2))
        print(result["output"])
        return 0

    raise ConfigError(f"unknown command: {args.command}")
