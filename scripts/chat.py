#!/usr/bin/env python3
"""Multi-turn terminal chat against the local llama.cpp server."""

import argparse
import json
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8080"
DIM = "\033[2m"
RESET = "\033[0m"


def color(enabled: bool) -> bool:
    return enabled and sys.stdout.isatty()


class ChatError(Exception):
    pass


def stream_reply(base_url: str, messages: list, show_thinking: bool, use_color: bool, sampling: dict):
    payload = {
        "messages": messages,
        "stream": True,
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
    }
    if sampling.get("top_k") is not None:
        payload["top_k"] = sampling["top_k"]
    if sampling.get("min_p") is not None:
        payload["min_p"] = sampling["min_p"]
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    reasoning = []
    content = []
    timings = None
    thinking_open = False
    answer_open = False

    try:
        response = opener.open(request, timeout=600)
    except urllib.error.URLError as exc:
        raise ChatError(f"连不上本地服务 {base_url}：{exc.reason}") from exc

    with response:
        if response.status != 200:
            detail = response.read().decode("utf-8", errors="replace")
            raise ChatError(detail or f"服务返回 HTTP {response.status}")
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                message = chunk["error"]
                if isinstance(message, dict):
                    message = message.get("message", message)
                raise ChatError(str(message))
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("reasoning_content")
            if isinstance(piece, str) and piece:
                reasoning.append(piece)
                if show_thinking:
                    if not thinking_open:
                        label = f"{DIM}思考{RESET}\n" if use_color else "思考\n"
                        sys.stdout.write(label)
                        thinking_open = True
                    sys.stdout.write(f"{DIM}{piece}{RESET}" if use_color else piece)
                    sys.stdout.flush()
            piece = delta.get("content")
            if isinstance(piece, str) and piece:
                if not content:
                    piece = piece.lstrip("\n")
                if not piece:
                    continue
                content.append(piece)
                if thinking_open and not answer_open:
                    sys.stdout.write("\n\n")
                if not answer_open:
                    sys.stdout.write("回答\n")
                    answer_open = True
                sys.stdout.write(piece)
                sys.stdout.flush()

    if thinking_open or answer_open:
        sys.stdout.write("\n")
        if timings and timings.get("predicted_n"):
            speed = timings.get("predicted_per_second")
            note = f"{timings['predicted_n']} tokens"
            if speed:
                note += f"，{speed:.1f} token/s"
            sys.stdout.write(f"{DIM}{note}{RESET}\n" if use_color else note + "\n")
        sys.stdout.flush()
    elif not reasoning and not content:
        raise ChatError("服务没有返回内容")

    return "".join(reasoning), "".join(content)


def print_help():
    print(
        "命令：\n"
        "  /help          显示这条说明\n"
        "  /clear         清空这次对话的上下文\n"
        "  /think         显示或隐藏思考过程\n"
        "  /exit          退出\n"
        "上下文大约 16K。变长之后用 /clear 重开一轮。"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="在终端里和本地 DeepSeek 多轮对话")
    parser.add_argument("--url", default=DEFAULT_URL, help="llama.cpp 服务地址")
    parser.add_argument("--title", default="DeepSeek-R1-Distill-Qwen-32B")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--min-p", type=float)
    parser.add_argument("--no-think", action="store_true", help="不显示思考过程")
    args = parser.parse_args()
    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
    }

    use_color = color(True)
    show_thinking = not args.no_think
    messages = []

    if sys.stdin.isatty():
        try:
            import readline
        except ImportError:
            readline = None
        else:
            readline.parse_and_bind("set horizontal-scroll-mode off")
            del readline

    print(args.title)
    print(f"服务 {args.url}")
    print("输入 /help 查看命令。")

    while True:
        try:
            line = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in {"/exit", "/quit"}:
            return 0
        if line == "/help":
            print_help()
            continue
        if line == "/clear":
            messages.clear()
            print("上下文已清空。")
            continue
        if line == "/think":
            show_thinking = not show_thinking
            print("思考过程已显示。" if show_thinking else "思考过程已隐藏。")
            continue
        if line.startswith("/"):
            print("没有这个命令。输入 /help 查看。")
            continue

        messages.append({"role": "user", "content": line})
        try:
            reasoning, content = stream_reply(args.url, messages, show_thinking, use_color, sampling)
        except ChatError as exc:
            messages.pop()
            print(exc)
            continue
        except KeyboardInterrupt:
            print("\n已停止这一次生成。")
            messages.pop()
            continue
        assistant = {"role": "assistant", "content": content}
        if reasoning:
            assistant["reasoning_content"] = reasoning
        messages.append(assistant)


if __name__ == "__main__":
    sys.exit(main())
