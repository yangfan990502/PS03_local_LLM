"""Multi-turn terminal chat against the local OpenAI-compatible API."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

from local_llm.health import healthy, opener

DIM = "\033[2m"
RESET = "\033[0m"


class ChatError(Exception):
    pass


def color(enabled: bool) -> bool:
    return enabled and sys.stdout.isatty()


def make_opener(proxy: str | None):
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        return urllib.request.build_opener(handler)
    return opener()


def stream_reply(
    base_url: str,
    messages: list,
    show_thinking: bool,
    use_color: bool,
    sampling: dict,
    proxy: str | None = None,
):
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
    if sampling.get("model"):
        payload["model"] = sampling["model"]
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    reasoning = []
    content = []
    timings = None
    thinking_open = False
    answer_open = False
    started = time.time()
    first_token_s = None
    first_content_s = None
    saw_done = False

    try:
        response = make_opener(proxy).open(request, timeout=600)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ChatError(f"服务返回 HTTP {exc.code}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise ChatError(f"连不上本地服务 {base_url}：{exc.reason}") from exc

    with response:
        if response.status != 200:
            detail = response.read().decode("utf-8", errors="replace")
            raise ChatError(detail or f"服务返回 HTTP {response.status}")
        try:
            buffer = ""
            while True:
                raw = response.read(1024)
                if not raw:
                    break
                buffer += raw.decode("utf-8", errors="replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        saw_done = True
                        buffer = ""
                        break
                    try:
                        data = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
                    if "error" in data:
                        message = data["error"]
                        if isinstance(message, dict):
                            message = message.get("message", message)
                        raise ChatError(str(message))
                    if isinstance(data.get("timings"), dict):
                        timings = data["timings"]
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("reasoning_content")
                    if isinstance(piece, str) and piece:
                        if first_token_s is None:
                            first_token_s = time.time() - started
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
                        if first_token_s is None:
                            first_token_s = time.time() - started
                        if first_content_s is None:
                            first_content_s = time.time() - started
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
                if saw_done:
                    break
        except (ConnectionError, TimeoutError, OSError) as exc:
            raise ChatError(f"服务中断：{exc}") from exc

    if not saw_done and not reasoning and not content:
        raise ChatError("服务中断，没有收到完整的流式响应")
    if thinking_open or answer_open:
        sys.stdout.write("\n")
        notes = []
        if first_token_s is not None:
            notes.append(f"首 token {first_token_s:.3f}s")
        if first_content_s is not None:
            notes.append(f"首个回答 token {first_content_s:.3f}s")
        if timings and timings.get("predicted_n"):
            speed = timings.get("predicted_per_second")
            note = f"{timings['predicted_n']} tokens"
            if speed:
                note += f"，{speed:.1f} token/s"
            notes.append(note)
        if notes:
            text = "；".join(notes)
            sys.stdout.write(f"{DIM}{text}{RESET}\n" if use_color else text + "\n")
        sys.stdout.flush()
    elif not reasoning and not content:
        raise ChatError("服务没有返回内容")
    elif not saw_done:
        sys.stdout.write("\n流式响应不完整，已保留目前收到的内容。\n")

    return "".join(reasoning), "".join(content)


def print_help(context: int | None) -> None:
    extra = f"\n当前上下文配置：{context}。" if context else ""
    print(
        "命令：\n"
        "  /help          显示这条说明\n"
        "  /clear         清空这次对话的上下文\n"
        "  /think         显示或隐藏思考过程\n"
        "  /exit          退出"
        + extra
    )


def chat_loop(
    base_url: str,
    title: str,
    sampling: dict,
    show_thinking: bool = True,
    context: int | None = None,
    pass_reasoning: bool = True,
    proxy: str | None = None,
) -> int:
    if not healthy(base_url):
        print(f"本地服务不可用：{base_url}")
        return 1
    use_color = color(True)
    messages = []

    if sys.stdin.isatty():
        try:
            import readline
        except ImportError:
            readline = None
        else:
            readline.parse_and_bind("set horizontal-scroll-mode off")
            del readline

    print(title)
    print(f"服务 {base_url}")
    if context:
        print(f"上下文 {context}")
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
            print_help(context)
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
            reasoning, content = stream_reply(
                base_url, messages, show_thinking, use_color, sampling, proxy=proxy
            )
        except ChatError as exc:
            messages.pop()
            print(exc)
            continue
        except KeyboardInterrupt:
            print("\n已停止这一次生成。")
            messages.pop()
            continue
        assistant = {"role": "assistant", "content": content}
        if reasoning and pass_reasoning:
            assistant["reasoning_content"] = reasoning
        messages.append(assistant)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在终端里和本地模型多轮对话")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--title", default="local-llm")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--min-p", type=float)
    parser.add_argument("--proxy")
    parser.add_argument("--no-think", action="store_true")
    args = parser.parse_args(argv)
    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "model": args.model,
    }
    return chat_loop(args.url, args.title, sampling, show_thinking=not args.no_think, proxy=args.proxy)
