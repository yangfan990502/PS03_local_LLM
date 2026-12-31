"""Start and stop one llama.cpp container from resolved device and model config."""

from __future__ import annotations

import json
import socket
import subprocess
import time
from pathlib import Path

from local_llm.config import RuntimeConfig, repo_root
from local_llm.downloader import file_complete, inspect_model
from local_llm.health import healthy, wait_healthy

LABEL = "ps03.local_llm=true"
MANAGED_PREFIX = "local-llm-"


class RuntimeError_(RuntimeError):
    pass


def docker_args(cfg: RuntimeConfig) -> list[str]:
    model = cfg.model
    primary = model.primary_file.name
    args = [
        "docker", "run", "-d", "--rm",
        "--gpus", cfg.device.gpu_request,
        "--name", cfg.container_name,
        "--label", LABEL,
        "--label", f"ps03.model={model.id}",
        "--label", f"ps03.device={cfg.device.name}",
        "-p", f"{cfg.bind_host}:{cfg.port}:8080",
        "-v", f"{model.mount_dir}:/models:ro",
        cfg.image,
        "-m", f"/models/{primary}",
        "-c", str(cfg.context),
        "-ngl", str(cfg.n_gpu_layers),
        "-fa", "on" if cfg.flash_attn else "off",
    ]
    if model.jinja:
        args.append("--jinja")
    if model.reasoning_effort:
        args.extend(["--reasoning-effort", model.reasoning_effort])
    args.extend(["--temp", str(cfg.temperature), "--top-p", str(cfg.top_p)])
    if cfg.top_k is not None:
        args.extend(["--top-k", str(cfg.top_k)])
    if cfg.min_p is not None:
        args.extend(["--min-p", str(cfg.min_p)])
    args.extend(model.extra_args)
    # Host exposure is controlled by -p. The process inside the container still
    # listens on all interfaces so the published mapping can reach it.
    args.extend(["--host", "0.0.0.0", "--port", "8080"])
    return args


def ensure_model_files(cfg: RuntimeConfig) -> None:
    missing = [item.path for item in cfg.model.files if not file_complete(item)]
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise RuntimeError_(f"model files are missing or incomplete: {names}")


def docker_available() -> bool:
    result = subprocess.run(["docker", "info"], check=False, capture_output=True)
    return result.returncode == 0


def gpu_available() -> bool:
    result = subprocess.run(["nvidia-smi", "-L"], check=False, capture_output=True)
    return result.returncode == 0


def image_exists(image: str) -> bool:
    result = subprocess.run(["docker", "image", "inspect", image], check=False, capture_output=True)
    return result.returncode == 0


def port_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def gpu_memory() -> dict:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    used, total, free = [int(part.strip()) for part in out.split(",")]
    return {"used_mib": used, "total_mib": total, "free_mib": free}


def vram_budget_mib(cfg: RuntimeConfig) -> int:
    # Preliminary budget only. Qwen4 maps the second shard instead of loading it
    # entirely into VRAM, so the budget is based on the verified loaded size.
    if cfg.model.id == "qwen4-35b-a3b":
        return 30000
    if cfg.model.id == "deepseek-r1-32b":
        return 32000
    return max(8192, int(cfg.model.total_bytes / (1024 * 1024) * 1.15))


def running_managed() -> list[str]:
    result = subprocess.run(
        ["docker", "ps", "--filter", f"label={LABEL}", "--format", "{{.Names}}"],
        check=True,
        text=True,
        capture_output=True,
    )
    names = [name for name in result.stdout.splitlines() if name]
    if names:
        return names
    # Older V2 containers may lack labels. Fall back to the managed name prefix.
    fallback = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"],
        check=True,
        text=True,
        capture_output=True,
    )
    return [name for name in fallback.stdout.splitlines() if name.startswith(MANAGED_PREFIX)]


def container_state(name: str) -> dict:
    inspect = subprocess.run(["docker", "inspect", name], check=False, text=True, capture_output=True)
    if inspect.returncode != 0:
        return {"name": name, "exists": False, "running": False, "status": "STOPPED"}
    info = json.loads(inspect.stdout)[0]
    running = bool(info.get("State", {}).get("Running"))
    exit_code = info.get("State", {}).get("ExitCode")
    return {
        "name": name,
        "exists": True,
        "running": running,
        "exit_code": exit_code,
        "image": info.get("Config", {}).get("Image"),
        "ports": info.get("NetworkSettings", {}).get("Ports"),
        "labels": info.get("Config", {}).get("Labels") or {},
    }


def lifecycle_status(cfg: RuntimeConfig) -> str:
    state = container_state(cfg.container_name)
    if not state["exists"] or not state["running"]:
        if state.get("exists") and state.get("exit_code") not in {0, None}:
            return "ERROR"
        return "STOPPED"
    if healthy(cfg.base_url):
        return "READY"
    return "STARTING"


def preflight(cfg: RuntimeConfig) -> dict:
    report = {
        "docker": docker_available(),
        "gpu": gpu_available(),
        "image": image_exists(cfg.image),
        "model": inspect_model(cfg.model),
        "port_free": port_free(cfg.bind_host, cfg.port),
        "managed_running": running_managed(),
        "vram": gpu_memory() if gpu_available() else None,
        "vram_budget_mib": vram_budget_mib(cfg),
        "effective": cfg.effective(),
    }
    errors = []
    if not report["docker"]:
        errors.append("Docker is not available")
    if not report["gpu"]:
        errors.append("NVIDIA GPU is not available")
    if not report["image"]:
        errors.append(f"image not found: {cfg.image}")
    if not all(item["ready"] for item in report["model"]):
        errors.append("model shards are missing or incomplete")
    others = [name for name in report["managed_running"] if name != cfg.container_name]
    if others:
        errors.append(f"another managed model is running: {', '.join(others)}")
    if cfg.container_name not in report["managed_running"] and not report["port_free"]:
        errors.append(f"port {cfg.bind_host}:{cfg.port} is already in use")
    if report["vram"] and report["vram"]["free_mib"] < report["vram_budget_mib"]:
        errors.append(
            "free VRAM "
            f"{report['vram']['free_mib']} MiB is below the preliminary budget "
            f"{report['vram_budget_mib']} MiB"
        )
    report["errors"] = errors
    report["ok"] = not errors
    return report


def start(cfg: RuntimeConfig, log_dir: Path | None = None) -> float:
    print(json.dumps(cfg.effective(), ensure_ascii=False, indent=2), flush=True)
    check = preflight(cfg)
    if not check["ok"]:
        raise RuntimeError_("; ".join(check["errors"]))
    if container_state(cfg.container_name)["running"]:
        wait_healthy(cfg.base_url, timeout=cfg.device.start_timeout_s)
        return 0.0
    subprocess.run(["docker", "rm", "-f", cfg.container_name], check=False, capture_output=True)
    started = time.time()
    subprocess.run(docker_args(cfg), check=True)
    try:
        wait_healthy(cfg.base_url, timeout=cfg.device.start_timeout_s)
    except TimeoutError as exc:
        logs(cfg.container_name)
        stop(cfg)
        raise RuntimeError_(f"start timed out after {cfg.device.start_timeout_s}s") from exc
    load_s = time.time() - started
    target_dir = log_dir or (repo_root() / "logs")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / f"{cfg.container_name}.log").write_text(logs(cfg.container_name), encoding="utf-8")
    return load_s


def stop(cfg: RuntimeConfig | None = None, name: str | None = None) -> None:
    targets = []
    if name:
        targets = [name]
    elif cfg is not None:
        targets = [cfg.container_name]
    else:
        targets = running_managed()
    for target in targets:
        state = container_state(target)
        labels = state.get("labels") or {}
        managed = target.startswith(MANAGED_PREFIX) or labels.get("ps03.local_llm") == "true"
        if not managed:
            raise RuntimeError_(f"refusing to stop unmanaged container: {target}")
        subprocess.run(["docker", "stop", target], check=False, capture_output=True)


def logs(name: str, tail: int | None = None) -> str:
    command = ["docker", "logs", name]
    if tail is not None:
        command.extend(["--tail", str(tail)])
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    return (result.stdout or "") + (result.stderr or "")


def status(cfg: RuntimeConfig | None = None) -> dict:
    names = [cfg.container_name] if cfg is not None else running_managed()
    containers = []
    for name in names:
        state = container_state(name)
        if cfg is not None:
            state["lifecycle"] = lifecycle_status(cfg)
        elif state["running"]:
            state["lifecycle"] = "READY" if state["running"] else "STOPPED"
        containers.append(state)
    payload = {"containers": containers}
    if cfg is not None:
        payload["url"] = cfg.base_url
        payload["model"] = cfg.model.id
        payload["device"] = cfg.device.name
        payload["lifecycle"] = lifecycle_status(cfg)
        payload["effective"] = cfg.effective()
    return payload
