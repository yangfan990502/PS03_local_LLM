"""Start and stop one llama.cpp container from resolved device and model config."""

from __future__ import annotations

import fcntl
import json
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from local_llm.config import RuntimeConfig, publish_spec, repo_root
from local_llm.downloader import file_complete, inspect_model
from local_llm.health import healthy, wait_healthy

LABEL = "ps03.local_llm=true"
LABEL_KEY = "ps03.local_llm"
MANAGED_PREFIX = "local-llm-"


class RuntimeError_(RuntimeError):
    pass


def docker_args(cfg: RuntimeConfig) -> list[str]:
    model = cfg.model
    args = [
        "docker", "run", "-d", "--rm",
        "--gpus", cfg.device.gpu_request,
        "--name", cfg.container_name,
        "--label", LABEL,
        "--label", f"ps03.model={model.id}",
        "--label", f"ps03.device={cfg.device.name}",
        "--label", f"ps03.config={cfg.config_digest()}",
        "-p", publish_spec(cfg.bind_host, cfg.port),
        "-v", f"{model.mount_dir}:/models:ro",
        cfg.image,
    ]
    args.extend(cfg.llama_args())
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


def gpu_count() -> int:
    result = subprocess.run(["nvidia-smi", "-L"], check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError_("NVIDIA GPU query failed")
    return len([line for line in result.stdout.splitlines() if line.strip()])


def gpu_memory() -> dict:
    count = gpu_count()
    if count != 1:
        raise RuntimeError_(
            f"this round supports one GPU, found {count}; multi-GPU scheduling is not implemented"
        )
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError_(f"nvidia-smi memory query failed: {result.stderr.strip()}")
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError_(f"unexpected nvidia-smi memory output: {result.stdout!r}")
    used, total, free = [int(part.strip()) for part in lines[0].split(",")]
    return {"used_mib": used, "total_mib": total, "free_mib": free, "gpu_count": count}


def vram_budget_mib(cfg: RuntimeConfig) -> tuple[int, str]:
    budget = cfg.model.resources
    if budget is not None:
        return budget.min_vram_mib, budget.kind
    estimate = max(1, int(cfg.model.total_bytes / (1024 * 1024) * 1.15))
    return estimate, "estimate"


def _docker(command: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, check=False, text=True, capture_output=True)
    except OSError as exc:
        raise RuntimeError_(f"docker command failed: {exc}") from exc


def running_managed() -> list[str]:
    if not docker_available():
        raise RuntimeError_("Docker is not available")
    result = _docker(["docker", "ps", "--filter", f"label={LABEL}", "--format", "{{.Names}}"])
    if result.returncode != 0:
        raise RuntimeError_(f"docker ps failed: {result.stderr.strip()}")
    return [name for name in result.stdout.splitlines() if name]


def is_managed(state: dict) -> bool:
    labels = state.get("labels") or {}
    return labels.get(LABEL_KEY) == "true"


def container_state(name: str) -> dict:
    if not docker_available():
        return {
            "name": name,
            "exists": None,
            "running": None,
            "status": "UNKNOWN",
            "error": "Docker is not available",
        }
    inspect = _docker(["docker", "inspect", name])
    if inspect.returncode != 0:
        err = (inspect.stderr or inspect.stdout or "").lower()
        if "no such object" in err or "no such container" in err:
            return {"name": name, "exists": False, "running": False, "status": "STOPPED"}
        return {
            "name": name,
            "exists": None,
            "running": None,
            "status": "UNKNOWN",
            "error": (inspect.stderr or inspect.stdout or "docker inspect failed").strip(),
        }
    info = json.loads(inspect.stdout)[0]
    running = bool(info.get("State", {}).get("Running"))
    exit_code = info.get("State", {}).get("ExitCode")
    labels = info.get("Config", {}).get("Labels") or {}
    return {
        "name": name,
        "exists": True,
        "running": running,
        "exit_code": exit_code,
        "image": info.get("Config", {}).get("Image"),
        "ports": info.get("NetworkSettings", {}).get("Ports"),
        "labels": labels,
        "managed": labels.get(LABEL_KEY) == "true",
        "config_digest": labels.get("ps03.config"),
        "status": "RUNNING" if running else "EXITED",
    }


def lifecycle_status(cfg: RuntimeConfig) -> str:
    state = container_state(cfg.container_name)
    if state.get("status") == "UNKNOWN":
        return "UNKNOWN"
    if not state["exists"]:
        return "STOPPED"
    if not is_managed(state):
        return "UNKNOWN"
    if not state["running"]:
        if state.get("exit_code") not in {0, None}:
            return "ERROR"
        return "STOPPED"
    if healthy(cfg.base_url):
        return "READY"
    return "STARTING"


def preflight(cfg: RuntimeConfig) -> dict:
    budget, kind = vram_budget_mib(cfg)
    report = {
        "docker": docker_available(),
        "gpu": gpu_available(),
        "image": image_exists(cfg.image),
        "model": inspect_model(cfg.model),
        "port_free": port_free(cfg.bind_host, cfg.port),
        "managed_running": [],
        "vram": None,
        "vram_budget_mib": budget,
        "vram_budget_kind": kind,
        "effective": cfg.effective(),
    }
    errors = []
    if not report["docker"]:
        errors.append("Docker is not available")
        report["errors"] = errors
        report["ok"] = False
        return report
    try:
        report["managed_running"] = running_managed()
    except RuntimeError_ as exc:
        errors.append(str(exc))
    if not report["gpu"]:
        errors.append("NVIDIA GPU is not available")
    else:
        try:
            report["vram"] = gpu_memory()
        except RuntimeError_ as exc:
            errors.append(str(exc))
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
        kind_note = "estimate" if kind == "estimate" else "preliminary budget"
        errors.append(
            "free VRAM "
            f"{report['vram']['free_mib']} MiB is below the {kind_note} "
            f"{report['vram_budget_mib']} MiB"
        )
    report["errors"] = errors
    report["ok"] = not errors
    return report


def _lock_path() -> Path:
    path = repo_root() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path / "runtime.lock"


@contextmanager
def runtime_lock():
    handle = _lock_path().open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _require_managed_or_absent(state: dict, name: str) -> None:
    if state.get("status") == "UNKNOWN":
        raise RuntimeError_(state.get("error") or f"cannot determine state of {name}")
    if state.get("exists") and not is_managed(state):
        raise RuntimeError_(
            f"container {name} exists but is not managed by PS03; "
            "refusing to stop, delete, or take it over. "
            "If this is a leftover unlabeled container, migrate it manually."
        )


def _same_running_config(cfg: RuntimeConfig, state: dict) -> bool:
    labels = state.get("labels") or {}
    return (
        labels.get("ps03.model") == cfg.model.id
        and labels.get("ps03.device") == cfg.device.name
        and labels.get("ps03.config") == cfg.config_digest()
        and state.get("image") == cfg.image
    )


def start(cfg: RuntimeConfig, log_dir: Path | None = None) -> float:
    print(json.dumps(cfg.effective(), ensure_ascii=False, indent=2), flush=True)
    with runtime_lock():
        return _start_locked(cfg, log_dir)


def _start_locked(cfg: RuntimeConfig, log_dir: Path | None = None) -> float:
    if not docker_available():
        raise RuntimeError_("Docker is not available")
    state = container_state(cfg.container_name)
    _require_managed_or_absent(state, cfg.container_name)
    if state.get("running"):
        if not _same_running_config(cfg, state):
            raise RuntimeError_(
                f"{cfg.container_name} is already running with a different configuration; "
                "stop it manually before starting with new parameters"
            )
        wait_healthy(cfg.base_url, timeout=cfg.device.start_timeout_s)
        return 0.0
    if state.get("exists") and is_managed(state) and not state.get("running"):
        # A leftover managed container without --rm success. Remove only this
        # managed instance after confirming labels.
        removed = _docker(["docker", "rm", "-f", cfg.container_name])
        if removed.returncode != 0:
            raise RuntimeError_(f"failed to remove stopped managed container: {removed.stderr.strip()}")
    check = preflight(cfg)
    if not check["ok"]:
        raise RuntimeError_("; ".join(check["errors"]))
    started = time.time()
    created = False
    try:
        launched = _docker(docker_args(cfg))
        if launched.returncode != 0:
            raise RuntimeError_(f"docker run failed: {launched.stderr.strip()}")
        created = True
        wait_healthy(cfg.base_url, timeout=cfg.device.start_timeout_s)
    except Exception:
        if created:
            current = container_state(cfg.container_name)
            if current.get("exists") and is_managed(current):
                logs_text = logs(cfg.container_name)
                target_dir = log_dir or (repo_root() / "logs")
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / f"{cfg.container_name}.failed.log").write_text(logs_text, encoding="utf-8")
                _docker(["docker", "rm", "-f", cfg.container_name])
        raise
    load_s = time.time() - started
    target_dir = log_dir or (repo_root() / "logs")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / f"{cfg.container_name}.log").write_text(logs(cfg.container_name), encoding="utf-8")
    return load_s


def stop(cfg: RuntimeConfig | None = None, name: str | None = None) -> None:
    with runtime_lock():
        _stop_locked(cfg, name)


def _stop_locked(cfg: RuntimeConfig | None = None, name: str | None = None) -> None:
    if not docker_available():
        raise RuntimeError_("Docker is not available")
    if name:
        targets = [name]
    elif cfg is not None:
        targets = [cfg.container_name]
    else:
        targets = running_managed()
    for target in targets:
        state = container_state(target)
        if state.get("status") == "UNKNOWN":
            raise RuntimeError_(state.get("error") or f"cannot determine state of {target}")
        if not state.get("exists"):
            continue
        if not is_managed(state):
            raise RuntimeError_(f"refusing to stop unmanaged container: {target}")
        stopped = _docker(["docker", "stop", target])
        if stopped.returncode != 0:
            raise RuntimeError_(f"failed to stop {target}: {stopped.stderr.strip()}")
        after = container_state(target)
        if after.get("running"):
            raise RuntimeError_(f"container {target} is still running after stop")


def logs(name: str, tail: int | None = None) -> str:
    state = container_state(name)
    if state.get("exists") and not is_managed(state):
        raise RuntimeError_(f"refusing to read logs of unmanaged container: {name}")
    command = ["docker", "logs", name]
    if tail is not None:
        command.extend(["--tail", str(tail)])
    result = _docker(command)
    return (result.stdout or "") + (result.stderr or "")


def status(cfg: RuntimeConfig | None = None) -> dict:
    if not docker_available():
        return {"lifecycle": "UNKNOWN", "error": "Docker is not available", "containers": []}
    names = [cfg.container_name] if cfg is not None else running_managed()
    containers = []
    for name in names:
        state = container_state(name)
        if cfg is not None:
            state["lifecycle"] = lifecycle_status(cfg)
        elif state.get("status") == "UNKNOWN":
            state["lifecycle"] = "UNKNOWN"
        elif state.get("running") and is_managed(state):
            ports = state.get("ports") or {}
            published = None
            mapping = ports.get("8080/tcp") or []
            if mapping:
                host = mapping[0].get("HostIp") or "127.0.0.1"
                port = mapping[0].get("HostPort")
                if host and ":" in host and not str(host).startswith("["):
                    host = f"[{host}]"
                published = f"http://{host}:{port}"
            state["url"] = published
            state["lifecycle"] = "READY" if published and healthy(published) else "STARTING"
        elif state.get("exists") and not state.get("running"):
            state["lifecycle"] = "ERROR" if state.get("exit_code") not in {0, None} else "STOPPED"
        else:
            state["lifecycle"] = "STOPPED"
        containers.append(state)
    payload = {"containers": containers}
    if cfg is not None:
        payload["url"] = cfg.base_url
        payload["model"] = cfg.model.id
        payload["device"] = cfg.device.name
        payload["lifecycle"] = lifecycle_status(cfg)
        payload["effective"] = cfg.effective()
    elif not containers:
        payload["lifecycle"] = "STOPPED"
    elif any(item.get("lifecycle") == "READY" for item in containers):
        payload["lifecycle"] = "READY"
    elif any(item.get("lifecycle") == "STARTING" for item in containers):
        payload["lifecycle"] = "STARTING"
    else:
        payload["lifecycle"] = containers[0].get("lifecycle", "UNKNOWN")
    return payload
