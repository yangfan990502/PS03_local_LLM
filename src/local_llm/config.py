"""Load device and model TOML without changing the system Python.

Python 3.10 on this machine has neither tomllib nor tomli. The project keeps a
documented TOML subset parser so the CLI stays zero-dependency. Supported
values are strings, integers, floats, booleans, and arrays of those values.
Dotted tables, inline tables, and dates are rejected.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    pass


DEFAULTS = {
    "bind_host": "127.0.0.1",
    "port": 8080,
    "gpu_request": "all",
    "n_gpu_layers": 99,
    "flash_attn": True,
    "start_timeout_s": 180,
    "parallel": 4,
    "cache_type_k": "f16",
    "cache_type_v": "f16",
    "kv_unified": True,
}

LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}

# Values accepted by llama-server at commit 4f9c6e7.
KV_CACHE_TYPES = {
    "f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
}

CHAT_TEMPLATES = {
    "default", "jinja",
    "bailing", "bailing-think", "bailing2", "chatglm3", "chatglm4", "chatml",
    "command-r", "deepseek", "deepseek-ocr", "deepseek2", "deepseek3",
    "exaone-moe", "exaone3", "exaone4", "falcon3", "gemma", "gigachat",
    "glmedge", "gpt-oss", "granite", "granite-4.0", "granite-4.1", "grok-2",
    "hunyuan-dense", "hunyuan-moe", "hunyuan-vl", "kimi-k2", "llama2",
    "llama2-sys", "llama2-sys-bos", "llama2-sys-strip", "llama3", "llama4",
    "megrez", "minicpm", "mistral-v1", "mistral-v3", "mistral-v3-tekken",
    "mistral-v7", "mistral-v7-tekken", "monarch", "openchat", "orion",
    "pangu-embedded", "phi3", "phi4", "rwkv-world", "seed_oss", "smolvlm",
    "solar-open", "vicuna", "vicuna-orca", "yandex", "zephyr",
}

MANAGED_SERVER_FLAGS = {
    "-m", "--model",
    "-c", "--ctx-size",
    "-ngl", "--gpu-layers", "--n-gpu-layers",
    "-fa", "--flash-attn",
    "-np", "--parallel",
    "-ctk", "--cache-type-k",
    "-ctv", "--cache-type-v",
    "-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified",
    "--temp", "--temperature",
    "--top-p", "--top-k", "--min-p",
    "--jinja", "--no-jinja",
    "--chat-template", "--chat-template-file",
    "--reasoning-effort",
    "--host", "--port",
}

DEVICE_TABLES = {
    "device": {"name", "architecture", "gpu", "compute_capability", "cuda_arch", "cuda_version", "verified", "notes"},
    "runtime": {"backend", "image", "bind_host", "port", "gpu_request", "start_timeout_s"},
    "security": {"allowed_bind_hosts"},
    "paths": {"model_root"},
    "build": {
        "cuda_devel", "cuda_runtime", "cuda_devel_digest", "cuda_runtime_digest",
        "llama_commit", "jobs",
    },
}

MODEL_TABLES = {
    "model": {
        "id", "name", "source", "revision", "quant", "context", "n_gpu_layers",
        "flash_attn", "jinja", "chat_template", "reasoning_effort", "pass_reasoning",
        "parallel", "kv_unified", "extra_args",
    },
    "files": {"dir", "paths", "sizes", "sha256", "sha256_trusted"},
    "download": {"urls"},
    "kv_cache": {"cache_type_k", "cache_type_v"},
    "sampling": {"temperature", "top_p", "top_k", "min_p"},
    "resources": {
        "min_vram_mib", "budget_kind", "budget_context", "budget_parallel",
        "budget_cache_type_k", "budget_cache_type_v", "notes",
    },
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_toml(text: str) -> dict[str, Any]:
    """Parse the small TOML subset used by this project's config files."""
    data: dict[str, Any] = {}
    current = data
    current_name = ""
    pending = ""
    pending_line = 0
    seen_tables: set[str] = set()
    seen_keys: dict[str, set[str]] = {"": set()}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw).strip()
        if not line and not pending:
            continue
        if pending:
            pending = f"{pending} {line}".strip()
        else:
            pending = line
            pending_line = line_no
        if not _value_complete(pending):
            continue
        line = pending
        pending = ""
        if line.startswith("[") and line.endswith("]") and "=" not in line:
            name = line[1:-1].strip()
            if not name or "." in name:
                raise ConfigError(f"unsupported table on line {pending_line}: {line}")
            if name in seen_tables:
                raise ConfigError(f"duplicate table on line {pending_line}: {name}")
            seen_tables.add(name)
            current = data.setdefault(name, {})
            if not isinstance(current, dict):
                raise ConfigError(f"table conflict on line {pending_line}: {name}")
            current_name = name
            seen_keys.setdefault(name, set())
            continue
        if "=" not in line:
            raise ConfigError(f"invalid line {pending_line}: {line}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"missing key on line {pending_line}")
        if key in seen_keys[current_name]:
            raise ConfigError(f"duplicate key on line {pending_line}: {key}")
        seen_keys[current_name].add(key)
        current[key] = _parse_value(value.strip(), pending_line)
    if pending:
        raise ConfigError(f"unterminated value starting on line {pending_line}")
    return data


def load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    return parse_toml(path.read_text(encoding="utf-8"))


def _reject_unknown(raw: dict[str, Any], allowed: dict[str, set[str]], path: Path) -> None:
    for table, keys in raw.items():
        if table not in allowed:
            raise ConfigError(f"{path} has unsupported table [{table}]")
        if not isinstance(keys, dict):
            raise ConfigError(f"{path} table [{table}] must be a table")
        extra = set(keys) - allowed[table]
        if extra:
            names = ", ".join(sorted(extra))
            raise ConfigError(f"{path} has unsupported keys in [{table}]: {names}")


def _strip_comment(line: str) -> str:
    in_string = False
    escaped = False
    for index, char in enumerate(line):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "#":
            return line[:index]
    return line


def _value_complete(text: str) -> bool:
    if "=" not in text and text.startswith("["):
        return text.endswith("]")
    if "=" not in text:
        return True
    value = text.split("=", 1)[1]
    in_string = False
    escaped = False
    depth = 0
    for char in value:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
    return not in_string and depth <= 0


def _parse_value(text: str, line_no: int) -> Any:
    if text in {"true", "false"}:
        return text == "true"
    if text.startswith('"') or text.startswith("[") or text[:1].isdigit() or text[:1] in {"-", "+"}:
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ConfigError(f"invalid value on line {line_no}: {text}") from exc
        if isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, list) and all(isinstance(item, (str, int, float, bool)) for item in value):
            return value
        raise ConfigError(f"unsupported value type on line {line_no}: {text}")
    raise ConfigError(f"unsupported value on line {line_no}: {text}")


def _require(table: dict[str, Any], key: str, path: Path) -> Any:
    if key not in table:
        raise ConfigError(f"{path} is missing {key}")
    return table[key]


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer")
    return value


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    return float(value)


def _as_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be a boolean")
    return value


def _as_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be a string")
    return value


def format_http_host(host: str) -> str:
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def publish_spec(bind_host: str, port: int) -> str:
    return f"{format_http_host(bind_host)}:{port}:8080"


@dataclass
class DeviceConfig:
    name: str
    architecture: str
    gpu: str
    compute_capability: str
    cuda_arch: str
    cuda_version: str
    backend: str
    image: str
    bind_host: str
    port: int
    gpu_request: str
    model_root: Path
    allowed_bind_hosts: list[str]
    start_timeout_s: int
    verified: bool
    notes: str
    source: Path
    cuda_devel: str = "nvidia/cuda:13.2.1-devel-ubuntu22.04"
    cuda_runtime: str = "nvidia/cuda:13.2.1-runtime-ubuntu22.04"
    cuda_devel_digest: str = ""
    cuda_runtime_digest: str = ""
    llama_commit: str = "4f9c6e7bfd87267bc80fee13132d0c6227ccf247"
    build_jobs: int = 8


@dataclass
class ModelFile:
    path: Path
    size: int
    sha256: str
    url: str
    sha256_trusted: bool = False
    revision: str = ""


@dataclass
class ResourceBudget:
    min_vram_mib: int
    kind: str
    context: int
    parallel: int
    cache_type_k: str
    cache_type_v: str
    notes: str = ""


@dataclass
class ModelConfig:
    id: str
    name: str
    source_repo: str
    revision: str
    quant: str
    context: int
    n_gpu_layers: int
    flash_attn: bool
    jinja: bool
    chat_template: str
    reasoning_effort: str
    pass_reasoning: bool
    temperature: float
    top_p: float
    top_k: int | None
    min_p: float | None
    parallel: int
    kv_unified: bool
    cache_type_k: str
    cache_type_v: str
    files: list[ModelFile]
    extra_args: list[str] = field(default_factory=list)
    resources: ResourceBudget | None = None
    source: Path = Path()

    @property
    def primary_file(self) -> Path:
        return self.files[0].path

    @property
    def mount_dir(self) -> Path:
        parents = {item.path.parent for item in self.files}
        if len(parents) != 1:
            raise ConfigError(f"model {self.id} files must share one directory")
        return next(iter(parents))

    @property
    def total_bytes(self) -> int:
        return sum(item.size for item in self.files)


@dataclass
class RuntimeConfig:
    device: DeviceConfig
    model: ModelConfig
    root: Path
    bind_host: str
    port: int
    image: str
    context: int
    n_gpu_layers: int
    flash_attn: bool
    temperature: float
    top_p: float
    top_k: int | None
    min_p: float | None
    parallel: int
    kv_unified: bool
    cache_type_k: str
    cache_type_v: str

    @property
    def container_name(self) -> str:
        return f"local-llm-{self.model.id}"

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.bind_host in {"0.0.0.0", "::"} else self.bind_host
        return f"http://{format_http_host(host)}:{self.port}"

    def llama_args(self) -> list[str]:
        primary = self.model.primary_file.name
        args = [
            "-m", f"/models/{primary}",
            "-c", str(self.context),
            "-ngl", str(self.n_gpu_layers),
            "-fa", "on" if self.flash_attn else "off",
            "-np", str(self.parallel),
            "-ctk", self.cache_type_k,
            "-ctv", self.cache_type_v,
        ]
        if self.kv_unified:
            args.append("--kv-unified")
        else:
            args.append("--no-kv-unified")
        if self.model.jinja:
            args.append("--jinja")
        if self.model.chat_template not in {"", "default", "jinja"}:
            args.extend(["--chat-template", self.model.chat_template])
        if self.model.reasoning_effort:
            args.extend(["--reasoning-effort", self.model.reasoning_effort])
        args.extend(["--temp", str(self.temperature), "--top-p", str(self.top_p)])
        if self.top_k is not None:
            args.extend(["--top-k", str(self.top_k)])
        if self.min_p is not None:
            args.extend(["--min-p", str(self.min_p)])
        args.extend(self.model.extra_args)
        args.extend(["--host", "0.0.0.0", "--port", "8080"])
        return args

    def config_digest(self) -> str:
        payload = {
            "image": self.image,
            "bind_host": self.bind_host,
            "port": self.port,
            "llama_args": self.llama_args(),
            "mount": str(self.model.mount_dir),
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def effective(self) -> dict[str, Any]:
        budget = self.model.resources
        return {
            "device": self.device.name,
            "model": self.model.id,
            "image": self.image,
            "bind_host": self.bind_host,
            "port": self.port,
            "publish": publish_spec(self.bind_host, self.port),
            "url": self.base_url,
            "context": self.context,
            "context_scope": "server KV pool; with kv_unified each slot may use up to this size",
            "n_gpu_layers": self.n_gpu_layers,
            "flash_attn": self.flash_attn,
            "parallel": self.parallel,
            "kv_unified": self.kv_unified,
            "cache_type_k": self.cache_type_k,
            "cache_type_v": self.cache_type_v,
            "jinja": self.model.jinja,
            "chat_template": self.model.chat_template,
            "chat_template_scope": "server",
            "reasoning_effort": self.model.reasoning_effort,
            "pass_reasoning": self.model.pass_reasoning,
            "pass_reasoning_scope": "client history; not a llama-server flag",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "llama_args": self.llama_args(),
            "config_digest": self.config_digest(),
            "min_vram_mib": None if budget is None else budget.min_vram_mib,
            "vram_budget_kind": None if budget is None else budget.kind,
            "files": [str(item.path) for item in self.model.files],
        }


def devices_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "configs" / "devices"


def models_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "configs" / "models"


def list_devices(root: Path | None = None) -> list[str]:
    names = []
    for path in sorted(devices_dir(root).glob("*.toml")):
        if path.name.endswith(".example.toml"):
            continue
        names.append(path.stem)
    return names


def list_models(root: Path | None = None) -> list[str]:
    return [path.stem for path in sorted(models_dir(root).glob("*.toml"))]


def load_device(name: str, root: Path | None = None) -> DeviceConfig:
    root = root or repo_root()
    path = devices_dir(root) / f"{name}.toml"
    if name.endswith(".example") or not path.is_file():
        example = devices_dir(root) / f"{name}.example.toml"
        if example.is_file() or name in {"rtx5070ti", "agx", "jetson-agx"}:
            raise ConfigError(
                f"device {name} is not an active verified profile on this machine"
            )
    raw = load_toml(path)
    _reject_unknown(raw, DEVICE_TABLES, path)
    device = raw.get("device") or {}
    runtime = raw.get("runtime") or {}
    paths = raw.get("paths") or {}
    security = raw.get("security") or {}
    build = raw.get("build") or {}
    model_root = Path(_as_str(paths.get("model_root", "."), "model_root"))
    if not model_root.is_absolute():
        model_root = (root / model_root).resolve()
    allowed = [_as_str(item, "allowed_bind_hosts") for item in security.get("allowed_bind_hosts") or ["127.0.0.1", "::1"]]
    verified = _as_bool(device.get("verified", False), "verified")
    cfg = DeviceConfig(
        name=_as_str(_require(device, "name", path), "name"),
        architecture=_as_str(_require(device, "architecture", path), "architecture"),
        gpu=_as_str(_require(device, "gpu", path), "gpu"),
        compute_capability=_as_str(_require(device, "compute_capability", path), "compute_capability"),
        cuda_arch=_as_str(_require(device, "cuda_arch", path), "cuda_arch"),
        cuda_version=_as_str(_require(device, "cuda_version", path), "cuda_version"),
        backend=_as_str(_require(runtime, "backend", path), "backend"),
        image=_as_str(_require(runtime, "image", path), "image"),
        bind_host=_as_str(runtime.get("bind_host", DEFAULTS["bind_host"]), "bind_host"),
        port=_as_int(runtime.get("port", DEFAULTS["port"]), "port"),
        gpu_request=_as_str(runtime.get("gpu_request", DEFAULTS["gpu_request"]), "gpu_request"),
        model_root=model_root,
        allowed_bind_hosts=allowed,
        start_timeout_s=_as_int(runtime.get("start_timeout_s", DEFAULTS["start_timeout_s"]), "start_timeout_s"),
        verified=verified,
        notes=_as_str(device.get("notes", ""), "notes"),
        source=path,
        cuda_devel=_as_str(build.get("cuda_devel", "nvidia/cuda:13.2.1-devel-ubuntu22.04"), "cuda_devel"),
        cuda_runtime=_as_str(build.get("cuda_runtime", "nvidia/cuda:13.2.1-runtime-ubuntu22.04"), "cuda_runtime"),
        cuda_devel_digest=_as_str(build.get("cuda_devel_digest", ""), "cuda_devel_digest"),
        cuda_runtime_digest=_as_str(build.get("cuda_runtime_digest", ""), "cuda_runtime_digest"),
        llama_commit=_as_str(build.get("llama_commit", DEFAULTS.get("llama_commit", "4f9c6e7bfd87267bc80fee13132d0c6227ccf247")), "llama_commit"),
        build_jobs=_as_int(build.get("jobs", 8), "jobs"),
    )
    validate_device(cfg)
    return cfg


def load_model(model_id: str, root: Path | None = None, model_root: Path | None = None) -> ModelConfig:
    root = root or repo_root()
    path = models_dir(root) / f"{model_id}.toml"
    raw = load_toml(path)
    _reject_unknown(raw, MODEL_TABLES, path)
    model = raw.get("model") or {}
    files = raw.get("files") or {}
    sampling = raw.get("sampling") or {}
    download = raw.get("download") or {}
    cache = raw.get("kv_cache") or {}
    resources = raw.get("resources") or {}
    rel_paths = list(_require(files, "paths", path))
    sizes = list(_require(files, "sizes", path))
    hashes = list(files.get("sha256") or [""] * len(rel_paths))
    urls = list(download.get("urls") or [""] * len(rel_paths))
    trusted = _as_bool(files.get("sha256_trusted", False), "sha256_trusted")
    if not (len(rel_paths) == len(sizes) == len(hashes) == len(urls)):
        raise ConfigError(f"{path} file, size, hash, and url counts differ")
    directory = Path(_as_str(files.get("dir", "."), "files.dir"))
    base = model_root or root
    resolved = []
    revision = _as_str(model.get("revision", ""), "revision")
    for rel, size, digest, url in zip(rel_paths, sizes, hashes, urls):
        file_path = Path(_as_str(rel, "files.paths"))
        if not file_path.is_absolute():
            file_path = (base / directory / file_path).resolve()
        resolved.append(
            ModelFile(
                path=file_path,
                size=_as_int(size, "files.sizes"),
                sha256=_as_str(digest, "files.sha256"),
                url=_as_str(url, "download.urls"),
                sha256_trusted=trusted and bool(digest),
                revision=revision,
            )
        )
    top_k = sampling.get("top_k")
    min_p = sampling.get("min_p")
    extra_args = model.get("extra_args") or []
    if not isinstance(extra_args, list) or not all(isinstance(item, str) for item in extra_args):
        raise ConfigError("extra_args must be an array of strings")
    budget = None
    if resources:
        budget = ResourceBudget(
            min_vram_mib=_as_int(_require(resources, "min_vram_mib", path), "min_vram_mib"),
            kind=_as_str(resources.get("budget_kind", "measured-conservative"), "budget_kind"),
            context=_as_int(resources.get("budget_context", model.get("context", 0)), "budget_context"),
            parallel=_as_int(resources.get("budget_parallel", model.get("parallel", DEFAULTS["parallel"])), "budget_parallel"),
            cache_type_k=_as_str(resources.get("budget_cache_type_k", cache.get("cache_type_k", DEFAULTS["cache_type_k"])), "budget_cache_type_k"),
            cache_type_v=_as_str(resources.get("budget_cache_type_v", cache.get("cache_type_v", DEFAULTS["cache_type_v"])), "budget_cache_type_v"),
            notes=_as_str(resources.get("notes", ""), "resources.notes"),
        )
    cfg = ModelConfig(
        id=_as_str(_require(model, "id", path), "id"),
        name=_as_str(_require(model, "name", path), "name"),
        source_repo=_as_str(model.get("source", ""), "source"),
        revision=revision,
        quant=_as_str(_require(model, "quant", path), "quant"),
        context=_as_int(_require(model, "context", path), "context"),
        n_gpu_layers=_as_int(model.get("n_gpu_layers", DEFAULTS["n_gpu_layers"]), "n_gpu_layers"),
        flash_attn=_as_bool(model.get("flash_attn", DEFAULTS["flash_attn"]), "flash_attn"),
        jinja=_as_bool(model.get("jinja", False), "jinja"),
        chat_template=_as_str(model.get("chat_template", "jinja" if model.get("jinja") else "default"), "chat_template"),
        reasoning_effort=_as_str(model.get("reasoning_effort", ""), "reasoning_effort"),
        pass_reasoning=_as_bool(model.get("pass_reasoning", True), "pass_reasoning"),
        temperature=_as_float(_require(sampling, "temperature", path), "temperature"),
        top_p=_as_float(_require(sampling, "top_p", path), "top_p"),
        top_k=None if top_k is None else _as_int(top_k, "top_k"),
        min_p=None if min_p is None else _as_float(min_p, "min_p"),
        parallel=_as_int(model.get("parallel", DEFAULTS["parallel"]), "parallel"),
        kv_unified=_as_bool(model.get("kv_unified", DEFAULTS["kv_unified"]), "kv_unified"),
        cache_type_k=_as_str(cache.get("cache_type_k", DEFAULTS["cache_type_k"]), "cache_type_k"),
        cache_type_v=_as_str(cache.get("cache_type_v", DEFAULTS["cache_type_v"]), "cache_type_v"),
        files=resolved,
        extra_args=list(extra_args),
        resources=budget,
        source=path,
    )
    if cfg.id != model_id:
        raise ConfigError(f"{path} id {cfg.id} does not match file name {model_id}")
    validate_model(cfg)
    return cfg


def validate_device(device: DeviceConfig) -> None:
    if not device.verified:
        raise ConfigError(f"device {device.name} is marked unverified and cannot be used")
    if device.architecture not in {"x86_64", "amd64"}:
        raise ConfigError(f"unsupported architecture for this round: {device.architecture}")
    if device.bind_host not in device.allowed_bind_hosts:
        raise ConfigError(
            f"bind_host {device.bind_host} is not in allowed_bind_hosts {device.allowed_bind_hosts}"
        )
    if not (1 <= device.port <= 65535):
        raise ConfigError(f"invalid port: {device.port}")
    if device.backend != "llama.cpp":
        raise ConfigError(f"unsupported backend: {device.backend}")
    if device.start_timeout_s <= 0:
        raise ConfigError("start_timeout_s must be positive")
    if device.build_jobs <= 0:
        raise ConfigError("build jobs must be positive")


def validate_extra_args(extra_args: list[str]) -> None:
    for item in extra_args:
        flag = item.split("=", 1)[0]
        if flag in MANAGED_SERVER_FLAGS:
            raise ConfigError(f"extra_args cannot override managed flag {flag}")


def validate_model(model: ModelConfig) -> None:
    if model.context <= 0:
        raise ConfigError("context must be positive")
    if model.parallel <= 0:
        raise ConfigError("parallel must be positive")
    if not model.files:
        raise ConfigError(f"model {model.id} has no files")
    if model.n_gpu_layers < 0:
        raise ConfigError("n_gpu_layers must be >= 0")
    if model.cache_type_k not in KV_CACHE_TYPES:
        raise ConfigError(f"unsupported cache_type_k: {model.cache_type_k}")
    if model.cache_type_v not in KV_CACHE_TYPES:
        raise ConfigError(f"unsupported cache_type_v: {model.cache_type_v}")
    if model.chat_template not in CHAT_TEMPLATES:
        raise ConfigError(f"unsupported chat_template: {model.chat_template}")
    if model.temperature < 0:
        raise ConfigError("temperature must be >= 0")
    if not (0 < model.top_p <= 1):
        raise ConfigError("top_p must be in (0, 1]")
    if model.top_k is not None and model.top_k < 0:
        raise ConfigError("top_k must be >= 0")
    if model.min_p is not None and not (0 <= model.min_p <= 1):
        raise ConfigError("min_p must be in [0, 1]")
    if model.reasoning_effort and model.reasoning_effort not in {
        "default", "minimal", "low", "medium", "high", "xhigh", "max",
    }:
        raise ConfigError(f"unsupported reasoning_effort: {model.reasoning_effort}")
    validate_extra_args(model.extra_args)
    if model.resources is not None:
        if model.resources.min_vram_mib <= 0:
            raise ConfigError("min_vram_mib must be positive")
        if model.resources.kind not in {"measured-conservative", "estimate"}:
            raise ConfigError(f"unsupported budget_kind: {model.resources.kind}")


def validate_bind_host(device: DeviceConfig, bind_host: str) -> None:
    if bind_host not in device.allowed_bind_hosts:
        raise ConfigError(
            f"refusing bind_host {bind_host}; device {device.name} allows {device.allowed_bind_hosts}"
        )


def validate_runtime(cfg: RuntimeConfig) -> None:
    if cfg.context <= 0:
        raise ConfigError("context must be positive")
    if cfg.parallel <= 0:
        raise ConfigError("parallel must be positive")
    if cfg.n_gpu_layers < 0:
        raise ConfigError("n_gpu_layers must be >= 0")
    if cfg.cache_type_k not in KV_CACHE_TYPES or cfg.cache_type_v not in KV_CACHE_TYPES:
        raise ConfigError("unsupported KV cache type")
    if cfg.temperature < 0:
        raise ConfigError("temperature must be >= 0")
    if not (0 < cfg.top_p <= 1):
        raise ConfigError("top_p must be in (0, 1]")
    if cfg.top_k is not None and cfg.top_k < 0:
        raise ConfigError("top_k must be >= 0")
    if cfg.min_p is not None and not (0 <= cfg.min_p <= 1):
        raise ConfigError("min_p must be in [0, 1]")
    if not (1 <= cfg.port <= 65535):
        raise ConfigError(f"invalid port: {cfg.port}")
    budget = cfg.model.resources
    if budget is None or budget.kind == "estimate":
        return
    mismatches = []
    if cfg.context != budget.context:
        mismatches.append(f"context {cfg.context} != budget_context {budget.context}")
    if cfg.parallel != budget.parallel:
        mismatches.append(f"parallel {cfg.parallel} != budget_parallel {budget.parallel}")
    if cfg.cache_type_k != budget.cache_type_k:
        mismatches.append(f"cache_type_k {cfg.cache_type_k} != budget {budget.cache_type_k}")
    if cfg.cache_type_v != budget.cache_type_v:
        mismatches.append(f"cache_type_v {cfg.cache_type_v} != budget {budget.cache_type_v}")
    if mismatches:
        raise ConfigError(
            "VRAM budget no longer matches runtime parameters; update [resources]: "
            + "; ".join(mismatches)
        )


def resolve_runtime(
    device_name: str,
    model_id: str,
    overrides: dict[str, Any] | None = None,
    root: Path | None = None,
) -> RuntimeConfig:
    """Apply defaults, then device, then model, then CLI overrides.

    Device security constraints such as allowed bind addresses are checked
    after overrides and cannot be relaxed by model config.
    """
    root = root or repo_root()
    device = load_device(device_name, root)
    model = load_model(model_id, root, model_root=device.model_root)
    overrides = {key: value for key, value in (overrides or {}).items() if value is not None}
    bind_host = str(overrides.get("bind_host", device.bind_host))
    validate_bind_host(device, bind_host)
    port = int(overrides.get("port", device.port))
    cfg = RuntimeConfig(
        device=device,
        model=model,
        root=root,
        bind_host=bind_host,
        port=port,
        image=str(overrides.get("image", device.image)),
        context=int(overrides.get("context", model.context)),
        n_gpu_layers=int(overrides.get("n_gpu_layers", model.n_gpu_layers)),
        flash_attn=bool(overrides.get("flash_attn", model.flash_attn)),
        temperature=float(overrides.get("temperature", model.temperature)),
        top_p=float(overrides.get("top_p", model.top_p)),
        top_k=model.top_k if "top_k" not in overrides else overrides.get("top_k"),
        min_p=model.min_p if "min_p" not in overrides else overrides.get("min_p"),
        parallel=int(overrides.get("parallel", model.parallel)),
        kv_unified=bool(overrides.get("kv_unified", model.kv_unified)),
        cache_type_k=str(overrides.get("cache_type_k", model.cache_type_k)),
        cache_type_v=str(overrides.get("cache_type_v", model.cache_type_v)),
    )
    validate_runtime(cfg)
    return cfg


def load_runtime(device: str, model_id: str, root: Path | None = None) -> RuntimeConfig:
    return resolve_runtime(device, model_id, root=root)


def with_image(cfg: RuntimeConfig, image: str) -> RuntimeConfig:
    updated = replace(cfg, image=image)
    validate_runtime(updated)
    return updated
