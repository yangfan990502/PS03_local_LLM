"""Load device and model TOML without changing the system Python."""

from __future__ import annotations

import ast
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
}

LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_toml(text: str) -> dict[str, Any]:
    """Parse the small TOML subset used by this project's config files."""
    data: dict[str, Any] = {}
    current = data
    pending = ""
    pending_line = 0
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
            current = data.setdefault(name, {})
            if not isinstance(current, dict):
                raise ConfigError(f"table conflict on line {pending_line}: {name}")
            continue
        if "=" not in line:
            raise ConfigError(f"invalid line {pending_line}: {line}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"missing key on line {pending_line}")
        current[key] = _parse_value(value.strip(), pending_line)
    if pending:
        raise ConfigError(f"unterminated value starting on line {pending_line}")
    return data


def load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    return parse_toml(path.read_text(encoding="utf-8"))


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
            return ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ConfigError(f"invalid value on line {line_no}: {text}") from exc
    raise ConfigError(f"unsupported value on line {line_no}: {text}")


def _require(table: dict[str, Any], key: str, path: Path) -> Any:
    if key not in table:
        raise ConfigError(f"{path} is missing {key}")
    return table[key]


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


@dataclass
class ModelFile:
    path: Path
    size: int
    sha256: str
    url: str
    sha256_trusted: bool = False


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
    cache_type_k: str
    cache_type_v: str
    files: list[ModelFile]
    extra_args: list[str] = field(default_factory=list)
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

    @property
    def container_name(self) -> str:
        return f"local-llm-{self.model.id}"

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.bind_host in {"0.0.0.0", "::"} else self.bind_host
        return f"http://{host}:{self.port}"

    def effective(self) -> dict[str, Any]:
        return {
            "device": self.device.name,
            "model": self.model.id,
            "image": self.image,
            "bind_host": self.bind_host,
            "port": self.port,
            "publish": f"{self.bind_host}:{self.port}:8080",
            "context": self.context,
            "n_gpu_layers": self.n_gpu_layers,
            "flash_attn": self.flash_attn,
            "parallel": self.parallel,
            "cache_type_k": self.model.cache_type_k,
            "cache_type_v": self.model.cache_type_v,
            "jinja": self.model.jinja,
            "chat_template": self.model.chat_template,
            "reasoning_effort": self.model.reasoning_effort,
            "pass_reasoning": self.model.pass_reasoning,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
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
    device = raw.get("device") or {}
    runtime = raw.get("runtime") or {}
    paths = raw.get("paths") or {}
    security = raw.get("security") or {}
    model_root = Path(str(paths.get("model_root", ".")))
    if not model_root.is_absolute():
        model_root = (root / model_root).resolve()
    allowed = [str(item) for item in security.get("allowed_bind_hosts") or ["127.0.0.1", "::1"]]
    cfg = DeviceConfig(
        name=str(_require(device, "name", path)),
        architecture=str(_require(device, "architecture", path)),
        gpu=str(_require(device, "gpu", path)),
        compute_capability=str(_require(device, "compute_capability", path)),
        cuda_arch=str(_require(device, "cuda_arch", path)),
        cuda_version=str(_require(device, "cuda_version", path)),
        backend=str(_require(runtime, "backend", path)),
        image=str(_require(runtime, "image", path)),
        bind_host=str(runtime.get("bind_host", DEFAULTS["bind_host"])),
        port=int(runtime.get("port", DEFAULTS["port"])),
        gpu_request=str(runtime.get("gpu_request", DEFAULTS["gpu_request"])),
        model_root=model_root,
        allowed_bind_hosts=allowed,
        start_timeout_s=int(runtime.get("start_timeout_s", DEFAULTS["start_timeout_s"])),
        verified=bool(device.get("verified", False)),
        notes=str(device.get("notes", "")),
        source=path,
    )
    validate_device(cfg)
    return cfg


def load_model(model_id: str, root: Path | None = None) -> ModelConfig:
    root = root or repo_root()
    path = models_dir(root) / f"{model_id}.toml"
    raw = load_toml(path)
    model = raw.get("model") or {}
    files = raw.get("files") or {}
    sampling = raw.get("sampling") or {}
    download = raw.get("download") or {}
    cache = raw.get("kv_cache") or {}
    rel_paths = list(_require(files, "paths", path))
    sizes = list(_require(files, "sizes", path))
    hashes = list(files.get("sha256") or [""] * len(rel_paths))
    urls = list(download.get("urls") or [""] * len(rel_paths))
    trusted = bool(files.get("sha256_trusted", False))
    if not (len(rel_paths) == len(sizes) == len(hashes) == len(urls)):
        raise ConfigError(f"{path} file, size, hash, and url counts differ")
    directory = Path(str(files.get("dir", ".")))
    resolved = []
    for rel, size, digest, url in zip(rel_paths, sizes, hashes, urls):
        file_path = Path(str(rel))
        if not file_path.is_absolute():
            file_path = (root / directory / file_path).resolve()
        resolved.append(
            ModelFile(
                path=file_path,
                size=int(size),
                sha256=str(digest),
                url=str(url),
                sha256_trusted=trusted and bool(digest),
            )
        )
    top_k = sampling.get("top_k")
    min_p = sampling.get("min_p")
    cfg = ModelConfig(
        id=str(_require(model, "id", path)),
        name=str(_require(model, "name", path)),
        source_repo=str(model.get("source", "")),
        revision=str(model.get("revision", "")),
        quant=str(_require(model, "quant", path)),
        context=int(_require(model, "context", path)),
        n_gpu_layers=int(model.get("n_gpu_layers", DEFAULTS["n_gpu_layers"])),
        flash_attn=bool(model.get("flash_attn", DEFAULTS["flash_attn"])),
        jinja=bool(model.get("jinja", False)),
        chat_template=str(model.get("chat_template", "jinja" if model.get("jinja") else "default")),
        reasoning_effort=str(model.get("reasoning_effort", "")),
        pass_reasoning=bool(model.get("pass_reasoning", True)),
        temperature=float(_require(sampling, "temperature", path)),
        top_p=float(_require(sampling, "top_p", path)),
        top_k=None if top_k is None else int(top_k),
        min_p=None if min_p is None else float(min_p),
        parallel=int(model.get("parallel", DEFAULTS["parallel"])),
        cache_type_k=str(cache.get("cache_type_k", DEFAULTS["cache_type_k"])),
        cache_type_v=str(cache.get("cache_type_v", DEFAULTS["cache_type_v"])),
        files=resolved,
        extra_args=[str(item) for item in model.get("extra_args") or []],
        source=path,
    )
    if cfg.id != model_id:
        raise ConfigError(f"{path} id {cfg.id} does not match file name {model_id}")
    validate_model(cfg)
    return cfg


def validate_device(device: DeviceConfig) -> None:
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


def validate_model(model: ModelConfig) -> None:
    if model.context <= 0:
        raise ConfigError("context must be positive")
    if not model.files:
        raise ConfigError(f"model {model.id} has no files")
    if model.n_gpu_layers < 0:
        raise ConfigError("n_gpu_layers must be >= 0")
    if model.jinja and model.chat_template not in {"jinja", "default"}:
        raise ConfigError(f"unsupported chat_template: {model.chat_template}")


def validate_bind_host(device: DeviceConfig, bind_host: str) -> None:
    if bind_host not in device.allowed_bind_hosts:
        raise ConfigError(
            f"refusing bind_host {bind_host}; device {device.name} allows {device.allowed_bind_hosts}"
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
    model = load_model(model_id, root)
    overrides = {key: value for key, value in (overrides or {}).items() if value is not None}
    bind_host = str(overrides.get("bind_host", device.bind_host))
    validate_bind_host(device, bind_host)
    port = int(overrides.get("port", device.port))
    if not (1 <= port <= 65535):
        raise ConfigError(f"invalid port: {port}")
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
    )
    if cfg.context <= 0:
        raise ConfigError("context must be positive")
    return cfg


def load_runtime(device: str, model_id: str, root: Path | None = None) -> RuntimeConfig:
    return resolve_runtime(device, model_id, root=root)


def with_image(cfg: RuntimeConfig, image: str) -> RuntimeConfig:
    return replace(cfg, image=image)
