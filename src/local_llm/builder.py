"""Build llama.cpp images without changing the host CUDA install."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from local_llm.config import DeviceConfig, repo_root

LLAMA_COMMIT = "4f9c6e7bfd87267bc80fee13132d0c6227ccf247"
LEGACY_IMAGE = "deepseek-locate/llama.cpp:server-cuda"
NEW_IMAGE = "deepseek-locate/llama.cpp:server-cuda13.2-sm89"

CMAKE_ARGS = [
    "-DGGML_CUDA=ON",
    "-DGGML_NATIVE=OFF",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DGGML_BACKEND_DL=OFF",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DGGML_CUDA_NCCL=OFF",
]


def image_exists(image: str) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def image_id(image: str) -> str:
    result = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        check=False,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def image_digest(image: str) -> str:
    result = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{index .RepoDigests 0}}"],
        check=False,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def verify_llama_source(root: Path, expected: str) -> str:
    dest = root / "llama.cpp"
    stamp = dest / ".ps03-commit"
    if (dest / ".git").is_dir():
        head = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(dest), "status", "--porcelain"],
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
        if head != expected:
            raise RuntimeError(f"llama.cpp HEAD is {head}, expected {expected}")
        if dirty:
            raise RuntimeError("llama.cpp has uncommitted changes; refusing to build")
        stamp.write_text(expected + "\n", encoding="utf-8")
        return head
    if stamp.is_file():
        recorded = stamp.read_text(encoding="utf-8").strip()
        if recorded != expected:
            raise RuntimeError(f"llama.cpp stamp is {recorded}, expected {expected}")
        return recorded
    raise RuntimeError("llama.cpp source is missing a commit stamp; run scripts/fetch_llama.sh")


def fetch_llama(root: Path | None = None) -> None:
    root = root or repo_root()
    script = root / "scripts" / "fetch_llama.sh"
    subprocess.run(["bash", str(script)], check=True)


def build_image(
    device: DeviceConfig,
    rebuild: bool = False,
    root: Path | None = None,
    recipe: str = "reuse",
) -> str:
    """Build or reuse an image.

    recipe=reuse keeps the device default image if it already exists.
    recipe=legacy rebuilds docker/Dockerfile.legacy onto the V1 tag only with --rebuild.
    recipe=nvidia builds the independent NVIDIA CUDA image tag.
    """
    root = root or repo_root()
    expected = device.llama_commit or LLAMA_COMMIT
    if recipe == "nvidia":
        image = NEW_IMAGE
        dockerfile = root / "docker" / "Dockerfile.nvidia"
    elif recipe == "legacy":
        image = LEGACY_IMAGE
        dockerfile = root / "docker" / "Dockerfile.legacy"
    else:
        image = device.image
        dockerfile = root / "docker" / "Dockerfile.cuda"
        if image_exists(image) and not rebuild:
            print(f"image already present: {image}", flush=True)
            return image
    if image_exists(image) and not rebuild:
        print(f"image already present: {image}", flush=True)
        return image
    fetch_llama(root)
    source_commit = verify_llama_source(root, expected)
    command = [
        "docker", "build",
        "-f", str(dockerfile),
        "-t", image,
        "--build-arg", f"CUDA_ARCH={device.cuda_arch}",
        "--build-arg", f"LLAMA_COMMIT={expected}",
        "--build-arg", f"BUILD_JOBS={device.build_jobs}",
        str(root),
    ]
    if recipe == "nvidia":
        command[4:4] = [
            "--build-arg", f"CUDA_DEVEL={device.cuda_devel}",
            "--build-arg", f"CUDA_RUNTIME={device.cuda_runtime}",
        ]
    subprocess.run(command, check=True)
    record = {
        "image": image,
        "id": image_id(image),
        "dockerfile": str(dockerfile),
        "cuda_arch": device.cuda_arch,
        "cuda_devel": device.cuda_devel,
        "cuda_runtime": device.cuda_runtime,
        "cuda_devel_digest": device.cuda_devel_digest,
        "cuda_runtime_digest": device.cuda_runtime_digest,
        "llama_commit": source_commit,
        "cmake_args": CMAKE_ARGS + [f"-DCMAKE_CUDA_ARCHITECTURES={device.cuda_arch}"],
        "build_jobs": device.build_jobs,
        "recipe": recipe,
        "apt_packages_pinned": False,
        "notes": "APT packages are not fully pinned, so two builds can still differ.",
    }
    out = root / "logs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "last_build.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return image
