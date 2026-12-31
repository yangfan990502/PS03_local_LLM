"""Build llama.cpp images without changing the host CUDA install."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from local_llm.config import DeviceConfig, repo_root

LLAMA_COMMIT = "4f9c6e7bfd87267bc80fee13132d0c6227ccf247"
LEGACY_IMAGE = "deepseek-locate/llama.cpp:server-cuda"
NEW_IMAGE = "deepseek-locate/llama.cpp:server-cuda13.2-sm89"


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

    recipe=reuse keeps the verified V1 image.
    recipe=legacy rebuilds docker/Dockerfile.legacy without changing the V1 tag
    unless --rebuild is set.
    recipe=nvidia builds the independent NVIDIA CUDA image tag.
    """
    root = root or repo_root()
    if recipe == "nvidia":
        image = NEW_IMAGE
        dockerfile = root / "docker" / "Dockerfile.nvidia"
    elif recipe == "legacy":
        image = device.image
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
    command = [
        "docker", "build",
        "-f", str(dockerfile),
        "-t", image,
        "--build-arg", f"CUDA_ARCH={device.cuda_arch}",
        "--build-arg", f"LLAMA_COMMIT={LLAMA_COMMIT}",
        str(root),
    ]
    subprocess.run(command, check=True)
    record = {
        "image": image,
        "id": image_id(image),
        "dockerfile": str(dockerfile),
        "cuda_arch": device.cuda_arch,
        "llama_commit": LLAMA_COMMIT,
        "recipe": recipe,
    }
    out = root / "logs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "last_build.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return image
