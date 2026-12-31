"""Environment checks that do not start a model."""

from __future__ import annotations

import json
import subprocess

from local_llm.builder import image_exists
from local_llm.config import list_devices, list_models, load_device, load_model, repo_root
from local_llm.downloader import inspect_model
from local_llm.runtime import docker_available, gpu_available, gpu_memory, running_managed


def collect(device_name: str = "rtx4090") -> dict:
    report = {
        "root": str(repo_root()),
        "devices": list_devices(),
        "models": list_models(),
        "docker": docker_available(),
        "gpu": gpu_available(),
        "managed_running": running_managed() if docker_available() else [],
    }
    if report["gpu"]:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            check=False,
            text=True,
            capture_output=True,
        )
        report["nvidia_smi"] = smi.stdout.strip()
        try:
            report["vram"] = gpu_memory()
        except Exception as exc:  # noqa: BLE001 - doctor reports GPU query problems
            report["vram_error"] = str(exc)
    try:
        device = load_device(device_name)
        report["device"] = {
            "name": device.name,
            "image": device.image,
            "image_present": image_exists(device.image) if report["docker"] else False,
            "bind_host": device.bind_host,
            "port": device.port,
            "verified": device.verified,
        }
    except Exception as exc:  # noqa: BLE001 - doctor reports config problems
        report["device_error"] = str(exc)
    model_reports = {}
    for model_id in list_models():
        model = load_model(model_id)
        model_reports[model_id] = inspect_model(model)
    report["model_files"] = model_reports
    report["notes"] = [
        "RTX 5070 Ti is a template only and is not verified.",
        "Jetson AGX has no config in this round.",
        "Existing model hashes are local baseline records, not upstream trusted checksums.",
    ]
    return report


def main(device_name: str = "rtx4090") -> int:
    report = collect(device_name)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok = bool(report.get("docker") and report.get("gpu") and report.get("device", {}).get("image_present"))
    files_ok = all(
        item["ready"]
        for reports in report.get("model_files", {}).values()
        for item in reports
    )
    return 0 if ok and files_ok else 1
