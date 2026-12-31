"""HTTP health checks that ignore the process proxy environment."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_json(url: str, timeout: float = 5) -> dict:
    request = urllib.request.Request(url)
    with opener().open(request, timeout=timeout) as response:
        payload = response.read().decode("utf-8")
        if not payload:
            return {"status": response.status}
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return {"status": response.status, "body": payload}
        if isinstance(data, dict):
            return data
        return {"data": data}


def healthy(base_url: str, timeout: float = 2) -> bool:
    try:
        data = get_json(base_url.rstrip("/") + "/health", timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
    status = str(data.get("status", "")).lower()
    return status in {"ok", "healthy", ""} or data.get("status") == 200


def wait_healthy(base_url: str, timeout: float = 180) -> float:
    started = time.time()
    while time.time() - started < timeout:
        if healthy(base_url):
            return time.time() - started
        time.sleep(0.4)
    raise TimeoutError(f"health check timed out: {base_url}")
