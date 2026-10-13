"""Smoke-test remote deployment health endpoints without hardware."""

from __future__ import annotations

import json
from pathlib import Path
import sys


APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import app  # noqa: E402


def main() -> None:
    client = app.app.test_client()
    health = client.get("/healthz")
    strict = client.get("/healthz?strict=1")
    ready = client.get("/readyz")

    assert health.status_code == 200
    assert health.json["ok"] is True
    assert "models" in health.json
    assert "core" in health.json["models"]
    assert "scene_runtime" in health.json["models"]
    assert set(health.json["models"]["scene_runtime"]["scenes"]) == {
        "driving_simulation", "smart_classroom", "office_state", "rest_recovery"
    }
    assert strict.status_code in {200, 503}
    assert ready.status_code == strict.status_code
    assert ready.json["ok"] == strict.json["ok"]
    assert health.headers.get("X-Content-Type-Options") == "nosniff"
    assert "camera=(self)" in health.headers.get("Permissions-Policy", "")

    print(
        json.dumps(
            {
                "healthz": {
                    "status_code": health.status_code,
                    "ok": health.json["ok"],
                    "status": health.json["status"],
                },
                "readyz": {
                    "status_code": ready.status_code,
                    "ok": ready.json["ok"],
                    "status": ready.json["status"],
                    "missing_core": ready.json["models"]["missing_core"],
                    "missing_optional": ready.json["models"]["missing_optional"],
                },
                "security_headers": {
                    "x_content_type_options": health.headers.get("X-Content-Type-Options"),
                    "referrer_policy": health.headers.get("Referrer-Policy"),
                    "permissions_policy": health.headers.get("Permissions-Policy"),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
