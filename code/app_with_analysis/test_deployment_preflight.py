"""Smoke-test deployment_preflight without hardware or a running server."""

from __future__ import annotations

import os
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import deployment_preflight


def make_file(root: Path, relative: Path, content: bytes = b"x") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def make_scene_manifests(root: Path) -> None:
    for scene_id, relative in deployment_preflight.SCENE_MANIFESTS.items():
        payload = {
            "scene_id": scene_id,
            "unavailable_reason": "test model pending",
            "variants": [],
        }
        make_file(root, relative, json.dumps(payload).encode("utf-8"))


def add_promoted_scene(root: Path, scene_id: str, include_model_card: bool = True) -> None:
    relative = deployment_preflight.SCENE_MANIFESTS[scene_id]
    version_dir = relative.parent.parent / "test-v1"
    feature_names = ["feature_a"]
    make_file(root, version_dir / "model.joblib", b"model")
    make_file(
        root,
        version_dir / "metrics.json",
        json.dumps({"status": "passed"}).encode("utf-8"),
    )
    make_file(
        root,
        version_dir / "feature_names.json",
        json.dumps(feature_names).encode("utf-8"),
    )
    if include_model_card:
        make_file(
            root,
            version_dir / "model_card.json",
            json.dumps({"source": {"license": "CC BY 4.0"}}).encode("utf-8"),
        )
    payload = {
        "scene_id": scene_id,
        "variants": [
            {
                "variant_id": "test_variant",
                "model_path": "../test-v1/model.joblib",
                "feature_names": feature_names,
                "validation": {"status": "passed"},
            }
        ],
    }
    make_file(root, relative, json.dumps(payload).encode("utf-8"))


def make_args(root: Path, **overrides: object) -> SimpleNamespace:
    values = {
        "project_root": str(root),
        "health_url": "",
        "timeout": 0.1,
        "production_origin": "",
        "require_production_security": False,
        "require_full_demo": False,
        "skip_requirements": True,
        "json": True,
        "fail_on_error": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def statuses(report: dict[str, object]) -> dict[str, str]:
    return {item["name"]: item["status"] for item in report["checks"]}


def with_env(updates: dict[str, str], func) -> None:
    old = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            os.environ[key] = value
        func()
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_core_ready_optional_warns() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_scene_manifests(root)
        report = deployment_preflight.build_report(make_args(root))
        state = statuses(report)
        assert report["ok"] is True
        assert state["artifact.core.scene_classroom_manifest"] == "ok"
        assert state["scene.smart_classroom"] == "warn"
        assert state["artifact.full_demo.gaze_l2cs_weights"] == "warn"


def test_full_demo_missing_is_error_when_required() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_scene_manifests(root)
        report = deployment_preflight.build_report(make_args(root, require_full_demo=True))
        state = statuses(report)
        assert report["ok"] is False
        assert state["artifact.full_demo.gaze_l2cs_weights"] == "error"
        assert state["scene.driving_simulation"] == "error"


def test_promoted_scene_requires_validation_metadata() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_scene_manifests(root)
        add_promoted_scene(root, "driving_simulation", include_model_card=True)
        report = deployment_preflight.build_report(make_args(root))
        assert statuses(report)["scene.driving_simulation"] == "ok"

        add_promoted_scene(root, "driving_simulation", include_model_card=False)
        (root / deployment_preflight.SCENE_MANIFESTS["driving_simulation"].parent.parent / "test-v1" / "model_card.json").unlink()
        report = deployment_preflight.build_report(make_args(root))
        assert statuses(report)["scene.driving_simulation"] == "warn"


def test_production_security_env_passes() -> None:
    def run() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_scene_manifests(root)
            report = deployment_preflight.build_report(
                make_args(
                    root,
                    require_production_security=True,
                    production_origin="https://multimodel.example.com",
                )
            )
            state = statuses(report)
            assert state["security.server_secret"] == "ok"
            assert state["security.socketio_cors"] == "ok"
            assert state["security.secure_cookie"] == "ok"
            assert state["security.backend_device_mode"] == "ok"
            assert state["security.production_https"] == "ok"

    with_env(
        {
            "SERVER_SECRET_KEY": "prod-secret-for-test",
            "SOCKETIO_CORS_ORIGINS": "https://multimodel.example.com",
            "SESSION_COOKIE_SECURE": "1",
            "BACKEND_DEVICE_ENABLED": "0",
        },
        run,
    )


def test_production_http_origin_is_rejected() -> None:
    def run() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_scene_manifests(root)
            report = deployment_preflight.build_report(
                make_args(
                    root,
                    require_production_security=True,
                    production_origin="http://192.0.2.10:28000",
                )
            )
            assert statuses(report)["security.production_https"] == "error"
            assert report["ok"] is False

    with_env(
        {
            "SERVER_SECRET_KEY": "prod-secret-for-test",
            "SOCKETIO_CORS_ORIGINS": "http://192.0.2.10:28000",
            "SESSION_COOKIE_SECURE": "1",
            "BACKEND_DEVICE_ENABLED": "0",
        },
        run,
    )


def main() -> None:
    test_core_ready_optional_warns()
    test_full_demo_missing_is_error_when_required()
    test_promoted_scene_requires_validation_metadata()
    test_production_security_env_passes()
    test_production_http_origin_is_rejected()
    print("deployment preflight tests passed")


if __name__ == "__main__":
    main()
