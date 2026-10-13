"""Remote deployment preflight checks for Multimodel.

The checks are intentionally no-hardware: they do not import the Flask app,
open serial ports, start cameras, or touch the Ganglion reconnect path.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from runtime_config import PROJECT_ROOT


REQUIREMENT_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")

CORE_MODEL_ARTIFACTS = {
    "scene_driving_manifest": Path("models/scenes/driving_simulation/current/manifest.json"),
    "scene_classroom_manifest": Path("models/scenes/smart_classroom/current/manifest.json"),
    "scene_office_manifest": Path("models/scenes/office_state/current/manifest.json"),
    "scene_recovery_manifest": Path("models/scenes/rest_recovery/current/manifest.json"),
}

SCENE_MANIFESTS = {
    "driving_simulation": CORE_MODEL_ARTIFACTS["scene_driving_manifest"],
    "smart_classroom": CORE_MODEL_ARTIFACTS["scene_classroom_manifest"],
    "office_state": CORE_MODEL_ARTIFACTS["scene_office_manifest"],
    "rest_recovery": CORE_MODEL_ARTIFACTS["scene_recovery_manifest"],
}

FULL_DEMO_ARTIFACTS = {
    "gaze_l2cs_weights": Path("models/gaze/L2CSNet_gaze360.pkl"),
    "region_realtime_mapper": Path(
        "models/gaze_region_pretrain/"
        "realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1/"
        "realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1.joblib"
    ),
}

SUPPORTING_ARTIFACTS = {
    "legacy_attention_model": Path("models/attention/current/attention_model.joblib"),
    "legacy_attention_feature_names": Path("models/attention/current/feature_names.joblib"),
    "attention_metrics": Path("models/attention/current/metrics.json"),
    "attention_feature_importance": Path("models/attention/current/feature_importance.csv"),
    "eeg_domain_reference": Path("models/attention/current/eeg_domain_reference.json"),
}


@dataclass
class CheckResult:
    name: str
    status: str
    message: str
    details: dict[str, object] | None = None


def add_result(results: list[CheckResult], name: str, status: str, message: str, **details: object) -> None:
    results.append(CheckResult(name=name, status=status, message=message, details=details or None))


def parse_requirements(path: Path) -> list[str]:
    if not path.exists():
        return []
    names = []
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        match = REQUIREMENT_RE.match(line)
        if match:
            names.append(match.group(1))
    return names


def distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python(results: list[CheckResult]) -> None:
    version = ".".join(str(part) for part in sys.version_info[:3])
    if sys.version_info[:2] >= (3, 10):
        add_result(results, "python.version", "ok", f"Python {version}", executable=sys.executable)
    else:
        add_result(results, "python.version", "error", f"Python {version}; expected 3.10+", executable=sys.executable)


def check_requirements(project_root: Path, results: list[CheckResult]) -> None:
    requirement_names = parse_requirements(project_root / "requirements.txt")
    if not requirement_names:
        add_result(results, "python.requirements", "error", "requirements.txt not found or empty")
        return

    missing = []
    installed = {}
    for name in requirement_names:
        version = distribution_version(name)
        if version is None:
            missing.append(name)
        else:
            installed[name] = version

    soft_missing = []
    hard_missing = []
    for name in missing:
        if sys.platform.startswith("win") and name.lower() == "gunicorn":
            soft_missing.append(name)
        else:
            hard_missing.append(name)

    if hard_missing:
        add_result(
            results,
            "python.requirements",
            "error",
            f"{len(hard_missing)} required Python distributions are missing",
            missing=hard_missing,
            soft_missing=soft_missing,
            installed_count=len(installed),
        )
    elif soft_missing:
        add_result(
            results,
            "python.requirements",
            "warn",
            f"{len(soft_missing)} deployment-only Python distributions are missing on this platform",
            soft_missing=soft_missing,
            installed_count=len(installed),
        )
    else:
        add_result(
            results,
            "python.requirements",
            "ok",
            f"{len(installed)} required Python distributions are installed",
            installed=installed,
        )


def file_summary(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "modified_at": int(stat.st_mtime),
    }


def check_artifacts(project_root: Path, require_full_demo: bool, results: list[CheckResult]) -> None:
    for label, relative in CORE_MODEL_ARTIFACTS.items():
        path = project_root / relative
        if path.exists():
            add_result(results, f"artifact.core.{label}", "ok", f"found {relative}", **file_summary(path))
        else:
            add_result(results, f"artifact.core.{label}", "error", f"missing {relative}", path=str(path))

    for label, relative in FULL_DEMO_ARTIFACTS.items():
        path = project_root / relative
        if path.exists():
            add_result(results, f"artifact.full_demo.{label}", "ok", f"found {relative}", **file_summary(path))
        else:
            status = "error" if require_full_demo else "warn"
            add_result(results, f"artifact.full_demo.{label}", status, f"missing {relative}", path=str(path))

    for label, relative in SUPPORTING_ARTIFACTS.items():
        path = project_root / relative
        if path.exists():
            add_result(results, f"artifact.supporting.{label}", "ok", f"found {relative}", **file_summary(path))
        else:
            add_result(results, f"artifact.supporting.{label}", "warn", f"missing {relative}", path=str(path))


def check_scene_models(project_root: Path, require_full_demo: bool, results: list[CheckResult]) -> None:
    """Validate manifest JSON and require at least one promoted artifact per scene."""
    accepted_statuses = {"passed", "legacy_public_baseline"}
    for scene_id, relative in SCENE_MANIFESTS.items():
        path = project_root / relative
        if not path.exists():
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            add_result(results, f"scene.{scene_id}", "error", f"invalid scene manifest: {exc}", path=str(path))
            continue
        if manifest.get("scene_id") != scene_id:
            add_result(results, f"scene.{scene_id}", "error", "scene_id does not match manifest path", path=str(path))
            continue
        promoted = []
        missing = []
        metadata_errors = []
        for variant in manifest.get("variants", []):
            validation_status = variant.get("validation", {}).get("status")
            if validation_status not in accepted_statuses:
                continue
            model_path = (path.parent / str(variant.get("model_path", ""))).resolve()
            if not model_path.exists() or model_path.stat().st_size <= 0:
                missing.append(str(model_path))
                continue
            if validation_status == "passed":
                version_dir = model_path.parent
                required_metadata = {
                    "metrics": version_dir / "metrics.json",
                    "feature_names": version_dir / "feature_names.json",
                    "model_card": version_dir / "model_card.json",
                }
                absent = [str(item) for item in required_metadata.values() if not item.exists()]
                if absent:
                    metadata_errors.append({
                        "variant_id": str(variant.get("variant_id", "unknown")),
                        "missing": absent,
                    })
                    continue
                try:
                    metrics = json.loads(required_metadata["metrics"].read_text(encoding="utf-8"))
                    feature_names = json.loads(
                        required_metadata["feature_names"].read_text(encoding="utf-8")
                    )
                    model_card = json.loads(required_metadata["model_card"].read_text(encoding="utf-8"))
                    if metrics.get("status") != "passed":
                        raise ValueError("metrics status is not passed")
                    if list(feature_names) != list(variant.get("feature_names", [])):
                        raise ValueError("feature_names.json does not match manifest")
                    if not model_card.get("source", {}).get("license"):
                        raise ValueError("model card does not declare source license")
                except Exception as exc:
                    metadata_errors.append({
                        "variant_id": str(variant.get("variant_id", "unknown")),
                        "error": str(exc),
                    })
                    continue
            promoted.append(str(variant.get("variant_id", "unknown")))
        if promoted:
            add_result(
                results,
                f"scene.{scene_id}",
                "ok",
                f"{len(promoted)} promoted model variant(s) available",
                variants=promoted,
            )
        else:
            status = "error" if require_full_demo else "warn"
            add_result(
                results,
                f"scene.{scene_id}",
                status,
                manifest.get("unavailable_reason") or "no promoted model variant is available",
                missing_artifacts=missing,
                metadata_errors=metadata_errors,
            )


def check_writable_dir(path: Path, results: list[CheckResult]) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".preflight-", suffix=".tmp", dir=path, delete=True) as handle:
            handle.write(b"ok")
            handle.flush()
        add_result(results, f"dir.writable.{path.name}", "ok", f"writable {path}", path=str(path))
    except Exception as exc:
        add_result(results, f"dir.writable.{path.name}", "error", f"not writable {path}: {exc}", path=str(path))


def check_directories(project_root: Path, results: list[CheckResult]) -> None:
    for relative in (Path("data"), Path("data/logs"), Path("data/calibrations")):
        check_writable_dir(project_root / relative, results)


def env_bool(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "no", "off"}


def check_security_env(require_production_security: bool, production_origin: str | None, results: list[CheckResult]) -> None:
    secret = os.environ.get("SERVER_SECRET_KEY") or "multimodel-dev-secret"
    cors = os.environ.get("SOCKETIO_CORS_ORIGINS") or "*"
    secure_cookie = env_bool("SESSION_COOKIE_SECURE", "0")
    backend_device_enabled = env_bool("BACKEND_DEVICE_ENABLED", "0")

    weak_secret = secret == "multimodel-dev-secret"
    open_cors = cors == "*"
    origin_mismatch = bool(production_origin and production_origin not in [item.strip() for item in cors.split(",")])
    production_https = bool(production_origin and urlparse(production_origin).scheme.lower() == "https")

    add_result(
        results,
        "security.production_https",
        "error" if require_production_security and not production_https else ("warn" if not production_https else "ok"),
        "Production origin uses HTTPS; browser camera and serial APIs are available"
        if production_https
        else "Production origin must use HTTPS for browser camera and serial APIs",
        production_origin=production_origin or "",
    )

    add_result(
        results,
        "security.server_secret",
        "error" if require_production_security and weak_secret else ("warn" if weak_secret else "ok"),
        "SERVER_SECRET_KEY is using the development default" if weak_secret else "SERVER_SECRET_KEY is customized",
    )
    add_result(
        results,
        "security.socketio_cors",
        "error" if require_production_security and (open_cors or origin_mismatch) else ("warn" if open_cors or origin_mismatch else "ok"),
        "SOCKETIO_CORS_ORIGINS is open or does not include the production origin"
        if open_cors or origin_mismatch
        else "SOCKETIO_CORS_ORIGINS is restricted",
        value=cors,
        production_origin=production_origin or "",
    )
    add_result(
        results,
        "security.secure_cookie",
        "error" if require_production_security and not secure_cookie else ("warn" if not secure_cookie else "ok"),
        "SESSION_COOKIE_SECURE is disabled" if not secure_cookie else "SESSION_COOKIE_SECURE is enabled",
    )
    add_result(
        results,
        "security.backend_device_mode",
        "error" if require_production_security and backend_device_enabled else ("warn" if backend_device_enabled else "ok"),
        "BACKEND_DEVICE_ENABLED is enabled; remote production should use browser device capture"
        if backend_device_enabled
        else "BACKEND_DEVICE_ENABLED is disabled",
    )


def read_json_url(url: str, timeout: float) -> tuple[int, object]:
    with urlopen(url, timeout=timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
        return response.status, json.loads(raw)


def check_health_url(base_url: str, timeout: float, results: list[CheckResult]) -> None:
    base = base_url.rstrip("/")
    for path in ("/healthz", "/readyz"):
        url = base + path
        started = time.perf_counter()
        try:
            status_code, payload = read_json_url(url, timeout)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            ok = status_code == 200 and bool(isinstance(payload, dict) and payload.get("ok"))
            if path == "/healthz":
                status = "ok" if status_code == 200 else "error"
            else:
                status = "ok" if ok else "warn"
            add_result(
                results,
                f"http{path}",
                status,
                f"{path} returned HTTP {status_code}",
                elapsed_ms=elapsed_ms,
                payload=payload if isinstance(payload, dict) else {},
            )
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            add_result(results, f"http{path}", "error", f"{path} check failed: {exc}", url=url)


def summarize(results: list[CheckResult]) -> dict[str, object]:
    counts = {"ok": 0, "warn": 0, "error": 0}
    for item in results:
        counts[item.status] = counts.get(item.status, 0) + 1
    return {
        "ok": counts.get("error", 0) == 0,
        "counts": counts,
        "checks": [asdict(item) for item in results],
    }


def build_report(args: argparse.Namespace) -> dict[str, object]:
    project_root = Path(args.project_root).expanduser().resolve()
    results: list[CheckResult] = []
    check_python(results)
    if not args.skip_requirements:
        check_requirements(project_root, results)
    check_artifacts(project_root, args.require_full_demo, results)
    check_scene_models(project_root, args.require_full_demo, results)
    check_directories(project_root, results)
    check_security_env(args.require_production_security, args.production_origin, results)
    if args.health_url:
        check_health_url(args.health_url, args.timeout, results)

    report = summarize(results)
    report["project_root"] = str(project_root)
    report["generated_at"] = int(time.time())
    report["mode"] = {
        "require_full_demo": bool(args.require_full_demo),
        "require_production_security": bool(args.require_production_security),
        "production_origin": args.production_origin or "",
        "health_url": args.health_url or "",
    }
    return report


def print_text_report(report: dict[str, object]) -> None:
    counts = report["counts"]
    print(f"Project root: {report['project_root']}")
    print(f"Checks: ok={counts['ok']} warn={counts['warn']} error={counts['error']}")
    for item in report["checks"]:
        marker = {"ok": "[OK]", "warn": "[WARN]", "error": "[ERROR]"}.get(item["status"], "[?]")
        print(f"{marker} {item['name']}: {item['message']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT_ROOT), help="Project root to inspect")
    parser.add_argument("--health-url", default="", help="Optional running service base URL, for example http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=3.0, help="HTTP timeout seconds")
    parser.add_argument("--production-origin", default="", help="Expected HTTPS origin, for example https://multimodel.example.com")
    parser.add_argument("--require-production-security", action="store_true", help="Treat dev secrets/open CORS/insecure cookies as errors")
    parser.add_argument("--require-full-demo", action="store_true", help="Require all four scene models and gaze model artifacts")
    parser.add_argument("--skip-requirements", action="store_true", help="Skip installed Python distribution checks")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    parser.add_argument("--fail-on-error", action="store_true", help="Return nonzero when any error is present")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(args)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print_text_report(report)
    if args.fail_on_error and not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
