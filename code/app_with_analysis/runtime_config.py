from __future__ import annotations

import os
import sys
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent


def _project_root() -> Path:
    raw = os.environ.get("MULTIMODEL_PROJECT_ROOT")
    if raw:
        return Path(raw).expanduser().resolve()
    return APP_DIR.parents[1]


PROJECT_ROOT = _project_root()
REGION_GAZE_DIR = PROJECT_ROOT / "code" / "region_gaze_test"
LEGACY_GAZE_DIR = APP_DIR / "yandong"
ATTENTION_MODEL_DIR = PROJECT_ROOT / "models" / "attention" / "current"
SCENE_MODEL_DIR = PROJECT_ROOT / "models" / "scenes"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"[WARN] Invalid integer env {name}={raw!r}; using {default}")
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"[WARN] Invalid float env {name}={raw!r}; using {default}")
        return default


def _env_csv(name: str, default: str | list[str]) -> str | list[str]:
    raw = os.environ.get(name)
    if raw is None:
        return default
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        return default
    if len(values) == 1:
        return values[0]
    return values


def _env_path(name: str, default: Path, base: Path = PROJECT_ROOT) -> Path:
    raw = os.environ.get(name)
    path = Path(raw).expanduser() if raw else default
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def configure_process_environment() -> None:
    os.environ.setdefault("MEDIAPIPE_DISABLE_XNNPACK", "1")


def add_runtime_import_paths() -> None:
    for import_dir in (REGION_GAZE_DIR, LEGACY_GAZE_DIR):
        import_path = str(import_dir)
        if import_path not in sys.path:
            sys.path.insert(0, import_path)


SERVER_HOST = os.environ.get("HOST", "127.0.0.1")
SERVER_PORT = _env_int("PORT", 5000)
SERVER_SECRET_KEY = os.environ.get("SERVER_SECRET_KEY") or "multimodel-dev-secret"
SOCKETIO_CORS_ORIGINS = _env_csv("SOCKETIO_CORS_ORIGINS", "*")
SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
SESSION_COOKIE_SAMESITE = os.environ.get("SESSION_COOKIE_SAMESITE", "Lax")
SECURITY_HEADERS_ENABLED = _env_bool("SECURITY_HEADERS_ENABLED", True)
SECURITY_REFERRER_POLICY = os.environ.get("SECURITY_REFERRER_POLICY", "strict-origin-when-cross-origin")
ALLOW_UNSAFE_WERKZEUG = _env_bool("ALLOW_UNSAFE_WERKZEUG", True)
BACKEND_DEVICE_ENABLED = _env_bool("BACKEND_DEVICE_ENABLED", False)
REMOTE_EYE_MAX_FPS = _env_float("REMOTE_EYE_MAX_FPS", 8.0)
REMOTE_EYE_MAX_FRAME_BYTES = _env_int("REMOTE_EYE_MAX_FRAME_BYTES", 900_000)
EEG_BRIDGE_TOKEN = os.environ.get("EEG_BRIDGE_TOKEN", "")

CALIBRATION_FILE = _env_path("GAZE_CALIBRATION_FILE", APP_DIR / "gaze_calibration.json")
CALIBRATION_SAMPLES = _env_int("GAZE_CALIBRATION_SAMPLES", 12)
CALIBRATION_DIRECTIONS = ["中间", "左", "右", "上", "下", "左上", "右上", "左下", "右下"]

DEFAULT_GANGLION_SERIAL_PORT = os.environ.get("GANGLION_SERIAL_PORT", "COM5")
DEFAULT_GANGLION_MAC_ADDRESS = os.environ.get("GANGLION_MAC_ADDRESS", "EA:C7:BB:A3:B3:D9")
DEFAULT_GANGLION_OTHER_INFO = os.environ.get("GANGLION_OTHER_INFO", "fw:2")
GANGLION_CONNECT_RETRIES = _env_int("GANGLION_CONNECT_RETRIES", 4)
GANGLION_RETRY_DELAY_SECONDS = _env_float("GANGLION_RETRY_DELAY_SECONDS", 5.0)
GANGLION_ENABLE_SERIAL_RESET = _env_bool("GANGLION_ENABLE_SERIAL_RESET", False)
GANGLION_SERIAL_RESET_SECONDS = _env_float("GANGLION_SERIAL_RESET_SECONDS", 1.0)
GANGLION_SESSION_RELEASE_SECONDS = _env_float("GANGLION_SESSION_RELEASE_SECONDS", 1.0)
GANGLION_STREAM_WARMUP_SECONDS = _env_float("GANGLION_STREAM_WARMUP_SECONDS", 3.0)
GANGLION_FIRST_PACKET_TIMEOUT_SECONDS = _env_float("GANGLION_FIRST_PACKET_TIMEOUT_SECONDS", 20.0)
GANGLION_STREAM_RECOVERY_RETRIES = _env_int("GANGLION_STREAM_RECOVERY_RETRIES", 3)
GANGLION_STREAM_RECOVERY_CONNECT_RETRIES = _env_int("GANGLION_STREAM_RECOVERY_CONNECT_RETRIES", 2)
GANGLION_STREAM_RECOVERY_DELAY_SECONDS = _env_float("GANGLION_STREAM_RECOVERY_DELAY_SECONDS", 6.0)
GANGLION_STREAM_POLL_INTERVAL_SECONDS = _env_float("GANGLION_STREAM_POLL_INTERVAL_SECONDS", 1.0)
GANGLION_NO_DATA_TIMEOUT_SECONDS = _env_float("GANGLION_NO_DATA_TIMEOUT_SECONDS", 8.0)
GANGLION_STALE_THREAD_JOIN_SECONDS = _env_float("GANGLION_STALE_THREAD_JOIN_SECONDS", 35.0)
GANGLION_NO_CLIENT_STOP_GRACE_SECONDS = _env_float("GANGLION_NO_CLIENT_STOP_GRACE_SECONDS", 4.0)

DEFAULT_WRISTBAND_SERIAL_PORT = os.environ.get("WRISTBAND_SERIAL_PORT", "COM6")
WRISTBAND_BAUD_RATE = _env_int("WRISTBAND_BAUD_RATE", 115200)
WRISTBAND_BACKEND_AUTO_START = _env_bool("WRISTBAND_BACKEND_AUTO_START", False)
WRISTBAND_EMIT_INTERVAL_SECONDS = _env_float("WRISTBAND_EMIT_INTERVAL_SECONDS", 0.2)

REGION_MAPPER_REQUEST = os.environ.get("REGION_MAPPER_REQUEST", "fast_l2cs")
REGION_MAPPER_MIN_SAMPLES = _env_int("REGION_MAPPER_MIN_SAMPLES", 8)
REGION_HISTORY_SECONDS = _env_float("REGION_HISTORY_SECONDS", 3.0)
REGION_L2CS_INTERVAL_SECONDS = _env_float("REGION_L2CS_INTERVAL_SECONDS", 0.8)
REGION_WORKER_ENABLED = _env_bool("REGION_WORKER_ENABLED", True)
REGION_WORKER_INTERVAL_SECONDS = _env_float("REGION_WORKER_INTERVAL_SECONDS", 0.5)
REGION_WORKER_HISTORY_SECONDS = _env_float("REGION_WORKER_HISTORY_SECONDS", 8.0)
REGION_WORKER_MIN_SAMPLES = _env_int("REGION_WORKER_MIN_SAMPLES", 4)
REGION_WORKER_RESULT_MAX_AGE_SECONDS = _env_float("REGION_WORKER_RESULT_MAX_AGE_SECONDS", 8.0)
REGION_PREDICT_INTERVAL_SECONDS = _env_float("REGION_PREDICT_INTERVAL_SECONDS", 0.25)
REGION_LOW_CONFIDENCE = _env_float("REGION_LOW_CONFIDENCE", 0.55)
REGION_LOW_MARGIN = _env_float("REGION_LOW_MARGIN", 0.12)

REGION_LABELS_ZH = {
    "top_left": "左上",
    "top_center": "正上",
    "top_right": "右上",
    "middle_left": "正左",
    "center": "中间",
    "middle_right": "正右",
    "bottom_left": "左下",
    "bottom_center": "正下",
    "bottom_right": "右下",
}
ZH_TO_REGION = {
    "左上": "top_left",
    "正上": "top_center",
    "上": "top_center",
    "右上": "top_right",
    "正左": "middle_left",
    "左": "middle_left",
    "中间": "center",
    "中心": "center",
    "正右": "middle_right",
    "右": "middle_right",
    "左下": "bottom_left",
    "正下": "bottom_center",
    "下": "bottom_center",
    "右下": "bottom_right",
}

DEFAULT_FILTER_CONFIG = {
    "bandpass_enabled": True,
    "bp_low": 5.0,
    "bp_high": 50.0,
    "notch50_enabled": True,
    "notch50_bw": 4.0,
    "notch60_enabled": False,
    "notch60_bw": 4.0,
}

EEG_FEATURE_MAX_AGE_SECONDS = _env_float("EEG_FEATURE_MAX_AGE_SECONDS", 3.0)
