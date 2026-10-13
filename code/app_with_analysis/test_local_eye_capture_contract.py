"""Static guardrails for the desktop-local eye capture path."""

from __future__ import annotations

from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]


def section(source: str, start: str, end: str) -> str:
    return source.split(start, 1)[1].split(end, 1)[0]


def main() -> None:
    app_source = (APP_DIR / "app.py").read_text(encoding="utf-8")
    template = (APP_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    launcher = (PROJECT_ROOT / "open_platform.ps1").read_text(encoding="utf-8")

    start_handler = section(
        app_source,
        "@socketio.on('start_eye_tracking')",
        "@socketio.on('stop_eye_tracking')",
    )
    assert "target=eye_tracking_loop" in start_handler
    assert "'capture_mode': 'backend'" in start_handler
    assert "state.start_eye()" not in start_handler

    start_click = section(
        template,
        "startEyeBtn.addEventListener('click'",
        "stopEyeBtn.addEventListener('click'",
    )
    assert "socket.emit('start_eye_tracking', { mode: 'backend' })" in start_click
    assert "await startBrowserEyeCapture()" not in start_click

    status_handler = section(
        template,
        "socket.on('eye_tracking_status'",
        "socket.on('connect'",
    )
    assert "startEyeFramePump();" not in status_handler
    assert "stopBrowserEyeCapture();" in status_handler

    assert "time.sleep(0.033)" in app_source
    assert "gaze_history.append((normalized_gaze_x, normalized_gaze_y))" in app_source
    assert "state.gaze_history.append((normalized_gaze_x, normalized_gaze_y))" in app_source
    assert "gaze_history.append((avg_gaze_x, avg_gaze_y))" not in app_source
    assert "state.gaze_history.append((avg_gaze_x, avg_gaze_y))" not in app_source
    assert '$env:BACKEND_DEVICE_ENABLED = "1"' in launcher

    print("local eye capture contract tests passed")


if __name__ == "__main__":
    main()
