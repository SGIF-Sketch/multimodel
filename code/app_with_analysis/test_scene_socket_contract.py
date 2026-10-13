"""Socket.IO contract smoke tests for passive scenes, without hardware."""

from __future__ import annotations

from pathlib import Path
import sys


APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import app  # noqa: E402


def event_payload(events, name):
    matches = [item for item in events if item.get("name") == name]
    assert matches, f"missing Socket.IO event {name}: {events}"
    args = matches[-1].get("args") or []
    return args[0] if args else {}


def main() -> None:
    client = app.socketio.test_client(app.app)
    assert client.is_connected()

    client.emit("get_scene_catalog")
    catalog = event_payload(client.get_received(), "scene_catalog")
    assert catalog["default_scene_id"] == "smart_classroom"
    assert len(catalog["scenes"]) == 4

    client.emit("select_scene", {"scene_id": "driving_simulation"})
    selected = event_payload(client.get_received(), "scene_selected")
    assert selected["ok"] is True
    assert selected["available"] is True

    client.emit("analyze_scene", {"scene_id": "driving_simulation", "eye": {}, "gsr": {}})
    insufficient = event_payload(client.get_received(), "scene_result")
    assert insufficient["status"] == "insufficient"
    assert insufficient["score"] is None

    client.emit("select_scene", {"scene_id": "missing"})
    rejected = event_payload(client.get_received(), "scene_selected")
    assert rejected["ok"] is False

    client.disconnect()
    print("scene Socket.IO contract tests passed")


if __name__ == "__main__":
    main()
