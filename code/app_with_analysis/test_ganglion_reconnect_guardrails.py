"""Guardrails for the fragile Ganglion/BLED112 reconnect path.

These checks do not exercise hardware. They pin the configuration choices that
were introduced after the BLED112 reconnect stabilization work, so future remote
deployment cleanup does not accidentally reintroduce known-risk changes.
"""

from __future__ import annotations

from pathlib import Path
import sys


APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import runtime_config  # noqa: E402


def main() -> None:
    app_source = (APP_DIR / "app.py").read_text(encoding="utf-8")

    assert runtime_config.DEFAULT_GANGLION_SERIAL_PORT == "COM5"
    assert runtime_config.DEFAULT_GANGLION_MAC_ADDRESS == "EA:C7:BB:A3:B3:D9"
    assert runtime_config.DEFAULT_GANGLION_OTHER_INFO == "fw:2"
    assert runtime_config.GANGLION_ENABLE_SERIAL_RESET is False
    assert not hasattr(runtime_config, "GANGLION_DISCOVERY_TIMEOUT_SECONDS")

    assert "params.timeout" not in app_source
    assert "if GANGLION_ENABLE_SERIAL_RESET:" in app_source
    assert "other_info" in app_source

    print("Ganglion reconnect guardrails passed")


if __name__ == "__main__":
    main()
