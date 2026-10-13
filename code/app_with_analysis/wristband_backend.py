from __future__ import annotations

import threading
import time

from runtime_config import (
    DEFAULT_WRISTBAND_SERIAL_PORT,
    WRISTBAND_BAUD_RATE,
    WRISTBAND_EMIT_INTERVAL_SECONDS,
)
from wristband_signal import WristbandSignalProcessor


class WristbandBackend:
    """Manage the optional server-side wristband serial reader."""

    def __init__(self, socketio):
        self.socketio = socketio
        self.thread = None
        self.running = False
        self.lock = threading.RLock()
        self.control_lock = threading.Lock()
        self.processor = WristbandSignalProcessor()
        self.emit_interval_seconds = WRISTBAND_EMIT_INTERVAL_SECONDS

    def build_status(self, status, message="", port=None):
        payload = {
            "status": status,
            "message": message,
            "port": port or DEFAULT_WRISTBAND_SERIAL_PORT,
            "backend": True,
        }
        with self.lock:
            payload["features"] = self.processor.features()
        return payload

    def payload(self, now=None):
        now = time.time() if now is None else now
        with self.lock:
            return self.processor.payload(now)

    def serial_loop(self, serial_port=None):
        port = serial_port or DEFAULT_WRISTBAND_SERIAL_PORT
        last_emit_at = 0.0
        try:
            import serial
        except Exception as exc:
            self.running = False
            print(f"[WRIST] pyserial unavailable: {exc}")
            self.socketio.emit(
                "wristband_status",
                self.build_status("error", f"pyserial unavailable: {exc}", port),
            )
            return

        try:
            ser = serial.Serial(port, WRISTBAND_BAUD_RATE, timeout=0.2)
        except Exception as exc:
            self.running = False
            print(f"[WRIST] open failed on {port}: {exc}")
            self.socketio.emit(
                "wristband_status",
                self.build_status("error", f"open failed: {exc}", port),
            )
            return

        read_failed = False
        print(f"[WRIST] backend serial connected on {port} at {WRISTBAND_BAUD_RATE} baud")
        self.socketio.emit(
            "wristband_status",
            self.build_status("connected", "backend serial connected", port),
        )
        try:
            while self.running:
                chunk = ser.read(512)
                if chunk:
                    with self.lock:
                        self.processor.feed(chunk)
                now = time.time()
                if now - last_emit_at >= self.emit_interval_seconds:
                    with self.lock:
                        payload = self.processor.payload(now)
                    payload["port"] = port
                    payload["backend"] = True
                    self.socketio.emit("wristband_data", payload)
                    last_emit_at = now
        except Exception as exc:
            read_failed = True
            print(f"[WRIST] read failed on {port}: {exc}")
            self.socketio.emit(
                "wristband_status",
                self.build_status("error", f"read failed: {exc}", port),
            )
        finally:
            try:
                ser.close()
            except Exception:
                pass
            self.running = False
            if not read_failed:
                print(f"[WRIST] backend serial stopped on {port}")
                self.socketio.emit(
                    "wristband_status",
                    self.build_status("stopped", "backend serial stopped", port),
                )

    def start(self, serial_port=None):
        with self.control_lock:
            if self.thread is not None and self.thread.is_alive():
                return True
            self.processor = WristbandSignalProcessor()
            self.running = True
            self.thread = threading.Thread(
                target=self.serial_loop,
                args=(serial_port or DEFAULT_WRISTBAND_SERIAL_PORT,),
                name="wristband-serial",
                daemon=True,
            )
            self.thread.start()
            return True

    def stop(self):
        with self.control_lock:
            self.running = False
            thread = self.thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)
        with self.control_lock:
            if self.thread is thread:
                self.thread = None
        with self.lock:
            self.processor = WristbandSignalProcessor()

    def is_alive(self):
        with self.control_lock:
            return self.thread is not None and self.thread.is_alive()
