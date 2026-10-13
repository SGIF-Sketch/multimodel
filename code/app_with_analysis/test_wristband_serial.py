"""Read the wristband serial stream and summarize packet quality.

This is a hardware smoke test for the CH340 wristband stream. It does not
start the Flask app and does not write any files by default.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Iterable, Sequence

import serial


HEAD = 0xFA
TAIL = 0xAF
PACKET_LEN = 19


def to_int16(high: int, low: int) -> int:
    value = (high << 8) | low
    return value - 65536 if value > 32767 else value


def stats(values: Iterable[float]) -> dict[str, float | int] | None:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return None
    clean.sort()
    n = len(clean)
    return {
        "n": n,
        "min": clean[0],
        "p50": clean[n // 2],
        "mean": sum(clean) / n,
        "max": clean[-1],
    }


def parse_packet(packet: Sequence[int]) -> dict[str, object]:
    checksum = sum(packet[1:17]) & 0xFF
    sum_ok = checksum == packet[17]
    acc = (
        to_int16(packet[3], packet[4]),
        to_int16(packet[5], packet[6]),
        to_int16(packet[7], packet[8]),
    )
    gyro = (
        to_int16(packet[9], packet[10]),
        to_int16(packet[11], packet[12]),
        to_int16(packet[13], packet[14]),
    )
    return {
        "t": time.time(),
        "sum_ok": sum_ok,
        "gsr": (packet[1] << 8) | packet[2],
        "acc": acc,
        "gyro": gyro,
        "hr": packet[15],
        "spo2": packet[16],
        "acc_norm": math.sqrt(sum(value * value for value in acc)),
        "gyro_norm": math.sqrt(sum(value * value for value in gyro)),
    }


def read_packets(port: str, baud: int, seconds: float) -> dict[str, object]:
    buffer = bytearray()
    frames: list[dict[str, object]] = []
    bad_checksum = 0
    sync_dropped_bytes = 0
    started = time.time()

    with serial.Serial(port, baud, timeout=0.2) as ser:
        while time.time() - started < seconds:
            chunk = ser.read(512)
            if chunk:
                buffer.extend(chunk)

            while len(buffer) >= PACKET_LEN:
                try:
                    head_idx = buffer.index(HEAD)
                except ValueError:
                    keep = min(len(buffer), PACKET_LEN - 1)
                    sync_dropped_bytes += max(0, len(buffer) - keep)
                    del buffer[: len(buffer) - keep]
                    break

                if head_idx:
                    sync_dropped_bytes += head_idx
                    del buffer[:head_idx]

                if len(buffer) < PACKET_LEN:
                    break

                if buffer[PACKET_LEN - 1] != TAIL:
                    sync_dropped_bytes += 1
                    del buffer[0]
                    continue

                packet = bytes(buffer[:PACKET_LEN])
                del buffer[:PACKET_LEN]
                frame = parse_packet(packet)
                if not frame["sum_ok"]:
                    bad_checksum += 1
                frames.append(frame)

    valid = [frame for frame in frames if frame["sum_ok"]]
    duration = max(0.001, time.time() - started)
    return {
        "port": port,
        "baud": baud,
        "duration_s": duration,
        "frames": len(frames),
        "valid_frames": len(valid),
        "fps_valid": len(valid) / duration,
        "bad_checksum": bad_checksum,
        "sync_dropped_bytes": sync_dropped_bytes,
        "gsr": stats(frame["gsr"] for frame in valid),
        "hr": stats(frame["hr"] for frame in valid),
        "spo2": stats(frame["spo2"] for frame in valid),
        "acc_norm": stats(frame["acc_norm"] for frame in valid),
        "gyro_norm": stats(frame["gyro_norm"] for frame in valid),
        "hr_zero_count": sum(1 for frame in valid if frame["hr"] == 0),
        "spo2_zero_count": sum(1 for frame in valid if frame["spo2"] == 0),
        "first_valid": valid[0] if valid else None,
        "last_valid": valid[-1] if valid else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM6")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = read_packets(args.port, args.baud, args.seconds)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
