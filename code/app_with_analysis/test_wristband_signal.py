"""Smoke-test wristband packet parsing and quality gates with synthetic packets."""

from __future__ import annotations

import json
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from wristband_signal import HEAD, TAIL, WristbandSignalProcessor  # noqa: E402


def int16_bytes(value: int) -> tuple[int, int]:
    value &= 0xFFFF
    return (value >> 8) & 0xFF, value & 0xFF


def make_packet(
    *,
    gsr: int = 100,
    acc_x: int = 0,
    acc_y: int = 0,
    acc_z: int = 16384,
    gyro_x: int = 0,
    gyro_y: int = 0,
    gyro_z: int = 0,
    hr: int = 72,
    spo2: int = 98,
) -> bytes:
    payload = [HEAD, (gsr >> 8) & 0xFF, gsr & 0xFF]
    for value in (acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z):
        high, low = int16_bytes(value)
        payload.extend([high, low])
    payload.extend([hr & 0xFF, spo2 & 0xFF])
    checksum = sum(payload[1:17]) & 0xFF
    payload.extend([checksum, TAIL])
    return bytes(payload)


def test_split_packet_reassembles() -> dict[str, object]:
    processor = WristbandSignalProcessor()
    packet = make_packet(gsr=321, acc_x=-10, acc_y=20, gyro_z=-30)
    assert processor.feed(packet[:7], now=1000.0) == []
    frames = processor.feed(packet[7:], now=1000.02)
    assert len(frames) == 1
    frame = frames[0]
    assert frame.gsr == 321
    assert frame.acc_x == -10
    assert frame.acc_y == 20
    assert frame.gyro_z == -30
    return {"case": "split_packet", "passed": True, "packets": processor.packets}


def test_bad_checksum_is_dropped() -> dict[str, object]:
    processor = WristbandSignalProcessor()
    bad = bytearray(make_packet(gsr=111))
    bad[17] ^= 0xFF
    good = make_packet(gsr=222)
    frames = processor.feed(b"\x00\x01" + bytes(bad) + good, now=1000.0)
    assert len(frames) == 1
    assert frames[0].gsr == 222
    assert processor.packets == 2
    assert processor.bad_checksum == 1
    assert processor.sync_dropped_bytes >= 2
    return {
        "case": "bad_checksum",
        "passed": True,
        "packets": processor.packets,
        "bad_checksum": processor.bad_checksum,
        "sync_dropped_bytes": processor.sync_dropped_bytes,
    }


def test_quality_features_accept_stable_physiology() -> dict[str, object]:
    processor = WristbandSignalProcessor()
    base = 1000.0
    for i in range(60):
        processor.feed(
            make_packet(
                gsr=100 + (i % 5),
                acc_z=16384 + (i % 3),
                hr=72 + (i % 2),
                spo2=98,
            ),
            now=base + i * 0.02,
        )
    features = processor.features(base + 1.3)
    assert features["wrist_samples"] == 60
    assert 1.0 < features["wrist_window_seconds"] < 2.0
    assert features["wrist_packet_rate_hz"] > 40
    assert features["wrist_signal_quality_score"] == 1.0
    assert features["wrist_motion_level_value"] == 0
    assert features["wrist_baseline_ready"] == 0
    assert features["gsr_quality_good"] == 1
    assert features["hr_valid"] == 1
    assert "spo2_valid" not in features
    assert "spo2_median" not in features
    return {"case": "quality_features", "passed": True, "features": features}


def test_baseline_requires_time_window() -> dict[str, object]:
    processor = WristbandSignalProcessor()
    base = 1000.0
    for i in range(1100):
        processor.feed(
            make_packet(
                gsr=140 + (i % 7),
                acc_z=16384 + (i % 3),
                hr=74 + (i % 3),
                spo2=98,
            ),
            now=base + i * 0.02,
        )
    features = processor.features(base + 22.1)
    assert features["wrist_window_seconds"] >= 20
    assert features["wrist_baseline_ready"] == 1
    assert features["gsr_baseline_ready"] == 1
    assert features["hr_baseline_ready"] == 1
    return {"case": "baseline_time_window", "passed": True, "features": features}


def test_hr_baseline_does_not_create_bad_gsr_baseline() -> dict[str, object]:
    processor = WristbandSignalProcessor()
    base = 1000.0
    for i in range(1100):
        processor.feed(
            make_packet(
                gsr=1,
                acc_z=16384 + (i % 3),
                hr=76 + (i % 3),
                spo2=98,
            ),
            now=base + i * 0.02,
        )
    features = processor.features(base + 22.1)
    assert features["wrist_baseline_ready"] == 1
    assert features["hr_baseline_ready"] == 1
    assert features["gsr_quality_good"] == 0
    assert features["gsr_baseline_ready"] == 0
    return {"case": "hr_baseline_without_gsr", "passed": True, "features": features}


def main() -> None:
    results = [
        test_split_packet_reassembles(),
        test_bad_checksum_is_dropped(),
        test_quality_features_accept_stable_physiology(),
        test_baseline_requires_time_window(),
        test_hr_baseline_does_not_create_bad_gsr_baseline(),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
