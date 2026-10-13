"""Wristband packet parsing and lightweight signal features."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Sequence


HEAD = 0xFA
TAIL = 0xAF
PACKET_LEN = 19


def to_int16(high: int, low: int) -> int:
    value = (high << 8) | low
    return value - 65536 if value > 32767 else value


def _is_finite(value: float) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def summarize(values: Iterable[float]) -> dict[str, float | int] | None:
    clean = [float(value) for value in values if _is_finite(value)]
    if not clean:
        return None
    clean.sort()
    n = len(clean)
    mean = sum(clean) / n
    variance = sum((value - mean) ** 2 for value in clean) / n

    def percentile(p: float) -> float:
        idx = max(0, min(n - 1, int((n - 1) * p)))
        return clean[idx]

    return {
        "n": n,
        "min": clean[0],
        "max": clean[-1],
        "mean": mean,
        "std": math.sqrt(variance),
        "p25": percentile(0.25),
        "p50": percentile(0.50),
        "p75": percentile(0.75),
    }


def mean(values: Iterable[float]) -> float:
    clean = [float(value) for value in values if _is_finite(value)]
    return sum(clean) / len(clean) if clean else 0.0


def is_valid_hr(value: float) -> bool:
    return _is_finite(value) and 35 <= float(value) <= 220


@dataclass
class WristbandFrame:
    t: float
    gsr: int
    acc_x: int
    acc_y: int
    acc_z: int
    gyro_x: int
    gyro_y: int
    gyro_z: int
    hr: int
    spo2: int

    @property
    def acc_norm(self) -> float:
        return math.sqrt(self.acc_x * self.acc_x + self.acc_y * self.acc_y + self.acc_z * self.acc_z)

    @property
    def gyro_norm(self) -> float:
        return math.sqrt(self.gyro_x * self.gyro_x + self.gyro_y * self.gyro_y + self.gyro_z * self.gyro_z)

    def raw_payload(self) -> dict[str, float | int]:
        return {
            "timestamp": self.t,
            "gsr": self.gsr,
            "hr": self.hr,
            "spo2": self.spo2,
            "accX": self.acc_x,
            "accY": self.acc_y,
            "accZ": self.acc_z,
            "gyroX": self.gyro_x,
            "gyroY": self.gyro_y,
            "gyroZ": self.gyro_z,
            "acc_norm": self.acc_norm,
            "gyro_norm": self.gyro_norm,
        }


class WristbandSignalProcessor:
    def __init__(self, sample_buffer_seconds: float = 60.0, feature_window_seconds: float = 30.0):
        self.sample_buffer_seconds = float(sample_buffer_seconds)
        self.feature_window_seconds = float(feature_window_seconds)
        self.buffer = bytearray()
        self.samples: deque[WristbandFrame] = deque()
        self.packets = 0
        self.bad_checksum = 0
        self.sync_dropped_bytes = 0
        self.baseline_ready = False
        self.gsr_median: float | None = None
        self.gsr_iqr: float | None = None
        self.hr_median: float | None = None

    def feed(self, chunk: bytes, now: float | None = None) -> list[WristbandFrame]:
        now = time.time() if now is None else float(now)
        frames: list[WristbandFrame] = []
        if chunk:
            self.buffer.extend(chunk)

        while len(self.buffer) >= PACKET_LEN:
            try:
                head_idx = self.buffer.index(HEAD)
            except ValueError:
                keep = min(len(self.buffer), PACKET_LEN - 1)
                self.sync_dropped_bytes += max(0, len(self.buffer) - keep)
                del self.buffer[: len(self.buffer) - keep]
                break

            if head_idx:
                self.sync_dropped_bytes += head_idx
                del self.buffer[:head_idx]

            if len(self.buffer) < PACKET_LEN:
                break

            if self.buffer[PACKET_LEN - 1] != TAIL:
                self.sync_dropped_bytes += 1
                del self.buffer[0]
                continue

            packet = bytes(self.buffer[:PACKET_LEN])
            del self.buffer[:PACKET_LEN]
            self.packets += 1
            checksum = sum(packet[1:17]) & 0xFF
            if checksum != packet[17]:
                self.bad_checksum += 1
                continue

            frame = WristbandFrame(
                t=now,
                gsr=(packet[1] << 8) | packet[2],
                acc_x=to_int16(packet[3], packet[4]),
                acc_y=to_int16(packet[5], packet[6]),
                acc_z=to_int16(packet[7], packet[8]),
                gyro_x=to_int16(packet[9], packet[10]),
                gyro_y=to_int16(packet[11], packet[12]),
                gyro_z=to_int16(packet[13], packet[14]),
                hr=packet[15],
                spo2=packet[16],
            )
            self.samples.append(frame)
            frames.append(frame)

        self.prune(now)
        return frames

    def prune(self, now: float | None = None) -> None:
        now = time.time() if now is None else float(now)
        cutoff = now - self.sample_buffer_seconds
        while self.samples and self.samples[0].t < cutoff:
            self.samples.popleft()

    def recent(self, now: float | None = None) -> list[WristbandFrame]:
        now = time.time() if now is None else float(now)
        cutoff = now - self.feature_window_seconds
        return [sample for sample in self.samples if sample.t >= cutoff]

    def _slope_per_minute(self, samples: Sequence[WristbandFrame], key: str) -> float:
        if len(samples) < 20:
            return 0.0
        part_size = max(5, int(len(samples) * 0.2))
        first = [float(getattr(sample, key)) for sample in samples[:part_size]]
        last = [float(getattr(sample, key)) for sample in samples[-part_size:]]
        duration_min = max(1 / 60, (samples[-1].t - samples[0].t) / 60)
        return (mean(last) - mean(first)) / duration_min

    def features(self, now: float | None = None) -> dict[str, float | int]:
        now = time.time() if now is None else float(now)
        self.prune(now)
        recent = self.recent(now)
        gsr_stats = summarize(sample.gsr for sample in recent)
        acc_stats = summarize(sample.acc_norm for sample in recent)
        gyro_stats = summarize(sample.gyro_norm for sample in recent)
        hr_values = [sample.hr for sample in recent if is_valid_hr(sample.hr)]
        hr_stats = summarize(hr_values)
        window_seconds = recent[-1].t - recent[0].t if len(recent) >= 2 else 0.0

        acc_std = float(acc_stats["std"]) if acc_stats else 0.0
        gyro_std = float(gyro_stats["std"]) if gyro_stats else 0.0
        motion_level = 0
        if acc_std > 600 or gyro_std > 250:
            motion_level = 2
        elif acc_std > 200 or gyro_std > 100:
            motion_level = 1
        motion_quality = 0.25 if motion_level == 2 else (0.65 if motion_level == 1 else 1.0)

        enough_samples = len(recent) >= 50
        gsr_range = float(gsr_stats["max"] - gsr_stats["min"]) if gsr_stats else 0.0
        gsr_quality_good = bool(enough_samples and gsr_stats and gsr_stats["p50"] > 5 and gsr_range >= 2 and motion_level < 2)
        hr_valid = bool(enough_samples and hr_stats and len(hr_values) / max(1, len(recent)) >= 0.5)
        baseline_window_ready = window_seconds >= min(20.0, self.feature_window_seconds * 0.75)

        if not self.baseline_ready and baseline_window_ready and motion_level < 2 and (gsr_quality_good or hr_valid):
            self.baseline_ready = True
            self.gsr_median = float(gsr_stats["p50"]) if gsr_quality_good and gsr_stats else None
            self.gsr_iqr = max(1.0, float(gsr_stats["p75"] - gsr_stats["p25"])) if gsr_quality_good and gsr_stats else None
            self.hr_median = float(hr_stats["p50"]) if hr_valid and hr_stats else None
        elif self.baseline_ready and motion_level == 0:
            if gsr_quality_good and gsr_stats:
                if self.gsr_median is None or self.gsr_iqr is None:
                    self.gsr_median = float(gsr_stats["p50"])
                    self.gsr_iqr = max(1.0, float(gsr_stats["p75"] - gsr_stats["p25"]))
                else:
                    self.gsr_median = self.gsr_median * 0.995 + float(gsr_stats["p50"]) * 0.005
                    self.gsr_iqr = max(1.0, self.gsr_iqr * 0.995 + max(1.0, float(gsr_stats["p75"] - gsr_stats["p25"])) * 0.005)
            if hr_valid and hr_stats:
                if self.hr_median is None:
                    self.hr_median = float(hr_stats["p50"])
                else:
                    self.hr_median = self.hr_median * 0.995 + float(hr_stats["p50"]) * 0.005

        gsr_median = float(gsr_stats["p50"]) if gsr_stats else 0.0
        gsr_delta = gsr_median - self.gsr_median if self.baseline_ready and self.gsr_median is not None else 0.0
        gsr_arousal_z = gsr_delta / self.gsr_iqr if self.baseline_ready and self.gsr_iqr else 0.0
        hr_median = float(hr_stats["p50"]) if hr_stats else 0.0
        hr_delta = hr_median - self.hr_median if self.baseline_ready and self.hr_median is not None else 0.0
        bad_rate = self.bad_checksum / self.packets if self.packets else 0.0
        last_age = now - self.samples[-1].t if self.samples else -1.0
        if len(recent) >= 2:
            packet_rate_hz = (len(recent) - 1) / max(0.001, recent[-1].t - recent[0].t)
        else:
            packet_rate_hz = 0.0
        packet_quality = max(0.0, min(1.0, 1.0 - bad_rate * 10.0))
        contact_quality = 0.0
        if gsr_quality_good:
            contact_quality += 0.6
        if hr_valid:
            contact_quality += 0.4
        signal_quality = packet_quality * motion_quality * min(1.0, contact_quality)

        return {
            "wrist_samples": len(recent),
            "wrist_last_age_seconds": round(last_age, 2),
            "wrist_window_seconds": round(window_seconds, 2),
            "wrist_packet_rate_hz": round(packet_rate_hz, 2),
            "wrist_bad_checksum_rate": round(bad_rate, 4),
            "wrist_signal_quality_score": round(signal_quality, 3),
            "wrist_motion_level_value": motion_level,
            "wrist_motion_quality": motion_quality,
            "wrist_acc_norm_std": round(acc_std, 2),
            "wrist_gyro_norm_std": round(gyro_std, 2),
            "wrist_baseline_ready": 1 if self.baseline_ready else 0,
            "gsr_baseline_ready": 1 if self.gsr_median is not None and self.gsr_iqr is not None else 0,
            "hr_baseline_ready": 1 if self.hr_median is not None else 0,
            "gsr_valid": 1 if gsr_quality_good else 0,
            "gsr_quality_good": 1 if gsr_quality_good else 0,
            "gsr_raw_median": round(gsr_median, 3),
            "gsr_raw_mean": round(float(gsr_stats["mean"]), 3) if gsr_stats else 0,
            "gsr_raw_std": round(float(gsr_stats["std"]), 3) if gsr_stats else 0,
            "gsr_slope_per_min": round(self._slope_per_minute(recent, "gsr"), 3),
            "gsr_delta_baseline": round(gsr_delta, 3),
            "gsr_arousal_z": round(gsr_arousal_z, 3),
            "hr_valid": 1 if hr_valid else 0,
            "hr_median": hr_median,
            "hr_delta_baseline": round(hr_delta, 3),
        }

    def payload(self, now: float | None = None) -> dict[str, object]:
        latest = self.samples[-1].raw_payload() if self.samples else {}
        return {
            "status": "ok" if self.samples else "waiting",
            "raw": latest,
            "features": self.features(now),
            "packets": self.packets,
            "bad_checksum": self.bad_checksum,
            "sync_dropped_bytes": self.sync_dropped_bytes,
        }
