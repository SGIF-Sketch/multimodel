"""Unit tests for deployable eye/heart feature extraction."""

from __future__ import annotations

import unittest

import numpy as np

from multimodal_scene_features import (
    ecg_hr_median,
    eog_blink_frequency,
    gaze_stability,
    rate_hz_to_blinks_per_minute,
)


class MultimodalFeatureTests(unittest.TestCase):
    def test_ecg_detector_recovers_known_heart_rate(self) -> None:
        rate = 256.0
        seconds = 12.0
        samples = int(rate * seconds)
        signal = np.zeros(samples, dtype=np.float64)
        for peak in np.arange(0.6, seconds, 60.0 / 75.0):
            center = int(round(peak * rate))
            offsets = np.arange(-8, 9)
            valid = center + offsets
            valid = valid[(valid >= 0) & (valid < samples)]
            signal[valid] += np.exp(-0.5 * ((valid - center) / 2.5) ** 2)
        estimate = ecg_hr_median(signal, rate)
        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(float(estimate), 75.0, delta=3.0)

    def test_eog_detector_returns_plausible_blink_frequency(self) -> None:
        rate = 128.0
        seconds = 20.0
        samples = int(rate * seconds)
        signal = np.zeros(samples, dtype=np.float64)
        for peak in (3.0, 7.0, 11.0, 15.0, 19.0):
            center = int(peak * rate)
            offsets = np.arange(-20, 21)
            valid = center + offsets
            valid = valid[(valid >= 0) & (valid < samples)]
            signal[valid] += 3.0 * np.exp(-0.5 * ((valid - center) / 6.0) ** 2)
        estimate = eog_blink_frequency(np.vstack([signal, signal]), rate)
        self.assertIsNotNone(estimate)
        self.assertGreaterEqual(float(estimate), 9.0)
        self.assertLessEqual(float(estimate), 24.0)

    def test_gaze_stability_is_higher_for_compact_samples(self) -> None:
        rng = np.random.default_rng(7)
        compact = rng.normal([960.0, 540.0], [8.0, 8.0], size=(100, 2))
        dispersed = rng.normal([960.0, 540.0], [240.0, 160.0], size=(100, 2))
        compact_score = gaze_stability(compact)
        dispersed_score = gaze_stability(dispersed)
        self.assertIsNotNone(compact_score)
        self.assertIsNotNone(dispersed_score)
        self.assertGreater(float(compact_score), float(dispersed_score))
        self.assertGreaterEqual(float(dispersed_score), 0.2)
        self.assertLessEqual(float(compact_score), 0.98)

    def test_blink_rate_conversion_uses_events_per_second(self) -> None:
        self.assertAlmostEqual(
            float(rate_hz_to_blinks_per_minute(np.array([0.2, 0.25, 0.3]))),
            15.0,
        )


if __name__ == "__main__":
    unittest.main()
