"""Deterministic tests for the CLARE office training path."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train_clare_office import (  # noqa: E402
    _balanced_per_subject,
    _gaze_features,
    _heart_rate,
    cognitive_load_label,
)


class ClareOfficeTests(unittest.TestCase):
    def test_published_binary_label_boundary(self) -> None:
        self.assertEqual(cognitive_load_label(4), "stable")
        self.assertEqual(cognitive_load_label(5), "high_load")
        self.assertEqual(cognitive_load_label(9), "high_load")

    def test_heart_rate_uses_only_plausible_intervals(self) -> None:
        peaks = np.arange(0.0, 20.0, 0.8)
        peaks = np.insert(peaks, 5, 5.01)
        self.assertAlmostEqual(_heart_rate(peaks, 0.0, 20.0), 75.0, places=5)

    def test_gaze_sentinels_are_not_treated_as_real_coordinates(self) -> None:
        timestamps = np.arange(1000, dtype=float) / 50.0
        x = 960.0 + np.sin(timestamps) * 20.0
        y = 540.0 + np.cos(timestamps) * 20.0
        x[:200] = -2_147_483_648.0
        y[:200] = 715_003_200.0
        blink = np.zeros(1000)
        for index in (300, 500, 700):
            blink[index : index + 3] = 1.0
        frame = pd.DataFrame(
            {
                "Timestamp": timestamps,
                "Gaze X": x,
                "Gaze Y": y,
                "Blink detected (binary)": blink,
            }
        )
        stability, frequency = _gaze_features(frame, 0.0, 20.0)
        self.assertGreater(stability, 0.8)
        self.assertLessEqual(stability, 0.98)
        self.assertAlmostEqual(frequency, 9.0)

    def test_balancing_keeps_both_classes_within_each_subject(self) -> None:
        frame = pd.DataFrame(
            {
                "subject": ["a"] * 6 + ["b"] * 5,
                "label": ["stable"] * 2 + ["high_load"] * 4
                + ["stable"] * 4 + ["high_load"],
                "value": range(11),
            }
        )
        balanced = _balanced_per_subject(frame)
        counts = balanced.groupby(["subject", "label"]).size().unstack()
        self.assertTrue((counts.stable == counts.high_load).all())


if __name__ == "__main__":
    unittest.main()
