"""Deterministic tests for the CL-Drive recovery training path."""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train_cldrive_recovery import _balanced_per_subject, _read_eda  # noqa: E402


class CLDriveRecoveryTests(unittest.TestCase):
    def test_eda_reader_selects_populated_conductance_channel(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "eda.csv"
            pd.DataFrame(
                {
                    "Timestamp": [0.0, 1.0, 2.0],
                    "GSR Conductance CAL": [np.nan, np.nan, 1.0],
                    "GSR Conductance CAL.1": [2.0, 2.5, 3.0],
                }
            ).to_csv(path, index=False)
            frame = _read_eda(path)
            self.assertEqual(
                frame["GSR Conductance CAL"].tolist(), [2.0, 2.5, 3.0]
            )

    def test_balancing_samples_each_subject_independently(self) -> None:
        frame = pd.DataFrame(
            {
                "subject": ["a"] * 7 + ["b"] * 6,
                "label": ["stable"] * 2 + ["insufficient"] * 5
                + ["stable"] * 4 + ["insufficient"] * 2,
                "level": [1] * 13,
                "offset_seconds": range(13),
            }
        )
        balanced = _balanced_per_subject(frame)
        counts = balanced.groupby(["subject", "label"]).size().unstack()
        self.assertTrue((counts.stable == counts.insufficient).all())


if __name__ == "__main__":
    unittest.main()
