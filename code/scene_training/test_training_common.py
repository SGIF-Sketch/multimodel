from __future__ import annotations

import numpy as np
import pandas as pd
import unittest

from training_common import (
    _base_estimators,
    evaluate_candidate,
    expected_calibration_error,
)


class TrainingCommonTests(unittest.TestCase):
    def test_expected_calibration_error_is_zero_for_perfect_predictions(self):
        y = np.array(["a", "b", "a", "b"])
        probabilities = np.array(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
        )
        self.assertEqual(
            expected_calibration_error(y, probabilities, np.array(["a", "b"])),
            0.0,
        )

    def test_outer_validation_keeps_subjects_in_one_fold(self):
        rng = np.random.default_rng(20260713)
        groups = np.repeat([f"p{value:02d}" for value in range(12)], 20)
        y = np.tile(np.repeat(["low", "high"], 10), 12)
        X = pd.DataFrame(
            {
                "signal": (y == "high").astype(float)
                + rng.normal(0, 0.1, len(y)),
                "noise": rng.normal(size=len(y)),
            }
        )
        metrics, _, fold_ids = evaluate_candidate(
            _base_estimators()["logistic_regression"], X, y, groups
        )
        self.assertGreater(metrics["macro_f1"], 0.9)
        for subject in np.unique(groups):
            self.assertEqual(len(np.unique(fold_ids[groups == subject])), 1)


if __name__ == "__main__":
    unittest.main()
