"""Small behavioral tests for tabular import, leakage prevention and prediction."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml_workbench.data_io import profile_frame, read_table
from ml_workbench.engine import predict_bundle, train_models


class WorkbenchEngineTests(unittest.TestCase):
    def frame(self, count=60):
        return pd.DataFrame({"subject_id": [f"P{i // 6}" for i in range(count)],
                             "time": np.arange(count), "heart": np.arange(count, dtype=float),
                             "region": ["左" if i % 2 else "右" for i in range(count)],
                             "label": ["投入" if i % 2 else "分散" for i in range(count)]})

    def config(self, **changes):
        config = {"task": "classification", "target": "label", "features": ["heart", "region"],
                  "algorithms": ["logistic_regression", "extra_trees"], "split": "random", "seed": 4,
                  "deduplicate": False, "params": {"n_estimators": 10, "max_depth": 3, "k": 5}}
        config.update(changes)
        return config

    def bundle(self, experiment, algorithm):
        return {key: experiment[key] for key in ("task", "target", "features", "feature_schema")} | {
            "pipeline": experiment["results"][algorithm]["pipeline"], "algorithm": algorithm}

    def test_csv_encodings_headers_and_profile_json(self):
        for encoding in ("utf-8-sig", "gb18030"):
            frame = read_table("心率,标签\n68,投入\n75,分散\n".encode(encoding), "数据.csv")
            self.assertEqual(frame.columns.tolist(), ["心率", "标签"])
            profile = profile_frame(frame)
            json.dumps(profile, allow_nan=False, ensure_ascii=False)
            self.assertEqual(profile["suggested_features"], ["心率"])
        for content in (b"a,a\n1,2", b"a,\n1,2"):
            with self.assertRaises(ValueError):
                read_table(content, "data.csv")

    def test_xlsx_import(self):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            self.skipTest("openpyxl not installed")
        buffer = io.BytesIO()
        pd.DataFrame({"x": [1, 2], "label": ["A", "B"]}).to_excel(buffer, index=False)
        self.assertEqual(read_table(buffer.getvalue(), "test.xlsx").shape, (2, 2))

    def test_all_selected_models_retained_and_same_split(self):
        experiment = train_models(self.frame(), self.config())
        self.assertEqual(set(experiment["results"]), {"logistic_regression", "extra_trees"})
        self.assertEqual(experiment["failures"], {})
        self.assertFalse(set(experiment["train_indices"]) & set(experiment["test_indices"]))
        self.assertEqual(len(experiment["train_indices"]) + len(experiment["test_indices"]), 60)
        for result in experiment["results"].values():
            self.assertIn("f1_macro", result["test_metrics"])
            self.assertEqual(len(result["confusion_matrix"]), 2)

    def test_numeric_imputation_and_scaler_fit_train_only(self):
        frame = self.frame()
        frame.loc[4, "heart"] = np.nan
        experiment = train_models(frame, self.config())
        training = frame.iloc[experiment["train_indices"]]["heart"]
        expected_median = training.median()
        expected_mean = training.fillna(expected_median).mean()
        for result in experiment["results"].values():
            numeric = result["pipeline"].named_steps["preprocess"].named_transformers_["numeric"]
            self.assertAlmostEqual(numeric.named_steps["imputer"].statistics_[0], expected_median)
            self.assertAlmostEqual(numeric.named_steps["scaler"].mean_[0], expected_mean)

    def test_group_and_time_do_not_leak(self):
        frame = self.frame()
        group = train_models(frame, self.config(split="group", split_column="subject_id"))
        train_subjects = set(frame.iloc[group["train_indices"]]["subject_id"])
        test_subjects = set(frame.iloc[group["test_indices"]]["subject_id"])
        self.assertFalse(train_subjects & test_subjects)
        frame["time"] = np.arange(60) // 3
        time_split = train_models(frame, self.config(split="time", split_column="time"))
        train_times = frame.iloc[time_split["train_indices"]]["time"]
        test_times = frame.iloc[time_split["test_indices"]]["time"]
        self.assertLess(train_times.max(), test_times.min())
        frame["time"] = pd.date_range("2026-10-01", periods=60, freq="min").astype(str)
        date_split = train_models(frame, self.config(split="time", split_column="time"))
        self.assertLess(frame.iloc[date_split["train_indices"]]["time"].max(), frame.iloc[date_split["test_indices"]]["time"].min())

    def test_encoder_does_not_learn_test_categories(self):
        frame = self.frame()
        frame.loc[48:, "region"] = "测试专有类别"
        experiment = train_models(frame, self.config(split="time", split_column="time"))
        for result in experiment["results"].values():
            encoder = result["pipeline"].named_steps["preprocess"].named_transformers_["categorical"].named_steps["encoder"]
            self.assertNotIn("测试专有类别", encoder.categories_[0])

    def test_knn_failure_does_not_remove_other_model(self):
        config = self.config(algorithms=["knn", "extra_trees"], params={"k": 100, "n_estimators": 10})
        experiment = train_models(self.frame(), config)
        self.assertIn("knn", experiment["failures"])
        self.assertIn("extra_trees", experiment["results"])

    def test_prediction_schema_unknown_category_and_collision(self):
        experiment = train_models(self.frame(), self.config())
        bundle = self.bundle(experiment, "extra_trees")
        input_rows = pd.DataFrame({"heart": ["72", None], "region": ["未知新区域", None], "wb_prediction": ["原值", "原值"]})
        output = predict_bundle(bundle, input_rows)
        self.assertEqual(output["wb_prediction"].tolist(), ["原值", "原值"])
        self.assertIn("wb_prediction_2", output.columns)
        probabilities = output.filter(regex="^wb_probability_").to_numpy()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        with self.assertRaisesRegex(ValueError, "缺少"):
            predict_bundle(bundle, pd.DataFrame({"heart": [72]}))
        with self.assertRaisesRegex(ValueError, "数字"):
            predict_bundle(bundle, pd.DataFrame({"heart": ["72 bpm"], "region": ["左"]}))
        with self.assertRaisesRegex(ValueError, "无穷"):
            predict_bundle(bundle, pd.DataFrame({"heart": [np.inf], "region": ["左"]}))

    def test_regression_and_invalid_config(self):
        frame = self.frame()
        frame["target"] = 2 * frame["heart"] + 1
        experiment = train_models(frame, self.config(task="regression", target="target", algorithms=["linear_regression", "random_forest"]))
        self.assertEqual(len(experiment["results"]), 2)
        self.assertLess(experiment["results"]["linear_regression"]["test_metrics"]["mae"], 1e-8)
        output = predict_bundle(self.bundle(experiment, "linear_regression"), pd.DataFrame({"heart": [30], "region": ["左"]}))
        self.assertAlmostEqual(output["wb_prediction"].iloc[0], 61)
        with self.assertRaisesRegex(ValueError, "不能"):
            train_models(frame, self.config(features=["heart", "label"]))
        with self.assertRaisesRegex(ValueError, "不能"):
            train_models(frame, self.config(features=["heart", "subject_id"], split="group", split_column="subject_id"))


if __name__ == "__main__":
    unittest.main()
