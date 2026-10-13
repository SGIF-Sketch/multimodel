"""Integrity checks for the runtime scene-model release."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import joblib


ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT / "models" / "scenes"
SCENES = {
    "driving_simulation",
    "smart_classroom",
    "office_state",
    "rest_recovery",
}
PROHIBITED_FEATURE_PARTS = ("pupil", "hrv", "spo2", "precise_gaze", "gender")


class ExportedSceneModelTests(unittest.TestCase):
    def test_every_scene_has_a_validated_three_device_variant(self) -> None:
        found = set()
        for manifest_path in MODEL_ROOT.glob("*/current/manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            scene_id = str(manifest["scene_id"])
            passed_three_device = [
                variant
                for variant in manifest.get("variants", [])
                if variant.get("validation", {}).get("status") == "passed"
                and set(variant.get("modalities", [])) == {"eeg", "eye", "wrist"}
            ]
            if passed_three_device:
                found.add(scene_id)
        self.assertEqual(found, SCENES)

    def test_exported_artifacts_are_complete_and_within_gates(self) -> None:
        for manifest_path in MODEL_ROOT.glob("*/current/manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for variant in manifest.get("variants", []):
                validation = variant.get("validation", {})
                if validation.get("status") != "passed":
                    continue
                with self.subTest(scene=manifest["scene_id"], variant=variant["variant_id"]):
                    model_path = (manifest_path.parent / variant["model_path"]).resolve()
                    version_dir = model_path.parent
                    for name in (
                        "model.joblib",
                        "metrics.json",
                        "feature_names.json",
                        "feature_importance.csv",
                        "model_card.json",
                    ):
                        self.assertTrue((version_dir / name).is_file(), name)

                    metrics = json.loads((version_dir / "metrics.json").read_text(encoding="utf-8"))
                    selected = metrics["candidates"][metrics["selected_model"]]
                    self.assertEqual(metrics["status"], "passed")
                    self.assertTrue(metrics["no_subject_overlap"])
                    self.assertGreaterEqual(selected["macro_f1"], metrics["gate"]["macro_f1"])
                    self.assertGreaterEqual(selected["roc_auc"], metrics["gate"]["roc_auc"])
                    self.assertLessEqual(selected["ece"], metrics["gate"]["ece"])
                    self.assertGreaterEqual(
                        selected["macro_f1"] - selected["majority_macro_f1"],
                        metrics["gate"].get("majority_margin", 0.0) - 1e-9,
                    )
                    self.assertLess(selected["inference_ms_per_sample"], 100.0)

                    feature_names = list(variant["feature_names"])
                    self.assertEqual(feature_names, metrics["feature_names"])
                    self.assertEqual(len(feature_names), len(set(feature_names)))
                    for name in feature_names:
                        lowered = name.lower()
                        self.assertFalse(any(part in lowered for part in PROHIBITED_FEATURE_PARTS))

                    model = joblib.load(model_path)
                    self.assertTrue(hasattr(model, "predict_proba"))


if __name__ == "__main__":
    unittest.main()
