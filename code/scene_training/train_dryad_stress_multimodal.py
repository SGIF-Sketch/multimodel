"""Train office-load and recovery-readiness EEG+heart models from Dryad."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_scene_features import EEG_SCENE_FEATURES
from training_common import Gate, train_select_export


HEART = ["hr_median", "hr_delta_baseline"]


def _source() -> dict[str, object]:
    return {
        "dataset": "ECG and EEG stress features (Dryad)",
        "doi": "10.5061/dryad.kd51c5bbf",
        "url": "https://datadryad.org/dataset/doi:10.5061/dryad.kd51c5bbf",
        "license": "CC0 1.0",
        "participants": 40,
        "conditions": {"EO": "eyes-open rest", "AC1": "low-stress arithmetic", "AC2": "high-stress arithmetic"},
        "synchronized_modalities": ["EEG band power", "ECG-derived mean heart rate"],
        "deployment_mapping": {
            "EEG electrodes": "Fp1, Fp2, P3, P4 aggregate mapped to live four-channel aggregate",
            "ECG mean HR": "wrist window median HR",
        },
        "deployment_features_excluded": ["HRV", "gender", "ECG frequency-domain features"],
        "known_domain_gap": "source gamma is 30-60 Hz and source HR is phase mean; live gamma is capped at 45/50 Hz and HR is a window median",
    }


def _train_variant(
    frame: pd.DataFrame,
    *,
    scene_id: str,
    artifact: str,
    variant_id: str,
    features: list[str],
    label: str,
    gate: Gate,
    window_seconds: int,
    class_score_map: dict[str, float],
    output: Path,
    semantics: str,
) -> dict[str, object]:
    return train_select_export(
        frame,
        features,
        label,
        "subject",
        gate,
        output / scene_id / artifact,
        {
            "scene_id": scene_id,
            "variant_id": variant_id,
            "window_seconds": window_seconds,
            "stride_seconds_training": "one published phase-level observation",
            "class_score_map": class_score_map,
            "source": _source(),
            "label_semantics": semantics,
        },
    )


def train(cache: Path, output: Path) -> dict[str, object]:
    frame = pd.read_csv(cache, dtype={"subject": str})
    if len(frame) != 120 or frame["subject"].nunique() != 40:
        raise RuntimeError("Dryad cache must contain three synchronized phases for 40 participants")

    office = frame.copy()
    office["office_label"] = office["phase"].map(
        {"EO": "stable", "AC1": "activated", "AC2": "high_load"}
    )
    recovery = frame.copy()
    recovery["recovery_label"] = np.where(
        recovery["phase"].eq("EO"), "stable", "insufficient"
    )

    results: dict[str, object] = {}
    office_variants = {
        "dryad-eeg-wrist-v1": ("eeg_wrist_dryad", EEG_SCENE_FEATURES + HEART),
        "dryad-eeg-v1": ("eeg_dryad", EEG_SCENE_FEATURES),
        "dryad-wrist-v1": ("wrist_dryad", HEART),
    }
    for artifact, (variant_id, features) in office_variants.items():
        result = _train_variant(
            office,
            scene_id="office_state",
            artifact=artifact,
            variant_id=variant_id,
            features=features,
            label="office_label",
            gate=Gate(macro_f1=0.60, roc_auc=0.70, ece=0.15, majority_margin=0.10),
            window_seconds=20,
            class_score_map={"stable": 20.0, "activated": 60.0, "high_load": 90.0},
            output=output,
            semantics="EO=stable, AC1=activated, AC2=high_load",
        )
        results[f"office_state/{artifact}"] = result
        print("office_state", artifact, result["status"], result["selected_model"])

    recovery_variants = {
        "dryad-eeg-wrist-v1": ("eeg_wrist_dryad", EEG_SCENE_FEATURES + HEART),
        "dryad-eeg-v1": ("eeg_dryad", EEG_SCENE_FEATURES),
        "dryad-wrist-v1": ("wrist_dryad", HEART),
    }
    for artifact, (variant_id, features) in recovery_variants.items():
        result = _train_variant(
            recovery,
            scene_id="rest_recovery",
            artifact=artifact,
            variant_id=variant_id,
            features=features,
            label="recovery_label",
            gate=Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
            window_seconds=30,
            class_score_map={"insufficient": 0.0, "stable": 100.0},
            output=output,
            semantics="EO=stable readiness; AC1/AC2=insufficient recovery readiness. This is not a longitudinal recovery-stage label.",
        )
        results[f"rest_recovery/{artifact}"] = result
        print("rest_recovery", artifact, result["status"], result["selected_model"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/public_scene_training/cache/dryad_stress_multimodal_features.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/public_scene_training/artifacts")
    )
    args = parser.parse_args()
    train(args.cache, args.output)


if __name__ == "__main__":
    main()
