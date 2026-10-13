"""Train EEG-aware attention models with grouped evaluation and ablations.

Default input uses the project-local EEG feature tables under data/eeg_features.
Public datasets can be added by first converting them to standardized CSV files
with the same feature names and an attention_level or concentration label.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from eeg_attention_features import DERIVED_FEATURE_NAMES, MODEL_BAND_ORDER, MODEL_FEATURE_NAMES


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
DEFAULT_MULTIMODAL_DIR = PROJECT_ROOT / "data" / "multimodal_features"
DEFAULT_EEG_DIR = PROJECT_ROOT / "data" / "eeg_features"
DEFAULT_STANDARDIZED_DIR = PROJECT_ROOT / "data" / "public_eeg_training"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "models" / "attention"

MULTIMODAL_FEATURE_NAMES = [
    "gsr",
    "hr",
    "blink_freq",
    "stability",
    "closed_ratio",
    "eye_closed",
    "gaze_x",
    "gaze_y",
    "stress_level",
    "engagement",
]
APP_FEATURE_NAMES = MODEL_FEATURE_NAMES + MULTIMODAL_FEATURE_NAMES
EEG_INDEX_FEATURE_NAMES = MODEL_FEATURE_NAMES + [
    "eeg_delta_mean",
    "eeg_theta_mean",
    "eeg_alpha_mean",
    "eeg_beta_mean",
    "eeg_gamma_mean",
    "eeg_beta_alpha_ratio",
    "eeg_beta_theta_ratio",
    "eeg_theta_beta_ratio",
    "eeg_theta_alpha_ratio",
    "eeg_engagement_index",
    "eeg_focus_index",
    "eeg_fatigue_index",
    "eeg_workload_index",
    "eeg_quality_score",
]
FEATURE_SET_MAP = {
    "eeg_multimodal": APP_FEATURE_NAMES,
    "eeg_indices": EEG_INDEX_FEATURE_NAMES,
    "no_eeg": MULTIMODAL_FEATURE_NAMES,
    "eeg_only": MODEL_FEATURE_NAMES,
}

EPS = 1e-9


def read_feature_tables(input_dir: Path, source_name: str) -> pd.DataFrame:
    rows = []
    if not input_dir.exists():
        return pd.DataFrame()
    for csv_path in sorted(input_dir.glob("*.csv")):
        frame = pd.read_csv(csv_path)
        if "source_dataset" not in frame.columns:
            frame["source_dataset"] = source_name
        frame["source_file"] = csv_path.name
        if "group_id" not in frame.columns:
            frame["group_id"] = f"{source_name}:{csv_path.stem}"
        frame["group_id"] = frame["group_id"].astype(str).map(lambda value: f"{source_name}:{value}")
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def load_training_data(
    eeg_dir: Path,
    multimodal_dir: Path,
    standardized_dirs: Iterable[Path] | None,
    include_local_eeg: bool,
    include_synthetic_multimodal: bool,
) -> pd.DataFrame:
    frames = []
    if include_local_eeg:
        local_eeg = read_feature_tables(eeg_dir, "local_eeg_features")
        if not local_eeg.empty:
            frames.append(local_eeg)

    if include_synthetic_multimodal:
        local_multimodal = read_feature_tables(multimodal_dir, "local_synthetic_multimodal")
        if not local_multimodal.empty:
            frames.append(local_multimodal)

    for standardized_dir in standardized_dirs or []:
        if standardized_dir and standardized_dir.exists():
            public_frames = read_feature_tables(standardized_dir, standardized_dir.name)
            if not public_frames.empty:
                frames.append(public_frames)

    if not frames:
        raise RuntimeError("No training CSV files found.")
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["attention_level"] = make_labels(combined)
    return augment_eeg_features(combined)


def make_labels(frame: pd.DataFrame) -> pd.Series:
    if "attention_level" in frame.columns:
        labels = pd.to_numeric(frame["attention_level"], errors="coerce")
        return labels.round().clip(0, 2).astype("Int64")
    if "concentration" in frame.columns:
        concentration = pd.to_numeric(frame["concentration"], errors="coerce")
        return pd.cut(
            concentration,
            bins=[-np.inf, 0.4, 0.7, np.inf],
            labels=[0, 1, 2],
        ).astype("Int64")
    raise RuntimeError("Training data needs attention_level or concentration.")


def augment_eeg_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill EEG derived columns that are available during live inference."""

    augmented = frame.copy()
    for band in MODEL_BAND_ORDER:
        channel_names = [f"{band}{channel_idx}" for channel_idx in range(4)]
        if all(name in augmented.columns for name in channel_names):
            augmented[f"eeg_{band}_mean"] = augmented[channel_names].apply(
                pd.to_numeric,
                errors="coerce",
            ).mean(axis=1)

    alpha = pd.to_numeric(augmented.get("eeg_alpha_mean", 0.0), errors="coerce")
    beta = pd.to_numeric(augmented.get("eeg_beta_mean", 0.0), errors="coerce")
    theta = pd.to_numeric(augmented.get("eeg_theta_mean", 0.0), errors="coerce")

    augmented["eeg_beta_alpha_ratio"] = beta / (alpha + EPS)
    augmented["eeg_beta_theta_ratio"] = beta / (theta + EPS)
    augmented["eeg_theta_beta_ratio"] = theta / (beta + EPS)
    augmented["eeg_theta_alpha_ratio"] = theta / (alpha + EPS)
    if "eeg_engagement_index" not in augmented.columns:
        augmented["eeg_engagement_index"] = beta / (alpha + theta + EPS)
    augmented["eeg_focus_index"] = (2.0 * beta) / (alpha + theta + EPS)
    if "eeg_fatigue_index" not in augmented.columns:
        augmented["eeg_fatigue_index"] = theta / (beta + EPS)
    if "eeg_workload_index" not in augmented.columns:
        augmented["eeg_workload_index"] = 0.0
    if "eeg_quality_score" not in augmented.columns:
        augmented["eeg_quality_score"] = 1.0

    for name in DERIVED_FEATURE_NAMES:
        if name not in augmented.columns:
            augmented[name] = 0.0
    return augmented


def clean_for_features(frame: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    required = ["attention_level", "group_id"] + feature_names
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")
    clean = frame[required + ["source_dataset", "source_file"]].copy()
    for name in feature_names:
        clean[name] = pd.to_numeric(clean[name], errors="coerce")
    clean = clean.dropna(subset=["attention_level"] + feature_names)
    clean["attention_level"] = clean["attention_level"].astype(int)
    return clean


def split_grouped(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    y = frame["attention_level"].to_numpy()
    groups = frame["group_id"].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    if unique_groups.size >= 3 and min(np.bincount(pd.factorize(groups)[0])) > 0:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        return next(splitter.split(frame, y, groups))
    return train_test_split(
        np.arange(len(frame)),
        test_size=0.2,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None,
    )


def build_model() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=320,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1,
    )


def evaluate_feature_set(frame: pd.DataFrame, feature_names: List[str]) -> Dict[str, object]:
    clean = clean_for_features(frame, feature_names)
    if clean["attention_level"].nunique() < 2:
        raise RuntimeError("Need at least two attention classes after cleaning.")

    train_idx, test_idx = split_grouped(clean)
    train = clean.iloc[train_idx]
    test = clean.iloc[test_idx]
    model = build_model()
    model.fit(train[feature_names], train["attention_level"])
    pred = model.predict(test[feature_names])

    return {
        "samples": int(len(clean)),
        "train_samples": int(len(train)),
        "test_samples": int(len(test)),
        "groups": int(clean["group_id"].nunique()),
        "class_counts": {
            str(key): int(value)
            for key, value in clean["attention_level"].value_counts().sort_index().items()
        },
        "accuracy": float(accuracy_score(test["attention_level"], pred)),
        "macro_f1": float(f1_score(test["attention_level"], pred, average="macro")),
        "classification_report": classification_report(
            test["attention_level"],
            pred,
            labels=[0, 1, 2],
            output_dict=True,
            zero_division=0,
        ),
        "feature_importance": [
            {"feature": name, "importance": float(value)}
            for name, value in sorted(
                zip(feature_names, model.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        ],
    }


def train_final_model(frame: pd.DataFrame, feature_names: List[str], output_dir: Path) -> None:
    clean = clean_for_features(frame, feature_names)
    model = build_model()
    model.fit(clean[feature_names], clean["attention_level"])
    joblib.dump(model, output_dir / "attention_model.joblib", compress=3)
    joblib.dump(feature_names, output_dir / "feature_names.joblib", compress=3)
    pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False).to_csv(
        output_dir / "feature_importance.csv", index=False
    )


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def copy_to_runtime(output_dir: Path) -> None:
    current_dir = DEFAULT_OUTPUT_ROOT / "current"
    current_dir.mkdir(parents=True, exist_ok=True)
    for name in ["attention_model.joblib", "feature_names.joblib", "feature_importance.csv", "metrics.json"]:
        shutil.copy2(output_dir / name, current_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EEG-aware attention fusion models.")
    parser.add_argument("--eeg-dir", type=Path, default=DEFAULT_EEG_DIR)
    parser.add_argument("--multimodal-dir", type=Path, default=DEFAULT_MULTIMODAL_DIR)
    parser.add_argument("--standardized-dir", type=Path, default=DEFAULT_STANDARDIZED_DIR)
    parser.add_argument(
        "--extra-standardized-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional public standardized feature directory. Can be passed multiple times.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--include-local-eeg",
        action="store_true",
        help="Also read data/eeg_features. Off by default to avoid using project-local datasets.",
    )
    parser.add_argument(
        "--include-synthetic-multimodal",
        action="store_true",
        help="Also read data/multimodal_features. These rows include generated non-EEG features.",
    )
    parser.add_argument(
        "--final-feature-set",
        default="eeg_only",
        choices=sorted(FEATURE_SET_MAP),
        help="Feature set used by the installed/final model.",
    )
    parser.add_argument("--install", action="store_true", help="Copy the trained model into models/attention/current.")
    args = parser.parse_args()

    run_name = args.run_name or time.strftime("eeg_attention_%Y%m%d_%H%M%S")
    output_dir = args.output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_training_data(
        args.eeg_dir,
        args.multimodal_dir,
        [args.standardized_dir] + list(args.extra_standardized_dir),
        args.include_local_eeg,
        args.include_synthetic_multimodal,
    )

    metrics: Dict[str, object] = {
        "run_name": run_name,
        "final_feature_set": args.final_feature_set,
        "final_features": FEATURE_SET_MAP[args.final_feature_set],
        "input_rows": int(len(frame)),
        "sources": sorted(str(value) for value in frame["source_dataset"].dropna().unique()),
        "feature_sets": {},
    }
    for name, features in FEATURE_SET_MAP.items():
        try:
            metrics["feature_sets"][name] = evaluate_feature_set(frame, features)
        except Exception as exc:
            metrics["feature_sets"][name] = {"skipped": True, "reason": str(exc)}

    train_final_model(frame, FEATURE_SET_MAP[args.final_feature_set], output_dir)
    write_json(output_dir / "metrics.json", metrics)

    print(f"[OK] Saved model run: {output_dir}")
    for name, result in metrics["feature_sets"].items():
        if result.get("skipped"):
            print(f"{name:16s} skipped: {result['reason']}")
            continue
        print(
            f"{name:16s} accuracy={result['accuracy']:.3f} "
            f"macro_f1={result['macro_f1']:.3f} samples={result['samples']}"
        )

    if args.install:
        copy_to_runtime(output_dir)
        print("[OK] Installed model into live app directory and models/attention/current")


if __name__ == "__main__":
    main()
