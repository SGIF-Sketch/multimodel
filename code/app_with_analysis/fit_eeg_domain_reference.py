"""Fit robust EEG feature reference ranges from public training features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from eeg_attention_features import MODEL_FEATURE_NAMES
from train_eeg_attention_fusion import augment_eeg_features, make_labels, read_feature_tables


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "attention" / "current" / "eeg_domain_reference.json"
DEFAULT_STANDARDIZED_DIRS = [
    PROJECT_ROOT / "data" / "public_eeg_training" / "eegmat",
    PROJECT_ROOT / "data" / "public_eeg_training" / "stew",
]
EPS = 1e-9


def load_public_training(standardized_dirs: Iterable[Path]) -> pd.DataFrame:
    frames = []
    for path in standardized_dirs:
        frame = read_feature_tables(path, path.name)
        if frame.empty:
            continue
        frame["attention_level"] = make_labels(frame)
        frames.append(frame)
    if not frames:
        raise RuntimeError("No public standardized EEG features found.")
    return augment_eeg_features(pd.concat(frames, ignore_index=True, sort=False))


def compute_scores(frame: pd.DataFrame, reference: Dict[str, object]) -> np.ndarray:
    scores: List[np.ndarray] = []
    features = reference["features"]
    for name in MODEL_FEATURE_NAMES:
        stats = features[name]
        values = np.log1p(pd.to_numeric(frame[name], errors="coerce").fillna(0.0).clip(lower=0.0))
        scores.append(np.abs((values.to_numpy() - float(stats["median_log1p"])) / float(stats["scale_log1p"])))
    return np.mean(np.vstack(scores), axis=0)


def fit_reference(frame: pd.DataFrame) -> Dict[str, object]:
    features: Dict[str, Dict[str, float]] = {}
    for name in MODEL_FEATURE_NAMES:
        values = np.log1p(pd.to_numeric(frame[name], errors="coerce").dropna().clip(lower=0.0))
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = max(float(q75 - q25) / 1.349, 1.4826 * mad, EPS)
        features[name] = {
            "median_log1p": median,
            "scale_log1p": float(scale),
            "q25_log1p": float(q25),
            "q75_log1p": float(q75),
        }

    reference = {
        "version": 1,
        "feature_transform": "log1p",
        "score": "mean_abs_robust_z",
        "feature_names": MODEL_FEATURE_NAMES,
        "features": features,
    }
    scores = compute_scores(frame, reference)
    reference["thresholds"] = {
        "normal_max": float(np.quantile(scores, 0.95)),
        "severe_min": float(np.quantile(scores, 0.99)),
    }
    reference["training_score_summary"] = {
        "samples": int(len(scores)),
        "mean": float(np.mean(scores)),
        "p50": float(np.quantile(scores, 0.50)),
        "p90": float(np.quantile(scores, 0.90)),
        "p95": float(np.quantile(scores, 0.95)),
        "p99": float(np.quantile(scores, 0.99)),
        "max": float(np.max(scores)),
    }
    return reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standardized-dir", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dirs = args.standardized_dir or DEFAULT_STANDARDIZED_DIRS
    frame = load_public_training(dirs)
    reference = fit_reference(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), **reference["training_score_summary"]}, indent=2))


if __name__ == "__main__":
    main()
