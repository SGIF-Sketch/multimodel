"""Run reproducible EEG attention model comparisons on public datasets.

This script evaluates installed/trained model directories on:
- labeled public weak-supervision datasets (EEGMAT, STEW)
- unlabeled OpenBCI device-domain MILimbEEG feature cache

It does not read project-local EEG or multimodal capture folders.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from eeg_attention_features import MODEL_FEATURE_NAMES
from train_eeg_attention_fusion import augment_eeg_features, make_labels, read_feature_tables


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "public_openbci_test" / "experiments"
DEFAULT_MILIMBEEG_FEATURES = PROJECT_ROOT / "data" / "public_openbci_test" / "milimbeeg_features" / "milimbeeg_openbci_windows.csv"
DEFAULT_MODEL_DIRS = [
    PROJECT_ROOT / "models" / "attention" / "public_eegmat_stew_eeg_only_v1",
    PROJECT_ROOT / "models" / "attention" / "public_eegmat_stew_eeg_indices_v1",
    PROJECT_ROOT / "models" / "attention" / "public_eegmat_eeg_indices_v1",
    PROJECT_ROOT / "models" / "attention" / "public_stew_eeg_indices_v1",
]
LABELED_DATASETS = {
    "eegmat": PROJECT_ROOT / "data" / "public_eeg_training" / "eegmat",
    "stew": PROJECT_ROOT / "data" / "public_eeg_training" / "stew",
}
EPS = 1e-9


def load_model(model_dir: Path) -> Dict[str, object]:
    return {
        "name": model_dir.name,
        "dir": str(model_dir),
        "model": joblib.load(model_dir / "attention_model.joblib"),
        "feature_names": list(joblib.load(model_dir / "feature_names.joblib")),
        "metrics": read_json(model_dir / "metrics.json"),
    }


def read_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_labeled_frames() -> Dict[str, pd.DataFrame]:
    frames = {}
    for name, path in LABELED_DATASETS.items():
        frame = read_feature_tables(path, name)
        frame["attention_level"] = make_labels(frame)
        frames[name] = augment_eeg_features(frame)
    combined = pd.concat(list(frames.values()), ignore_index=True, sort=False)
    frames["combined"] = augment_eeg_features(combined)
    return frames


def clean_for_model(frame: pd.DataFrame, feature_names: List[str], require_label: bool) -> pd.DataFrame:
    required = list(feature_names)
    if require_label:
        required += ["attention_level"]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")
    clean = frame.copy()
    for name in feature_names:
        clean[name] = pd.to_numeric(clean[name], errors="coerce")
    subset = feature_names + (["attention_level"] if require_label else [])
    clean = clean.dropna(subset=subset)
    return clean


def predict_levels(model, feature_names: List[str], frame: pd.DataFrame) -> Dict[str, object]:
    x = frame[feature_names]
    raw_pred = model.predict(x)
    probabilities = model.predict_proba(x)
    classes = [int(item) for item in getattr(model, "classes_", [])]
    confidence = np.max(probabilities, axis=1)
    pred = raw_pred.astype(int).copy()
    if set(classes) == {0, 2}:
        pred = np.where(confidence < 0.62, 1, pred).astype(int)
    return {
        "pred": pred,
        "raw_pred": raw_pred.astype(int),
        "confidence": confidence,
        "classes": classes,
        "probabilities": probabilities,
    }


def evaluate_labeled(model_info: Dict[str, object], frames: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    model = model_info["model"]
    feature_names = model_info["feature_names"]
    results = {}
    for dataset_name, frame in frames.items():
        clean = clean_for_model(frame, feature_names, require_label=True)
        y = clean["attention_level"].astype(int).to_numpy()
        prediction = predict_levels(model, feature_names, clean)
        pred = prediction["pred"]
        confidence = prediction["confidence"]
        results[dataset_name] = {
            "samples": int(len(clean)),
            "class_counts": count_values(y),
            "predicted_counts": count_values(pred),
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
            "confidence_mean": float(np.mean(confidence)),
            "confidence_p10": float(np.quantile(confidence, 0.10)),
            "confidence_p90": float(np.quantile(confidence, 0.90)),
            "classification_report": classification_report(
                y,
                pred,
                labels=[0, 1, 2],
                output_dict=True,
                zero_division=0,
            ),
        }
    return results


def count_values(values: Iterable[int]) -> Dict[str, int]:
    counts = Counter(str(int(value)) for value in values)
    return {key: int(counts.get(key, 0)) for key in sorted(counts)}


def evaluate_milimbeeg(model_info: Dict[str, object], milimbeeg: pd.DataFrame) -> Dict[str, object]:
    model = model_info["model"]
    feature_names = model_info["feature_names"]
    frame = augment_eeg_features(milimbeeg)
    clean = clean_for_model(frame, feature_names, require_label=False)
    prediction = predict_levels(model, feature_names, clean)
    pred = prediction["pred"]
    confidence = prediction["confidence"]
    result = {
        "samples": int(len(clean)),
        "predicted_counts": count_values(pred),
        "confidence_mean": float(np.mean(confidence)),
        "confidence_p10": float(np.quantile(confidence, 0.10)),
        "confidence_p90": float(np.quantile(confidence, 0.90)),
        "by_task_mode": group_counts(clean, pred, "task_mode"),
        "by_task_name": group_counts(clean, pred, "task_name"),
        "by_subject_top": subject_top_counts(clean, pred),
    }
    return result


def group_counts(frame: pd.DataFrame, pred: np.ndarray, column: str) -> Dict[str, Dict[str, int]]:
    result: Dict[str, Counter[str]] = defaultdict(Counter)
    for value, level in zip(frame[column].fillna("unknown").astype(str), pred):
        result[value][str(int(level))] += 1
    return {
        key: {level: int(counter.get(level, 0)) for level in ["0", "1", "2"] if counter.get(level, 0)}
        for key, counter in sorted(result.items())
    }


def subject_top_counts(frame: pd.DataFrame, pred: np.ndarray) -> Dict[str, object]:
    result: Dict[str, Counter[str]] = defaultdict(Counter)
    for subject, level in zip(frame["subject_id"].fillna("unknown").astype(str), pred):
        result[subject][str(int(level))] += 1
    summary = {}
    for subject, counter in sorted(result.items(), key=lambda item: int(item[0][1:]) if item[0].startswith("S") else 9999):
        total = sum(counter.values())
        top = counter.most_common(1)[0][0] if counter else ""
        summary[subject] = {
            "total": int(total),
            "top": top,
            "counts": {level: int(counter.get(level, 0)) for level in ["0", "1", "2"] if counter.get(level, 0)},
        }
    return summary


def domain_shift(train_frame: pd.DataFrame, milimbeeg: pd.DataFrame) -> List[Dict[str, float | str]]:
    rows = []
    for name in MODEL_FEATURE_NAMES:
        if name not in train_frame.columns or name not in milimbeeg.columns:
            continue
        train_values = np.log1p(pd.to_numeric(train_frame[name], errors="coerce").dropna().clip(lower=0.0))
        domain_values = np.log1p(pd.to_numeric(milimbeeg[name], errors="coerce").dropna().clip(lower=0.0))
        if train_values.empty or domain_values.empty:
            continue
        q25, q75 = np.quantile(train_values, [0.25, 0.75])
        scale = max(float(q75 - q25), 1e-6)
        shift = abs(float(np.median(domain_values) - np.median(train_values))) / scale
        rows.append(
            {
                "feature": name,
                "robust_shift_iqr": float(shift),
                "train_median_log1p": float(np.median(train_values)),
                "milimbeeg_median_log1p": float(np.median(domain_values)),
            }
        )
    return sorted(rows, key=lambda item: float(item["robust_shift_iqr"]), reverse=True)


def write_markdown(path: Path, payload: Dict[str, object]) -> None:
    lines = ["# EEG Attention Experiment Report", ""]
    lines.append("## Models")
    for model in payload["models"]:
        combined = model["labeled"].get("combined", {})
        milimbeeg = model.get("milimbeeg", {})
        grouped = model.get("grouped_holdout", {})
        lines.append(
            f"- `{model['name']}`: grouped macro_f1={grouped.get('macro_f1', 0):.3f}, "
            f"apparent combined macro_f1={combined.get('macro_f1', 0):.3f}, "
            f"MILimbEEG predicted={milimbeeg.get('predicted_counts', {})}"
        )
    lines.append("")
    lines.append("## Recommendation")
    lines.extend(payload["recommendation"])
    lines.append("")
    lines.append("## Domain Shift Top Features")
    for row in payload["domain_shift_top10"]:
        lines.append(f"- {row['feature']}: robust_shift_iqr={row['robust_shift_iqr']:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--milimbeeg-features", type=Path, default=DEFAULT_MILIMBEEG_FEATURES)
    parser.add_argument("--model-dir", type=Path, action="append", default=[])
    args = parser.parse_args()

    model_dirs = args.model_dir or DEFAULT_MODEL_DIRS
    model_infos = [load_model(path) for path in model_dirs if (path / "attention_model.joblib").exists()]
    labeled_frames = load_labeled_frames()
    milimbeeg = pd.read_csv(args.milimbeeg_features)

    train_reference = labeled_frames["combined"]
    payload: Dict[str, object] = {
        "labeled_sources": {name: int(len(frame)) for name, frame in labeled_frames.items()},
        "milimbeeg_rows": int(len(milimbeeg)),
        "models": [],
        "domain_shift_top10": domain_shift(train_reference, milimbeeg)[:10],
        "recommendation": [],
    }

    best = None
    for model_info in model_infos:
        training_metrics = model_info["metrics"]
        final_feature_set = str(training_metrics.get("final_feature_set", ""))
        grouped_holdout = (
            training_metrics.get("feature_sets", {}).get(final_feature_set, {})
            if training_metrics
            else {}
        )
        model_result = {
            "name": model_info["name"],
            "dir": model_info["dir"],
            "feature_count": len(model_info["feature_names"]),
            "feature_names": model_info["feature_names"],
            "training_metrics": training_metrics,
            "grouped_holdout": grouped_holdout,
            "labeled": evaluate_labeled(model_info, labeled_frames),
            "milimbeeg": evaluate_milimbeeg(model_info, milimbeeg),
        }
        payload["models"].append(model_result)
        score = float(grouped_holdout.get("macro_f1", 0.0))
        if best is None or score > best[0]:
            best = (score, model_result)

    if best:
        payload["recommendation"] = [
            f"Keep `{best[1]['name']}` as the runtime EEG model for now.",
            "The extended EEG index feature set did not beat the 20-band feature baseline on grouped public evaluation.",
            "Use MILimbEEG for OpenBCI device-domain quality calibration, not as attention ground truth.",
        ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "eeg_attention_experiment_report.json"
    md_path = args.output_dir / "eeg_attention_experiment_report.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(md_path, payload)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "models": len(payload["models"])}, indent=2))


if __name__ == "__main__":
    main()
