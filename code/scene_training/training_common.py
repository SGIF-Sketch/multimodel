"""Subject-grouped, calibrated model selection for public scene datasets."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import time
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 20260713


@dataclass(frozen=True)
class Gate:
    macro_f1: float
    roc_auc: float
    ece: float = 0.15
    majority_margin: float = 0.0


def _base_estimators() -> dict[str, Callable[[], object]]:
    return {
        "logistic_regression": lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "extra_trees": lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=400,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=180,
                        max_leaf_nodes=15,
                        learning_rate=0.05,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, classes: np.ndarray, bins: int = 10
) -> float:
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted = classes[predicted_indices]
    confidence = np.max(probabilities, axis=1)
    correct = predicted == y_true
    error = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if not np.any(mask):
            continue
        error += float(np.mean(mask)) * abs(
            float(np.mean(correct[mask])) - float(np.mean(confidence[mask]))
        )
    return float(error)


def _grouped_calibrator(
    factory: Callable[[], object], X: pd.DataFrame, y: np.ndarray, groups: np.ndarray
) -> CalibratedClassifierCV:
    unique_groups = np.unique(groups)
    splits = min(3, len(unique_groups))
    if splits < 2:
        raise ValueError("at least two subjects are required for calibration")
    cv = list(
        StratifiedGroupKFold(
            n_splits=splits, shuffle=True, random_state=RANDOM_STATE + 17
        ).split(X, y, groups)
    )
    return CalibratedClassifierCV(
        estimator=factory(), method="sigmoid", cv=cv, n_jobs=-1, ensemble=False
    )


def _roc_auc(y: np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> float:
    try:
        if len(classes) == 2:
            positive = classes[1]
            return float(roc_auc_score(y == positive, probabilities[:, 1]))
        return float(
            roc_auc_score(y, probabilities, labels=classes, multi_class="ovr", average="macro")
        )
    except ValueError:
        return 0.0


def _nested_binary_threshold(
    factory: Callable[[], object],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    classes: np.ndarray,
) -> float:
    inner = StratifiedGroupKFold(
        n_splits=min(3, len(np.unique(groups))),
        shuffle=True,
        random_state=RANDOM_STATE + 31,
    )
    probabilities = np.zeros((len(y), 2), dtype=np.float64)
    for train_idx, validation_idx in inner.split(X, y, groups):
        model = _grouped_calibrator(
            factory, X.iloc[train_idx], y[train_idx], groups[train_idx]
        )
        model.fit(X.iloc[train_idx], y[train_idx])
        values = model.predict_proba(X.iloc[validation_idx])
        order = [list(model.classes_).index(label) for label in classes]
        probabilities[validation_idx] = values[:, order]
    candidates = []
    for threshold in np.linspace(0.05, 0.95, 91):
        prediction = np.where(
            probabilities[:, 1] >= threshold, classes[1], classes[0]
        )
        candidates.append(
            (float(f1_score(y, prediction, average="macro")), -abs(threshold - 0.5), threshold)
        )
    return float(max(candidates)[2])


def evaluate_candidate(
    factory: Callable[[], object],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    tune_binary_threshold: bool = False,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    classes = np.unique(y)
    probabilities = np.zeros((len(y), len(classes)), dtype=np.float64)
    predictions = np.empty(len(y), dtype=y.dtype)
    fold_ids = np.full(len(y), -1, dtype=np.int32)
    outer = StratifiedGroupKFold(
        n_splits=min(5, len(np.unique(groups))),
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds = []
    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y, groups)):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups & test_groups:
            raise RuntimeError("subject leakage detected in outer validation")
        model = _grouped_calibrator(
            factory, X.iloc[train_idx], y[train_idx], groups[train_idx]
        )
        decision_threshold = None
        if tune_binary_threshold and len(classes) == 2:
            decision_threshold = _nested_binary_threshold(
                factory,
                X.iloc[train_idx],
                y[train_idx],
                groups[train_idx],
                classes,
            )
        model.fit(X.iloc[train_idx], y[train_idx])
        fold_probability = model.predict_proba(X.iloc[test_idx])
        order = [list(model.classes_).index(label) for label in classes]
        probabilities[test_idx] = fold_probability[:, order]
        fold_ids[test_idx] = fold
        if decision_threshold is None:
            prediction = classes[np.argmax(probabilities[test_idx], axis=1)]
        else:
            prediction = np.where(
                probabilities[test_idx, 1] >= decision_threshold,
                classes[1],
                classes[0],
            )
        predictions[test_idx] = prediction
        folds.append(
            {
                "fold": fold,
                "train_subjects": len(train_groups),
                "test_subjects": len(test_groups),
                "test_subject_ids": sorted(str(value) for value in test_groups),
                "macro_f1": float(f1_score(y[test_idx], prediction, average="macro")),
                "roc_auc": _roc_auc(y[test_idx], probabilities[test_idx], classes),
                "decision_threshold": decision_threshold,
            }
        )
    prediction = predictions
    counts = pd.Series(y).value_counts()
    majority = counts.index[0]
    majority_prediction = np.full(len(y), majority, dtype=y.dtype)
    metrics = {
        "macro_f1": float(f1_score(y, prediction, average="macro")),
        "roc_auc": _roc_auc(y, probabilities, classes),
        "ece": expected_calibration_error(y, probabilities, classes),
        "majority_macro_f1": float(
            f1_score(y, majority_prediction, average="macro")
        ),
        "subjects": int(len(np.unique(groups))),
        "samples": int(len(y)),
        "classes": [str(value) for value in classes],
        "class_counts": {str(key): int(value) for key, value in counts.items()},
        "folds": folds,
        "validation": "5-fold StratifiedGroupKFold by participant",
        "calibration": "sigmoid; inner StratifiedGroupKFold by participant",
    }
    thresholds = [
        float(item["decision_threshold"])
        for item in folds
        if item["decision_threshold"] is not None
    ]
    if thresholds:
        metrics["decision_threshold"] = float(np.median(thresholds))
        metrics["threshold_selection"] = (
            "nested inner StratifiedGroupKFold by participant; median outer-fold threshold"
        )
    return metrics, probabilities, fold_ids


def _passes(metrics: dict[str, object], gate: Gate) -> bool:
    return bool(
        metrics["macro_f1"] >= gate.macro_f1
        and metrics["roc_auc"] >= gate.roc_auc
        and metrics["ece"] <= gate.ece
        and metrics["macro_f1"]
        >= metrics["majority_macro_f1"] + gate.majority_margin
    )


def _fit_and_benchmark(
    factory: Callable[[], object], X: pd.DataFrame, y: np.ndarray, groups: np.ndarray
) -> tuple[CalibratedClassifierCV, int, float]:
    model = _grouped_calibrator(factory, X, y, groups)
    model.fit(X, y)
    payload = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    sample = pd.concat([X.iloc[:1]] * 100, ignore_index=True)
    started = time.perf_counter()
    for _ in range(20):
        model.predict_proba(sample)
    elapsed = (time.perf_counter() - started) / 2000.0 * 1000.0
    return model, len(payload), float(elapsed)


def standardized_feature_effects(
    X: pd.DataFrame, y: np.ndarray
) -> dict[str, float]:
    classes = np.unique(y)
    scores = {}
    for name in X.columns:
        values = X[name].to_numpy(dtype=np.float64)
        spread = max(float(np.nanstd(values)), 1e-9)
        means = [float(np.nanmean(values[y == label])) for label in classes]
        scores[name] = (max(means) - min(means)) / spread
    total = sum(scores.values()) or 1.0
    return {name: float(value / total) for name, value in scores.items()}


def train_select_export(
    frame: pd.DataFrame,
    feature_names: list[str],
    label_name: str,
    group_name: str,
    gate: Gate,
    output_dir: Path,
    metadata: dict[str, object],
    tune_binary_threshold: bool = False,
) -> dict[str, object]:
    clean = frame.dropna(subset=feature_names + [label_name, group_name]).copy()
    X = clean[feature_names].astype(float)
    y = clean[label_name].astype(str).to_numpy()
    groups = clean[group_name].astype(str).to_numpy()
    evaluations = {}
    fitted = {}
    for name, factory in _base_estimators().items():
        metrics, _, _ = evaluate_candidate(
            factory, X, y, groups, tune_binary_threshold=tune_binary_threshold
        )
        model, size_bytes, inference_ms = _fit_and_benchmark(factory, X, y, groups)
        metrics["artifact_size_bytes"] = size_bytes
        metrics["inference_ms_per_sample"] = inference_ms
        metrics["passed"] = _passes(metrics, gate)
        evaluations[name] = metrics
        fitted[name] = model

    passing = [name for name, value in evaluations.items() if value["passed"]]
    selected = None
    if passing:
        best_f1 = max(float(evaluations[name]["macro_f1"]) for name in passing)
        near_ties = [
            name
            for name in passing
            if best_f1 - float(evaluations[name]["macro_f1"]) <= 0.01
        ]
        selected = min(
            near_ties,
            key=lambda name: (
                int(evaluations[name]["artifact_size_bytes"]),
                float(evaluations[name]["inference_ms_per_sample"]),
            ),
        )

    result = {
        **metadata,
        "status": "passed" if selected else "failed",
        "selected_model": selected,
        "feature_names": feature_names,
        "gate": {
            "macro_f1": gate.macro_f1,
            "roc_auc": gate.roc_auc,
            "ece": gate.ece,
            "majority_margin": gate.majority_margin,
        },
        "candidates": evaluations,
        "no_subject_overlap": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "feature_names.json").write_text(
        json.dumps(feature_names, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    importance = standardized_feature_effects(X, y)
    pd.DataFrame(
        sorted(importance.items(), key=lambda item: item[1], reverse=True),
        columns=["feature", "importance"],
    ).to_csv(output_dir / "feature_importance.csv", index=False)
    model_path = output_dir / "model.joblib"
    if selected:
        joblib.dump(fitted[selected], model_path, compress=3)
    elif model_path.exists():
        # Never leave a previously passing model beside newly failed metrics.
        model_path.unlink()
    return result
