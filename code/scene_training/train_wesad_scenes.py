"""Train wrist-only office and recovery variants from public WESAD data."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from training_common import Gate, train_select_export


FEATURES = [
    "gsr_arousal_z",
    "gsr_raw_std",
    "gsr_slope_per_min",
    "hr_delta_baseline",
    "hr_median",
]
LABEL_RATE = 700.0
EDA_RATE = 4.0
BVP_RATE = 64.0
ACC_RATE = 32.0


def _vector(value: object) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)


def estimate_hr(bvp: np.ndarray) -> float | None:
    values = _vector(bvp)
    if len(values) < int(BVP_RATE * 8):
        return None
    values = values - float(np.mean(values))
    try:
        sos = butter(3, (0.6, 3.5), btype="bandpass", fs=BVP_RATE, output="sos")
        values = sosfiltfilt(sos, values)
    except ValueError:
        return None
    peaks, _ = find_peaks(
        values,
        distance=int(BVP_RATE * 0.32),
        prominence=max(float(np.std(values)) * 0.25, 1e-9),
    )
    if len(peaks) < 4:
        return None
    intervals = np.diff(peaks) / BVP_RATE
    intervals = intervals[(intervals >= 0.3) & (intervals <= 1.7)]
    if len(intervals) < 3:
        return None
    return float(60.0 / np.median(intervals))


def slice_time(values: np.ndarray, rate: float, start: float, end: float) -> np.ndarray:
    first = max(0, int(round(start * rate)))
    last = min(len(values), int(round(end * rate)))
    return values[first:last]


def prepare_subject(path: Path, window_seconds: int, stride: int) -> list[dict]:
    with path.open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    subject = str(payload.get("subject", path.parent.name))
    labels = _vector(payload["label"]).astype(int)
    wrist = payload["signal"]["wrist"]
    eda = _vector(wrist["EDA"])
    bvp = _vector(wrist["BVP"])
    acc = np.asarray(wrist["ACC"], dtype=np.float64)

    baseline_mask = labels == 1
    baseline_seconds = np.flatnonzero(baseline_mask) / LABEL_RATE
    if len(baseline_seconds) < int(60 * LABEL_RATE):
        return []
    baseline_start = float(baseline_seconds[0])
    baseline_end = float(baseline_seconds[-1])
    baseline_eda = slice_time(eda, EDA_RATE, baseline_start, baseline_end)
    gsr_baseline = float(np.median(baseline_eda))
    gsr_iqr = max(
        float(np.percentile(baseline_eda, 75) - np.percentile(baseline_eda, 25)),
        1e-6,
    )
    baseline_hr_values = []
    for start in np.arange(baseline_start, baseline_end - 30.0, 30.0):
        value = estimate_hr(slice_time(bvp, BVP_RATE, start, start + 30.0))
        if value is not None:
            baseline_hr_values.append(value)
    if not baseline_hr_values:
        return []
    hr_baseline = float(np.median(baseline_hr_values))

    rows = []
    duration = min(len(labels) / LABEL_RATE, len(eda) / EDA_RATE, len(bvp) / BVP_RATE)
    for start in np.arange(0.0, duration - window_seconds, float(stride)):
        end = start + window_seconds
        window_labels = slice_time(labels, LABEL_RATE, start, end).astype(int)
        values, counts = np.unique(window_labels, return_counts=True)
        label = int(values[np.argmax(counts)])
        if label not in {1, 2, 3, 4} or int(np.max(counts)) < len(window_labels) * 0.9:
            continue
        eda_window = slice_time(eda, EDA_RATE, start, end)
        bvp_window = slice_time(bvp, BVP_RATE, start, end)
        acc_window = slice_time(acc, ACC_RATE, start, end)
        hr_median = estimate_hr(bvp_window)
        if hr_median is None or not 35.0 <= hr_median <= 220.0:
            continue
        fifth = max(1, len(eda_window) // 5)
        gsr_median = float(np.median(eda_window))
        gsr_slope = float(
            (np.mean(eda_window[-fifth:]) - np.mean(eda_window[:fifth]))
            / max(window_seconds / 60.0, 1 / 60)
        )
        acc_norm = np.linalg.norm(acc_window, axis=1) if len(acc_window) else np.array([])
        rows.append(
            {
                "subject": subject,
                "source_label": label,
                "start_second": float(start),
                "gsr_arousal_z": float(
                    np.clip((gsr_median - gsr_baseline) / gsr_iqr, -20.0, 20.0)
                ),
                "gsr_raw_std": float(np.std(eda_window)),
                "gsr_slope_per_min": gsr_slope,
                "hr_median": hr_median,
                "hr_delta_baseline": hr_median - hr_baseline,
                "acc_norm_std": float(np.std(acc_norm)) if len(acc_norm) else 0.0,
            }
        )
    return rows


def prepare(root: Path, cache: Path, window_seconds: int, stride: int) -> pd.DataFrame:
    key = f"_{window_seconds}_{stride}"
    actual_cache = cache.with_name(cache.stem + key + cache.suffix)
    if actual_cache.exists():
        return pd.read_pickle(actual_cache)
    files = sorted(root.rglob("S*.pkl"))
    if not files:
        raise FileNotFoundError(f"no WESAD participant pickle files below {root}")
    rows = []
    for index, path in enumerate(files, 1):
        rows.extend(prepare_subject(path, window_seconds, stride))
        print(f"prepared WESAD participant {index}/{len(files)}: {path.parent.name}")
    frame = pd.DataFrame(rows)
    actual_cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(actual_cache)
    return frame


def train(root: Path, output: Path, cache: Path) -> None:
    source = {
        "dataset": "WESAD: Wearable Stress and Affect Detection",
        "url": "https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html",
        "uci_doi": "10.24432/C57K5T",
        "license": "Scientific, non-commercial use with attribution",
        "participants": 15,
        "device": "Empatica E4 wrist sensor",
        "label_mapping": {"1": "baseline", "2": "stress", "3": "amusement", "4": "meditation"},
    }
    office = prepare(root, cache, 20, 10)
    office = office[office.source_label.isin([1, 2])].copy()
    office["label"] = np.where(office.source_label == 2, "stress", "stable")
    office_result = train_select_export(
        office,
        FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "office_state" / "wesad-wrist-v1",
        {
            "scene_id": "office_state",
            "variant_id": "wrist_wesad",
            "window_seconds": 20,
            "stride_seconds_training": 10,
            "class_score_map": {"stable": 0.0, "stress": 100.0},
            "source": source,
        },
    )

    recovery = prepare(root, cache, 30, 15)
    recovery = recovery[recovery.source_label.isin([1, 2, 4])].copy()
    recovery["label"] = np.where(
        recovery.source_label == 2, "insufficient", "recovering"
    )
    recovery_result = train_select_export(
        recovery,
        FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "rest_recovery" / "wesad-wrist-v1",
        {
            "scene_id": "rest_recovery",
            "variant_id": "wrist_wesad",
            "window_seconds": 30,
            "stride_seconds_training": 15,
            "class_score_map": {"insufficient": 0.0, "recovering": 100.0},
            "source": source,
        },
    )
    print(
        {
            "office": (office_result["status"], office_result["selected_model"]),
            "recovery": (recovery_result["status"], recovery_result["selected_model"]),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("data/public_scene_training/artifacts")
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/public_scene_training/cache/wesad_wrist_features.pkl"),
    )
    args = parser.parse_args()
    train(args.root, args.output, args.cache)


if __name__ == "__main__":
    main()
