"""Train office and recovery wrist variants from the PhysioNet HCI dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from training_common import Gate, train_select_export


PHASES = (
    ("resting", -60.0, 0.0),
    ("working", 0.0, 360.0),
    ("stress_1", 360.0, 720.0),
    ("recovery_1", 720.0, 1080.0),
    ("stress_2", 1080.0, 1440.0),
    ("recovery_2", 1440.0, 1800.0),
)
FEATURES = [
    "gsr_arousal_z",
    "gsr_raw_std",
    "gsr_slope_per_min",
    "hr_delta_baseline",
    "hr_median",
]


def read_empatica(path: Path) -> tuple[float, float, np.ndarray]:
    frame = pd.read_csv(path, header=None)
    start = float(frame.iloc[0, 0])
    rate = float(frame.iloc[1, 0])
    values = frame.iloc[2:].to_numpy(dtype=np.float64)
    return start, rate, values


def values_between(
    start: float,
    rate: float,
    values: np.ndarray,
    absolute_start: float,
    absolute_end: float,
) -> np.ndarray:
    first = max(0, int(np.floor((absolute_start - start) * rate)))
    last = min(len(values), int(np.ceil((absolute_end - start) * rate)))
    return values[first:last]


def phase_for(second: float) -> str | None:
    for name, start, end in PHASES:
        if start <= second < end:
            return name
    return None


def build_windows(subject_dir: Path, window_seconds: int, stride: int) -> list[dict]:
    subject = subject_dir.name
    tag_values = pd.read_csv(subject_dir / "tags.csv", header=None).iloc[:, 0]
    if tag_values.empty:
        return []
    experiment_start = float(tag_values.iloc[0])
    eda_start, eda_rate, eda = read_empatica(subject_dir / "EDA.csv")
    hr_start, hr_rate, hr = read_empatica(subject_dir / "HR.csv")
    acc_start, acc_rate, acc = read_empatica(subject_dir / "ACC.csv")

    baseline_eda = values_between(
        eda_start, eda_rate, eda, experiment_start, experiment_start + 60.0
    )[:, 0]
    baseline_hr = values_between(
        hr_start, hr_rate, hr, experiment_start, experiment_start + 60.0
    )[:, 0]
    baseline_eda = baseline_eda[np.isfinite(baseline_eda)]
    baseline_hr = baseline_hr[
        np.isfinite(baseline_hr) & (baseline_hr >= 35.0) & (baseline_hr <= 220.0)
    ]
    if len(baseline_eda) < 120 or len(baseline_hr) < 20:
        return []
    gsr_baseline = float(np.median(baseline_eda))
    gsr_iqr = max(
        float(np.percentile(baseline_eda, 75) - np.percentile(baseline_eda, 25)),
        1e-6,
    )
    hr_baseline = float(np.median(baseline_hr))

    rows = []
    for offset in range(-60, 1800 - window_seconds + 1, stride):
        phase = phase_for(offset + window_seconds / 2.0)
        if phase is None:
            continue
        absolute_start = experiment_start + offset
        absolute_end = absolute_start + window_seconds
        eda_window = values_between(
            eda_start, eda_rate, eda, absolute_start, absolute_end
        )[:, 0]
        hr_window = values_between(
            hr_start, hr_rate, hr, absolute_start, absolute_end
        )[:, 0]
        acc_window = values_between(
            acc_start, acc_rate, acc, absolute_start, absolute_end
        )
        eda_window = eda_window[np.isfinite(eda_window)]
        hr_window = hr_window[
            np.isfinite(hr_window) & (hr_window >= 35.0) & (hr_window <= 220.0)
        ]
        if len(eda_window) < window_seconds * eda_rate * 0.8 or len(hr_window) < 5:
            continue
        acc_norm = np.linalg.norm(acc_window, axis=1) if len(acc_window) else np.array([])
        acc_std = float(np.std(acc_norm)) if len(acc_norm) else 0.0
        if acc_std > 20.0:
            continue
        gsr_median = float(np.median(eda_window))
        gsr_std = float(np.std(eda_window))
        fifth = max(1, len(eda_window) // 5)
        duration_minutes = max(window_seconds / 60.0, 1.0 / 60.0)
        gsr_slope = float(
            (np.mean(eda_window[-fifth:]) - np.mean(eda_window[:fifth]))
            / duration_minutes
        )
        hr_median = float(np.median(hr_window))
        rows.append(
            {
                "subject": subject,
                "phase": phase,
                "offset_seconds": offset,
                "gsr_arousal_z": float(
                    np.clip((gsr_median - gsr_baseline) / gsr_iqr, -20.0, 20.0)
                ),
                "gsr_raw_std": gsr_std,
                "gsr_slope_per_min": gsr_slope,
                "hr_delta_baseline": hr_median - hr_baseline,
                "hr_median": hr_median,
                "acc_norm_std": acc_std,
            }
        )
    return rows


def prepare(root: Path, window_seconds: int, stride: int) -> pd.DataFrame:
    rows = []
    for subject_dir in sorted(root.glob("p*")):
        if subject_dir.is_dir():
            rows.extend(build_windows(subject_dir, window_seconds, stride))
    return pd.DataFrame(rows)


def train(root: Path, output: Path) -> None:
    source = {
        "dataset": "Neurophysiological Dataset of Stress Resilience During HCI",
        "version": "1.0.0",
        "url": "https://physionet.org/content/neuro-stress-resilience-hci/1.0.0/",
        "license": "Open Data Commons Open Database License v1.0",
        "participants_excluded_by_source": ["p14", "p23"],
        "phase_anchor": "first Empatica tag; fixed published protocol timeline",
    }

    office = prepare(root, window_seconds=20, stride=10)
    office = office[office.phase.isin(["working", "stress_1", "stress_2"])].copy()
    office["label"] = np.where(office.phase.str.startswith("stress"), "stress", "stable")
    office_result = train_select_export(
        office,
        FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "office_state" / "physionet-wrist-v1",
        {
            "scene_id": "office_state",
            "variant_id": "wrist_physionet",
            "window_seconds": 20,
            "stride_seconds_training": 10,
            "class_score_map": {"stable": 0.0, "stress": 100.0},
            "source": source,
        },
    )

    recovery = prepare(root, window_seconds=30, stride=15)
    recovery = recovery[
        recovery.phase.isin(
            ["resting", "working", "stress_1", "stress_2", "recovery_1", "recovery_2"]
        )
    ].copy()
    recovery["label"] = np.where(
        recovery.phase.str.startswith("stress"), "insufficient", "recovering"
    )
    recovery_result = train_select_export(
        recovery,
        FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "rest_recovery" / "physionet-wrist-v1",
        {
            "scene_id": "rest_recovery",
            "variant_id": "wrist_physionet",
            "window_seconds": 30,
            "stride_seconds_training": 15,
            "class_score_map": {"insufficient": 0.0, "recovering": 100.0},
            "source": source,
        },
    )
    print(
        {
            "office": {
                "status": office_result["status"],
                "selected": office_result["selected_model"],
            },
            "recovery": {
                "status": recovery_result["status"],
                "selected": recovery_result["selected_model"],
            },
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/public_scene_training/downloads/physionet_ppg"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    args = parser.parse_args()
    train(args.root, args.output)


if __name__ == "__main__":
    main()
