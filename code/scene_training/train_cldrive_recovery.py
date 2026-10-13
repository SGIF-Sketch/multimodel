"""Train passive recovery readiness from synchronized CL-Drive baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_scene_features import extract_eeg_scene_features_batch
from train_clare_office import (
    ECG_COLUMNS,
    _ecg_peak_times,
    _eeg_window,
    _gaze_features,
    _heart_rate,
    _read_numeric,
)
from training_common import Gate, train_select_export


WINDOW_SECONDS = 30.0
FEATURES = [
    "eeg_fatigue_index_delta_baseline",
    "eeg_alpha_rel_mean_delta_baseline",
    "stability_delta_baseline",
    "blink_freq",
    "gsr_arousal_z",
    "hr_delta_baseline",
]
OFFICE_FEATURES = [
    "eeg_engagement_index_delta_baseline",
    "eeg_alpha_rel_mean_delta_baseline",
    "stability_delta_baseline",
    "blink_freq",
    "gsr_arousal_z",
    "hr_delta_baseline",
]


def _read_eda(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["Timestamp"] = pd.to_numeric(frame["Timestamp"], errors="coerce")
    candidates = [name for name in frame if name.startswith("GSR Conductance CAL")]
    if not candidates:
        raise ValueError(f"GSR conductance column missing: {path}")
    selected = max(candidates, key=lambda name: int(frame[name].notna().sum()))
    frame["GSR Conductance CAL"] = pd.to_numeric(frame[selected], errors="coerce")
    return frame[["Timestamp", "GSR Conductance CAL"]]


def _eda_values(frame: pd.DataFrame, start: float, end: float) -> np.ndarray:
    mask = (frame.Timestamp >= start) & (frame.Timestamp < end)
    values = frame.loc[mask, "GSR Conductance CAL"].to_numpy(dtype=np.float64)
    return values[np.isfinite(values) & (values >= 0.0)]


def _level_rows(
    root: Path,
    subject: str,
    level: int,
    label_times: np.ndarray,
    label_values: np.ndarray,
    window_seconds: float = WINDOW_SECONDS,
) -> list[dict[str, object]]:
    baseline_paths = {
        "eeg": root / "EEG" / subject / f"eeg_baseline_level_{level}.csv",
        "ecg": root / "ECG" / subject / f"ecg_baseline_level_{level}.csv",
        "eda": root / "EDA" / subject / f"eda_baseline_level_{level}.csv",
        "gaze": root / "Gaze" / subject / f"gaze_baseline_level_{level}.csv",
    }
    data_paths = {
        "eeg": root / "EEG" / subject / f"eeg_data_level_{level}.csv",
        "ecg": root / "ECG" / subject / f"ecg_data_level_{level}.csv",
        "eda": root / "EDA" / subject / f"eda_data_level_{level}.csv",
        "gaze": root / "Gaze" / subject / f"gaze_data_level_{level}.csv",
    }
    if not all(path.is_file() for path in (*baseline_paths.values(), *data_paths.values())):
        return []

    baseline_eeg = _read_numeric(
        baseline_paths["eeg"], ["Timestamp", "TP9", "AF7", "AF8", "TP10"]
    )
    baseline_ecg = _read_numeric(
        baseline_paths["ecg"], ["Timestamp", *ECG_COLUMNS]
    )
    baseline_eda = _read_eda(baseline_paths["eda"])
    baseline_gaze = _read_numeric(
        baseline_paths["gaze"],
        ["Timestamp", "Gaze X", "Gaze Y", "Blink detected (binary)"],
    )
    eeg_reference_window = _eeg_window(baseline_eeg, 0.0, 60.0)
    eye_reference = _gaze_features(baseline_gaze, 0.0, 60.0)
    eda_reference = _eda_values(baseline_eda, 0.0, 60.0)
    baseline_peaks = _ecg_peak_times(baseline_ecg)
    hr_reference = _heart_rate(baseline_peaks, 0.0, 60.0)
    if (
        eeg_reference_window is None
        or eye_reference is None
        or len(eda_reference) < 60 * 64
        or hr_reference is None
    ):
        return []
    eeg_reference = extract_eeg_scene_features_batch(
        eeg_reference_window[np.newaxis, ...], 256.0
    )[0]
    gsr_reference = float(np.median(eda_reference))
    gsr_iqr = max(
        float(np.percentile(eda_reference, 75) - np.percentile(eda_reference, 25)),
        1e-6,
    )

    data_eeg = _read_numeric(
        data_paths["eeg"], ["Timestamp", "TP9", "AF7", "AF8", "TP10"]
    )
    data_ecg = _read_numeric(data_paths["ecg"], ["Timestamp", *ECG_COLUMNS])
    data_eda = _read_eda(data_paths["eda"])
    data_gaze = _read_numeric(
        data_paths["gaze"],
        ["Timestamp", "Gaze X", "Gaze Y", "Blink detected (binary)"],
    )
    data_peaks = _ecg_peak_times(data_ecg)
    data_origin = float(round(float(data_eeg.Timestamp.min()) / 10.0) * 10.0)

    pending = []
    # The first 60 seconds establish the per-level baseline.  Only the
    # non-overlapping second minute is eligible as a stable endpoint.
    for start in np.arange(60.0, 120.0 - window_seconds + 0.1, window_seconds):
        end = start + window_seconds
        eeg_window = _eeg_window(baseline_eeg, start, end)
        eye = _gaze_features(baseline_gaze, start, end)
        eda_values = _eda_values(baseline_eda, start, end)
        heart_rate = _heart_rate(baseline_peaks, start, end)
        if (
            eeg_window is not None
            and eye is not None
            and len(eda_values) >= window_seconds * 64
            and heart_rate is not None
        ):
            pending.append(("stable", eeg_window, eye, eda_values, heart_rate, start))

    for label_time, label_value in zip(label_times, label_values):
        if not np.isfinite(label_value) or float(label_value) < 5.0:
            continue
        end = data_origin + float(label_time)
        start = end - window_seconds
        if start < data_origin:
            continue
        eeg_window = _eeg_window(data_eeg, start, end)
        eye = _gaze_features(data_gaze, start, end)
        eda_values = _eda_values(data_eda, start, end)
        heart_rate = _heart_rate(data_peaks, start, end)
        if (
            eeg_window is not None
            and eye is not None
            and len(eda_values) >= window_seconds * 64
            and heart_rate is not None
        ):
            pending.append(
                ("insufficient", eeg_window, eye, eda_values, heart_rate, end)
            )
    if not pending:
        return []
    eeg_features = extract_eeg_scene_features_batch(
        np.stack([item[1] for item in pending]), 256.0
    )
    rows = []
    for item, features in zip(pending, eeg_features):
        label, _, eye, eda_values, heart_rate, offset = item
        rows.append(
            {
                "subject": subject,
                "level": level,
                "offset_seconds": float(offset),
                "label": label,
                "eeg_fatigue_index_delta_baseline": (
                    features["eeg_fatigue_index"]
                    - eeg_reference["eeg_fatigue_index"]
                ),
                "eeg_engagement_index_delta_baseline": (
                    features["eeg_engagement_index"]
                    - eeg_reference["eeg_engagement_index"]
                ),
                "eeg_alpha_rel_mean_delta_baseline": (
                    features["eeg_alpha_rel_mean"]
                    - eeg_reference["eeg_alpha_rel_mean"]
                ),
                "stability_delta_baseline": eye[0] - eye_reference[0],
                "blink_freq": eye[1],
                "gsr_arousal_z": float(
                    np.clip(
                        (np.median(eda_values) - gsr_reference) / gsr_iqr,
                        -20.0,
                        20.0,
                    )
                ),
                "hr_delta_baseline": heart_rate - hr_reference,
            }
        )
    return rows


def prepare(
    root: Path,
    cache: Path,
    rebuild: bool = False,
    window_seconds: float = WINDOW_SECONDS,
) -> pd.DataFrame:
    if cache.exists() and not rebuild:
        return pd.read_pickle(cache)
    modality_subjects = [
        {path.name for path in (root / modality).iterdir() if path.is_dir()}
        for modality in ("EEG", "ECG", "EDA", "Gaze")
    ]
    modality_subjects.append({path.stem for path in (root / "Labels").glob("*.csv")})
    subjects = sorted(set.intersection(*modality_subjects))
    rows = []
    for subject in subjects:
        labels = pd.read_csv(root / "Labels" / f"{subject}.csv")
        times = pd.to_numeric(labels["time"], errors="coerce").to_numpy(dtype=np.float64)
        subject_rows = []
        for level in range(1, 10):
            name = f"lvl_{level}"
            if name not in labels:
                continue
            values = pd.to_numeric(labels[name], errors="coerce").to_numpy(dtype=np.float64)
            subject_rows.extend(
                _level_rows(
                    root,
                    subject,
                    level,
                    times,
                    values,
                    window_seconds=window_seconds,
                )
            )
        rows.extend(subject_rows)
        print(f"features {subject}: {len(subject_rows)} windows", flush=True)
    frame = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def _balanced_per_subject(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame.groupby(["subject", "label"]).size().unstack(fill_value=0)
    subjects = counts[(counts > 0).all(axis=1)].index
    result = []
    for subject in subjects:
        current = frame[frame.subject.eq(subject)]
        limit = int(current.label.value_counts().min())
        for _, group in current.groupby("label"):
            group = group.sort_values(["level", "offset_seconds"])
            positions = np.linspace(0, len(group) - 1, limit)
            result.append(group.iloc[np.rint(positions).astype(int)])
    return pd.concat(result, ignore_index=True) if result else frame.iloc[:0]


def train(root: Path, cache: Path, output: Path, rebuild: bool = False) -> dict[str, object]:
    frame = _balanced_per_subject(prepare(root, cache, rebuild=rebuild))
    source = {
        "dataset": "CL-Drive",
        "version": "Borealis V1",
        "url": "https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP3/JJ2YZZ",
        "doi": "10.5683/SP3/JJ2YZZ",
        "license": "CC BY-NC 4.0",
        "participants_in_synchronized_download": 21,
        "participants_after_quality_filter": int(frame.subject.nunique()),
        "synchronized_modalities": [
            "Muse four-channel EEG",
            "coarse gaze stability and blink events",
            "ECG-derived heart rate and EDA-derived GSR",
        ],
        "deployment_features_excluded": [
            "pupil diameter",
            "precise gaze point",
            "HRV",
            "raw ECG",
        ],
        "known_domain_gap": (
            "The stable endpoint is a pre-drive quiet baseline and not a medical recovery stage; "
            "ECG/EDA are reduced to local wrist-compatible HR/GSR features"
        ),
    }
    return train_select_export(
        frame,
        FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "rest_recovery" / "cldrive-eeg-eye-wrist-v1",
        {
            "scene_id": "rest_recovery",
            "variant_id": "eeg_eye_wrist_cldrive",
            "window_seconds": 30,
            "stride_seconds_training": 10,
            "class_score_map": {"insufficient": 0.0, "stable": 100.0},
            "source": source,
            "label_semantics": (
                "non-overlapping quiet baseline endpoints=stable; Paas 5-9 active driving windows=insufficient; "
                "low-load and transition windows excluded; UI middle level is calibrated uncertainty"
            ),
        },
        tune_binary_threshold=True,
    )


def train_office(
    root: Path, cache: Path, output: Path, rebuild: bool = False
) -> dict[str, object]:
    frame = prepare(root, cache, rebuild=rebuild, window_seconds=20.0).copy()
    frame["label"] = frame.label.replace({"insufficient": "high_load"})
    frame = _balanced_per_subject(frame)
    source = {
        "dataset": "CL-Drive",
        "version": "Borealis V1",
        "url": "https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP3/JJ2YZZ",
        "doi": "10.5683/SP3/JJ2YZZ",
        "license": "CC BY-NC 4.0",
        "participants_in_synchronized_download": 21,
        "participants_after_quality_filter": int(frame.subject.nunique()),
        "synchronized_modalities": [
            "Muse four-channel EEG",
            "coarse gaze stability and blink events",
            "ECG-derived heart rate and EDA-derived GSR",
        ],
        "deployment_features_excluded": [
            "pupil diameter",
            "precise gaze point",
            "HRV",
            "raw ECG",
        ],
        "known_domain_gap": (
            "The source task is simulated driving rather than office work; only passive load features are transferred. "
            "ECG/EDA are reduced to local wrist-compatible HR/GSR features"
        ),
    }
    return train_select_export(
        frame,
        OFFICE_FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "office_state" / "cldrive-eeg-eye-wrist-v1",
        {
            "scene_id": "office_state",
            "variant_id": "eeg_eye_wrist_cldrive_office",
            "window_seconds": 20,
            "stride_seconds_training": 10,
            "class_score_map": {"stable": 20.0, "high_load": 90.0},
            "source": source,
            "label_semantics": (
                "non-overlapping quiet baseline endpoints=stable; Paas 5-9 active load windows=high_load; "
                "low-load and transition windows excluded; UI middle level is calibrated uncertainty"
            ),
        },
        tune_binary_threshold=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/public_scene_training/extracted/cldrive"),
    )
    parser.add_argument("--scene", choices=("recovery", "office"), default="recovery")
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    cache = args.cache or Path("data/public_scene_training/cache") / (
        "cldrive_office.pkl" if args.scene == "office" else "cldrive_recovery.pkl"
    )
    trainer = train_office if args.scene == "office" else train
    result = trainer(args.root, cache, args.output, rebuild=args.rebuild_cache)
    print(result["status"], result["selected_model"], flush=True)


if __name__ == "__main__":
    main()
