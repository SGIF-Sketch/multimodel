"""Train the office scene from synchronized CLARE EEG, gaze, ECG and EDA."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from eeg_scene_features import extract_eeg_scene_features_batch
from train_physionet_three_device import gaze_stability_direction
from training_common import Gate, train_select_export


EEG_RATE = 256.0
LABEL_SECONDS = 10.0
WINDOW_SECONDS = 20.0
FEATURES = [
    "eeg_engagement_index_delta_baseline",
    "eeg_alpha_rel_mean_delta_baseline",
    "stability_delta_baseline",
    "blink_freq",
    "gsr_arousal_z",
    "hr_delta_baseline",
]
ECG_COLUMNS = ("ECG LL-RA CAL", "ECG LA-RA CAL", "ECG Vx-RL CAL")


def cognitive_load_label(value: float) -> str:
    """Use the CLARE paper's 1-4 low / 5-9 high Paas-scale split."""
    return "stable" if float(value) < 5.0 else "high_load"


def _read_numeric(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=columns)
    for name in columns:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def _ecg_peak_times(frame: pd.DataFrame) -> np.ndarray:
    best = np.asarray([], dtype=np.float64)
    best_score = -np.inf
    for name in ECG_COLUMNS:
        clean = frame[["Timestamp", name]].dropna().drop_duplicates("Timestamp")
        clean = clean.sort_values("Timestamp")
        if len(clean) < 2000:
            continue
        timestamps = clean["Timestamp"].to_numpy(dtype=np.float64)
        values = clean[name].to_numpy(dtype=np.float64)
        deltas = np.diff(timestamps)
        deltas = deltas[(deltas > 0.0005) & (deltas < 0.02)]
        if not len(deltas):
            continue
        rate = float(np.clip(1.0 / np.median(deltas), 100.0, 1024.0))
        values -= np.median(values)
        try:
            filtered = sosfiltfilt(
                butter(3, [5.0, 25.0], btype="bandpass", fs=rate, output="sos"),
                values,
            )
        except ValueError:
            continue
        peaks, properties = find_peaks(
            filtered,
            distance=max(1, int(rate * 0.30)),
            prominence=max(float(np.std(filtered)) * 0.6, 1e-6),
        )
        peak_times = timestamps[peaks]
        intervals = np.diff(peak_times)
        plausible = intervals[(intervals >= 60.0 / 220.0) & (intervals <= 60.0 / 35.0)]
        if len(plausible) < 10:
            continue
        regularity = float(np.std(plausible) / max(np.mean(plausible), 1e-6))
        prominence = float(np.median(properties["prominences"]))
        score = len(plausible) - 20.0 * regularity + min(prominence, 10.0)
        if score > best_score:
            best_score = score
            best = peak_times
    return best


def _heart_rate(peaks: np.ndarray, start: float, end: float) -> float | None:
    selected = peaks[(peaks >= start) & (peaks < end)]
    intervals = np.diff(selected)
    intervals = intervals[(intervals >= 60.0 / 220.0) & (intervals <= 60.0 / 35.0)]
    if len(intervals) < 4:
        return None
    return float(60.0 / np.median(intervals))


def _eda_values(frame: pd.DataFrame, start: float, end: float) -> np.ndarray:
    mask = (frame["Timestamp"] >= start) & (frame["Timestamp"] < end)
    values = frame.loc[mask, "GSR Conductance CAL"].to_numpy(dtype=np.float64)
    return values[np.isfinite(values) & (values >= 0.0)]


def _gaze_features(
    frame: pd.DataFrame, start: float, end: float
) -> tuple[float, float] | None:
    window = frame[(frame["Timestamp"] >= start) & (frame["Timestamp"] < end)]
    x = window["Gaze X"].to_numpy(dtype=np.float64)
    y = window["Gaze Y"].to_numpy(dtype=np.float64)
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & ((np.abs(x) + np.abs(y)) > 1e-12)
        & (x >= 0.0)
        & (x <= 1920.0)
        & (y >= 0.0)
        & (y <= 1080.0)
    )
    duration = end - start
    if int(np.sum(valid)) < max(100, int(duration * 50.0 * 0.5)):
        return None
    stability = gaze_stability_direction(x[valid] / 1920.0, y[valid] / 1080.0)
    if stability is None:
        return None
    blink = window[["Timestamp", "Blink detected (binary)"]].dropna()
    if blink.empty:
        blink_frequency = 0.0
    else:
        blink = blink.groupby("Timestamp", as_index=False)["Blink detected (binary)"].max()
        values = (blink["Blink detected (binary)"].to_numpy(dtype=np.float64) > 0.5).astype(int)
        events = int(np.sum((values[1:] == 1) & (values[:-1] == 0)))
        blink_frequency = events / max(duration / 60.0, 1e-6)
    return float(stability), float(blink_frequency)


def _eeg_window(frame: pd.DataFrame, start: float, end: float) -> np.ndarray | None:
    values = frame[
        (frame["Timestamp"] >= start) & (frame["Timestamp"] < end)
    ][["AF7", "AF8", "TP9", "TP10"]].to_numpy(dtype=np.float64).T
    expected = int(round((end - start) * EEG_RATE))
    if values.shape[1] < expected * 0.9:
        return None
    if values.shape[1] > expected:
        values = values[:, :expected]
    elif values.shape[1] < expected:
        source = np.linspace(0.0, 1.0, values.shape[1])
        target = np.linspace(0.0, 1.0, expected)
        values = np.vstack([np.interp(target, source, channel) for channel in values])
    if not np.all(np.isfinite(values)) or np.any(np.std(values, axis=1) <= 1e-9):
        return None
    return values


def _baseline(root: Path, subject: str) -> dict[str, object] | None:
    eeg_path = root / "EEG" / subject / "eeg_baseline_0.csv"
    ecg_path = root / "ECG" / subject / "ecg_data_baseline_0.csv"
    eda_path = root / "EDA" / subject / "eda_data_baseline_0.csv"
    gaze_path = root / "Gaze" / subject / "gaze_data_baseline_0.csv"
    if not all(path.is_file() for path in (eeg_path, ecg_path, eda_path, gaze_path)):
        return None
    eeg = _read_numeric(eeg_path, ["Timestamp", "TP9", "AF7", "AF8", "TP10"])
    eeg_window = _eeg_window(eeg, 0.0, 60.0)
    if eeg_window is None:
        return None
    eeg_features = extract_eeg_scene_features_batch(eeg_window[np.newaxis, ...], EEG_RATE)[0]

    gaze = _read_numeric(
        gaze_path,
        ["Timestamp", "Gaze X", "Gaze Y", "Blink detected (binary)"],
    )
    gaze_features = _gaze_features(gaze, 0.0, 60.0)
    if gaze_features is None:
        return None

    eda = _read_numeric(eda_path, ["Timestamp", "GSR Conductance CAL"])
    eda_values = _eda_values(eda, 0.0, 60.0)
    if len(eda_values) < 60 * 64:
        return None
    eda_median = float(np.median(eda_values))
    eda_iqr = max(
        float(np.percentile(eda_values, 75) - np.percentile(eda_values, 25)),
        1e-6,
    )

    ecg = _read_numeric(ecg_path, ["Timestamp", *ECG_COLUMNS])
    heart_rate = _heart_rate(_ecg_peak_times(ecg), 0.0, 60.0)
    if heart_rate is None:
        return None
    return {
        "eeg": eeg_features,
        "stability": gaze_features[0],
        "gsr": eda_median,
        "gsr_iqr": eda_iqr,
        "hr": heart_rate,
    }


def _session_rows(
    root: Path,
    subject: str,
    session: int,
    labels: pd.Series,
    baseline: dict[str, object],
) -> list[dict[str, object]]:
    paths = {
        "eeg": root / "EEG" / subject / f"eeg_data_exp_{session}.csv",
        "ecg": root / "ECG" / subject / f"ecg_data_experiment_{session}.csv",
        "eda": root / "EDA" / subject / f"eda_data_experiment_{session}.csv",
        "gaze": root / "Gaze" / subject / f"gaze_data_experiment_{session}.csv",
    }
    if not all(path.is_file() for path in paths.values()):
        return []
    eeg = _read_numeric(paths["eeg"], ["Timestamp", "TP9", "AF7", "AF8", "TP10"])
    ecg = _read_numeric(paths["ecg"], ["Timestamp", *ECG_COLUMNS])
    eda = _read_numeric(paths["eda"], ["Timestamp", "GSR Conductance CAL"])
    gaze = _read_numeric(
        paths["gaze"],
        ["Timestamp", "Gaze X", "Gaze Y", "Blink detected (binary)"],
    )
    peaks = _ecg_peak_times(ecg)
    pending = []
    for index, label_value in enumerate(labels.dropna().to_numpy(dtype=np.float64)):
        end = (index + 1) * LABEL_SECONDS
        start = end - WINDOW_SECONDS
        if start < 0.0:
            continue
        eeg_window = _eeg_window(eeg, start, end)
        eye = _gaze_features(gaze, start, end)
        eda_values = _eda_values(eda, start, end)
        heart_rate = _heart_rate(peaks, start, end)
        if (
            eeg_window is None
            or eye is None
            or len(eda_values) < WINDOW_SECONDS * 64
            or heart_rate is None
        ):
            continue
        pending.append((index, label_value, eeg_window, eye, eda_values, heart_rate))
    if not pending:
        return []
    eeg_features = extract_eeg_scene_features_batch(
        np.stack([item[2] for item in pending]), EEG_RATE
    )
    rows = []
    eeg_baseline = baseline["eeg"]
    for item, features in zip(pending, eeg_features):
        index, label_value, _, eye, eda_values, heart_rate = item
        rows.append(
            {
                "subject": subject,
                "session": session,
                "label_index": index,
                "label_score": float(label_value),
                "label": cognitive_load_label(label_value),
                "eeg_engagement_index_delta_baseline": (
                    features["eeg_engagement_index"]
                    - eeg_baseline["eeg_engagement_index"]
                ),
                "eeg_alpha_rel_mean_delta_baseline": (
                    features["eeg_alpha_rel_mean"]
                    - eeg_baseline["eeg_alpha_rel_mean"]
                ),
                "stability_delta_baseline": eye[0] - float(baseline["stability"]),
                "blink_freq": eye[1],
                "gsr_arousal_z": float(
                    np.clip(
                        (np.median(eda_values) - float(baseline["gsr"]))
                        / float(baseline["gsr_iqr"]),
                        -20.0,
                        20.0,
                    )
                ),
                "hr_delta_baseline": heart_rate - float(baseline["hr"]),
            }
        )
    return rows


def prepare(root: Path, cache: Path, rebuild: bool = False) -> pd.DataFrame:
    if cache.exists() and not rebuild:
        return pd.read_pickle(cache)
    modality_subjects = []
    for modality in ("EEG", "ECG", "EDA", "Gaze"):
        modality_subjects.append(
            {path.name for path in (root / modality).iterdir() if path.is_dir()}
        )
    modality_subjects.append({path.stem for path in (root / "Labels").glob("*.csv")})
    subjects = sorted(set.intersection(*modality_subjects))
    rows = []
    for subject in subjects:
        baseline = _baseline(root, subject)
        if baseline is None:
            print(f"excluded {subject}: baseline quality", flush=True)
            continue
        labels = pd.read_csv(root / "Labels" / f"{subject}.csv")
        subject_rows = []
        for name in labels.columns:
            if not name.startswith("level_"):
                continue
            session = int(name.split("_")[-1])
            subject_rows.extend(
                _session_rows(root, subject, session, labels[name], baseline)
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
            positions = np.linspace(0, len(group) - 1, limit)
            result.append(group.iloc[np.rint(positions).astype(int)])
    return pd.concat(result, ignore_index=True) if result else frame.iloc[:0]


def train(root: Path, cache: Path, output: Path, rebuild: bool = False) -> dict[str, object]:
    frame = _balanced_per_subject(prepare(root, cache, rebuild=rebuild))
    source = {
        "dataset": "CLARE: Cognitive Load Assessment in REaltime with Multimodal Data",
        "version": "Borealis V1",
        "url": "https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP3/H0AELT",
        "doi": "10.5683/SP3/H0AELT",
        "license": "CC BY-NC 4.0",
        "participants_in_synchronized_download": 19,
        "participants_after_quality_and_class_filter": int(frame.subject.nunique()),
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
            "ECG and laboratory EDA are reduced to HR/GSR features compatible with the local wrist input; "
            "the source sensors are not the local wrist device"
        ),
    }
    return train_select_export(
        frame,
        FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "office_state" / "clare-eeg-eye-wrist-v1",
        {
            "scene_id": "office_state",
            "variant_id": "eeg_eye_wrist_clare",
            "window_seconds": 20,
            "stride_seconds_training": 10,
            "class_score_map": {"stable": 20.0, "high_load": 90.0},
            "source": source,
            "label_semantics": (
                "Paas 1-4=stable and 5-9=high_load following the published binary CLARE task; "
                "the UI middle level is calibrated uncertainty, not a diagnosis"
            ),
        },
        tune_binary_threshold=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/public_scene_training/extracted/clare"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/public_scene_training/cache/clare_office.pkl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    result = train(args.root, args.cache, args.output, rebuild=args.rebuild_cache)
    print(result["status"], result["selected_model"], flush=True)


if __name__ == "__main__":
    main()
