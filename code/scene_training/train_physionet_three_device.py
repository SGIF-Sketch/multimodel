"""Train synchronized EEG + coarse eye + Empatica office/recovery models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_scene_features import EEG_SCENE_FEATURES, extract_eeg_scene_features_batch
from training_common import Gate, train_select_export


RATE = 250.0
FEATURE_PIPELINE_VERSION = 2
PHASES = (
    ("resting", -60.0, 0.0),
    ("working", 0.0, 360.0),
    ("stress_1", 360.0, 720.0),
    ("recovery_1", 720.0, 1080.0),
    ("stress_2", 1080.0, 1440.0),
    ("recovery_2", 1440.0, 1800.0),
)
WRIST_FEATURES = [
    "gsr_arousal_z",
    "gsr_raw_std",
    "gsr_slope_per_min",
    "hr_delta_baseline",
    "hr_median",
    "wrist_acc_norm_std",
]
OFFICE_COMPACT = [
    "eeg_engagement_index",
    "eeg_alpha_rel_mean",
    "stability",
    "gsr_arousal_z",
    "hr_delta_baseline",
    "wrist_acc_norm_std",
]
RECOVERY_COMPACT = [
    "eeg_fatigue_index_delta_baseline",
    "eeg_alpha_rel_mean_delta_baseline",
    "stability_delta_baseline",
    "gsr_arousal_z",
    "hr_delta_baseline",
    "wrist_acc_norm_std",
]


def read_empatica(path: Path) -> tuple[float, float, np.ndarray]:
    frame = pd.read_csv(path, header=None)
    start = float(frame.iloc[0, 0])
    rate = float(frame.iloc[1, 0])
    return start, rate, frame.iloc[2:].to_numpy(dtype=np.float64)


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


def _event_change_indices(event: np.ndarray) -> np.ndarray:
    values = np.asarray(event, dtype=np.float64)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.asarray([], dtype=np.int64)
    fill = float(np.median(values[finite][: min(int(RATE * 30), np.sum(finite))]))
    clean = np.where(finite, values, fill)
    scale = max(float(np.nanpercentile(np.abs(clean), 95)), 1.0)
    changed = np.flatnonzero(np.abs(np.diff(clean, prepend=clean[0])) > scale * 1e-6)
    active = np.flatnonzero(np.abs(clean - fill) > scale * 1e-6)
    candidates = np.unique(np.concatenate([changed, active]))
    if not len(candidates):
        return candidates
    collapsed = [int(candidates[0])]
    for index in candidates[1:]:
        if int(index) - collapsed[-1] > int(RATE * 30):
            collapsed.append(int(index))
    return np.asarray(collapsed, dtype=np.int64)


def infer_working_start(
    timestamp: np.ndarray, event: np.ndarray, tag_timestamp: float
) -> tuple[int, str]:
    values = np.asarray(timestamp, dtype=np.float64)
    finite = np.isfinite(values)
    if np.any(finite):
        # Prefer a direct Unix timestamp match when the synchronized row uses it.
        candidates = [tag_timestamp, tag_timestamp / 86400.0 + 719529.0]
        for target in candidates:
            distance = np.abs(values[finite] - target)
            index_in_finite = int(np.argmin(distance))
            if float(distance[index_in_finite]) <= (2.0 if target > 1e8 else 2.0 / 86400.0):
                index = int(np.flatnonzero(finite)[index_in_finite])
                return index, "timestamp matched to first Empatica working-baseline tag"

    changes = _event_change_indices(event)
    if len(changes):
        first = int(changes[0])
        seconds_from_start = first / RATE
        intervals = np.diff(changes) / RATE
        if len(intervals) >= 3 and 300.0 <= float(np.median(intervals[:4])) <= 420.0:
            return first, "first event in the published approximately 360-second phase sequence"
        if 20.0 <= seconds_from_start <= 300.0:
            return first, "first neuro event near the published working-baseline start"
        if 300.0 <= seconds_from_start <= 540.0:
            return max(0, first - int(360 * RATE)), "first neuro event minus one published phase"

    fallback = max(0, len(values) - int(1800 * RATE))
    return fallback, "recording end minus the published 30-minute task protocol"


def gaze_stability_direction(x: np.ndarray, y: np.ndarray) -> float | None:
    values = np.column_stack([x, y]).astype(np.float64)
    valid = np.all(np.isfinite(values), axis=1) & np.any(np.abs(values) > 1e-12, axis=1)
    if float(np.mean(valid)) < 0.50:
        return None
    values = values[valid]
    if len(values) < 100:
        return None
    center = np.median(values, axis=0)
    distance = np.sqrt(np.sum((values - center) ** 2, axis=1))
    limit = float(np.percentile(distance, 95))
    dispersion = float(np.mean(np.minimum(distance, limit)))
    # Gaze direction components are approximately normalized to [-1, 1].  The
    # scale below emits the same 0.2..0.98 coarse stability range as the live UI.
    return float(np.clip(1.0 - dispersion / 0.5, 0.2, 0.98))


def _subject_baselines(ppg_dir: Path, working_tag: float) -> dict[str, float] | None:
    eda_start, eda_rate, eda = read_empatica(ppg_dir / "EDA.csv")
    hr_start, hr_rate, hr = read_empatica(ppg_dir / "HR.csv")
    eda_values = values_between(
        eda_start, eda_rate, eda, working_tag, working_tag + 60.0
    )[:, 0]
    hr_values = values_between(
        hr_start, hr_rate, hr, working_tag, working_tag + 60.0
    )[:, 0]
    eda_values = eda_values[np.isfinite(eda_values)]
    hr_values = hr_values[
        np.isfinite(hr_values) & (hr_values >= 35.0) & (hr_values <= 220.0)
    ]
    if len(eda_values) < 120 or len(hr_values) < 20:
        return None
    return {
        "gsr": float(np.median(eda_values)),
        "gsr_iqr": max(
            float(np.percentile(eda_values, 75) - np.percentile(eda_values, 25)),
            1e-6,
        ),
        "hr": float(np.median(hr_values)),
    }


def _wrist_features(
    ppg: dict[str, tuple[float, float, np.ndarray]],
    baseline: dict[str, float],
    absolute_start: float,
    absolute_end: float,
) -> dict[str, float] | None:
    eda_start, eda_rate, eda = ppg["eda"]
    hr_start, hr_rate, hr = ppg["hr"]
    acc_start, acc_rate, acc = ppg["acc"]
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
    duration = absolute_end - absolute_start
    if len(eda_window) < duration * eda_rate * 0.8 or len(hr_window) < 5:
        return None
    acc_norm = np.linalg.norm(acc_window, axis=1) if len(acc_window) else np.array([])
    acc_std = float(np.std(acc_norm)) if len(acc_norm) else 0.0
    if not np.isfinite(acc_std) or acc_std > 20.0:
        return None
    gsr_median = float(np.median(eda_window))
    fifth = max(1, len(eda_window) // 5)
    duration_minutes = max(duration / 60.0, 1.0 / 60.0)
    hr_median = float(np.median(hr_window))
    hr_fifth = max(1, len(hr_window) // 5)
    return {
        "gsr_raw_median": gsr_median,
        "gsr_delta_baseline": gsr_median - baseline["gsr"],
        "gsr_arousal_z": float(
            np.clip((gsr_median - baseline["gsr"]) / baseline["gsr_iqr"], -20, 20)
        ),
        "gsr_raw_std": float(np.std(eda_window)),
        "gsr_slope_per_min": float(
            (np.mean(eda_window[-fifth:]) - np.mean(eda_window[:fifth]))
            / duration_minutes
        ),
        "hr_median": hr_median,
        "hr_delta_baseline": hr_median - baseline["hr"],
        "hr_median_trend_per_min": float(
            (np.median(hr_window[-hr_fifth:]) - np.median(hr_window[:hr_fifth]))
            / duration_minutes
        ),
        "wrist_acc_norm_std": acc_std,
    }


def build_subject_windows(
    subject: str,
    neuro_path: Path,
    ppg_dir: Path,
    window_seconds: int,
    stride_seconds: int,
) -> list[dict[str, object]]:
    with np.load(neuro_path) as source:
        timestamp = source["timestamp"].astype(np.float64)
        event = source["event"].astype(np.float64)
        eeg = np.vstack(
            [source["eeg_af3"], source["eeg_af4"], source["eeg_p7"], source["eeg_p8"]]
        ).astype(np.float64)
        gaze_x = source["gaze_right_x"].astype(np.float64)
        gaze_y = source["gaze_right_y"].astype(np.float64)

    tag_values = pd.read_csv(ppg_dir / "tags.csv", header=None).iloc[:, 0]
    if tag_values.empty:
        return []
    working_tag = float(tag_values.iloc[0])
    working_index, alignment = infer_working_start(timestamp, event, working_tag)
    baseline = _subject_baselines(ppg_dir, working_tag)
    if baseline is None:
        return []
    baseline_last = working_index + int(round(60.0 * RATE))
    if working_index < 0 or baseline_last > eeg.shape[1]:
        return []
    eeg_baseline_window = eeg[:, working_index:baseline_last].copy()
    if float(np.mean(np.isfinite(eeg_baseline_window))) < 0.95:
        return []
    if not np.all(np.isfinite(eeg_baseline_window)):
        for channel in range(eeg_baseline_window.shape[0]):
            values = eeg_baseline_window[channel]
            finite = np.isfinite(values)
            eeg_baseline_window[channel] = np.interp(
                np.arange(len(values)), np.flatnonzero(finite), values[finite]
            )
    if np.any(np.std(eeg_baseline_window, axis=1) <= 1e-12):
        return []
    eeg_baseline = extract_eeg_scene_features_batch(
        eeg_baseline_window[np.newaxis, ...], RATE
    )[0]
    stability_baseline = gaze_stability_direction(
        gaze_x[working_index:baseline_last], gaze_y[working_index:baseline_last]
    )
    if stability_baseline is None:
        return []
    ppg = {
        "eda": read_empatica(ppg_dir / "EDA.csv"),
        "hr": read_empatica(ppg_dir / "HR.csv"),
        "acc": read_empatica(ppg_dir / "ACC.csv"),
    }

    pending: list[
        tuple[int, str, np.ndarray, float, float, dict[str, float]]
    ] = []
    for offset in range(-60, 1800 - window_seconds + 1, stride_seconds):
        phase = phase_for(offset + window_seconds / 2.0)
        if phase is None:
            continue
        first = working_index + int(round(offset * RATE))
        last = first + int(round(window_seconds * RATE))
        if first < 0 or last > eeg.shape[1]:
            continue
        eeg_window = eeg[:, first:last]
        finite_ratio = float(np.mean(np.isfinite(eeg_window)))
        if finite_ratio < 0.95:
            continue
        if not np.all(np.isfinite(eeg_window)):
            for channel in range(eeg_window.shape[0]):
                values = eeg_window[channel]
                finite = np.isfinite(values)
                eeg_window[channel] = np.interp(
                    np.arange(len(values)), np.flatnonzero(finite), values[finite]
                )
        if np.any(np.std(eeg_window, axis=1) <= 1e-12):
            continue
        stability = gaze_stability_direction(gaze_x[first:last], gaze_y[first:last])
        if stability is None:
            continue
        half = (last - first) // 2
        first_stability = gaze_stability_direction(
            gaze_x[first : first + half], gaze_y[first : first + half]
        )
        second_stability = gaze_stability_direction(
            gaze_x[last - half : last], gaze_y[last - half : last]
        )
        if first_stability is None or second_stability is None:
            continue
        stability_trend = (second_stability - first_stability) / (
            (window_seconds / 2.0) / 60.0
        )
        absolute_start = working_tag + offset
        wrist = _wrist_features(
            ppg, baseline, absolute_start, absolute_start + window_seconds
        )
        if wrist is None:
            continue
        pending.append(
            (offset, phase, eeg_window.copy(), stability, stability_trend, wrist)
        )

    if not pending:
        return []
    eeg_features = extract_eeg_scene_features_batch(
        np.stack([item[2] for item in pending]), RATE
    )
    half_samples = int(round(window_seconds * RATE / 2.0))
    first_eeg_features = extract_eeg_scene_features_batch(
        np.stack([item[2][:, :half_samples] for item in pending]), RATE
    )
    second_eeg_features = extract_eeg_scene_features_batch(
        np.stack([item[2][:, -half_samples:] for item in pending]), RATE
    )
    half_window_minutes = (window_seconds / 2.0) / 60.0
    rows = []
    for item, features, first_features, second_features in zip(
        pending, eeg_features, first_eeg_features, second_eeg_features
    ):
        offset, phase, _, stability, stability_trend, wrist = item
        eeg_trends = {
            f"{name}_trend_per_min": (
                second_features[name] - first_features[name]
            )
            / half_window_minutes
            for name in EEG_SCENE_FEATURES
        }
        eeg_deltas = {
            f"{name}_delta_baseline": features[name] - eeg_baseline[name]
            for name in EEG_SCENE_FEATURES
        }
        rows.append(
            {
                "subject": subject,
                "phase": phase,
                "offset_seconds": offset,
                "alignment": alignment,
                **features,
                **eeg_trends,
                **eeg_deltas,
                "stability": stability,
                "stability_trend_per_min": stability_trend,
                "stability_delta_baseline": stability - stability_baseline,
                **wrist,
            }
        )
    return rows


def prepare(
    neuro_root: Path,
    ppg_root: Path,
    cache: Path,
    window_seconds: int,
    stride_seconds: int,
) -> pd.DataFrame:
    source_files: list[Path] = []
    for neuro_path in sorted(neuro_root.glob("p*.npz")):
        ppg_dir = ppg_root / neuro_path.stem
        required = [
            ppg_dir / "tags.csv",
            ppg_dir / "EDA.csv",
            ppg_dir / "HR.csv",
            ppg_dir / "ACC.csv",
        ]
        if ppg_dir.is_dir() and all(path.is_file() for path in required):
            source_files.extend([neuro_path, *required])
    source_signature = {
        "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
        "files": [
        {
            "path": path.relative_to(neuro_root if path.suffix == ".npz" else ppg_root).as_posix(),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in source_files
        ],
    }
    signature_path = cache.with_suffix(cache.suffix + ".sources.json")
    if cache.exists() and signature_path.exists():
        try:
            cached_signature = json.loads(signature_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached_signature = None
        if cached_signature == source_signature:
            return pd.read_pickle(cache)
    rows = []
    for neuro_path in sorted(neuro_root.glob("p*.npz")):
        subject = neuro_path.stem
        ppg_dir = ppg_root / subject
        if not ppg_dir.is_dir():
            continue
        subject_rows = build_subject_windows(
            subject, neuro_path, ppg_dir, window_seconds, stride_seconds
        )
        rows.extend(subject_rows)
        print(f"features {subject}: {len(subject_rows)} windows", flush=True)
    frame = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    signature_path.write_text(
        json.dumps(source_signature, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frame


def _balanced_per_subject(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    counts = frame.groupby(["subject", label]).size().unstack(fill_value=0)
    subjects = counts[(counts > 0).all(axis=1)].index
    balanced = []
    for subject in subjects:
        current = frame[frame.subject.eq(subject)]
        limit = int(current[label].value_counts().min())
        for _, group in current.groupby(label):
            ordered = group.sort_values("offset_seconds")
            if len(ordered) == limit:
                balanced.append(ordered)
                continue
            positions = np.linspace(0, len(ordered) - 1, num=limit)
            indices = np.rint(positions).astype(int)
            balanced.append(ordered.iloc[indices])
    return pd.concat(balanced, ignore_index=True) if balanced else frame.iloc[:0]


def _source(participants: int) -> dict[str, object]:
    return {
        "dataset": "Neurophysiological Dataset of Stress Resilience During Human-Computer Interaction",
        "version": "1.0.0",
        "url": "https://physionet.org/content/neuro-stress-resilience-hci/1.0.0/",
        "doi": "10.13026/x3vc-p627",
        "license": "Open Data Commons Open Database License v1.0",
        "participants": participants,
        "participants_excluded_by_source": ["p14", "p23"],
        "synchronized_modalities": [
            "four-channel EEG projection",
            "coarse gaze-direction stability",
            "Empatica E4 EDA/HR/ACC",
        ],
        "deployment_features_excluded": [
            "pupil diameter",
            "precise gaze point",
            "fNIRS",
            "HRV",
            "demographics",
            "CD-RISC score",
        ],
        "phase_anchor": "neuro event/timestamp aligned to first Empatica working-baseline tag",
        "personal_baseline": "first 60 seconds of the published working-baseline phase",
    }


def train(
    neuro_root: Path, ppg_root: Path, cache_root: Path, output: Path
) -> dict[str, object]:
    office = prepare(
        neuro_root,
        ppg_root,
        cache_root / "physionet_three_device_office.pkl",
        20,
        10,
    )
    office = office[office.phase.isin(["working", "stress_1", "stress_2"])].copy()
    office["label"] = np.where(
        office.phase.str.startswith("stress"), "high_load", "stable"
    )
    office = _balanced_per_subject(office, "label")
    office_result = train_select_export(
        office,
        OFFICE_COMPACT,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "office_state" / "physionet-eeg-eye-wrist-v1",
        {
            "scene_id": "office_state",
            "variant_id": "eeg_eye_wrist_physionet",
            "window_seconds": 20,
            "stride_seconds_training": 10,
            "class_score_map": {"stable": 20.0, "high_load": 90.0},
            "source": _source(int(office.subject.nunique())),
            "label_semantics": (
                "working baseline=stable; two stress-task phases=high_load; "
                "the UI's middle level is calibrated uncertainty, not a separately labelled diagnosis"
            ),
        },
        tune_binary_threshold=True,
    )

    recovery = prepare(
        neuro_root,
        ppg_root,
        cache_root / "physionet_three_device_recovery.pkl",
        30,
        15,
    )
    recovery = recovery[
        recovery.phase.isin(
            ["resting", "stress_1", "stress_2", "recovery_1", "recovery_2"]
        )
    ].copy()
    recovery["label"] = np.where(
        recovery.phase.str.startswith("stress"), "insufficient", "recovering"
    )
    recovery = _balanced_per_subject(recovery, "label")
    recovery_result = train_select_export(
        recovery,
        RECOVERY_COMPACT,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "rest_recovery" / "physionet-eeg-eye-wrist-v1",
        {
            "scene_id": "rest_recovery",
            "variant_id": "eeg_eye_wrist_physionet",
            "window_seconds": 30,
            "stride_seconds_training": 15,
            "class_score_map": {"insufficient": 0.0, "recovering": 100.0},
            "source": _source(int(recovery.subject.nunique())),
            "label_semantics": (
                "stress phases=insufficient; resting/recovery phases=recovering; "
                "this is a passive recovery-state association, not a medical conclusion"
            ),
        },
        tune_binary_threshold=True,
    )
    summary = {
        "office_state": office_result,
        "rest_recovery": recovery_result,
    }
    print(
        {
            scene: (result["status"], result["selected_model"])
            for scene, result in summary.items()
        },
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--neuro-root",
        type=Path,
        default=Path("data/public_scene_training/extracted/physionet_three_device"),
    )
    parser.add_argument(
        "--ppg-root",
        type=Path,
        default=Path("data/public_scene_training/downloads/physionet_ppg"),
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("data/public_scene_training/cache"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    args = parser.parse_args()
    train(args.neuro_root, args.ppg_root, args.cache_root, args.output)


if __name__ == "__main__":
    main()
