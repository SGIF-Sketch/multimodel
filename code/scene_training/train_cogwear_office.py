"""Train hardware-aligned cognitive-load models from the PhysioNet CogWear data."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from eeg_scene_features import extract_eeg_scene_features
from training_common import Gate, train_select_export


WINDOW_SECONDS = 20
STRIDE_SECONDS = 10
BASELINE_SECONDS = 60
PREPARATION_VERSION = "cogwear-raw-window-v1"
EEG_DELTA_FEATURES = [
    "eeg_engagement_index_delta_baseline",
    "eeg_alpha_rel_mean_delta_baseline",
]
EEG_FEATURES = [
    *EEG_DELTA_FEATURES,
    "eeg_theta_rel_mean",
    "eeg_beta_rel_mean",
]
EEG_WRIST_FEATURES = [
    *EEG_DELTA_FEATURES,
    "gsr_arousal_z",
    "hr_delta_baseline",
]
RAW_COLUMNS = ["RAW_AF7", "RAW_AF8", "RAW_TP9", "RAW_TP10"]
QUALITY_COLUMNS = ["HeadBandOn", "HSI_AF7", "HSI_AF8", "HSI_TP9", "HSI_TP10"]


def _read_csv(
    archive: zipfile.ZipFile, name: str, columns: list[str]
) -> pd.DataFrame:
    wanted = set(columns)
    with archive.open(name) as handle:
        frame = pd.read_csv(handle, usecols=lambda value: value in wanted)
    for column in columns:
        if column not in frame:
            frame[column] = np.nan
    return frame[columns]


def _sampling_rate(frame: pd.DataFrame) -> float:
    times = frame.time.to_numpy(dtype=np.float64)
    duration = float(times[-1] - times[0]) if len(times) >= 2 else 0.0
    if duration <= 0.0:
        return 0.0
    return float((len(times) - 1) / duration)


def _clean_eeg_window(
    frame: pd.DataFrame, sampling_rate: float
) -> np.ndarray | None:
    if len(frame) < max(64, int(sampling_rate * WINDOW_SECONDS * 0.75)):
        return None
    raw_frame = frame[RAW_COLUMNS].astype(float)
    if bool(raw_frame.notna().mean().min() < 0.99):
        return None
    # The public CSV contains occasional isolated missing raw samples even
    # while HeadBandOn/HSI remain good. Limit interpolation to two consecutive
    # points, matching the live path's tolerance for tiny serial gaps.
    raw = raw_frame.interpolate(
        limit=2, limit_direction="both"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        return None
    if float(frame.HeadBandOn.fillna(0.0).mean()) < 0.90:
        return None
    hsi = frame[QUALITY_COLUMNS[1:]].to_numpy(dtype=np.float64)
    finite_hsi = hsi[np.isfinite(hsi)]
    if finite_hsi.size and float(np.mean(finite_hsi <= 2.0)) < 0.70:
        return None
    standard_deviation = np.std(raw, axis=0)
    if not np.all((standard_deviation >= 1.0) & (standard_deviation <= 500.0)):
        return None
    return raw


def _eeg_window_features(
    frame: pd.DataFrame, start: float, sampling_rate: float
) -> dict[str, float] | None:
    window = frame[frame.time.between(start, start + WINDOW_SECONDS, inclusive="left")]
    raw = _clean_eeg_window(window, sampling_rate)
    if raw is None:
        return None
    return extract_eeg_scene_features(
        raw.T,
        sampling_rate,
        unit="microvolts",
    )


def _heart_rate(frame: pd.DataFrame) -> float | None:
    if len(frame) < 256:
        return None
    sampling_rate = _sampling_rate(frame)
    if not 50.0 <= sampling_rate <= 80.0:
        return None
    signal = frame.bvp.to_numpy(dtype=np.float64)
    if not np.isfinite(signal).all() or float(np.std(signal)) < 0.1:
        return None
    signal = signal - np.median(signal)
    sos = butter(3, (0.7, 3.0), btype="bandpass", fs=sampling_rate, output="sos")
    filtered = sosfiltfilt(sos, signal)
    peaks, _ = find_peaks(
        filtered,
        distance=max(1, int(sampling_rate * 0.32)),
        prominence=max(0.05, float(np.std(filtered)) * 0.25),
    )
    if len(peaks) < 4:
        return None
    intervals = np.diff(frame.time.to_numpy(dtype=np.float64)[peaks])
    rates = 60.0 / intervals[(intervals >= 1.0 / 3.0) & (intervals <= 1.5)]
    if len(rates) < 3:
        return None
    value = float(np.median(rates))
    return value if 40.0 <= value <= 180.0 else None


def _session_paths(names: list[str]) -> list[tuple[str, str, str]]:
    available = set(names)
    sessions = []
    suffix = "/baseline/muse_eeg.csv"
    for baseline_muse in sorted(name for name in names if name.endswith(suffix)):
        session_root = baseline_muse[: -len(suffix)]
        load_muse = f"{session_root}/cognitive_load/muse_eeg.csv"
        if load_muse not in available:
            continue
        parts = PurePosixPath(session_root).parts
        if "pilot" in parts:
            index = parts.index("pilot")
            subject = f"pilot:{parts[index + 1]}"
        elif "survey_gamification" in parts:
            index = parts.index("survey_gamification")
            subject = f"survey:{parts[index + 1]}"
        else:
            continue
        sessions.append((subject, session_root, baseline_muse))
    return sessions


def _condition_frames(
    archive: zipfile.ZipFile, root: str, condition: str
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    prefix = f"{root}/{condition}"
    eeg = _read_csv(
        archive,
        f"{prefix}/muse_eeg.csv",
        [*RAW_COLUMNS, *QUALITY_COLUMNS, "time"],
    ).dropna(subset=["time"])
    names = set(archive.namelist())
    eda_name = f"{prefix}/empatica_eda.csv"
    bvp_name = f"{prefix}/empatica_bvp.csv"
    eda = (
        _read_csv(archive, eda_name, ["eda", "time"]).dropna(subset=["eda", "time"])
        if eda_name in names
        else None
    )
    bvp = (
        _read_csv(archive, bvp_name, ["bvp", "time"]).dropna(subset=["bvp", "time"])
        if bvp_name in names
        else None
    )
    return eeg, eda, bvp


def _baseline_reference(
    eeg: pd.DataFrame,
    eda: pd.DataFrame | None,
    bvp: pd.DataFrame | None,
) -> tuple[dict[str, float], float | None, float | None, float | None]:
    sampling_rate = _sampling_rate(eeg)
    start = float(eeg.time.iloc[0])
    eeg_windows = []
    for offset in range(0, BASELINE_SECONDS - WINDOW_SECONDS + 1, STRIDE_SECONDS):
        features = _eeg_window_features(eeg, start + offset, sampling_rate)
        if features:
            eeg_windows.append(features)
    if not eeg_windows:
        return {}, None, None, None
    baseline = {
        name: float(np.median([row[name] for row in eeg_windows]))
        for name in eeg_windows[0]
    }
    gsr_median = gsr_iqr = None
    if eda is not None and len(eda):
        eda_start = float(eda.time.iloc[0])
        values = eda[eda.time.lt(eda_start + BASELINE_SECONDS)].eda.to_numpy(
            dtype=np.float64
        )
        if len(values) >= 20:
            gsr_median = float(np.median(values))
            gsr_iqr = max(
                float(np.percentile(values, 75) - np.percentile(values, 25)),
                1e-6,
            )
    baseline_hr = None
    if bvp is not None and len(bvp):
        bvp_start = float(bvp.time.iloc[0])
        baseline_hr = _heart_rate(bvp[bvp.time.lt(bvp_start + BASELINE_SECONDS)])
    return baseline, gsr_median, gsr_iqr, baseline_hr


def prepare(archive_path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    with zipfile.ZipFile(archive_path) as archive:
        sessions = _session_paths(archive.namelist())
        for session_index, (subject, root, _) in enumerate(sessions, start=1):
            baseline_eeg, baseline_eda, baseline_bvp = _condition_frames(
                archive, root, "baseline"
            )
            reference, gsr_median, gsr_iqr, baseline_hr = _baseline_reference(
                baseline_eeg, baseline_eda, baseline_bvp
            )
            if not reference:
                print(f"skip {root}: no valid EEG baseline", flush=True)
                continue
            for condition, label in (
                ("baseline", "baseline"),
                ("cognitive_load", "cognitive_load"),
            ):
                eeg, eda, bvp = (
                    (baseline_eeg, baseline_eda, baseline_bvp)
                    if condition == "baseline"
                    else _condition_frames(archive, root, condition)
                )
                sampling_rate = _sampling_rate(eeg)
                if not 100.0 <= sampling_rate <= 300.0:
                    continue
                start = float(eeg.time.iloc[0])
                final = float(eeg.time.iloc[-1])
                while start + WINDOW_SECONDS <= final:
                    features = _eeg_window_features(eeg, start, sampling_rate)
                    if features:
                        row: dict[str, object] = {
                            "preparation_version": PREPARATION_VERSION,
                            "subject": subject,
                            "session": root,
                            "phase": condition,
                            "label": label,
                            "window_start_unix": start,
                            **features,
                            "eeg_engagement_index_delta_baseline": (
                                features["eeg_engagement_index"]
                                - reference["eeg_engagement_index"]
                            ),
                            "eeg_alpha_rel_mean_delta_baseline": (
                                features["eeg_alpha_rel_mean"]
                                - reference["eeg_alpha_rel_mean"]
                            ),
                            "gsr_arousal_z": np.nan,
                            "hr_delta_baseline": np.nan,
                        }
                        if eda is not None and gsr_median is not None and gsr_iqr:
                            eda_values = eda[
                                eda.time.between(
                                    start, start + WINDOW_SECONDS, inclusive="left"
                                )
                            ].eda.to_numpy(dtype=np.float64)
                            if len(eda_values) >= 20:
                                row["gsr_arousal_z"] = float(
                                    np.clip(
                                        (np.median(eda_values) - gsr_median) / gsr_iqr,
                                        -20.0,
                                        20.0,
                                    )
                                )
                        if bvp is not None and baseline_hr is not None:
                            current_hr = _heart_rate(
                                bvp[
                                    bvp.time.between(
                                        start, start + WINDOW_SECONDS, inclusive="left"
                                    )
                                ]
                            )
                            if current_hr is not None:
                                row["hr_delta_baseline"] = current_hr - baseline_hr
                        rows.append(row)
                    start += STRIDE_SECONDS
            print(
                f"prepared CogWear session {session_index}/{len(sessions)}: {root}",
                flush=True,
            )
    return pd.DataFrame(rows)


def _source(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "dataset": "CogWear: Can we detect cognitive effort with consumer-grade wearables?",
        "version": "1.0.0",
        "url": "https://physionet.org/content/consumer-grade-wearables/1.0.0/",
        "license": "Open Data Commons Open Database License v1.0",
        "participants": int(frame.subject.nunique()),
        "source_task": "relaxed baseline versus Stroop cognitive-load task",
        "personal_baseline": "first 60 seconds of each recording session",
        "target_gap": (
            "Muse S AF7/AF8 approximate the local frontal Ganglion positions; "
            "conditions were separate recordings and are not real office performance validation"
        ),
    }


def _train_variant(
    frame: pd.DataFrame,
    features: list[str],
    variant_id: str,
    artifact: str,
    modalities: str,
    output: Path,
) -> dict[str, object]:
    complete = frame.dropna(subset=features).copy()
    return train_select_export(
        complete,
        features,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "office_state" / artifact,
        {
            "scene_id": "office_state",
            "variant_id": variant_id,
            "window_seconds": WINDOW_SECONDS,
            "stride_seconds_training": STRIDE_SECONDS,
            "class_score_map": {"baseline": 0.0, "cognitive_load": 100.0},
            "source": _source(complete),
            "label_semantics": (
                f"CogWear relaxed baseline=low and Stroop cognitive load=high; {modalities}; "
                "the output is a load-related model index, not productivity or health"
            ),
        },
        tune_binary_threshold=True,
    )


def train(archive_path: Path, output: Path, cache_path: Path, refresh: bool = False) -> dict[str, object]:
    if cache_path.exists() and not refresh:
        frame = pd.read_csv(cache_path)
        if set(frame.preparation_version.astype(str)) != {PREPARATION_VERSION}:
            raise ValueError("CogWear feature cache version mismatch; rerun with --refresh")
    else:
        frame = prepare(archive_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache_path, index=False)
    if frame.subject.nunique() < 10 or set(frame.label) != {"baseline", "cognitive_load"}:
        raise ValueError("not enough paired CogWear participants after quality filtering")
    results = {
        "eeg_wrist": _train_variant(
            frame,
            EEG_WRIST_FEATURES,
            "eeg_wrist_cogwear",
            "cogwear-eeg-wrist-v1",
            "raw Muse EEG plus Empatica EDA/BVP",
            output,
        ),
        "eeg": _train_variant(
            frame,
            EEG_FEATURES,
            "eeg_cogwear",
            "cogwear-eeg-v1",
            "raw Muse EEG",
            output,
        ),
    }
    print(
        {
            name: {
                "status": result["status"],
                "selected": result["selected_model"],
                "subjects": result["source"]["participants"],
            }
            for name, result in results.items()
        },
        flush=True,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/public_scene_training/downloads/cogwear.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/public_scene_training/features/cogwear_windows.csv"),
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    train(args.archive, args.output, args.cache, args.refresh)


if __name__ == "__main__":
    main()
