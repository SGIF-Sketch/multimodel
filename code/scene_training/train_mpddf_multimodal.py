"""Train synchronized EEG + EOG(blink) + ECG(HR) driving variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from eeg_scene_features import EEG_SCENE_FEATURES
from mat_v5_memmap import open_numeric_array
from multimodal_scene_features import (
    ecg_hr_median,
    eog_blink_frequency,
)
from training_common import Gate, train_select_export


WINDOW_SECONDS = 10
EOG_RATE = 256.0
ECG_RATE = 1024.0
EYE = ["blink_freq"]
HEART = ["hr_median", "hr_delta_baseline"]


def _load_contiguous(path: Path, variable: str) -> np.ndarray:
    try:
        mapped = open_numeric_array(path, variable)
    except ValueError as exc:
        if "compressed MATLAB variable" not in str(exc):
            raise
        return np.asarray(loadmat(path, variable_names=[variable])[variable])
    with path.open("rb") as handle:
        handle.seek(mapped.offset)
        return np.fromfile(handle, dtype=mapped.dtype, count=mapped.size).reshape(
            mapped.shape, order="F"
        )


def prepare(root: Path, eeg_cache: Path, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    if not eeg_cache.exists():
        raise FileNotFoundError(f"prepare the MPD-DF EEG cache first: {eeg_cache}")
    frame = pd.read_pickle(eeg_cache).copy()
    frame["blink_freq"] = np.nan
    frame["hr_median"] = np.nan
    frame["hr_delta_baseline"] = np.nan

    for number, (subject, indices) in enumerate(frame.groupby("subject").groups.items(), 1):
        sid = str(subject).zfill(2)
        subject_root = root / sid
        eog_path = next(subject_root.glob(f"*{sid}_EOG.mat"), None)
        ecg_path = next(subject_root.glob(f"*{sid}_ECG.mat"), None)
        if eog_path is None or ecg_path is None:
            print(f"skip MPD-DF {sid}: EOG/ECG missing")
            continue
        eog = _load_contiguous(eog_path, "eog_data")
        ecg = _load_contiguous(ecg_path, "ecg_data")
        baseline_parts = []
        for start in range(0, min(60, len(ecg) - WINDOW_SECONDS + 1), WINDOW_SECONDS):
            part = np.transpose(ecg[start : start + WINDOW_SECONDS], (1, 0, 2)).reshape(-1)
            value = ecg_hr_median(part, ECG_RATE)
            if value is not None:
                baseline_parts.append(value)
        hr_baseline = float(np.median(baseline_parts)) if baseline_parts else np.nan

        for index in indices:
            start = int(round(float(frame.at[index, "start_second"])))
            end = start + WINDOW_SECONDS
            if end > len(eog) or end > len(ecg):
                continue
            eog_window = np.transpose(eog[start:end], (1, 0, 2)).reshape(2, -1)
            ecg_window = np.transpose(ecg[start:end], (1, 0, 2)).reshape(-1)
            blink = eog_blink_frequency(eog_window, EOG_RATE)
            heart = ecg_hr_median(ecg_window, ECG_RATE)
            if blink is not None:
                frame.at[index, "blink_freq"] = blink
            if heart is not None:
                frame.at[index, "hr_median"] = heart
                frame.at[index, "hr_delta_baseline"] = heart - hr_baseline
        print(f"prepared MPD-DF multimodal participant {sid} ({number}/50)")

    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def train(root: Path, eeg_cache: Path, cache: Path, output: Path) -> dict[str, object]:
    frame = prepare(root, eeg_cache, cache)
    frame["label"] = np.where(frame["source_label"] >= 2, "elevated_risk", "low_risk")
    source = {
        "dataset": "MPD-DF",
        "url": "https://www.nature.com/articles/s41597-026-06634-4",
        "figshare_doi": "10.6084/m9.figshare.28113164",
        "license": "CC BY 4.0",
        "participants": 50,
        "synchronized_modalities": ["EEG", "EOG-derived blink frequency", "ECG-derived median HR"],
        "deployment_mapping": {"EOG": "browser-camera eye", "ECG": "wrist heart rate"},
        "label_mapping": {"low_risk": [0, 1], "elevated_risk": [2, 3, 4]},
    }
    variants = {
        "mpddf-eeg-eye-wrist-v2": ("eeg_eye_wrist_mpddf", EEG_SCENE_FEATURES + EYE + HEART),
        "mpddf-eeg-eye-v2": ("eeg_eye_mpddf", EEG_SCENE_FEATURES + EYE),
        "mpddf-eeg-wrist-v2": ("eeg_wrist_mpddf", EEG_SCENE_FEATURES + HEART),
        "mpddf-eye-wrist-v2": ("eye_wrist_mpddf", EYE + HEART),
    }
    results = {}
    for artifact, (variant_id, features) in variants.items():
        results[artifact] = train_select_export(
            frame,
            features,
            "label",
            "subject",
            Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
            output / "driving_simulation" / artifact,
            {
                "scene_id": "driving_simulation",
                "variant_id": variant_id,
                "window_seconds": WINDOW_SECONDS,
                "stride_seconds_training": WINDOW_SECONDS,
                "class_score_map": {"elevated_risk": 0.0, "low_risk": 100.0},
                "source": source,
            },
            tune_binary_threshold=True,
        )
        print(artifact, results[artifact]["status"], results[artifact]["selected_model"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--eeg-cache", type=Path,
        default=Path("data/public_scene_training/cache/mpddf_eeg_features.pkl"),
    )
    parser.add_argument(
        "--cache", type=Path,
        default=Path("data/public_scene_training/cache/mpddf_multimodal_features.pkl"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    args = parser.parse_args()
    train(args.root, args.eeg_cache, args.cache, args.output)


if __name__ == "__main__":
    main()
