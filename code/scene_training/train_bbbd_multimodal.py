"""Train synchronized EEG + eye + heart smart-classroom variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_scene_features import EEG_SCENE_FEATURES
from multimodal_scene_features import gaze_stability, rate_hz_to_blinks_per_minute
from training_common import Gate, train_select_export


RATE = 128.0
WINDOW_SECONDS = 15
EYE = ["blink_freq", "stability"]
HEART = ["hr_median", "hr_delta_baseline"]
# The complete 12-feature EEG vector is retained as a research candidate below.
# For the deployable three-device variant we use one pre-defined, portable EEG
# engagement ratio plus the two eye signals and the personal-baseline heart-rate
# delta.  This avoids feeding highly collinear EEG ratios into a 30-participant
# model while still requiring a real input from every device.
COMPACT_THREE_DEVICE = [
    "eeg_engagement_index",
    "blink_freq",
    "stability",
    "hr_delta_baseline",
]


def _read(path: Path) -> np.ndarray:
    return pd.read_csv(path, sep="\t", header=None, compression="gzip").to_numpy(
        dtype=np.float64
    )


def _related(index: dict[str, Path], source_file: str, descriptor: str) -> Path | None:
    prefix = source_file.replace("_desc-eeg.bdf", "")
    return index.get(f"{prefix}_desc-{descriptor}.tsv.gz")


def prepare(root: Path, eeg_cache: Path, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    if not eeg_cache.exists():
        raise FileNotFoundError(f"prepare the BBBD EEG cache first: {eeg_cache}")
    frame = pd.read_pickle(eeg_cache).copy()
    for name in EYE + HEART:
        frame[name] = np.nan

    derivative = root / "derivatives"
    files = {path.name: path for path in derivative.rglob("*.tsv.gz")}
    subject_baselines: dict[str, float] = {}
    for subject in sorted(frame["subject"].astype(str).unique()):
        candidates = sorted(
            path for name, path in files.items()
            if name.startswith(f"sub-{subject}_ses-01_") and "desc-heartrate" in name
        )
        values = []
        for path in candidates:
            heart = _read(path).reshape(-1)
            heart = heart[np.isfinite(heart) & (heart >= 35.0) & (heart <= 220.0)]
            values.extend(heart[: int(RATE * 60)].tolist())
            if len(values) >= RATE * 60:
                break
        if values:
            subject_baselines[subject] = float(np.median(values))

    grouped = frame.groupby("source_file").groups
    for number, (source_file, indices) in enumerate(grouped.items(), 1):
        blink_path = _related(files, source_file, "blinkrate")
        gaze_path = _related(files, source_file, "gaze_visualangle_eyetrack")
        heart_path = _related(files, source_file, "heartrate")
        if not blink_path or not gaze_path or not heart_path:
            continue
        blink = _read(blink_path).reshape(-1)
        gaze = _read(gaze_path)
        heart = _read(heart_path).reshape(-1)
        subject = str(frame.at[next(iter(indices)), "subject"])
        baseline = subject_baselines.get(subject, float(np.nanmedian(heart)))
        for index in indices:
            start = int(round(float(frame.at[index, "start_second"]) * RATE))
            end = start + int(WINDOW_SECONDS * RATE)
            limit = min(len(blink), len(gaze), len(heart))
            if end > limit:
                continue
            bpm = rate_hz_to_blinks_per_minute(blink[start:end])
            stability = gaze_stability(gaze[start:end, :2])
            hr = heart[start:end]
            hr = hr[np.isfinite(hr) & (hr >= 35.0) & (hr <= 220.0)]
            if bpm is not None:
                frame.at[index, "blink_freq"] = bpm
            if stability is not None:
                frame.at[index, "stability"] = stability
            if len(hr):
                median = float(np.median(hr))
                frame.at[index, "hr_median"] = median
                frame.at[index, "hr_delta_baseline"] = median - baseline
        if number % 20 == 0 or number == len(grouped):
            print(f"prepared BBBD multimodal file {number}/{len(grouped)}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def train(root: Path, eeg_cache: Path, cache: Path, output: Path) -> dict[str, object]:
    frame = prepare(root, eeg_cache, cache)
    source = {
        "dataset": "Brain, Body, and Behavior Dataset (BBBD), experiment 2",
        "url": "https://www.nature.com/articles/s41597-026-07215-1",
        "zenodo_record": "19241964",
        "license": "CC BY 4.0",
        "participants": 31,
        "conditions": {"ses-01": "attentive", "ses-02": "distracted counting"},
        "synchronized_modalities": ["EEG", "eye tracking", "ECG-derived heart rate"],
        "deployment_features_excluded": ["pupil diameter", "precise gaze point", "HRV"],
    }
    variants = {
        "bbbd-eeg-eye-wrist-v3": (
            "eeg_eye_wrist_bbbd",
            COMPACT_THREE_DEVICE,
        ),
        "bbbd-eeg-eye-wrist-v2": ("eeg_eye_wrist_bbbd", EEG_SCENE_FEATURES + EYE + HEART),
        "bbbd-eeg-eye-v2": ("eeg_eye_bbbd", EEG_SCENE_FEATURES + EYE),
        "bbbd-eeg-wrist-v2": ("eeg_wrist_bbbd", EEG_SCENE_FEATURES + HEART),
        "bbbd-eye-wrist-v2": ("eye_wrist_bbbd", EYE + HEART),
    }
    results = {}
    for artifact, (variant_id, features) in variants.items():
        results[artifact] = train_select_export(
            frame,
            features,
            "label",
            "subject",
            Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
            output / "smart_classroom" / artifact,
            {
                "scene_id": "smart_classroom",
                "variant_id": variant_id,
                "window_seconds": WINDOW_SECONDS,
                "stride_seconds_training": WINDOW_SECONDS,
                "class_score_map": {"distracted": 0.0, "engaged": 100.0},
                "source": source,
            },
        )
        print(artifact, results[artifact]["status"], results[artifact]["selected_model"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--eeg-cache", type=Path,
        default=Path("data/public_scene_training/cache/bbbd_eeg_features.pkl"),
    )
    parser.add_argument(
        "--cache", type=Path,
        default=Path("data/public_scene_training/cache/bbbd_multimodal_features.pkl"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    args = parser.parse_args()
    train(args.root, args.eeg_cache, args.cache, args.output)


if __name__ == "__main__":
    main()
