"""Train the smart-classroom model from BBBD experiment 2."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import mne
import numpy as np
import pandas as pd

from eeg_scene_features import EEG_SCENE_FEATURES, extract_eeg_scene_features
from training_common import Gate, train_select_export


PUBLIC_CHANNELS = ("Fp1", "Fp2", "P9", "P10")
LIVE_CHANNEL_ROLES = ("Fp1", "Fp2", "TP9", "TP10")


def _id(pattern: str, value: str) -> str:
    match = re.search(pattern, value, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"cannot parse BIDS id from {value}")
    return match.group(1)


def _pick_names(raw: mne.io.BaseRaw) -> list[str]:
    lookup = {name.casefold().replace("eeg ", "").strip(): name for name in raw.ch_names}
    missing = [name for name in PUBLIC_CHANNELS if name.casefold() not in lookup]
    if missing:
        raise ValueError(f"BBBD recording lacks required channels {missing}: {raw.ch_names}")
    return [lookup[name.casefold()] for name in PUBLIC_CHANNELS]


def find_filtered_bdf(root: Path) -> list[Path]:
    derivative = [
        path
        for path in root.rglob("*.bdf")
        if "derivative" in str(path).casefold() or "filtered" in path.name.casefold()
    ]
    return sorted(derivative or list(root.rglob("*.bdf")))


def prepare(
    root: Path, cache: Path, window_seconds: int = 15, stride_seconds: int = 15
) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    files = find_filtered_bdf(root)
    if not files:
        raise FileNotFoundError(f"no BBBD BDF files found below {root}")
    rows = []
    for index, path in enumerate(files, 1):
        subject = _id(r"sub-([a-z0-9]+)", path.name)
        session = _id(r"ses-([a-z0-9]+)", path.name)
        if session not in {"01", "02", "1", "2"}:
            continue
        label = "engaged" if session in {"01", "1"} else "distracted"
        raw = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
        picks = _pick_names(raw)
        sampling_rate = float(raw.info["sfreq"])
        window_samples = int(round(window_seconds * sampling_rate))
        stride_samples = int(round(stride_seconds * sampling_rate))
        # Avoid transition artifacts at the start and end of each video.
        first = int(round(5.0 * sampling_rate))
        last = raw.n_times - int(round(5.0 * sampling_rate))
        for start in range(first, last - window_samples + 1, stride_samples):
            channels = raw.get_data(picks=picks, start=start, stop=start + window_samples)
            features = extract_eeg_scene_features(
                channels, sampling_rate, unit="volts"
            )
            if features:
                rows.append(
                    {
                        **features,
                        "subject": subject,
                        "session": session,
                        "label": label,
                        "source_file": path.name,
                        "start_second": start / sampling_rate,
                    }
                )
        raw.close()
        print(f"prepared BBBD file {index}/{len(files)}: {path.name}")
    frame = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def train(root: Path, output: Path, cache: Path) -> dict[str, object]:
    frame = prepare(root, cache)
    return train_select_export(
        frame,
        EEG_SCENE_FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "smart_classroom" / "bbbd-eeg-v1",
        {
            "scene_id": "smart_classroom",
            "variant_id": "eeg_bbbd",
            "window_seconds": 15,
            "stride_seconds_training": 15,
            "class_score_map": {"distracted": 0.0, "engaged": 100.0},
            "source": {
                "dataset": "Brain, Body, and Behavior Dataset (BBBD), experiment 2",
                "url": "https://www.nature.com/articles/s41597-026-07215-1",
                "zenodo_record": "19241964",
                "license": "CC BY 4.0",
                "participants": 31,
                "conditions": {
                    "ses-01": "attentive educational-video viewing",
                    "ses-02": "distracted viewing while silently counting backwards",
                },
                "public_channels": list(PUBLIC_CHANNELS),
                "live_channel_roles": list(LIVE_CHANNEL_ROLES),
                "channel_mapping": {
                    "Fp1": "Fp1",
                    "Fp2": "Fp2",
                    "TP9": "P9 (nearest available posterior-temporal site)",
                    "TP10": "P10 (nearest available posterior-temporal site)",
                },
            },
        },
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
        default=Path("data/public_scene_training/cache/bbbd_eeg_features.pkl"),
    )
    args = parser.parse_args()
    result = train(args.root, args.output, args.cache)
    print({"status": result["status"], "selected": result["selected_model"]})


if __name__ == "__main__":
    main()
