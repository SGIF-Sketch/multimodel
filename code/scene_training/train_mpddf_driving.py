"""Train the three-level simulated-driving model from MPD-DF."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from eeg_scene_features import EEG_SCENE_FEATURES, extract_eeg_scene_features_batch
from mat_v5_memmap import open_numeric_array
from training_common import Gate, train_select_export


MPD_CHANNELS = (0, 31, 9, 20)  # Fp1, Fp2, TP9, TP10 in the published EDF order


def fatigue_class(value: int) -> str | None:
    if value == 0:
        return "alert"
    if value in {1, 2}:
        return "rising"
    if value in {3, 4}:
        return "high_risk"
    return None


def subject_id(path: Path) -> str:
    match = re.search(r"(?:^|_)(\d{2})(?:_|$)", path.stem)
    if match:
        return match.group(1)
    if path.parent.name.isdigit():
        return path.parent.name.zfill(2)
    raise ValueError(f"cannot infer participant from {path}")


def prepare(root: Path, cache: Path, window_seconds: int = 10) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    rows = []
    files = sorted(root.rglob("*EEG*.mat"))
    if not files:
        raise FileNotFoundError(f"no MPD-DF EEG .mat files found below {root}")
    for index, path in enumerate(files, 1):
        eeg = open_numeric_array(path, "eeg_data")
        labels = np.asarray(open_numeric_array(path, "annotation")).reshape(-1).astype(int)
        if eeg.ndim != 3 or eeg.shape[1] < 32:
            raise ValueError(f"unexpected EEG shape in {path}: {eeg.shape}")
        participant = subject_id(path)
        limit = min(len(eeg), len(labels))
        window_count = limit // window_seconds
        label_blocks = labels[: window_count * window_seconds].reshape(
            window_count, window_seconds
        )
        accepted = []
        for window_index, window_labels in enumerate(label_blocks):
            valid = window_labels[np.isin(window_labels, [0, 1, 2, 3, 4])]
            if len(valid) < window_seconds * 0.8:
                continue
            values, counts = np.unique(valid, return_counts=True)
            label_value = int(values[np.argmax(counts)])
            if int(np.max(counts)) < window_seconds * 0.8:
                continue
            label = fatigue_class(label_value)
            accepted.append((window_index, label, label_value))
        if accepted:
            # MATLAB v5 stores the first dimension contiguously. On spinning
            # disks, selecting four channels directly causes thousands of
            # seeks; one sequential copy is substantially faster and is freed
            # immediately after the four-channel subset is formed.
            with path.open("rb") as handle:
                handle.seek(eeg.offset)
                sequential = np.fromfile(
                    handle, dtype=eeg.dtype, count=eeg.size
                ).reshape(eeg.shape, order="F")
            selected = sequential[
                : window_count * window_seconds, MPD_CHANNELS, ::2
            ].copy()
            del sequential, eeg
            windows = np.transpose(
                selected.reshape(window_count, window_seconds, 4, -1),
                (0, 2, 1, 3),
            ).reshape(window_count, 4, -1)
            indices = [item[0] for item in accepted]
            feature_rows = extract_eeg_scene_features_batch(windows[indices], 250.0)
            for (window_index, label, label_value), features in zip(
                accepted, feature_rows
            ):
                rows.append(
                    {
                        **features,
                        "subject": participant,
                        "label": label,
                        "source_label": label_value,
                        "start_second": window_index * window_seconds,
                    }
                )
        print(f"prepared MPD-DF participant {participant} ({index}/{len(files)})")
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
        Gate(macro_f1=0.60, roc_auc=0.0, ece=0.15, majority_margin=0.10),
        output / "driving_simulation" / "mpddf-eeg-v1",
        {
            "scene_id": "driving_simulation",
            "variant_id": "eeg_mpddf",
            "window_seconds": 10,
            "stride_seconds_training": 10,
            "class_score_map": {"high_risk": 0.0, "rising": 50.0, "alert": 100.0},
            "source": {
                "dataset": "MPD-DF",
                "url": "https://www.nature.com/articles/s41597-026-06634-4",
                "figshare_doi": "10.6084/m9.figshare.28113164",
                "license": "CC BY 4.0",
                "participants": 50,
                "channels": ["Fp1", "Fp2", "TP9", "TP10"],
                "label_mapping": {
                    "alert": [0],
                    "rising": [1, 2],
                    "high_risk": [3, 4],
                    "excluded": [8, 9],
                },
            },
        },
    )


def train_binary(root: Path, output: Path, cache: Path) -> dict[str, object]:
    frame = prepare(root, cache).copy()
    frame["binary_label"] = np.where(
        frame["source_label"] == 0, "alert", "fatigue"
    )
    return train_select_export(
        frame,
        EEG_SCENE_FEATURES,
        "binary_label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "driving_simulation" / "mpddf-eeg-binary-v1",
        {
            "scene_id": "driving_simulation",
            "variant_id": "eeg_mpddf_binary",
            "window_seconds": 10,
            "stride_seconds_training": 10,
            "class_score_map": {"fatigue": 0.0, "alert": 100.0},
            "display_mapping": "calibrated alert probability is divided into three UI bands",
            "source": {
                "dataset": "MPD-DF",
                "url": "https://www.nature.com/articles/s41597-026-06634-4",
                "figshare_doi": "10.6084/m9.figshare.28113164",
                "license": "CC BY 4.0",
                "participants": 50,
                "channels": ["Fp1", "Fp2", "TP9", "TP10"],
                "label_mapping": {
                    "alert": [0],
                    "fatigue": [1, 2, 3, 4],
                    "excluded": [8, 9],
                },
                "three_class_candidate": "failed gate because severe-fatigue windows were sparse across subjects",
            },
        },
    )


def train_risk_binary(root: Path, output: Path, cache: Path) -> dict[str, object]:
    frame = prepare(root, cache).copy()
    frame["risk_label"] = np.where(
        frame["source_label"] >= 2, "elevated_risk", "low_risk"
    )
    return train_select_export(
        frame,
        EEG_SCENE_FEATURES,
        "risk_label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "driving_simulation" / "mpddf-eeg-risk-v1",
        {
            "scene_id": "driving_simulation",
            "variant_id": "eeg_mpddf_risk",
            "window_seconds": 10,
            "stride_seconds_training": 10,
            "class_score_map": {"elevated_risk": 0.0, "low_risk": 100.0},
            "display_mapping": "calibrated low-risk probability is divided into three UI bands",
            "source": {
                "dataset": "MPD-DF",
                "url": "https://www.nature.com/articles/s41597-026-06634-4",
                "figshare_doi": "10.6084/m9.figshare.28113164",
                "license": "CC BY 4.0",
                "participants": 50,
                "channels": ["Fp1", "Fp2", "TP9", "TP10"],
                "label_mapping": {
                    "low_risk": [0, 1],
                    "elevated_risk": [2, 3, 4],
                    "excluded": [8, 9],
                },
                "three_class_candidate": "failed gate because severe-fatigue windows were sparse across subjects",
            },
        },
        tune_binary_threshold=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--task",
        choices=("three-level", "binary", "risk-binary"),
        default="three-level",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/public_scene_training/artifacts")
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/public_scene_training/cache/mpddf_eeg_features.pkl"),
    )
    args = parser.parse_args()
    if args.task == "binary":
        result = train_binary(args.root, args.output, args.cache)
    elif args.task == "risk-binary":
        result = train_risk_binary(args.root, args.output, args.cache)
    else:
        result = train(args.root, args.output, args.cache)
    print({"status": result["status"], "selected": result["selected_model"]})


if __name__ == "__main__":
    main()
