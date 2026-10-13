"""Download and convert the public HuggingFace STEW workload dataset.

The converted CSVs use the app's 20 EEG-band feature contract. This script only
uses the public HuggingFace dataset files; it does not read project-local EEG
or multimodal training tables.
"""

from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from eeg_attention_features import EegFeatureExtractor, MODEL_FEATURE_NAMES


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
HF_BASE_URL = "https://huggingface.co/datasets/monster-monash/STEW/resolve/main"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "public_eeg_training" / "stew_raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "public_eeg_training" / "stew"

# Emotiv EPOC channel order commonly used for STEW.
STEW_CHANNELS = [
    "AF3",
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
]
CHANNEL_MAP = {
    "alpha0": "AF3",
    "alpha1": "AF4",
    "alpha2": "T7",
    "alpha3": "T8",
}
SELECTED_CHANNELS = ["AF3", "AF4", "T7", "T8"]


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    print(f"[DOWNLOAD] {url}")
    with urllib.request.urlopen(url, timeout=300) as response, path.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def read_subject_ids(path: Path, sample_count: int) -> np.ndarray:
    if not path.exists():
        return np.arange(sample_count) // max(1, sample_count // 48)
    frame = pd.read_csv(path, header=None)
    values = frame.iloc[:, 0].to_numpy()
    if values.shape[0] != sample_count:
        return np.arange(sample_count) // max(1, sample_count // 48)
    return values


def selected_stew_channels() -> List[int]:
    return [STEW_CHANNELS.index(name) for name in SELECTED_CHANNELS]


def convert_stew(raw_dir: Path, output_dir: Path, limit_samples: int | None) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    x_path = raw_dir / "STEW_X.npy"
    y_path = raw_dir / "STEW_y.npy"
    subject_path = raw_dir / "STEW_subject_id.csv"
    download(f"{HF_BASE_URL}/STEW_X.npy", x_path)
    download(f"{HF_BASE_URL}/STEW_y.npy", y_path)
    download(f"{HF_BASE_URL}/STEW_subject_id.csv", subject_path)

    x = np.load(x_path, mmap_mode="r")
    y = np.load(y_path)
    sample_count = int(x.shape[0])
    if limit_samples is not None:
        sample_count = min(sample_count, limit_samples)
    subject_ids = read_subject_ids(subject_path, x.shape[0])
    channel_indices = selected_stew_channels()
    extractor = EegFeatureExtractor(baseline_window_count=1)
    rows_by_subject: Dict[str, List[Dict[str, object]]] = {}

    for idx in range(sample_count):
        selected = np.asarray(x[idx, channel_indices, :], dtype=np.float64)
        features = extractor.compute(selected, 128.0, [0, 1, 2, 3])
        if not features:
            continue
        raw_label = int(y[idx])
        attention_level = 2 if raw_label > 0 else 0
        subject_id = str(subject_ids[idx])
        row = {name: features[name] for name in MODEL_FEATURE_NAMES}
        row.update(
            {
                "attention_level": attention_level,
                "concentration": 0.85 if attention_level == 2 else 0.2,
                "source_dataset": "huggingface_stew",
                "source_file": "STEW_X.npy",
                "group_id": f"stew_subject_{subject_id}",
                "sample_index": idx,
                "sampling_rate": 128.0,
                "selected_channels": ",".join(SELECTED_CHANNELS),
                "workload_label_raw": raw_label,
                "eeg_quality_score": features.get("eeg_quality_score", 0.0),
                "eeg_engagement_index": features.get("eeg_engagement_index", 0.0),
                "eeg_fatigue_index": features.get("eeg_fatigue_index", 0.0),
                "eeg_workload_index": features.get("eeg_workload_index", 0.0),
            }
        )
        rows_by_subject.setdefault(subject_id, []).append(row)
        if idx and idx % 5000 == 0:
            print(f"[PROGRESS] {idx}/{sample_count} samples")

    for subject_id, rows in sorted(rows_by_subject.items(), key=lambda item: str(item[0])):
        out_path = output_dir / f"subject_{subject_id}.csv"
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"[SKIP] {out_path}")
            continue
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"[OK] subject {subject_id}: {len(rows)} windows -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public STEW workload EEG features.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit-samples", type=int, default=None)
    args = parser.parse_args()
    convert_stew(args.raw_dir, args.output_dir, args.limit_samples)


if __name__ == "__main__":
    main()
