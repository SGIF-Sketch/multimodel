"""Download and convert PhysioNet EEGMAT into the app EEG feature contract.

This script does not read project-local training data. It only downloads the
public PhysioNet EEG during mental arithmetic task dataset and writes converted
CSV files under data/public_eeg_training/eegmat.
"""

from __future__ import annotations

import argparse
import csv
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from eeg_attention_features import EegFeatureExtractor, MODEL_FEATURE_NAMES


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
BASE_URL = "https://physionet.org/files/eegmat/1.0.0"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "public_eeg_training" / "eegmat_raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "public_eeg_training" / "eegmat"

TARGET_LABELS = ("Fp1", "Fp2", "T5", "T6")
FALLBACK_LABELS = ("F3", "F4", "P3", "P4")


@dataclass
class EdfData:
    labels: List[str]
    sampling_rates: List[float]
    signals: List[np.ndarray]


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    print(f"[DOWNLOAD] {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        path.write_bytes(response.read())


def list_records() -> List[str]:
    text = urllib.request.urlopen(f"{BASE_URL}/RECORDS", timeout=30).read().decode("utf-8")
    return [line.strip() for line in text.splitlines() if line.strip().endswith(".edf")]


def read_ascii_field(raw: bytes) -> str:
    return raw.decode("latin-1", errors="ignore").strip()


def read_edf(path: Path) -> EdfData:
    with path.open("rb") as handle:
        fixed_header = handle.read(256)
        if len(fixed_header) != 256:
            raise RuntimeError(f"Invalid EDF header: {path}")
        header_bytes = int(read_ascii_field(fixed_header[184:192]))
        record_count = int(float(read_ascii_field(fixed_header[236:244])))
        record_duration = float(read_ascii_field(fixed_header[244:252]))
        signal_count = int(read_ascii_field(fixed_header[252:256]))
        signal_header = handle.read(header_bytes - 256)

        def fields(offset: int, width: int) -> List[str]:
            return [
                read_ascii_field(signal_header[offset + i * width : offset + (i + 1) * width])
                for i in range(signal_count)
            ]

        offset = 0
        labels = fields(offset, 16)
        offset += 16 * signal_count
        offset += 80 * signal_count  # transducer type
        offset += 8 * signal_count  # physical dimension
        phys_min = np.asarray([float(value) for value in fields(offset, 8)], dtype=np.float64)
        offset += 8 * signal_count
        phys_max = np.asarray([float(value) for value in fields(offset, 8)], dtype=np.float64)
        offset += 8 * signal_count
        dig_min = np.asarray([float(value) for value in fields(offset, 8)], dtype=np.float64)
        offset += 8 * signal_count
        dig_max = np.asarray([float(value) for value in fields(offset, 8)], dtype=np.float64)
        offset += 8 * signal_count
        offset += 80 * signal_count  # prefiltering
        samples_per_record = np.asarray([int(value) for value in fields(offset, 8)], dtype=np.int64)

        total_samples = int(record_count * int(np.max(samples_per_record)))
        signals = [
            np.empty(int(record_count * samples_per_record[channel]), dtype=np.float64)
            for channel in range(signal_count)
        ]
        scale = (phys_max - phys_min) / np.maximum(dig_max - dig_min, 1.0)
        shift = phys_min - scale * dig_min

        for record_idx in range(record_count):
            for channel_idx in range(signal_count):
                count = int(samples_per_record[channel_idx])
                raw = np.frombuffer(handle.read(count * 2), dtype="<i2").astype(np.float64)
                start = record_idx * count
                signals[channel_idx][start : start + count] = raw * scale[channel_idx] + shift[channel_idx]

    sampling_rates = [float(count) / record_duration for count in samples_per_record]
    return EdfData(labels=labels, sampling_rates=sampling_rates, signals=signals)


def normalize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]", "", label.lower())


def select_channels(labels: List[str]) -> Tuple[List[int], List[str]]:
    normalized = {normalize_label(label): idx for idx, label in enumerate(labels)}
    for candidates in (TARGET_LABELS, FALLBACK_LABELS):
        indices = []
        for label in candidates:
            key = normalize_label(label)
            if key not in normalized:
                break
            indices.append(normalized[key])
        if len(indices) == 4:
            return indices, list(candidates)
    return list(range(4)), labels[:4]


def window_features(edf: EdfData, label: int, window_seconds: float, step_seconds: float) -> pd.DataFrame:
    indices, selected_labels = select_channels(edf.labels)
    sampling_rate = float(np.median([edf.sampling_rates[idx] for idx in indices]))
    min_len = min(edf.signals[idx].size for idx in indices)
    selected = np.vstack([edf.signals[idx][:min_len] for idx in indices])
    window = int(round(window_seconds * sampling_rate))
    step = int(round(step_seconds * sampling_rate))
    extractor = EegFeatureExtractor(baseline_window_count=1)
    rows: List[Dict[str, float]] = []
    for start in range(0, selected.shape[1] - window + 1, step):
        chunk = selected[:, start : start + window]
        features = extractor.compute(chunk, sampling_rate, [0, 1, 2, 3])
        if not features:
            continue
        row = {name: features[name] for name in MODEL_FEATURE_NAMES}
        row.update(
            {
                "attention_level": label,
                "concentration": 0.2 if label == 0 else 0.85,
                "source_dataset": "physionet_eegmat",
                "sampling_rate": sampling_rate,
                "window_start_seconds": round(start / sampling_rate, 3),
                "selected_channels": ",".join(selected_labels),
                "eeg_quality_score": features.get("eeg_quality_score", 0.0),
                "eeg_engagement_index": features.get("eeg_engagement_index", 0.0),
                "eeg_fatigue_index": features.get("eeg_fatigue_index", 0.0),
                "eeg_workload_index": features.get("eeg_workload_index", 0.0),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def convert_records(raw_dir: Path, output_dir: Path, records: Iterable[str], limit_subjects: int | None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    subject_count = 0
    for subject in sorted({record.split("_")[0] for record in records}):
        if limit_subjects is not None and subject_count >= limit_subjects:
            break
        out_path = output_dir / f"{subject}.csv"
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"[SKIP] {subject}: already converted -> {out_path}")
            subject_count += 1
            continue
        subject_rows = []
        for suffix, label in (("_1.edf", 0), ("_2.edf", 2)):
            record = f"{subject}{suffix}"
            raw_path = raw_dir / record
            download(f"{BASE_URL}/{record}", raw_path)
            edf = read_edf(raw_path)
            rows = window_features(edf, label=label, window_seconds=4.0, step_seconds=2.0)
            rows["source_file"] = record
            rows["group_id"] = subject
            subject_rows.append(rows)
        combined = pd.concat(subject_rows, ignore_index=True)
        combined.to_csv(out_path, index=False)
        subject_count += 1
        print(f"[OK] {subject}: {len(combined)} windows -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public PhysioNet EEGMAT feature CSVs.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit-subjects", type=int, default=None)
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    records = list_records()
    download(f"{BASE_URL}/README.txt", args.raw_dir / "README.txt")
    download(f"{BASE_URL}/subject-info.csv", args.raw_dir / "subject-info.csv")
    convert_records(args.raw_dir, args.output_dir, records, args.limit_subjects)


if __name__ == "__main__":
    main()
