"""Convert MILimbEEG CSV files into cached EEG window features.

MILimbEEG is an OpenBCI Cyton+Daisy motor/motor-imagery dataset. Its labels are
not attention labels, so the output is intended for device-domain validation,
quality checks, and distribution calibration rather than supervised attention
training.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from eeg_attention_features import DERIVED_FEATURE_NAMES, MODEL_FEATURE_NAMES, QUALITY_FEATURE_NAMES, EegFeatureExtractor


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "public_openbci_test" / "milimbeeg_mendeley_x8psbz3f6x" / "data"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "public_openbci_test" / "milimbeeg_features" / "milimbeeg_openbci_windows.csv"

SAMPLING_RATE = 125.0
WINDOW_SAMPLES = 256
STEP_SAMPLES = 128
MILIMBEEG_FRONTAL_TEMPORAL_CHANNELS = [1, 3, 8, 15]  # F3, F4, T3, T4, zero-based after index column.


def parse_milimbeeg_task(filename: str) -> Dict[str, str]:
    match = re.search(r"R(?P<run>\d+)(?P<mode>[IM])(?P<label>\d+)", filename.upper())
    if not match:
        return {"run_id": "", "task_mode": "", "task_label": "", "task_name": ""}
    task_map = {
        "1": "baseline_or_rest",
        "2": "close_left_hand",
        "3": "close_right_hand",
        "4": "dorsiflex_left_foot",
        "5": "plantar_left_foot",
        "6": "dorsiflex_right_foot",
        "7": "plantar_right_foot",
        "8": "rest",
    }
    mode = "imagery" if match.group("mode") == "I" else "motor"
    label = match.group("label")
    return {
        "run_id": match.group("run"),
        "task_mode": mode,
        "task_label": label,
        "task_name": task_map.get(label, label),
    }


def iter_windows(total_samples: int) -> Iterable[tuple[int, int]]:
    start = 0
    while start + WINDOW_SAMPLES <= total_samples:
        yield start, start + WINDOW_SAMPLES
        start += STEP_SAMPLES


def process_file(path_text: str, root_text: str) -> Dict[str, object]:
    path = Path(path_text)
    root = Path(root_text)
    subject_id = path.parent.name
    task = parse_milimbeeg_task(path.name)
    rows: List[Dict[str, object]] = []
    failures = 0

    try:
        frame = pd.read_csv(path)
        if frame.shape[1] < 17:
            raise RuntimeError("expected index plus 16 EEG channels")
        eeg = frame.iloc[:, 1:17].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T
        selected = eeg[MILIMBEEG_FRONTAL_TEMPORAL_CHANNELS]
        extractor = EegFeatureExtractor(baseline_window_count=1)

        for start, end in iter_windows(selected.shape[1]):
            features = extractor.compute(selected[:, start:end], SAMPLING_RATE, [0, 1, 2, 3])
            if not features:
                failures += 1
                continue
            row = {name: features.get(name, 0.0) for name in MODEL_FEATURE_NAMES}
            for name in DERIVED_FEATURE_NAMES + QUALITY_FEATURE_NAMES:
                row[name] = features.get(name, 0.0)
            row.update(
                {
                    "source_dataset": "milimbeeg_openbci",
                    "source_file": path.name,
                    "relative_path": path.relative_to(root).as_posix(),
                    "group_id": subject_id,
                    "subject_id": subject_id,
                    "sampling_rate": SAMPLING_RATE,
                    "window_start_sample": start,
                    "window_end_sample": end,
                    "window_start_seconds": round(start / SAMPLING_RATE, 3),
                    "selected_channels": "F3,F4,T3,T4",
                    **task,
                }
            )
            rows.append(row)
    except Exception as exc:
        return {"path": path_text, "rows": [], "failures": 0, "error": str(exc)}

    return {"path": path_text, "rows": rows, "failures": failures, "error": ""}


def collect_csvs(input_dir: Path) -> List[Path]:
    files = sorted(input_dir.rglob("*.csv"))
    if not files:
        raise RuntimeError(f"No CSV files found under {input_dir}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-files", type=int, default=None)
    args = parser.parse_args()

    files = collect_csvs(args.input_dir)
    if args.limit_files is not None:
        files = files[: args.limit_files]

    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(process_file, str(path), str(args.input_dir))
            for path in files
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            rows.extend(result["rows"])
            failures += int(result["failures"])
            if result["error"]:
                errors.append({"path": result["path"], "error": result["error"]})
            if index % 500 == 0 or index == len(futures):
                print(f"progress {index}/{len(futures)} rows={len(rows)} failures={failures} errors={len(errors)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    summary = {
        "input_dir": str(args.input_dir),
        "output": str(args.output),
        "files": len(files),
        "rows": len(rows),
        "feature_extraction_failures": failures,
        "errors": errors[:50],
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
