"""Run the installed attention model on public OpenBCI RAW text files.

This is an inference-only smoke test. It does not train or read project-local
session feature tables. The script parses OpenBCI GUI RAW text exports, selects
up to four usable EEG channels, extracts the shared EEG band features, and
summarizes model predictions plus data-quality fallbacks.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from eeg_attention_features import EegFeatureExtractor, MODEL_FEATURE_NAMES


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "public_openbci_test" / "raw"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "attention" / "current"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "public_openbci_test" / "openbci_model_test_report.json"
MILIMBEEG_FRONTAL_TEMPORAL_CHANNELS = [1, 3, 8, 15]  # F3, F4, T3, T4 in zero-based CSV channel order.

OPENBCI_SAMPLE_RATE_RE = re.compile(r"Sample Rate\s*=\s*([0-9.]+)", re.IGNORECASE)


def numeric_prefix(parts: Sequence[str]) -> List[float]:
    values: List[float] = []
    for part in parts:
        text = part.strip()
        if not text:
            continue
        try:
            values.append(float(text))
        except ValueError:
            break
    return values


def infer_openbci_eeg_channel_count(numeric_columns: int, max_eeg_channels: int) -> int:
    """Infer EEG columns from OpenBCI numeric columns.

    OpenBCI RAW exports usually store sample index, EEG channels, then three
    accel/AUX values. The common EEG counts are 4 (Ganglion), 8 (Cyton), and
    16 (Cyton + Daisy).
    """

    remaining = max(0, numeric_columns - 1)
    if remaining >= 19:
        return min(16, max_eeg_channels)
    if remaining >= 11:
        return min(8, max_eeg_channels)
    if remaining >= 7:
        return min(4, max_eeg_channels)
    return min(remaining, max_eeg_channels)


def load_openbci_raw(path: Path, max_eeg_channels: int = 16) -> Tuple[np.ndarray, float, Dict[str, object]]:
    sample_rate = None
    rows: List[List[float]] = []
    column_counts: Counter[int] = Counter()
    skipped_rows = 0
    header_lines: List[str] = []

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            if text.startswith("%"):
                header_lines.append(text)
                match = OPENBCI_SAMPLE_RATE_RE.search(text)
                if match:
                    sample_rate = float(match.group(1))
                continue

            values = numeric_prefix(text.split(","))
            if len(values) < 5:
                skipped_rows += 1
                continue
            column_counts[len(values)] += 1
            rows.append(values)

    if not rows:
        raise RuntimeError(f"No numeric OpenBCI rows found in {path}")
    if sample_rate is None:
        raise RuntimeError(f"Missing OpenBCI sample-rate header in {path}")

    min_columns = min(len(row) for row in rows)
    if min_columns < 5:
        raise RuntimeError(f"Not enough columns in {path}")

    eeg_channel_count = infer_openbci_eeg_channel_count(min_columns, max_eeg_channels)
    if eeg_channel_count < 4:
        raise RuntimeError(f"Need at least four EEG columns in {path}, found {eeg_channel_count}")

    trimmed = np.asarray([row[: 1 + eeg_channel_count] for row in rows], dtype=np.float64)
    eeg_data = trimmed[:, 1 : 1 + eeg_channel_count].T

    metadata = {
        "source_format": "openbci_raw_txt",
        "path": str(path),
        "sample_rate_hz": float(sample_rate),
        "samples": int(eeg_data.shape[1]),
        "duration_seconds": float(eeg_data.shape[1] / sample_rate),
        "raw_eeg_channels": int(eeg_channel_count),
        "column_counts": {str(key): int(value) for key, value in sorted(column_counts.items())},
        "skipped_rows": int(skipped_rows),
        "header_preview": header_lines[:6],
    }
    return eeg_data, float(sample_rate), metadata


def load_milimbeeg_csv(path: Path, sample_rate: float) -> Tuple[np.ndarray, float, Dict[str, object]]:
    frame = pd.read_csv(path)
    if frame.shape[1] < 17:
        raise RuntimeError(f"Need index plus 16 EEG columns in MILimbEEG CSV: {path}")

    eeg_frame = frame.iloc[:, 1:17].apply(pd.to_numeric, errors="coerce")
    eeg_data = eeg_frame.to_numpy(dtype=np.float64).T

    metadata = {
        "source_format": "milimbeeg_csv",
        "path": str(path),
        "sample_rate_hz": float(sample_rate),
        "samples": int(eeg_data.shape[1]),
        "duration_seconds": float(eeg_data.shape[1] / sample_rate),
        "raw_eeg_channels": int(eeg_data.shape[0]),
        "csv_columns": [str(item) for item in frame.columns],
        "subject_id": path.parent.name,
        "task_code": parse_milimbeeg_task(path.name),
    }
    return eeg_data, float(sample_rate), metadata


def parse_milimbeeg_task(filename: str) -> str:
    match = re.search(r"R\d+([IM])(\d+)", filename.upper())
    if not match:
        return ""
    mode = "imagery" if match.group(1) == "I" else "motor"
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
    return f"{mode}:{task_map.get(match.group(2), match.group(2))}"


def load_eeg_file(path: Path, csv_sample_rate: float) -> Tuple[np.ndarray, float, Dict[str, object]]:
    if path.suffix.lower() == ".csv":
        return load_milimbeeg_csv(path, csv_sample_rate)
    return load_openbci_raw(path)


def channel_health(values: np.ndarray) -> Dict[str, float | bool]:
    finite = np.isfinite(values)
    finite_ratio = float(np.mean(finite)) if values.size else 0.0
    if not np.any(finite):
        return {
            "finite_ratio": finite_ratio,
            "mean_uv": 0.0,
            "std_uv": 0.0,
            "peak_to_peak_uv": 0.0,
            "zero_ratio": 1.0,
            "saturation_ratio": 1.0,
            "usable": False,
            "score": 0.0,
        }

    clean = values[finite]
    std_uv = float(np.std(clean))
    ptp_uv = float(np.ptp(clean))
    zero_ratio = float(np.mean(np.abs(clean) < 1e-9))
    saturation_ratio = float(np.mean(np.abs(clean) >= 180000.0))
    usable = (
        finite_ratio >= 0.98
        and std_uv >= 0.5
        and ptp_uv >= 2.0
        and zero_ratio <= 0.20
        and saturation_ratio <= 0.05
    )
    score = math.log1p(max(std_uv, 0.0)) * (1.0 - min(1.0, zero_ratio + saturation_ratio))
    if not usable:
        score *= 0.05
    return {
        "finite_ratio": finite_ratio,
        "mean_uv": float(np.mean(clean)),
        "std_uv": std_uv,
        "peak_to_peak_uv": ptp_uv,
        "zero_ratio": zero_ratio,
        "saturation_ratio": saturation_ratio,
        "usable": usable,
        "score": float(score),
    }


def select_channels(eeg_data: np.ndarray) -> Tuple[List[int], List[Dict[str, float | bool | int]], int]:
    metrics: List[Dict[str, float | bool | int]] = []
    for channel_idx in range(eeg_data.shape[0]):
        metric = channel_health(eeg_data[channel_idx])
        metric["channel"] = channel_idx + 1
        metrics.append(metric)

    usable_count = sum(1 for metric in metrics if metric["usable"])
    ranked = sorted(
        range(len(metrics)),
        key=lambda idx: (
            bool(metrics[idx]["usable"]),
            float(metrics[idx]["score"]),
            float(metrics[idx]["std_uv"]),
        ),
        reverse=True,
    )
    return ranked[:4], metrics, int(usable_count)


def choose_channels(
    eeg_data: np.ndarray,
    source_format: str,
    preset: str,
) -> Tuple[List[int], List[Dict[str, float | bool | int]], int, str]:
    selected_channels, channel_metrics, usable_channel_count = select_channels(eeg_data)
    applied_preset = "best4"

    if preset == "first4":
        selected_channels = list(range(min(4, eeg_data.shape[0])))
        applied_preset = "first4"
    elif preset == "frontal_temporal":
        if eeg_data.shape[0] >= 16:
            selected_channels = list(MILIMBEEG_FRONTAL_TEMPORAL_CHANNELS)
            applied_preset = "frontal_temporal"
    elif preset == "auto" and source_format == "milimbeeg_csv" and eeg_data.shape[0] >= 16:
        selected_channels = list(MILIMBEEG_FRONTAL_TEMPORAL_CHANNELS)
        applied_preset = "frontal_temporal"

    if len(selected_channels) < 4:
        selected_channels = selected_channels + [idx for idx in range(eeg_data.shape[0]) if idx not in selected_channels]
        selected_channels = selected_channels[:4]
    return selected_channels, channel_metrics, usable_channel_count, applied_preset


def iter_windows(total_samples: int, window_samples: int, step_samples: int) -> Iterable[Tuple[int, int]]:
    if total_samples < window_samples:
        return
    start = 0
    while start + window_samples <= total_samples:
        yield start, start + window_samples
        start += step_samples


def clean_float(value: object) -> object:
    if isinstance(value, (np.floating, float)):
        as_float = float(value)
        return as_float if math.isfinite(as_float) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(key): clean_float(val) for key, val in value.items()}
    if isinstance(value, list):
        return [clean_float(item) for item in value]
    return value


def predict_features(model, feature_names: List[str], features: Dict[str, float]) -> Dict[str, object]:
    missing = [name for name in feature_names if name not in features]
    if missing:
        return {"status": "missing_model_features", "missing_features": missing[:12]}

    if any(name in MODEL_FEATURE_NAMES for name in feature_names) and not features.get("eeg_quality_good", 1.0):
        return {
            "status": "low_eeg_quality",
            "quality_score": float(features.get("eeg_quality_score", 0.0)),
        }

    input_array = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names,
        dtype=np.float64,
    )
    level = int(model.predict(input_array)[0])
    probabilities = model.predict_proba(input_array)[0]
    classes = [int(item) for item in getattr(model, "classes_", [])]
    confidence = float(np.max(probabilities))
    if set(classes) == {0, 2} and confidence < 0.62:
        level = 1
    return {
        "status": "model",
        "level": int(level),
        "confidence": confidence,
        "class_probabilities": {
            str(cls): float(probabilities[idx]) for idx, cls in enumerate(classes)
        },
        "quality_score": float(features.get("eeg_quality_score", 0.0)),
        "line_noise_ratio": float(features.get("eeg_line_noise_ratio", 0.0)),
        "muscle_noise_ratio": float(features.get("eeg_muscle_noise_ratio", 0.0)),
        "bad_channel_count": int(float(features.get("eeg_bad_channel_count", 0.0))),
    }


def summarize_predictions(predictions: List[Dict[str, object]]) -> Dict[str, object]:
    statuses = Counter(str(item.get("status", "unknown")) for item in predictions)
    model_predictions = [item for item in predictions if item.get("status") == "model"]
    low_quality = [item for item in predictions if item.get("status") == "low_eeg_quality"]
    summary: Dict[str, object] = {
        "window_status_counts": dict(sorted(statuses.items())),
        "model_window_count": len(model_predictions),
    }
    if model_predictions:
        levels = Counter(str(item["level"]) for item in model_predictions)
        confidences = [float(item["confidence"]) for item in model_predictions]
        qualities = [float(item.get("quality_score", 0.0)) for item in model_predictions]
        summary.update(
            {
                "predicted_level_counts": dict(sorted(levels.items())),
                "confidence_mean": float(np.mean(confidences)),
                "confidence_min": float(np.min(confidences)),
                "confidence_max": float(np.max(confidences)),
                "quality_score_mean": float(np.mean(qualities)),
                "quality_score_min": float(np.min(qualities)),
                "quality_score_max": float(np.max(qualities)),
            }
        )
    if low_quality:
        qualities = [float(item.get("quality_score", 0.0)) for item in low_quality]
        summary["low_quality_score_mean"] = float(np.mean(qualities))
    return summary


def evaluate_file(
    path: Path,
    model,
    feature_names: List[str],
    window_samples: int,
    step_samples: int,
    require_usable_channels: bool,
    csv_sample_rate: float,
    channel_preset: str,
    sample_predictions_per_file: int,
) -> Dict[str, object]:
    eeg_data, sample_rate, metadata = load_eeg_file(path, csv_sample_rate)
    selected_channels, channel_metrics, usable_channel_count, applied_channel_preset = choose_channels(
        eeg_data,
        str(metadata.get("source_format", "")),
        channel_preset,
    )

    file_result: Dict[str, object] = {
        **metadata,
        "selected_channels_1based": [idx + 1 for idx in selected_channels],
        "channel_preset": applied_channel_preset,
        "usable_channel_count": usable_channel_count,
        "channel_metrics": channel_metrics,
        "window_samples": int(window_samples),
        "step_samples": int(step_samples),
        "model_feature_count": len(feature_names),
    }

    if require_usable_channels and usable_channel_count < 4:
        file_result.update(
            {
                "windows_total": 0,
                "summary": {
                    "window_status_counts": {"insufficient_usable_channels": 1},
                    "model_window_count": 0,
                },
            "sample_predictions": [],
            }
        )
        return file_result

    if eeg_data.shape[1] < window_samples:
        file_result.update(
            {
                "windows_total": 0,
                "summary": {
                    "window_status_counts": {"too_short": 1},
                    "model_window_count": 0,
                },
                "sample_predictions": [],
            }
        )
        return file_result

    extractor = EegFeatureExtractor()
    selected_data = eeg_data[selected_channels]
    predictions: List[Dict[str, object]] = []

    for start, end in iter_windows(selected_data.shape[1], window_samples, step_samples):
        window = selected_data[:, start:end]
        features = extractor.compute(window, sample_rate, range(4))
        if not features:
            predictions.append({"status": "feature_extraction_failed", "start_sample": start})
            continue
        prediction = predict_features(model, feature_names, features)
        prediction.update(
            {
                "start_sample": int(start),
                "end_sample": int(end),
                "start_seconds": float(start / sample_rate),
                "end_seconds": float(end / sample_rate),
            }
        )
        predictions.append(prediction)

    file_result.update(
        {
            "windows_total": len(predictions),
            "summary": summarize_predictions(predictions),
            "sample_predictions": predictions[:sample_predictions_per_file],
        }
    )
    return file_result


def collect_inputs(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    paths = sorted(
        path for path in input_path.rglob("*") if path.suffix.lower() in {".txt", ".csv"}
    )
    if not paths:
        raise RuntimeError(f"No .txt or .csv files found under {input_path}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--window-samples", type=int, default=256)
    parser.add_argument("--step-samples", type=int, default=128)
    parser.add_argument("--csv-sample-rate", type=float, default=125.0)
    parser.add_argument(
        "--channel-preset",
        choices=["auto", "best4", "first4", "frontal_temporal"],
        default="auto",
    )
    parser.add_argument("--sample-predictions-per-file", type=int, default=3)
    parser.add_argument(
        "--allow-unusable-channels",
        action="store_true",
        help="Run feature extraction even when fewer than four physically usable channels were detected.",
    )
    args = parser.parse_args()

    model_path = args.model_dir / "attention_model.joblib"
    feature_path = args.model_dir / "feature_names.joblib"
    if not model_path.exists() or not feature_path.exists():
        raise RuntimeError(f"Missing installed model files under {args.model_dir}")

    model = joblib.load(model_path)
    feature_names = list(joblib.load(feature_path))
    try:
        input_paths = collect_inputs(args.input)
    except RuntimeError:
        if args.input.resolve() != DEFAULT_INPUT_DIR.resolve():
            raise
        print(json.dumps({
            "status": "skipped",
            "reason": "public OpenBCI evaluation data is not installed",
            "input": str(args.input),
        }, indent=2))
        return

    files = [
        evaluate_file(
            path=path,
            model=model,
            feature_names=feature_names,
            window_samples=args.window_samples,
            step_samples=args.step_samples,
            require_usable_channels=not args.allow_unusable_channels,
            csv_sample_rate=args.csv_sample_rate,
            channel_preset=args.channel_preset,
            sample_predictions_per_file=args.sample_predictions_per_file,
        )
        for path in input_paths
    ]

    overall_statuses: Counter[str] = Counter()
    overall_levels: Counter[str] = Counter()
    for file_result in files:
        statuses = file_result.get("summary", {}).get("window_status_counts", {})
        overall_statuses.update({str(key): int(value) for key, value in statuses.items()})
        level_counts = file_result.get("summary", {}).get("predicted_level_counts", {})
        overall_levels.update({str(key): int(value) for key, value in level_counts.items()})

    report = {
        "model_dir": str(args.model_dir),
        "model_type": type(model).__name__,
        "model_classes": [int(item) for item in getattr(model, "classes_", [])],
        "feature_names": feature_names,
        "input": str(args.input),
        "file_count": len(files),
        "overall_window_status_counts": dict(sorted(overall_statuses.items())),
        "overall_predicted_level_counts": dict(sorted(overall_levels.items())),
        "files": files,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(clean_float(report), indent=2), encoding="utf-8")
    print(json.dumps(clean_float({
        "output": str(args.output),
        "file_count": report["file_count"],
        "overall_window_status_counts": report["overall_window_status_counts"],
        "overall_predicted_level_counts": report["overall_predicted_level_counts"],
    }), indent=2))


if __name__ == "__main__":
    main()
