"""Train the BBBD smart-classroom eye-only degraded variant."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from training_common import Gate, train_select_export


FEATURES = ["blink_freq"]
RATE = 128.0


def _id(pattern: str, value: str) -> str:
    match = re.search(pattern, value, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"cannot parse BIDS id from {value}")
    return match.group(1)


def prepare(root: Path, cache: Path, window_seconds: int = 15) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    files = sorted((root / "derivatives").rglob("*desc-blinkrate.tsv.gz"))
    if not files:
        raise FileNotFoundError(f"no BBBD blink-rate files found below {root}")
    window = int(RATE * window_seconds)
    skip = int(RATE * 5)
    rows = []
    for path in files:
        subject = _id(r"sub-([a-z0-9]+)", path.name)
        session = _id(r"ses-([a-z0-9]+)", path.name)
        if session not in {"01", "02", "1", "2"}:
            continue
        label = "engaged" if session in {"01", "1"} else "distracted"
        values = pd.read_csv(
            path, sep="\t", header=None, compression="gzip"
        ).iloc[:, 0].to_numpy(dtype=np.float64)
        values[~np.isfinite(values)] = np.nan
        values[(values < 0.0) | (values > 120.0)] = np.nan
        for start in range(skip, len(values) - skip - window + 1, window):
            part = values[start : start + window]
            if np.mean(np.isfinite(part)) < 0.8:
                continue
            rows.append(
                {
                    "subject": subject,
                    "session": session,
                    "label": label,
                    "source_file": path.name,
                    "start_second": start / RATE,
                    "blink_freq": float(np.nanmedian(part)),
                }
            )
    frame = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def train(root: Path, output: Path, cache: Path) -> dict[str, object]:
    frame = prepare(root, cache)
    return train_select_export(
        frame,
        FEATURES,
        "label",
        "subject",
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.15),
        output / "smart_classroom" / "bbbd-eye-v1",
        {
            "scene_id": "smart_classroom",
            "variant_id": "eye_bbbd",
            "window_seconds": 15,
            "stride_seconds_training": 15,
            "class_score_map": {"distracted": 0.0, "engaged": 100.0},
            "source": {
                "dataset": "Brain, Body, and Behavior Dataset (BBBD), experiment 2",
                "url": "https://www.nature.com/articles/s41597-026-07215-1",
                "zenodo_record": "19241964",
                "license": "CC BY 4.0",
                "participants": 31,
                "public_feature": "continuous blink rate derived from EyeLink events",
                "live_feature": "30-second browser-camera blink count per minute",
                "limitation": "Different eye trackers and blink detectors; personal baseline and quality gate remain required.",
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
        default=Path("data/public_scene_training/cache/bbbd_eye_features.pkl"),
    )
    args = parser.parse_args()
    result = train(args.root, args.output, args.cache)
    print({"status": result["status"], "selected": result["selected_model"]})


if __name__ == "__main__":
    main()
