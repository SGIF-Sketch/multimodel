"""Train the rest-scene wrist model from QoL_Stress relax/stress phases."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from training_common import Gate, train_select_export


FEATURES = [
    "gsr_arousal_z",
    "hr_delta_baseline",
    "hr_median",
]
WINDOW_SECONDS = 30
STRIDE_SECONDS = 15


def _timed_scl(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame[frame.time_sec.ge(0)]
        .groupby("time_sec", as_index=False)["scl_avg"]
        .mean()
        .sort_values("time_sec")
    )


def prepare(archive_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open("data/eda.csv") as handle:
            eda = pd.read_csv(handle)
        with archive.open("data/ecg.csv") as handle:
            ecg = pd.read_csv(handle)

    eda = eda[
        eda.valid_data.astype(bool)
        & eda.phase.isin(["relax", "stress"])
        & np.isfinite(eda.scl_avg.astype(float))
    ].copy()
    ecg = ecg[
        ecg.phase.isin(["relax", "stress"])
        & ecg.heart_rate.between(35.0, 220.0)
    ].copy()

    eda_phases = eda.groupby(["username", "phase"]).size().unstack(fill_value=0)
    ecg_phases = ecg.groupby(["username", "phase"]).size().unstack(fill_value=0)
    eligible = sorted(
        set(eda_phases[(eda_phases > 0).all(axis=1)].index)
        & set(ecg_phases[(ecg_phases > 0).all(axis=1)].index)
    )
    rows: list[dict[str, object]] = []
    for subject in eligible:
        subject_eda = eda[eda.username.eq(subject)]
        subject_ecg = ecg[ecg.username.eq(subject)]
        relax_timed = _timed_scl(subject_eda[subject_eda.phase.eq("relax")])
        relax_hr = subject_ecg[subject_ecg.phase.eq("relax")].heart_rate.to_numpy(
            dtype=np.float64
        )
        if len(relax_timed) < 12 or not len(relax_hr):
            continue
        baseline_end = float(relax_timed.time_sec.iloc[0]) + 60.0
        baseline_eda = relax_timed[relax_timed.time_sec.le(baseline_end)].scl_avg.to_numpy(
            dtype=np.float64
        )
        if len(baseline_eda) < 8:
            continue
        gsr_baseline = float(np.median(baseline_eda))
        gsr_iqr = max(
            float(np.percentile(baseline_eda, 75) - np.percentile(baseline_eda, 25)),
            1e-6,
        )
        hr_baseline = float(np.median(relax_hr))
        for phase in ("relax", "stress"):
            phase_eda = _timed_scl(subject_eda[subject_eda.phase.eq(phase)])
            phase_hr = subject_ecg[subject_ecg.phase.eq(phase)].heart_rate.to_numpy(
                dtype=np.float64
            )
            if len(phase_eda) < 8 or not len(phase_hr):
                continue
            hr_median = float(np.median(phase_hr))
            start = float(phase_eda.time_sec.iloc[0])
            final = float(phase_eda.time_sec.iloc[-1])
            while start + WINDOW_SECONDS <= final:
                window = phase_eda[
                    phase_eda.time_sec.between(start, start + WINDOW_SECONDS)
                ]
                if len(window) >= 6:
                    gsr_median = float(np.median(window.scl_avg))
                    rows.append(
                        {
                            "subject": subject,
                            "phase": phase,
                            "window_start_seconds": start,
                            "label": "relaxed" if phase == "relax" else "stress",
                            "gsr_arousal_z": float(
                                np.clip(
                                    (gsr_median - gsr_baseline) / gsr_iqr,
                                    -20.0,
                                    20.0,
                                )
                            ),
                            "hr_delta_baseline": hr_median - hr_baseline,
                            "hr_median": hr_median,
                        }
                    )
                start += STRIDE_SECONDS
    return pd.DataFrame(rows)


def train(archive_path: Path, output: Path) -> dict[str, object]:
    frame = prepare(archive_path)
    source = {
        "dataset": "QoL_Stress: A Multimodal Dataset of Physiological and Self-Reported Stress Responses",
        "version": "1.0.0",
        "url": "https://zenodo.org/records/20757481",
        "doi": "10.5281/zenodo.20757481",
        "license": "CC BY 4.0",
        "participants": int(frame.subject.nunique()),
        "source_task": "guided relaxation followed by Stroop and Geometry Dash stress induction",
        "personal_baseline": "first 60 seconds of participant relaxation phase; median and IQR",
        "target_gap": "phase order was fixed and heart rate is phase-level; this validates relaxation-versus-stress association, not post-stress recovery speed",
    }
    result = train_select_export(
        frame,
        FEATURES,
        "label",
        "subject",
        # The phase-normalized features make this task unusually separable;
        # require stronger calibration than the generic scene gate so a
        # perfect-looking but poorly calibrated candidate is not promoted.
        Gate(macro_f1=0.65, roc_auc=0.70, ece=0.10),
        output / "rest_recovery" / "qol-stress-wrist-v1",
        {
            "scene_id": "rest_recovery",
            "variant_id": "wrist_qol_stress",
            "window_seconds": WINDOW_SECONDS,
            "stride_seconds_training": STRIDE_SECONDS,
            "class_score_map": {"stress": 0.0, "relaxed": 100.0},
            "source": source,
            "label_semantics": (
                "guided relaxation=relaxed; cognitive/game stress phase=stress; "
                "the output is a relaxation-state model index, not a recovery diagnosis"
            ),
        },
        tune_binary_threshold=True,
    )
    print(
        {
            "status": result["status"],
            "selected": result["selected_model"],
            "subjects": int(frame.subject.nunique()),
            "samples": len(frame),
        },
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/public_scene_training/downloads/qol_stress.zip"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    args = parser.parse_args()
    train(args.archive, args.output)


if __name__ == "__main__":
    main()
