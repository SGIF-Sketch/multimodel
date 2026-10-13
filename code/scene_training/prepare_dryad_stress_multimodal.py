"""Convert the Dryad EEG+ECG stress workbooks into deployable scene features.

The public workbook contains one synchronized observation per participant for
eyes-open rest (EO), low-stress arithmetic (AC1), and high-stress arithmetic
(AC2).  Only features that have a direct live equivalent are exported: broad
EEG band powers/ratios and mean heart rate.  HRV and gender are deliberately
excluded from the deployable feature table.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook


CHANNELS = ("Fp 1", "Fp 2", "P 3", "P 4")
BANDS = ("delta", "theta", "alpha", "beta1", "beta2", "gamma1", "gamma2")
EPS = 1e-12


def _subject_number(value: object) -> int:
    match = re.search(r"\d+", str(value))
    if not match:
        raise ValueError(f"invalid subject identifier: {value!r}")
    return int(match.group())


def _sheet_values(path: Path, sheet_name: str) -> list[tuple[object, ...]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(workbook[sheet_name].iter_rows(values_only=True))
    finally:
        workbook.close()


def _read_eeg(path: Path) -> dict[tuple[int, str], dict[str, float]]:
    rows = _sheet_values(path, "Non Normalize")
    electrode_names = [str(value) if value is not None else "" for value in rows[1][3:59]]
    selected_columns: dict[str, list[int]] = {band: [] for band in BANDS}
    for band_index, band in enumerate(BANDS):
        start = 3 + band_index * 8
        for channel in CHANNELS:
            offset = electrode_names[band_index * 8 : band_index * 8 + 8].index(channel)
            selected_columns[band].append(start + offset)

    output: dict[tuple[int, str], dict[str, float]] = {}
    segment = ""
    for row in rows[2:]:
        if row[0] is not None:
            segment = str(row[0]).strip().upper()
        if segment not in {"EO", "AC1", "AC2"} or row[1] is None:
            continue
        subject = _subject_number(row[1])
        channel_power: dict[str, np.ndarray] = {}
        for band, columns in selected_columns.items():
            channel_power[band] = np.asarray([float(row[index]) for index in columns])
        deployment_bands = {
            "delta": channel_power["delta"],
            "theta": channel_power["theta"],
            "alpha": channel_power["alpha"],
            "beta": channel_power["beta1"] + channel_power["beta2"],
            # The source's 30-60 Hz gamma-1 band is the closest public match
            # to the live extractor's 30-45/50 Hz gamma band.
            "gamma": channel_power["gamma1"],
        }
        total = sum(deployment_bands.values())
        relative = {
            name: float(np.mean(values / (total + EPS)))
            for name, values in deployment_bands.items()
        }
        absolute = {name: float(np.mean(values)) for name, values in deployment_bands.items()}
        alpha = absolute["alpha"]
        beta = absolute["beta"]
        theta = absolute["theta"]
        output[(subject, segment)] = {
            **{f"eeg_{name}_rel_mean": value for name, value in relative.items()},
            "eeg_beta_alpha_ratio": beta / (alpha + EPS),
            "eeg_beta_theta_ratio": beta / (theta + EPS),
            "eeg_theta_beta_ratio": theta / (beta + EPS),
            "eeg_theta_alpha_ratio": theta / (alpha + EPS),
            "eeg_engagement_index": beta / (alpha + theta + EPS),
            "eeg_focus_index": (2.0 * beta) / (alpha + theta + EPS),
            "eeg_fatigue_index": theta / (beta + EPS),
        }
    return output


def _read_heart(path: Path) -> dict[tuple[int, str], float]:
    output: dict[tuple[int, str], float] = {}
    for segment in ("EO", "AC1", "AC2"):
        rows = _sheet_values(path, segment)
        for row in rows[1:]:
            if row[0] is None or row[2] is None:
                continue
            output[(_subject_number(row[0]), segment)] = float(row[2])
    return output


def prepare(root: Path, output: Path) -> Path:
    eeg = _read_eeg(root / "EEG (EO, AC1, AC2).xlsx")
    heart = _read_heart(root / "ECG (EO, AC1, AC2).xlsx")
    keys = sorted(set(eeg) & set(heart))
    if len(keys) != 120:
        raise RuntimeError(f"expected 120 synchronized subject/phase rows, found {len(keys)}")

    rows = []
    for subject, segment in keys:
        baseline = heart[(subject, "EO")]
        rows.append(
            {
                "subject": f"{subject:02d}",
                "phase": segment,
                **eeg[(subject, segment)],
                # The workbook publishes phase-level mean HR.  It is mapped
                # to the live window median HR, while HRV-only fields are not used.
                "hr_median": heart[(subject, segment)],
                "hr_delta_baseline": heart[(subject, segment)] - baseline,
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} synchronized rows for 40 participants to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_scene_training/cache/dryad_stress_multimodal_features.csv"),
    )
    args = parser.parse_args()
    prepare(args.root, args.output)


if __name__ == "__main__":
    main()
