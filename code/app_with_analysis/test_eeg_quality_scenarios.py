"""Smoke-test EEG quality gates with synthetic no-wear and artifact scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import app  # noqa: E402
from eeg_attention_features import EegFeatureExtractor  # noqa: E402


PROJECT_ROOT = APP_DIR.parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "public_openbci_test" / "experiments" / "eeg_quality_scenarios.json"


def scenario_data(name: str, sampling_rate: float, samples: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(samples, dtype=np.float64) / sampling_rate
    if name == "flat_zero":
        return np.zeros((4, samples), dtype=np.float64)
    if name == "saturated_ads":
        return np.full((4, samples), 187500.0, dtype=np.float64) + rng.normal(0.0, 0.01, (4, samples))
    if name == "one_channel_disconnected":
        data = np.vstack([
            20.0 * np.sin(2 * np.pi * 10.0 * t),
            18.0 * np.sin(2 * np.pi * 12.0 * t),
            12.0 * np.sin(2 * np.pi * 18.0 * t),
            np.zeros_like(t),
        ])
        data[:3] += rng.normal(0.0, 1.0, (3, samples))
        return data
    if name == "low_amplitude_noise":
        return rng.normal(0.0, 0.2, (4, samples))
    if name == "mains_hum":
        return 120.0 * np.sin(2 * np.pi * 50.0 * t)[None, :] + rng.normal(0.0, 3.0, (4, samples))
    if name == "physiological_like":
        data = []
        for phase in [0.0, 0.6, 1.2, 1.8]:
            signal = (
                18.0 * np.sin(2 * np.pi * 10.0 * t + phase)
                + 10.0 * np.sin(2 * np.pi * 18.0 * t + phase)
                + 5.0 * np.sin(2 * np.pi * 6.0 * t + phase)
            )
            data.append(signal)
        return np.vstack(data) + rng.normal(0.0, 2.0, (4, samples))
    raise ValueError(name)


def evaluate_scenario(name: str, sampling_rate: float, samples: int) -> Dict[str, object]:
    data = scenario_data(name, sampling_rate, samples)
    extractor = EegFeatureExtractor(baseline_window_count=1)
    eeg_features = extractor.compute(data, sampling_rate, [0, 1, 2, 3])
    if eeg_features:
        eeg_features["eeg_age_seconds"] = 0.0
    features = app.calculate_features({}, {}, eeg_features)
    result = app.predict_attention(features)
    return {
        "scenario": name,
        "feature_extracted": bool(eeg_features),
        "eeg_valid": bool(result.get("eeg_valid")),
        "eeg_used": bool(result.get("eeg_used")),
        "fallback_reason": result.get("fallback_reason", ""),
        "analysis_mode": result.get("analysis_mode", ""),
        "level": result.get("level"),
        "confidence": result.get("confidence"),
        "eeg_quality_score": result.get("eeg_quality_score"),
        "eeg_quality_good": result.get("eeg_quality_good"),
        "eeg_line_noise_ratio": result.get("eeg_line_noise_ratio"),
        "eeg_muscle_noise_ratio": result.get("eeg_muscle_noise_ratio"),
        "eeg_domain_shift_level": result.get("eeg_domain_shift_level"),
        "eeg_domain_shift_score": result.get("eeg_domain_shift_score"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sampling-rate", type=float, default=250.0)
    parser.add_argument("--samples", type=int, default=512)
    args = parser.parse_args()

    names = [
        "flat_zero",
        "saturated_ads",
        "one_channel_disconnected",
        "low_amplitude_noise",
        "mains_hum",
        "physiological_like",
    ]
    results = [evaluate_scenario(name, args.sampling_rate, args.samples) for name in names]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
