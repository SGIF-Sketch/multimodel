"""EEG features shared with the live four-channel inference implementation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


APP_ROOT = Path(__file__).resolve().parents[1] / "app_with_analysis"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from eeg_attention_features import EegFeatureExtractor  # noqa: E402
from eeg_attention_features import EEG_BANDS, EPS, band_power, largest_power_of_two_at_most  # noqa: E402


EEG_SCENE_FEATURES = [
    "eeg_delta_rel_mean",
    "eeg_theta_rel_mean",
    "eeg_alpha_rel_mean",
    "eeg_beta_rel_mean",
    "eeg_gamma_rel_mean",
    "eeg_beta_alpha_ratio",
    "eeg_beta_theta_ratio",
    "eeg_theta_beta_ratio",
    "eeg_theta_alpha_ratio",
    "eeg_engagement_index",
    "eeg_focus_index",
    "eeg_fatigue_index",
]


def extract_eeg_scene_features(
    data: np.ndarray,
    sampling_rate: float,
    *,
    unit: str = "volts",
) -> dict[str, float] | None:
    """Extract the exact aggregate features emitted by the live application."""
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 4:
        raise ValueError("data must be four channels ordered Fp1,Fp2,TP9,TP10")
    if unit == "volts":
        values = values * 1_000_000.0
    elif unit != "microvolts":
        raise ValueError(f"unsupported EEG unit: {unit}")
    extractor = EegFeatureExtractor(baseline_window_count=30)
    features = extractor.compute(values, float(sampling_rate), range(4))
    if not features or not all(name in features for name in EEG_SCENE_FEATURES):
        return None
    return {name: float(features[name]) for name in EEG_SCENE_FEATURES}


def extract_eeg_scene_features_batch(
    data: np.ndarray, sampling_rate: float
) -> list[dict[str, float]]:
    """Vectorized equivalent for many fixed-length four-channel windows.

    This follows the online extractor's Hann/Welch window selection and band
    definitions. It is used only to make large public-dataset preparation
    practical; inference continues to use ``EegFeatureExtractor`` directly.
    """
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != 4 or values.shape[2] < 64:
        raise ValueError("data must have shape windows x 4 x samples")
    nfft = largest_power_of_two_at_most(values.shape[2])
    if nfft < 64:
        return []
    step = max(1, nfft // 2)
    if values.shape[2] >= nfft + step:
        starts = list(range(0, values.shape[2] - nfft + 1, step))
    else:
        starts = [values.shape[2] - nfft]
    chunks = np.stack([values[:, :, start : start + nfft] for start in starts], axis=2)
    chunks = chunks - np.mean(chunks, axis=-1, keepdims=True)
    window = np.hanning(nfft)
    scale = float(sampling_rate) * float(np.sum(window * window))
    spectra = np.fft.rfft(chunks * window, n=nfft, axis=-1)
    psd = np.mean((np.abs(spectra) ** 2) / max(scale, EPS), axis=2)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sampling_rate))
    feature_high = min(50.0, float(sampling_rate) / 2.0 - 1.0)

    def integrate(low: float, high: float) -> np.ndarray:
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            return np.zeros(values.shape[:2], dtype=np.float64)
        return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)

    total = integrate(1.0, feature_high)
    band_values = {}
    relative = {}
    for name, (low, high) in EEG_BANDS.items():
        power = np.maximum(0.0, integrate(low, min(high, feature_high)))
        band_values[name] = np.mean(power, axis=1)
        relative[name] = np.mean(power / (total + EPS), axis=1)

    alpha = band_values["alpha"]
    beta = band_values["beta"]
    theta = band_values["theta"]
    arrays = {
        **{f"eeg_{name}_rel_mean": relative[name] for name in EEG_BANDS},
        "eeg_beta_alpha_ratio": beta / (alpha + EPS),
        "eeg_beta_theta_ratio": beta / (theta + EPS),
        "eeg_theta_beta_ratio": theta / (beta + EPS),
        "eeg_theta_alpha_ratio": theta / (alpha + EPS),
        "eeg_engagement_index": beta / (alpha + theta + EPS),
        "eeg_focus_index": (2.0 * beta) / (alpha + theta + EPS),
        "eeg_fatigue_index": theta / (beta + EPS),
    }
    return [
        {name: float(arrays[name][index]) for name in EEG_SCENE_FEATURES}
        for index in range(values.shape[0])
    ]
