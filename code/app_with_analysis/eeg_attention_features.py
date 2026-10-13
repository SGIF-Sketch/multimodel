"""EEG feature extraction for attention and workload estimation.

The online app and training scripts should share this module so that EEG
features mean the same thing in live inference, saved sessions, and public
dataset pretraining.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np


EEG_BANDS: Mapping[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 50.0),
}

MODEL_BAND_ORDER: Tuple[str, ...] = ("alpha", "beta", "gamma", "delta", "theta")
MODEL_FEATURE_NAMES: List[str] = [
    f"{band}{channel_idx}"
    for channel_idx in range(4)
    for band in MODEL_BAND_ORDER
]

DERIVED_FEATURE_NAMES: List[str] = [
    "eeg_delta_mean",
    "eeg_theta_mean",
    "eeg_alpha_mean",
    "eeg_beta_mean",
    "eeg_gamma_mean",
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
    "eeg_workload_index",
]

QUALITY_FEATURE_NAMES: List[str] = [
    "eeg_valid",
    "eeg_quality_score",
    "eeg_quality_good",
    "eeg_bad_channel_count",
    "eeg_line_noise_ratio",
    "eeg_muscle_noise_ratio",
    "eeg_baseline_ready",
    "eeg_baseline_windows",
]

EPS = 1e-9


def largest_power_of_two_at_most(value: int) -> int:
    value = int(value)
    if value < 1:
        return 0
    return 1 << (value.bit_length() - 1)


def _safe_float(value: float, default: float = 0.0) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    return result if np.isfinite(result) else default


def prepare_signal(signal: Sequence[float]) -> np.ndarray | None:
    values = np.asarray(signal, dtype=np.float64)
    finite = np.isfinite(values)
    if values.size < 64 or not np.any(finite):
        return None
    if not np.all(finite):
        fill_value = float(np.median(values[finite]))
        values = np.where(finite, values, fill_value)
    values = values - float(np.mean(values))
    if float(np.std(values)) < 1e-6:
        return None
    return values


def raw_channel_artifact_metrics(signal: Sequence[float]) -> Dict[str, float]:
    values = np.asarray(signal, dtype=np.float64)
    finite = np.isfinite(values)
    if values.size == 0 or not np.any(finite):
        return {
            "finite_ratio": 0.0,
            "zero_ratio": 1.0,
            "saturation_ratio": 1.0,
            "std_uv": 0.0,
            "peak_to_peak_uv": 0.0,
        }

    clean = values[finite]
    return {
        "finite_ratio": float(np.mean(finite)),
        "zero_ratio": float(np.mean(np.abs(clean) < 1e-9)),
        "saturation_ratio": float(np.mean(np.abs(clean) >= 180000.0)),
        "std_uv": float(np.std(clean)),
        "peak_to_peak_uv": float(np.ptp(clean)),
    }


def welch_psd(signal: np.ndarray, sampling_rate: float) -> Tuple[np.ndarray, np.ndarray]:
    nfft = largest_power_of_two_at_most(signal.size)
    if nfft < 64:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    step = max(1, nfft // 2)
    if signal.size >= nfft + step:
        starts = range(0, signal.size - nfft + 1, step)
    else:
        starts = (signal.size - nfft,)

    window = np.hanning(nfft)
    scale = float(sampling_rate) * float(np.sum(window * window))
    spectra = []
    for start in starts:
        chunk = signal[start : start + nfft]
        chunk = chunk - float(np.mean(chunk))
        fft = np.fft.rfft(chunk * window, n=nfft)
        spectra.append((np.abs(fft) ** 2) / max(scale, EPS))

    psd = np.mean(np.vstack(spectra), axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sampling_rate))
    return freqs, psd


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    if freqs.size == 0 or psd.size == 0 or high <= low:
        return 0.0
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return 0.0
    return _safe_float(np.trapz(psd[mask], freqs[mask]))


@dataclass
class EegFeatureExtractor:
    """Stateful EEG feature extractor with a lightweight baseline buffer."""

    baseline_window_count: int = 30
    min_quality_for_baseline: float = 0.55
    baseline_values: MutableMapping[str, deque] = field(init=False)

    def __post_init__(self) -> None:
        self.baseline_values = defaultdict(lambda: deque(maxlen=self.baseline_window_count))

    @property
    def baseline_windows(self) -> int:
        if not self.baseline_values:
            return 0
        return min(len(values) for values in self.baseline_values.values())

    @property
    def baseline_ready(self) -> bool:
        return self.baseline_windows >= self.baseline_window_count

    def reset_baseline(self) -> None:
        self.baseline_values.clear()

    def compute(
        self,
        data: np.ndarray,
        sampling_rate: float,
        eeg_channels: Iterable[int],
    ) -> Dict[str, float]:
        if data is None:
            return {}
        values = np.asarray(data, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] < 64:
            return {}

        selected_channels = list(eeg_channels)[:4]
        if len(selected_channels) < 4:
            return {}

        nyquist = float(sampling_rate) / 2.0
        feature_high = min(50.0, nyquist - 1.0)
        if feature_high <= 31.0:
            return {}

        features: Dict[str, float] = {}
        band_means: MutableMapping[str, List[float]] = defaultdict(list)
        relative_means: MutableMapping[str, List[float]] = defaultdict(list)
        channel_quality_scores: List[float] = []
        bad_channel_count = 0
        line_ratios: List[float] = []
        muscle_ratios: List[float] = []

        frontal_theta_z: List[float] = []
        posterior_alpha_z: List[float] = []

        for channel_idx, channel in enumerate(selected_channels):
            if channel < 0 or channel >= values.shape[0]:
                return {}
            artifact_metrics = raw_channel_artifact_metrics(values[channel])
            disconnected_or_saturated = (
                artifact_metrics["finite_ratio"] < 0.98
                or artifact_metrics["zero_ratio"] > 0.20
                or artifact_metrics["saturation_ratio"] > 0.05
                or artifact_metrics["std_uv"] < 0.5
                or artifact_metrics["peak_to_peak_uv"] < 2.0
            )
            signal = prepare_signal(values[channel])
            if signal is None:
                bad_channel_count += 1
                continue

            freqs, psd = welch_psd(signal, sampling_rate)
            total_power = band_power(freqs, psd, 1.0, feature_high)
            line_noise = band_power(freqs, psd, 49.0, min(51.0, nyquist - 1.0))
            if nyquist > 62.0:
                line_noise += band_power(freqs, psd, 59.0, 61.0)
            muscle_power = band_power(freqs, psd, 35.0, feature_high)
            line_ratio = float(line_noise / (total_power + EPS))
            muscle_ratio = float(muscle_power / (total_power + EPS))
            line_ratios.append(line_ratio)
            muscle_ratios.append(muscle_ratio)

            rms = float(np.sqrt(np.mean(signal * signal)))
            quality = 1.0
            if rms > 250.0:
                quality -= 0.25
            if rms < 1.0:
                quality -= 0.45
            if line_ratio > 0.25:
                quality -= 0.20
            if muscle_ratio > 0.40:
                quality -= 0.20
            if artifact_metrics["zero_ratio"] > 0.05:
                quality -= 0.20
            if artifact_metrics["saturation_ratio"] > 0.01:
                quality -= 0.20
            if total_power <= EPS:
                quality -= 0.35
            quality = float(max(0.0, min(1.0, quality)))
            channel_quality_scores.append(quality)
            if disconnected_or_saturated or line_ratio > 0.50 or muscle_ratio > 0.80 or quality < 0.45:
                bad_channel_count += 1

            channel_band_powers: Dict[str, float] = {}
            for band_name, (low, high) in EEG_BANDS.items():
                band_high = min(high, feature_high)
                if band_high <= low:
                    continue
                power = max(0.0, band_power(freqs, psd, low, band_high))
                channel_band_powers[band_name] = power
                features[f"{band_name}{channel_idx}"] = power
                band_means[band_name].append(power)
                relative = float(power / (total_power + EPS))
                features[f"{band_name}{channel_idx}_rel"] = relative
                relative_means[band_name].append(relative)

        if not all(name in features for name in MODEL_FEATURE_NAMES):
            return {}

        for band_name in EEG_BANDS:
            values_for_band = band_means.get(band_name) or []
            rel_values_for_band = relative_means.get(band_name) or []
            if values_for_band:
                features[f"eeg_{band_name}_mean"] = float(np.mean(values_for_band))
            if rel_values_for_band:
                features[f"eeg_{band_name}_rel_mean"] = float(np.mean(rel_values_for_band))

        quality_score = float(np.mean(channel_quality_scores)) if channel_quality_scores else 0.0
        self._update_baseline(features, quality_score)
        self._add_z_scores(features)

        for channel_idx in (0, 1):
            value = features.get(f"theta{channel_idx}_z")
            if value is not None:
                frontal_theta_z.append(float(value))
        for channel_idx in (2, 3):
            value = features.get(f"alpha{channel_idx}_z")
            if value is not None:
                posterior_alpha_z.append(float(value))

        alpha = features.get("eeg_alpha_mean", 0.0)
        beta = features.get("eeg_beta_mean", 0.0)
        theta = features.get("eeg_theta_mean", 0.0)
        features["eeg_beta_alpha_ratio"] = float(beta / (alpha + EPS))
        features["eeg_beta_theta_ratio"] = float(beta / (theta + EPS))
        features["eeg_theta_beta_ratio"] = float(theta / (beta + EPS))
        features["eeg_theta_alpha_ratio"] = float(theta / (alpha + EPS))
        features["eeg_engagement_index"] = float(beta / (alpha + theta + EPS))
        features["eeg_focus_index"] = float((2.0 * beta) / (alpha + theta + EPS))
        features["eeg_fatigue_index"] = float(theta / (beta + EPS))
        features["eeg_workload_index"] = float(
            (np.mean(frontal_theta_z) if frontal_theta_z else 0.0)
            - (np.mean(posterior_alpha_z) if posterior_alpha_z else 0.0)
        )
        features["eeg_valid"] = 1.0
        features["eeg_quality_score"] = quality_score
        features["eeg_quality_good"] = 1.0 if quality_score >= 0.45 and bad_channel_count == 0 else 0.0
        features["eeg_bad_channel_count"] = float(bad_channel_count)
        features["eeg_line_noise_ratio"] = float(np.mean(line_ratios)) if line_ratios else 0.0
        features["eeg_muscle_noise_ratio"] = float(np.mean(muscle_ratios)) if muscle_ratios else 0.0
        features["eeg_baseline_ready"] = 1.0 if self.baseline_ready else 0.0
        features["eeg_baseline_windows"] = float(self.baseline_windows)
        return features

    def _update_baseline(self, features: Mapping[str, float], quality_score: float) -> None:
        if self.baseline_ready or quality_score < self.min_quality_for_baseline:
            return
        for name in MODEL_FEATURE_NAMES:
            self.baseline_values[name].append(float(np.log(features[name] + EPS)))

    def _baseline_stats(self, name: str) -> Tuple[float, float] | None:
        values = self.baseline_values.get(name)
        if not values or len(values) < 3:
            return None
        arr = np.asarray(values, dtype=np.float64)
        median = float(np.median(arr))
        mad = float(np.median(np.abs(arr - median)))
        scale = max(1.4826 * mad, 1e-6)
        return median, scale

    def _add_z_scores(self, features: Dict[str, float]) -> None:
        for name in MODEL_FEATURE_NAMES:
            stats = self._baseline_stats(name)
            z_name = f"{name}_z"
            if stats is None:
                features[z_name] = 0.0
                continue
            median, scale = stats
            features[z_name] = float((np.log(features[name] + EPS) - median) / scale)
