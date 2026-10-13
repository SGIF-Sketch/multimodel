"""Device-portable eye and heart features for scene-model training.

The functions in this module deliberately emit only features that the live
application can also produce.  Dataset-specific measurements such as pupil
diameter, precise areas of interest, and HRV are not used as required model
inputs.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


EYE_FEATURES = ["blink_freq", "stability"]
HEART_FEATURES = ["hr_median", "hr_delta_baseline"]


def _finite(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def _bandpass(values: np.ndarray, sampling_rate: float, low: float, high: float) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    nyquist = sampling_rate / 2.0
    upper = min(high, nyquist * 0.95)
    if low <= 0 or upper <= low or array.shape[-1] < max(32, int(sampling_rate)):
        return array - np.nanmedian(array, axis=-1, keepdims=True)
    sos = butter(3, [low / nyquist, upper / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, array, axis=-1)


def ecg_hr_median(ecg: np.ndarray, sampling_rate: float) -> float | None:
    """Estimate median heart rate from a single-lead ECG window.

    This is a compact Pan-Tompkins-style detector: QRS-band filtering,
    differentiation/energy integration, and a refractory-period peak search.
    It is intentionally used only to derive the same median-HR feature emitted
    by the wristband runtime.
    """

    signal = _finite(ecg)
    if len(signal) < sampling_rate * 4:
        return None
    signal = _bandpass(signal, sampling_rate, 5.0, 20.0)
    derivative = np.diff(signal, prepend=signal[0])
    energy = derivative * derivative
    width = max(1, int(round(0.12 * sampling_rate)))
    integrated = np.convolve(energy, np.ones(width) / width, mode="same")
    median = float(np.median(integrated))
    mad = float(np.median(np.abs(integrated - median)))
    threshold = median + max(3.0 * mad, float(np.std(integrated)) * 0.35)
    peaks, _ = find_peaks(
        integrated,
        height=threshold,
        distance=max(1, int(round(0.30 * sampling_rate))),
        prominence=max(mad * 1.5, np.finfo(float).eps),
    )
    if len(peaks) < 3:
        return None
    intervals = np.diff(peaks) / float(sampling_rate)
    intervals = intervals[(intervals >= 0.30) & (intervals <= 2.0)]
    if len(intervals) < 2:
        return None
    bpm = 60.0 / intervals
    bpm = bpm[(bpm >= 35.0) & (bpm <= 200.0)]
    return float(np.median(bpm)) if len(bpm) else None


def eog_blink_frequency(eog: np.ndarray, sampling_rate: float) -> float | None:
    """Convert two-channel EOG into a coarse blinks-per-minute feature."""

    values = np.asarray(eog, dtype=np.float64)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or values.shape[1] < sampling_rate * 4:
        return None
    centered = values - np.nanmedian(values, axis=1, keepdims=True)
    # Blinks are generally common-mode in the two periocular channels.  Using
    # the mean avoids depending on the exact left/right EOG montage.
    signal = np.nanmean(centered, axis=0)
    signal = _bandpass(signal, sampling_rate, 0.5, 8.0)
    magnitude = np.abs(signal)
    median = float(np.median(magnitude))
    mad = float(np.median(np.abs(magnitude - median)))
    # Conservative thresholds reduce the double-counting that absolute EOG
    # waveforms can otherwise cause around a single blink peak.
    threshold = median + max(6.0 * mad, float(np.std(magnitude)) * 1.5)
    peaks, _ = find_peaks(
        magnitude,
        height=threshold,
        distance=max(1, int(round(0.50 * sampling_rate))),
        prominence=max(4.0 * mad, np.finfo(float).eps),
    )
    minutes = values.shape[1] / float(sampling_rate) / 60.0
    if minutes <= 0:
        return None
    return float(np.clip(len(peaks) / minutes, 0.0, 90.0))


def gaze_stability(
    gaze_xy: np.ndarray,
    *,
    screen_width: float = 1920.0,
    screen_height: float = 1080.0,
) -> float | None:
    """Map screen-pixel gaze dispersion to the live 0.2..0.98 stability scale."""

    values = np.asarray(gaze_xy, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        return None
    values = values[:, :2]
    valid = np.all(np.isfinite(values), axis=1)
    values = values[valid]
    if len(values) < 20:
        return None
    normalized = values / np.asarray([screen_width, screen_height], dtype=np.float64)
    center = np.median(normalized, axis=0)
    distances = np.sqrt(np.sum((normalized - center) ** 2, axis=1))
    # Match the live implementation: stability = 1 - mean radial dispersion / .5.
    # Winsorisation prevents isolated tracker dropouts dominating an entire window.
    limit = float(np.percentile(distances, 95))
    dispersion = float(np.mean(np.minimum(distances, limit)))
    return float(np.clip(1.0 - dispersion / 0.5, 0.2, 0.98))


def rate_hz_to_blinks_per_minute(values: np.ndarray) -> float | None:
    """Convert BBBD's continuous blink-rate derivative (events/s) to BPM."""

    finite = _finite(values)
    if not len(finite):
        return None
    return float(np.clip(np.median(finite) * 60.0, 0.0, 90.0))
