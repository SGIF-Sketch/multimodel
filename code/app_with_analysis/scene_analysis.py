"""Passive multi-scene inference runtime.

Only model artifacts declared by a scene manifest are eligible for inference.
The runtime deliberately has no heuristic state fallback: when no validated
artifact matches the available modalities it returns an explicit non-result.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import csv
import json
from pathlib import Path
import time
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd


SCENE_ORDER = (
    "driving_simulation",
    "smart_classroom",
    "office_state",
    "rest_recovery",
)
MODALITIES = ("eeg", "eye", "wrist")

BASELINE_SECONDS = 60.0
BASELINE_MIN_SAMPLES = 20
BASELINE_MAX_AGE_SECONDS = 30.0 * 60.0
MODALITY_GAP_RESET_SECONDS = 15.0


def _finite(value: Any, default: float | None = None) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if np.isfinite(numeric) else default


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _safe_resolve(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    return path


@dataclass
class BaselineTracker:
    started_at: float = 0.0
    last_valid_at: float = 0.0
    completed_at: float = 0.0
    samples: deque = field(default_factory=lambda: deque(maxlen=240))

    def reset(self) -> None:
        self.started_at = 0.0
        self.last_valid_at = 0.0
        self.completed_at = 0.0
        self.samples.clear()

    def observe(self, values: Mapping[str, Any], now: float) -> None:
        if self.last_valid_at and now - self.last_valid_at > MODALITY_GAP_RESET_SECONDS:
            self.reset()
        if self.completed_at and now - self.completed_at > BASELINE_MAX_AGE_SECONDS:
            self.reset()
        numeric = {
            key: value
            for key, raw in values.items()
            if (value := _finite(raw)) is not None
        }
        if not numeric:
            return
        # A completed personal baseline is immutable for its 30-minute life.
        # Keep the modality heartbeat fresh, but do not let later scene data
        # silently drift the baseline statistics.
        if self.completed_at:
            self.last_valid_at = now
            return
        if not self.started_at:
            self.started_at = now
        self.last_valid_at = now
        self.samples.append(numeric)
        if self.progress(now) >= 1.0 and len(self.samples) >= BASELINE_MIN_SAMPLES and not self.completed_at:
            self.completed_at = now

    def mark_missing(self, now: float) -> None:
        if self.last_valid_at and now - self.last_valid_at > MODALITY_GAP_RESET_SECONDS:
            self.reset()

    def ready(self, now: float) -> bool:
        if not self.completed_at:
            return False
        if now - self.completed_at > BASELINE_MAX_AGE_SECONDS:
            self.reset()
            return False
        return True

    def progress(self, now: float) -> float:
        if self.completed_at:
            return 1.0
        if not self.started_at:
            return 0.0
        time_progress = (now - self.started_at) / BASELINE_SECONDS
        sample_progress = len(self.samples) / BASELINE_MIN_SAMPLES
        return _clamp(min(time_progress, sample_progress))

    def stats(self) -> dict[str, dict[str, float]]:
        values: dict[str, list[float]] = defaultdict(list)
        for sample in self.samples:
            for key, value in sample.items():
                values[key].append(float(value))
        result = {}
        for key, items in values.items():
            array = np.asarray(items, dtype=np.float64)
            result[key] = {
                "mean": float(np.mean(array)),
                "median": float(np.median(array)),
                "std": max(float(np.std(array)), 1e-6),
                "q25": float(np.percentile(array, 25)),
                "q75": float(np.percentile(array, 75)),
                "iqr": max(float(np.percentile(array, 75) - np.percentile(array, 25)), 1e-6),
            }
        return result


@dataclass
class SceneSessionRuntime:
    selected_scene_id: str = "smart_classroom"
    baselines: dict[str, BaselineTracker] = field(
        default_factory=lambda: {name: BaselineTracker() for name in MODALITIES}
    )
    smoothed_scores: dict[str, float] = field(default_factory=dict)
    stable_levels: dict[str, int] = field(default_factory=dict)
    pending_levels: dict[str, tuple[int, int]] = field(default_factory=dict)
    active_variants: dict[str, str] = field(default_factory=dict)
    feature_history: deque = field(default_factory=lambda: deque(maxlen=600))

    def select(self, scene_id: str) -> None:
        self.selected_scene_id = scene_id

    @staticmethod
    def variant_state_key(scene_id: str, variant_id: str) -> str:
        return f"{scene_id}:{variant_id}"

    def activate_variant(self, scene_id: str, variant_id: str) -> tuple[str, bool]:
        """Activate a model without carrying smoothing across model scales."""
        previous = self.active_variants.get(scene_id)
        changed = previous is not None and previous != variant_id
        state_key = self.variant_state_key(scene_id, variant_id)
        if previous != variant_id:
            self.smoothed_scores.pop(state_key, None)
            self.stable_levels.pop(state_key, None)
            self.pending_levels.pop(state_key, None)
        self.active_variants[scene_id] = variant_id
        return state_key, changed

    def deactivate_scene(self, scene_id: str) -> None:
        variant_id = self.active_variants.pop(scene_id, None)
        if variant_id is None:
            return
        state_key = self.variant_state_key(scene_id, variant_id)
        self.smoothed_scores.pop(state_key, None)
        self.stable_levels.pop(state_key, None)
        self.pending_levels.pop(state_key, None)

    def observe_features(self, features: Mapping[str, Any], now: float) -> None:
        numeric = {
            key: value
            for key, raw in features.items()
            if (value := _finite(raw)) is not None
        }
        if numeric:
            self.feature_history.append((float(now), numeric))
        cutoff = float(now) - 120.0
        while self.feature_history and self.feature_history[0][0] < cutoff:
            self.feature_history.popleft()

    def windowed_features(
        self,
        features: Mapping[str, Any],
        feature_names: tuple[str, ...],
        now: float,
        window_seconds: float,
    ) -> tuple[dict[str, Any], int]:
        cutoff = float(now) - max(1.0, float(window_seconds))
        combined = dict(features)
        samples = [values for timestamp, values in self.feature_history if timestamp >= cutoff]
        for name in feature_names:
            if name.endswith("_trend_per_min"):
                base_name = name[: -len("_trend_per_min")]
                points = [
                    (timestamp, values[base_name])
                    for timestamp, values in self.feature_history
                    if timestamp >= cutoff and base_name in values
                ]
                if len(points) >= 2 and points[-1][0] - points[0][0] >= 1.0:
                    times = np.asarray([item[0] for item in points], dtype=np.float64)
                    values = np.asarray([item[1] for item in points], dtype=np.float64)
                    times -= times[0]
                    combined[name] = float(np.polyfit(times, values, 1)[0] * 60.0)
                continue
            values = [sample[name] for sample in samples if name in sample]
            if values:
                combined[name] = float(np.median(np.asarray(values, dtype=np.float64)))
        return combined, len(samples)

    def update_level(self, scene_id: str, candidate: int, required: int) -> int:
        if scene_id not in self.stable_levels:
            self.stable_levels[scene_id] = candidate
            self.pending_levels.pop(scene_id, None)
            return candidate
        stable = self.stable_levels[scene_id]
        if candidate == stable:
            self.pending_levels.pop(scene_id, None)
            return stable
        pending_level, count = self.pending_levels.get(scene_id, (candidate, 0))
        count = count + 1 if pending_level == candidate else 1
        if count >= max(1, required):
            self.stable_levels[scene_id] = candidate
            self.pending_levels.pop(scene_id, None)
            return candidate
        self.pending_levels[scene_id] = (candidate, count)
        return stable


@dataclass
class ModelVariant:
    variant_id: str
    modalities: tuple[str, ...]
    priority: int
    feature_names: tuple[str, ...]
    model_path: Path
    model: Any = None
    loaded: bool = False
    load_error: str = ""
    class_score_map: dict[str, float] = field(default_factory=dict)
    confidence_middle_threshold: float = 0.0
    validation: dict[str, Any] = field(default_factory=dict)
    feature_importance: dict[str, float] = field(default_factory=dict)
    level_thresholds: tuple[float, float] | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            self.load_error = "model_artifact_missing"
            return
        try:
            self.model = joblib.load(self.model_path)
            if not hasattr(self.model, "predict_proba"):
                self.load_error = "predict_proba_not_supported"
                self.model = None
                return
            self.loaded = True
        except Exception as exc:  # pragma: no cover - environment-specific artifact errors
            self.load_error = f"model_load_error:{exc}"
            self.model = None


@dataclass
class SceneDefinition:
    scene_id: str
    name: str
    description: str
    icon: str
    version: str
    score_label: str
    score_direction: str
    window_seconds: int
    update_seconds: int
    smoothing_alpha: float
    level_thresholds: tuple[float, float]
    level_labels: tuple[str, str, str]
    suggestions: tuple[str, str, str]
    boundary: str
    required_consecutive: int
    variants: list[ModelVariant]
    unavailable_reason: str
    provenance: list[dict[str, Any]]
    manifest_path: Path
    feature_importance: dict[str, float] = field(default_factory=dict)

    @property
    def loaded_variants(self) -> list[ModelVariant]:
        return sorted((item for item in self.variants if item.loaded), key=lambda item: item.priority)

    @property
    def available(self) -> bool:
        return bool(self.loaded_variants)

    def catalog_payload(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "name": self.name,
            "description": self.description,
            "icon": self.icon,
            "version": self.version,
            "score_label": self.score_label,
            "score_direction": self.score_direction,
            "window_seconds": self.window_seconds,
            "update_seconds": self.update_seconds,
            "level_thresholds": list(self.level_thresholds),
            "available": self.available,
            "unavailable_reason": "" if self.available else self.unavailable_reason,
            "boundary": self.boundary,
            "level_labels": list(self.level_labels),
            "provenance": self.provenance,
            "variants": [
                {
                    "variant_id": variant.variant_id,
                    "modalities": list(variant.modalities),
                    "required_features": list(variant.feature_names),
                    "priority": variant.priority,
                    "loaded": variant.loaded,
                    "validation_status": variant.validation.get("status", "unknown"),
                    "validation": variant.validation,
                    "level_thresholds": list(
                        variant.level_thresholds
                        or _variant_level_thresholds(self, variant)
                    ),
                }
                for variant in self.variants
            ],
        }


class SceneModelRegistry:
    def __init__(self, model_root: Path):
        self.model_root = Path(model_root)
        self.scenes: dict[str, SceneDefinition] = {}
        self.load()

    def load(self) -> None:
        self.scenes.clear()
        if not self.model_root.exists():
            return
        for path in sorted(self.model_root.glob("*/current/manifest.json")):
            try:
                scene = self._load_manifest(path)
            except Exception as exc:
                print(f"[WARN] Scene manifest load failed {path}: {exc}")
                continue
            self.scenes[scene.scene_id] = scene

    def _load_manifest(self, path: Path) -> SceneDefinition:
        raw = json.loads(path.read_text(encoding="utf-8"))

        def load_importance(relative: object) -> dict[str, float]:
            importance_values: dict[str, float] = {}
            if not relative:
                return importance_values
            csv_path = _safe_resolve(path.parent, str(relative))
            if not csv_path.exists():
                return importance_values
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    value = _finite(row.get("importance"))
                    if row.get("feature") and value is not None:
                        importance_values[str(row["feature"])] = value
            return importance_values

        importance = load_importance(raw.get("feature_importance_path"))
        variants = []
        for item in raw.get("variants", []):
            variant = ModelVariant(
                variant_id=str(item["variant_id"]),
                modalities=tuple(str(value) for value in item.get("modalities", [])),
                priority=int(item.get("priority", 999)),
                feature_names=tuple(str(value) for value in item.get("feature_names", [])),
                model_path=_safe_resolve(path.parent, str(item.get("model_path", ""))),
                class_score_map={str(key): float(value) for key, value in item.get("class_score_map", {}).items()},
                confidence_middle_threshold=float(item.get("confidence_middle_threshold", 0.0)),
                validation=dict(item.get("validation", {})),
                feature_importance=(
                    load_importance(item.get("feature_importance_path")) or importance
                ),
                level_thresholds=(
                    tuple(float(value) for value in item["level_thresholds"])
                    if len(item.get("level_thresholds", [])) == 2
                    else None
                ),
            )
            if item.get("validation", {}).get("status") in {"passed", "legacy_public_baseline"}:
                variant.load()
            else:
                variant.load_error = "validation_not_passed"
            variants.append(variant)

        labels = tuple(raw.get("level_labels", ["低", "中", "高"]))
        thresholds = tuple(float(value) for value in raw.get("level_thresholds", [40.0, 70.0]))
        suggestions = tuple(raw.get("suggestions", ["继续观察", "继续观察", "继续观察"]))
        if len(labels) != 3 or len(suggestions) != 3 or len(thresholds) != 2:
            raise ValueError("level labels/suggestions/thresholds have invalid lengths")
        if not 0.0 <= thresholds[0] < thresholds[1] <= 100.0:
            raise ValueError("level_thresholds must be increasing values within 0..100")
        return SceneDefinition(
            scene_id=str(raw["scene_id"]),
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
            icon=str(raw.get("icon", "activity")),
            version=str(raw.get("version", "unknown")),
            score_label=str(raw.get("score_label", "状态得分")),
            score_direction=str(raw.get("score_direction", "higher_better")),
            window_seconds=int(raw.get("window_seconds", 15)),
            update_seconds=int(raw.get("update_seconds", 2)),
            smoothing_alpha=float(raw.get("smoothing_alpha", 0.25)),
            level_thresholds=thresholds,
            level_labels=labels,
            suggestions=suggestions,
            boundary=str(raw.get("boundary", "仅用于科研演示。")),
            required_consecutive=int(raw.get("required_consecutive", 3)),
            variants=variants,
            unavailable_reason=str(raw.get("unavailable_reason", "尚无通过验证的模型资产")),
            provenance=list(raw.get("provenance", [])),
            manifest_path=path,
            feature_importance=importance,
        )

    def catalog(self) -> dict[str, Any]:
        ordered = [self.scenes[item] for item in SCENE_ORDER if item in self.scenes]
        return {
            "default_scene_id": "smart_classroom",
            "baseline_seconds": int(BASELINE_SECONDS),
            "baseline_max_age_seconds": int(BASELINE_MAX_AGE_SECONDS),
            "scenes": [scene.catalog_payload() for scene in ordered],
        }

    def health(self) -> dict[str, Any]:
        status = {}
        for scene_id in SCENE_ORDER:
            scene = self.scenes.get(scene_id)
            status[scene_id] = {
                "manifest": bool(scene),
                "available": bool(scene and scene.available),
                "loaded_variants": len(scene.loaded_variants) if scene else 0,
                "errors": [
                    {"variant_id": variant.variant_id, "reason": variant.load_error}
                    for variant in (scene.variants if scene else [])
                    if not variant.loaded
                ],
            }
        return {
            "scenes": status,
            "all_available": all(item["available"] for item in status.values()),
            "missing_scenes": [scene_id for scene_id, item in status.items() if not item["available"]],
        }

    def get(self, scene_id: str) -> SceneDefinition | None:
        return self.scenes.get(scene_id)


def modality_state(features: Mapping[str, Any], eye_data: Mapping[str, Any], now: float) -> dict[str, dict[str, Any]]:
    eeg_age = _finite(features.get("eeg_age_seconds"), -1.0)
    eeg_quality = _clamp(_finite(features.get("eeg_quality_score"), 0.0) or 0.0)
    eeg_available = bool(
        features.get("eeg_valid")
        and features.get("eeg_quality_good")
        and features.get("eeg_domain_shift_level") != "severe"
        and eeg_age is not None
        and 0.0 <= eeg_age <= 3.0
    )

    eye_age = _finite(eye_data.get("sample_age_seconds"), 0.0)
    eye_available = bool(eye_data.get("available") and eye_age is not None and eye_age <= 3.0)
    region_confidence = _finite(eye_data.get("region_confidence"), 0.0) or 0.0
    stability = _finite(eye_data.get("stability"), 0.0) or 0.0
    eye_quality = _clamp(0.55 * stability + 0.45 * max(region_confidence, 0.45 if eye_available else 0.0))

    wrist_age = _finite(features.get("wrist_last_age_seconds"), -1.0)
    wrist_quality = _clamp(_finite(features.get("wrist_signal_quality_score"), 0.0) or 0.0)
    hr_valid = bool(features.get("hr_valid"))
    gsr_quality_good = bool(features.get("gsr_quality_good"))
    wrist_has_signal = hr_valid or gsr_quality_good
    # A valid HR-only window is sufficient for the independently validated
    # Dryad variants.  The aggregate wrist score can otherwise stay at 0.4
    # solely because GSR is absent, incorrectly suppressing a valid HR path.
    if hr_valid or gsr_quality_good:
        wrist_quality = max(wrist_quality, 0.6)
    wrist_available = bool(
        wrist_has_signal
        and wrist_age is not None
        and 0.0 <= wrist_age <= 3.0
        and wrist_quality >= 0.45
        and (_finite(features.get("wrist_motion_level_value"), 0.0) or 0.0) < 2.0
    )

    return {
        "eeg": {"available": eeg_available, "quality": eeg_quality, "age_seconds": eeg_age},
        "eye": {"available": eye_available, "quality": eye_quality, "age_seconds": eye_age},
        "wrist": {"available": wrist_available, "quality": wrist_quality, "age_seconds": wrist_age},
    }


def modality_features(modality: str, features: Mapping[str, Any]) -> dict[str, float]:
    if modality == "eeg":
        prefixes = ("alpha", "beta", "gamma", "delta", "theta", "eeg_")
        return {
            key: value
            for key, raw in features.items()
            if key.startswith(prefixes) and (value := _finite(raw)) is not None
        }
    if modality == "eye":
        names = ("blink_freq", "stability", "closed_ratio", "eye_closed", "region_confidence", "region_margin")
    else:
        names = (
            "gsr_raw_median", "gsr_raw_mean", "gsr_slope_per_min", "gsr_delta_baseline",
            "gsr_arousal_z", "hr_median", "hr_delta_baseline", "wrist_acc_norm_std",
            "wrist_gyro_norm_std", "wrist_motion_level_value", "wrist_signal_quality_score",
        )
    return {name: value for name in names if (value := _finite(features.get(name))) is not None}


def update_baselines(
    runtime: SceneSessionRuntime,
    states: Mapping[str, Mapping[str, Any]],
    features: Mapping[str, Any],
    now: float,
) -> None:
    for modality in MODALITIES:
        tracker = runtime.baselines[modality]
        if states[modality]["available"]:
            tracker.observe(modality_features(modality, features), now)
        else:
            tracker.mark_missing(now)


def _feature_modality(name: str) -> str:
    if name.startswith(("alpha", "beta", "gamma", "delta", "theta", "eeg_")):
        return "eeg"
    base_name = name
    for suffix in ("_trend_per_min", "_delta_baseline"):
        if base_name.endswith(suffix):
            base_name = base_name[: -len(suffix)]
    if base_name in {
        "blink_freq",
        "closed_ratio",
        "eye_closed",
        "stability",
        "region_confidence",
        "region_margin",
    }:
        return "eye"
    return "wrist"


def _baseline_feature_stats(
    runtime: SceneSessionRuntime, modality: str, name: str
) -> dict[str, float] | None:
    stats = runtime.baselines[modality].stats()
    if name in stats:
        return stats[name]
    suffix = "_delta_baseline"
    if name.endswith(suffix):
        base_name = (
            "hr_median" if name == "hr_delta_baseline" else name[: -len(suffix)]
        )
        base_stats = stats.get(base_name)
        if base_stats:
            return {"mean": 0.0, "median": 0.0, "std": base_stats["std"]}
    return None


def _personalized_features(
    features: Mapping[str, Any],
    variants: list[ModelVariant],
    runtime: SceneSessionRuntime,
) -> dict[str, Any]:
    enriched = dict(features)
    suffix = "_delta_baseline"
    requested = {
        name
        for variant in variants
        for name in variant.feature_names
        if name.endswith(suffix)
    }
    for name in requested:
        base_name = (
            "hr_median" if name == "hr_delta_baseline" else name[: -len(suffix)]
        )
        value = _finite(features.get(base_name))
        modality = _feature_modality(name)
        stats = runtime.baselines[modality].stats().get(base_name)
        if value is not None and stats:
            # Training pipelines use a fixed median from the initial personal
            # baseline. Always replace client-provided deltas so the server is
            # the canonical baseline implementation.
            enriched[name] = value - stats["median"]
    if any(
        "gsr_arousal_z" in variant.feature_names for variant in variants
    ):
        gsr_value = _finite(features.get("gsr_raw_median"))
        gsr_stats = runtime.baselines["wrist"].stats().get("gsr_raw_median")
        if gsr_value is not None and gsr_stats:
            # The browser wrist protocol uses integer-like raw conductance
            # values, so retain its minimum IQR scale of one unit.
            scale = max(float(gsr_stats.get("iqr", 1.0)), 1.0)
            enriched["gsr_arousal_z"] = _clamp(
                (gsr_value - gsr_stats["median"]) / scale, -20.0, 20.0
            )
    return enriched


def _baseline_payload(runtime: SceneSessionRuntime, now: float) -> dict[str, Any]:
    return {
        modality: {
            "ready": tracker.ready(now),
            "progress": round(tracker.progress(now), 3),
            "samples": len(tracker.samples),
        }
        for modality, tracker in runtime.baselines.items()
    }


def _base_result(
    scene: SceneDefinition | None,
    scene_id: str,
    status: str,
    runtime: SceneSessionRuntime,
    states: Mapping[str, Mapping[str, Any]],
    now: float,
    message: str,
) -> dict[str, Any]:
    return {
        "status": status,
        "scene_id": scene_id,
        "scene_name": scene.name if scene else scene_id,
        "model_version": scene.version if scene else "",
        "model_variant": "",
        "required_modalities": [],
        "level": None,
        "level_label": "等待分析",
        "score": None,
        "score_kind": "probability_weighted_model_index",
        "score_label": scene.score_label if scene else "状态得分",
        "confidence": None,
        "quality": None,
        "baseline_progress": _baseline_payload(runtime, now),
        "modalities": states,
        "contributions": {},
        "factors": [],
        "suggestion": message,
        "boundary": scene.boundary if scene else "仅用于科研演示。",
        "message": message,
        "timestamp": round(now, 3),
    }


def _predict_score(variant: ModelVariant, features: Mapping[str, Any]) -> tuple[float, float, int, dict[str, float]]:
    missing = [name for name in variant.feature_names if _finite(features.get(name)) is None]
    if missing:
        raise ValueError("missing_features:" + ",".join(missing[:8]))
    frame = pd.DataFrame(
        [[float(features[name]) for name in variant.feature_names]],
        columns=list(variant.feature_names),
    )
    probabilities = np.asarray(variant.model.predict_proba(frame)[0], dtype=np.float64)
    classes = list(getattr(variant.model, "classes_", range(len(probabilities))))
    probability_map = {str(label): float(probabilities[index]) for index, label in enumerate(classes)}
    if variant.class_score_map:
        score = sum(probability_map.get(label, 0.0) * value for label, value in variant.class_score_map.items())
    else:
        score = float(np.argmax(probabilities)) / max(1, len(probabilities) - 1) * 100.0
    confidence = float(np.max(probabilities))
    if confidence < variant.confidence_middle_threshold:
        level = 1
    elif score < 40.0:
        level = 0
    elif score < 70.0:
        level = 1
    else:
        level = 2
    return _clamp(score, 0.0, 100.0), _clamp(confidence), level, probability_map


def _missing_features(
    variant: ModelVariant, features: Mapping[str, Any]
) -> list[str]:
    return [
        name for name in variant.feature_names
        if _finite(features.get(name)) is None
    ]


def _variant_level_thresholds(
    scene: SceneDefinition, variant: ModelVariant
) -> tuple[float, float]:
    if variant.level_thresholds is not None:
        return variant.level_thresholds
    boundary = _finite(variant.validation.get("decision_boundary_score"))
    values = sorted(set(float(value) for value in variant.class_score_map.values()))
    if boundary is not None:
        if scene.scene_id == "driving_simulation":
            return min(40.0, boundary - 1.0), boundary
        return max(0.0, boundary - 10.0), min(100.0, boundary + 10.0)
    if len(values) >= 3:
        return (values[0] + values[1]) / 2.0, (values[-2] + values[-1]) / 2.0
    if len(values) == 2:
        midpoint = (values[0] + values[1]) / 2.0
        return max(0.0, midpoint - 10.0), min(100.0, midpoint + 10.0)
    return scene.level_thresholds


FEATURE_LABELS = {
    "eeg_alpha_rel_mean": "Alpha相对功率",
    "eeg_beta_rel_mean": "Beta相对功率",
    "eeg_theta_rel_mean": "Theta相对功率",
    "eeg_engagement_index": "脑电投入指数",
    "eeg_engagement_index_delta_baseline": "脑电投入指数基线变化",
    "eeg_fatigue_index": "脑电疲劳指数",
    "eeg_fatigue_index_delta_baseline": "脑电疲劳指数基线变化",
    "eeg_alpha_rel_mean_delta_baseline": "Alpha相对功率基线变化",
    "eeg_workload_index": "脑电负荷指数",
    "blink_freq": "眨眼频率",
    "closed_ratio": "闭眼比例",
    "stability": "视线稳定度",
    "stability_delta_baseline": "视线稳定度基线变化",
    "gsr_arousal_z": "GSR基线变化",
    "hr_delta_baseline": "心率基线变化",
    "wrist_motion_level_value": "运动干扰",
}


def _factor_payload(scene: SceneDefinition, variant: ModelVariant, features: Mapping[str, Any], runtime: SceneSessionRuntime) -> list[dict[str, Any]]:
    candidates = []
    for name in variant.feature_names:
        value = _finite(features.get(name))
        if value is None:
            continue
        modality = _feature_modality(name)
        stats = _baseline_feature_stats(runtime, modality, name)
        deviation = abs((value - stats["mean"]) / stats["std"]) if stats else 0.0
        importance = variant.feature_importance.get(
            name, scene.feature_importance.get(name, 0.01)
        )
        candidates.append((deviation * max(importance, 0.001), name, value, stats, modality))
    candidates.sort(reverse=True)
    factors = []
    for _, name, value, stats, modality in candidates[:3]:
        if stats:
            delta = value - stats["mean"]
            trend = "高于" if delta >= 0 else "低于"
            detail = f"{trend}个人基线 {abs(delta):.3g}"
        else:
            detail = f"当前值 {value:.3g}"
        factors.append({
            "feature": name,
            "label": FEATURE_LABELS.get(name, name),
            "detail": detail,
            "modality": modality,
            "causal": False,
        })
    while len(factors) < 3:
        fallback = (("eeg", "脑电频段", "观察相对频段功率变化"), ("eye", "眼动状态", "观察眨眼与稳定度"), ("wrist", "手环状态", "观察心率、GSR与运动质量"))[len(factors)]
        factors.append({"feature": "", "modality": fallback[0], "label": fallback[1], "detail": fallback[2], "causal": False})
    return factors


def _contributions(
    variant: ModelVariant,
    features: Mapping[str, Any],
    runtime: SceneSessionRuntime,
    original_score: float,
) -> dict[str, float]:
    deltas = {}
    for modality in variant.modalities:
        counterfactual = dict(features)
        changed = False
        for name in variant.feature_names:
            stats = _baseline_feature_stats(runtime, modality, name)
            if stats:
                counterfactual[name] = stats["mean"]
                changed = True
        if not changed:
            deltas[modality] = 0.0
            continue
        try:
            reset_score, _, _, _ = _predict_score(variant, counterfactual)
            deltas[modality] = abs(original_score - reset_score)
        except Exception:
            deltas[modality] = 0.0
    total = sum(deltas.values())
    if total <= 1e-9:
        return {}
    return {name: round(value / total, 3) for name, value in deltas.items()}


def analyze_scene(
    registry: SceneModelRegistry,
    runtime: SceneSessionRuntime,
    scene_id: str,
    features: Mapping[str, Any],
    eye_data: Mapping[str, Any],
    now: float | None = None,
) -> dict[str, Any]:
    now = float(now if now is not None else time.time())
    scene = registry.get(scene_id)
    states = modality_state(features, eye_data, now)
    update_baselines(runtime, states, features, now)
    if scene is None:
        return _base_result(None, scene_id, "unavailable", runtime, states, now, "未知场景")
    features = _personalized_features(features, scene.loaded_variants, runtime)
    runtime.observe_features(features, now)
    if not scene.available:
        return _base_result(scene, scene_id, "unavailable", runtime, states, now, scene.unavailable_reason)

    usable = {name for name, item in states.items() if item["available"]}
    signal_compatible = [variant for variant in scene.loaded_variants if set(variant.modalities).issubset(usable)]
    baseline_ready_variants = [
        variant
        for variant in signal_compatible
        if all(runtime.baselines[name].ready(now) for name in variant.modalities)
    ]
    executable: list[tuple[ModelVariant, dict[str, Any], int]] = []
    missing_by_variant: dict[str, list[str]] = {}
    for candidate in sorted(baseline_ready_variants, key=lambda item: item.priority):
        candidate_features, candidate_samples = runtime.windowed_features(
            features, candidate.feature_names, now, scene.window_seconds
        )
        missing = _missing_features(candidate, candidate_features)
        if missing:
            missing_by_variant[candidate.variant_id] = missing
            continue
        executable.append((candidate, candidate_features, candidate_samples))

    if not executable:
        runtime.deactivate_scene(scene_id)
        if baseline_ready_variants:
            result = _base_result(
                scene, scene_id, "insufficient", runtime, states, now,
                "当前设备有信号，但没有满足完整输入要求的模型",
            )
            result["missing_features_by_variant"] = missing_by_variant
            return result
        if signal_compatible:
            pending = min(signal_compatible, key=lambda item: item.priority)
            progress = min(runtime.baselines[name].progress(now) for name in pending.modalities)
            message = f"正在建立个人基线 {progress * 100:.0f}%"
            result = _base_result(scene, scene_id, "baselining", runtime, states, now, message)
            result["model_variant"] = pending.variant_id
            result["required_modalities"] = list(pending.modalities)
            return result
        return _base_result(scene, scene_id, "insufficient", runtime, states, now, "当前有效设备组合没有合格模型")

    variant, prediction_features, window_samples = executable[0]
    try:
        score, confidence, candidate_level, _ = _predict_score(
            variant, prediction_features
        )
    except Exception as exc:
        result = _base_result(scene, scene_id, "insufficient", runtime, states, now, "模型输入不足，无法生成结果")
        result["message"] = str(exc)
        return result

    state_key, variant_changed = runtime.activate_variant(scene_id, variant.variant_id)
    previous = runtime.smoothed_scores.get(state_key)
    smoothed = score if previous is None else scene.smoothing_alpha * score + (1.0 - scene.smoothing_alpha) * previous
    runtime.smoothed_scores[state_key] = smoothed
    low_threshold, high_threshold = _variant_level_thresholds(scene, variant)
    if confidence < variant.confidence_middle_threshold:
        candidate_level = 1
    elif smoothed < low_threshold:
        candidate_level = 0
    elif smoothed < high_threshold:
        candidate_level = 1
    else:
        candidate_level = 2
    level = runtime.update_level(state_key, candidate_level, scene.required_consecutive)
    quality = float(np.mean([states[name]["quality"] for name in variant.modalities]))
    result = _base_result(scene, scene_id, "ready", runtime, states, now, "分析已更新")
    result.update({
        "model_variant": variant.variant_id,
        "variant_changed": variant_changed,
        "required_modalities": list(variant.modalities),
        "level_thresholds": [round(low_threshold, 3), round(high_threshold, 3)],
        "level": level,
        "level_label": scene.level_labels[level],
        "score": round(smoothed, 1),
        "confidence": round(confidence, 3),
        "quality": round(quality, 3),
        "contributions": _contributions(
            variant, prediction_features, runtime, score
        ),
        "factors": _factor_payload(
            scene, variant, prediction_features, runtime
        ),
        "suggestion": scene.suggestions[level],
        "message": "历史公共基线" if variant.validation.get("status") == "legacy_public_baseline" else "分析已更新",
        "analysis_mode": "scene_model",
        "analysis_window_seconds": scene.window_seconds,
        "analysis_window_samples": window_samples,
        "eeg_used": "eeg" in variant.modalities,
        "eeg_valid": bool(states["eeg"]["available"]),
        "eeg_quality_score": round(float(states["eeg"]["quality"]), 3),
        "eeg_age_seconds": states["eeg"]["age_seconds"],
        "eeg_engagement_index": round(_finite(features.get("eeg_engagement_index"), 0.0) or 0.0, 4),
        "eeg_focus_index": round(_finite(features.get("eeg_focus_index"), 0.0) or 0.0, 4),
        "eeg_fatigue_index": round(_finite(features.get("eeg_fatigue_index"), 0.0) or 0.0, 4),
        "eeg_workload_index": round(_finite(features.get("eeg_workload_index"), 0.0) or 0.0, 4),
        "eeg_line_noise_ratio": round(_finite(features.get("eeg_line_noise_ratio"), 0.0) or 0.0, 4),
        "eeg_muscle_noise_ratio": round(_finite(features.get("eeg_muscle_noise_ratio"), 0.0) or 0.0, 4),
        "eeg_domain_shift_level": str(features.get("eeg_domain_shift_level", "unknown")),
        "eeg_domain_shift_score": round(_finite(features.get("eeg_domain_shift_score"), 0.0) or 0.0, 3),
    })
    return result
