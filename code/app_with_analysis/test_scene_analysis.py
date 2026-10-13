"""No-hardware tests for the passive multi-scene runtime."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from scene_analysis import (
    BaselineTracker,
    SceneModelRegistry,
    SceneSessionRuntime,
    _personalized_features,
    analyze_scene,
)


APP_DIR = Path(__file__).resolve().parent
SCENE_ROOT = APP_DIR.parents[1] / "models" / "scenes"


def eeg_features() -> dict[str, float]:
    result = {
        "eeg_valid": 1.0,
        "eeg_quality_good": 1.0,
        "eeg_quality_score": 0.92,
        "eeg_age_seconds": 0.1,
        "eeg_domain_shift_level": "normal",
        "eeg_engagement_index": 0.5,
        "eeg_focus_index": 0.5,
        "eeg_fatigue_index": 1.2,
        "eeg_workload_index": 0.2,
        "eeg_line_noise_ratio": 0.02,
        "eeg_muscle_noise_ratio": 0.04,
    }
    for channel in range(4):
        for band in ("alpha", "beta", "gamma", "delta", "theta"):
            result[f"{band}{channel}"] = 1.0 + channel * 0.1
    result.update({
        "eeg_delta_rel_mean": 0.22,
        "eeg_theta_rel_mean": 0.20,
        "eeg_alpha_rel_mean": 0.28,
        "eeg_beta_rel_mean": 0.20,
        "eeg_gamma_rel_mean": 0.10,
        "eeg_beta_alpha_ratio": 0.71,
        "eeg_beta_theta_ratio": 1.0,
        "eeg_theta_beta_ratio": 1.0,
        "eeg_theta_alpha_ratio": 0.71,
    })
    return result


def wrist_features() -> dict[str, float]:
    return {
        "wrist_last_age_seconds": 0.1,
        "wrist_signal_quality_score": 0.95,
        "wrist_motion_level_value": 0.0,
        "wrist_acc_norm_std": 0.04,
        "hr_valid": 1.0,
        "gsr_quality_good": 1.0,
        "gsr_arousal_z": 0.25,
        "gsr_raw_std": 0.08,
        "gsr_slope_per_min": 0.02,
        "hr_delta_baseline": 1.5,
        "hr_median": 74.0,
    }


def eye_features() -> tuple[dict[str, float], dict[str, float | bool]]:
    features = {
        "blink_freq": 14.0,
        "stability": 0.82,
        "closed_ratio": 0.08,
        "region_confidence": 0.88,
        "region_margin": 0.25,
    }
    state = {
        "available": True,
        "sample_age_seconds": 0.1,
        "stability": features["stability"],
        "region_confidence": features["region_confidence"],
    }
    return features, state


def test_catalog_and_validated_availability_policy() -> None:
    registry = SceneModelRegistry(SCENE_ROOT)
    catalog = registry.catalog()
    assert [item["scene_id"] for item in catalog["scenes"]] == [
        "driving_simulation", "smart_classroom", "office_state", "rest_recovery"
    ]
    assert registry.health()["all_available"] is True
    assert all(registry.get(scene_id).available for scene_id in (
        "driving_simulation", "smart_classroom", "office_state", "rest_recovery"
    ))
    assert registry.get("driving_simulation").level_thresholds == (40.0, 80.0)
    result = analyze_scene(registry, SceneSessionRuntime(), "driving_simulation", {}, {}, now=1000.0)
    assert result["status"] == "insufficient"
    assert result["score"] is None


def test_sixty_second_baseline_and_session_reuse() -> None:
    registry = SceneModelRegistry(SCENE_ROOT)
    runtime = SceneSessionRuntime()
    features = eeg_features()
    first = analyze_scene(registry, runtime, "smart_classroom", features, {}, now=1000.0)
    assert first["status"] == "baselining"

    result = first
    for offset in range(2, 62, 2):
        result = analyze_scene(registry, runtime, "smart_classroom", features, {}, now=1000.0 + offset)
    assert result["status"] == "ready"
    assert result["model_variant"] == "legacy_eeg"
    assert 0 <= result["score"] <= 100
    assert result["baseline_progress"]["eeg"]["ready"] is True
    assert set(result) >= {
        "status", "scene_id", "model_version", "model_variant", "level", "score",
        "confidence", "quality", "baseline_progress", "modalities", "contributions",
        "factors", "suggestion", "timestamp"
    }

    runtime.select("office_state")
    runtime.select("smart_classroom")
    reused = analyze_scene(registry, runtime, "smart_classroom", features, {}, now=1062.0)
    assert reused["status"] == "ready"
    assert reused["baseline_progress"]["eeg"]["ready"] is True


def test_gap_resets_only_missing_modality() -> None:
    registry = SceneModelRegistry(SCENE_ROOT)
    runtime = SceneSessionRuntime()
    features = eeg_features()
    for offset in range(0, 62, 2):
        analyze_scene(registry, runtime, "smart_classroom", features, {}, now=2000.0 + offset)
    assert runtime.baselines["eeg"].ready(2060.0)
    analyze_scene(registry, runtime, "smart_classroom", {}, {}, now=2077.0)
    assert runtime.baselines["eeg"].ready(2077.0) is False
    assert runtime.baselines["eye"].ready(2077.0) is False
    assert runtime.baselines["wrist"].ready(2077.0) is False


def test_promoted_public_models_reach_ready_with_synthetic_features() -> None:
    registry = SceneModelRegistry(SCENE_ROOT)
    eye_values, eye_state = eye_features()
    cases = (
        (
            "driving_simulation",
            {**eeg_features(), **wrist_features(), **eye_values},
            eye_state,
            "eeg_eye_wrist_mpddf",
        ),
        (
            "smart_classroom",
            {**eeg_features(), **wrist_features(), **eye_values},
            eye_state,
            "eeg_eye_wrist_bbbd",
        ),
        (
            "office_state",
            {**eeg_features(), **wrist_features(), **eye_values},
            eye_state,
            "eeg_wrist_cogwear",
        ),
        (
            "rest_recovery",
            {**eeg_features(), **wrist_features(), **eye_values},
            eye_state,
            "wrist_qol_stress",
        ),
    )
    for case_index, (scene_id, features, eye_data, variant_id) in enumerate(cases):
        runtime = SceneSessionRuntime()
        result = None
        started = 3000.0 + case_index * 100.0
        for offset in range(0, 62, 2):
            result = analyze_scene(
                registry, runtime, scene_id, features, eye_data, now=started + offset
            )
        assert result is not None
        assert result["status"] == "ready"
        assert result["model_variant"] == variant_id
        assert 0.0 <= result["score"] <= 100.0


def test_windowed_features_use_scene_duration() -> None:
    runtime = SceneSessionRuntime()
    runtime.observe_features({"hr_median": 60.0}, 100.0)
    runtime.observe_features({"hr_median": 80.0}, 110.0)
    runtime.observe_features({"hr_median": 100.0}, 130.0)
    features, samples = runtime.windowed_features(
        {"hr_median": 120.0}, ("hr_median",), now=130.0, window_seconds=20.0
    )
    assert samples == 2
    assert features["hr_median"] == 90.0

    trend_features, _ = runtime.windowed_features(
        {}, ("hr_median_trend_per_min",), now=130.0, window_seconds=30.0
    )
    assert round(trend_features["hr_median_trend_per_min"], 6) == 77.142857


def test_personal_baseline_delta_features_are_derived_for_models() -> None:
    runtime = SceneSessionRuntime()
    runtime.baselines["eeg"].samples.append({"eeg_fatigue_index": 1.1})
    runtime.baselines["eye"].samples.append({"stability": 0.8})
    variant = SimpleNamespace(
        feature_names=(
            "eeg_fatigue_index_delta_baseline",
            "stability_delta_baseline",
        )
    )
    enriched = _personalized_features(
        {"eeg_fatigue_index": 1.5, "stability": 0.7},
        [variant],
        runtime,
    )
    assert round(enriched["eeg_fatigue_index_delta_baseline"], 6) == 0.4
    assert round(enriched["stability_delta_baseline"], 6) == -0.1


def test_server_replaces_client_baseline_features() -> None:
    runtime = SceneSessionRuntime()
    runtime.baselines["wrist"].samples.extend(
        [
            {"hr_median": 70.0, "gsr_raw_median": 10.0},
            {"hr_median": 72.0, "gsr_raw_median": 12.0},
            {"hr_median": 74.0, "gsr_raw_median": 14.0},
        ]
    )
    variant = SimpleNamespace(
        feature_names=("hr_delta_baseline", "gsr_arousal_z")
    )
    enriched = _personalized_features(
        {
            "hr_median": 80.0,
            "hr_delta_baseline": 999.0,
            "gsr_raw_median": 18.0,
            "gsr_arousal_z": -999.0,
        },
        [variant],
        runtime,
    )
    assert enriched["hr_delta_baseline"] == 8.0
    assert enriched["gsr_arousal_z"] == 3.0


def test_missing_gsr_uses_complete_lower_priority_variant() -> None:
    registry = SceneModelRegistry(SCENE_ROOT)
    runtime = SceneSessionRuntime()
    eye_values, eye_state = eye_features()
    features = {**eeg_features(), **wrist_features(), **eye_values}
    for name in ("gsr_arousal_z", "gsr_raw_std", "gsr_slope_per_min"):
        features.pop(name)
    features["gsr_quality_good"] = 0.0
    result = None
    for offset in range(0, 62, 2):
        result = analyze_scene(
            registry,
            runtime,
            "office_state",
            features,
            eye_state,
            now=4500.0 + offset,
        )
    assert result is not None
    assert result["status"] == "ready"
    assert result["model_variant"] == "eeg_cogwear"


def test_variant_switch_does_not_reuse_smoothing_or_level_state() -> None:
    runtime = SceneSessionRuntime()
    first_key, changed = runtime.activate_variant("office_state", "first")
    assert changed is False
    runtime.smoothed_scores[first_key] = 91.0
    runtime.stable_levels[first_key] = 2
    second_key = runtime.variant_state_key("office_state", "second")
    runtime.smoothed_scores[second_key] = 7.0
    runtime.stable_levels[second_key] = 0
    activated_key, changed = runtime.activate_variant("office_state", "second")
    assert changed is True
    assert activated_key == second_key
    assert second_key not in runtime.smoothed_scores
    assert second_key not in runtime.stable_levels


def test_hr_only_wrist_uses_validated_hr_variant() -> None:
    registry = SceneModelRegistry(SCENE_ROOT)
    runtime = SceneSessionRuntime()
    features = {
        **wrist_features(),
        "wrist_signal_quality_score": 0.4,
        "gsr_quality_good": 0.0,
    }
    result = None
    for offset in range(0, 62, 2):
        result = analyze_scene(
            registry, runtime, "office_state", features, {}, now=5000.0 + offset
        )
    assert result is not None
    assert result["status"] == "ready"
    assert result["model_variant"] == "wrist_dryad"


def test_new_modality_baselines_before_automatic_upgrade() -> None:
    registry = SceneModelRegistry(SCENE_ROOT)
    runtime = SceneSessionRuntime()
    base_features = {**eeg_features(), **wrist_features()}
    result = None
    for offset in range(0, 62, 2):
        result = analyze_scene(
            registry,
            runtime,
            "driving_simulation",
            base_features,
            {},
            now=6000.0 + offset,
        )
    assert result is not None
    assert result["model_variant"] == "eeg_wrist_mpddf"

    eye_values, eye_state = eye_features()
    all_features = {**base_features, **eye_values}
    pending = analyze_scene(
        registry,
        runtime,
        "driving_simulation",
        all_features,
        eye_state,
        now=6062.0,
    )
    assert pending["model_variant"] == "eeg_wrist_mpddf"
    for offset in range(64, 124, 2):
        result = analyze_scene(
            registry,
            runtime,
            "driving_simulation",
            all_features,
            eye_state,
            now=6000.0 + offset,
        )
    assert result is not None
    assert result["model_variant"] == "eeg_eye_wrist_mpddf"


def test_baseline_age_and_three_sample_label_stability() -> None:
    tracker = BaselineTracker()
    for offset in range(0, 62, 2):
        tracker.observe({"value": 1.0}, 7000.0 + offset)
    assert tracker.ready(7060.0)
    frozen = tracker.stats()["value"]["median"]
    tracker.observe({"value": 100.0}, 7062.0)
    assert tracker.stats()["value"]["median"] == frozen
    tracker.last_valid_at = 8860.0
    tracker.observe({"value": 1.0}, 8861.0)
    assert tracker.ready(8861.0) is False
    assert tracker.started_at == 8861.0

    runtime = SceneSessionRuntime()
    assert runtime.update_level("scene", 0, 3) == 0
    assert runtime.update_level("scene", 2, 3) == 0
    assert runtime.update_level("scene", 2, 3) == 0
    assert runtime.update_level("scene", 2, 3) == 2


def main() -> None:
    test_catalog_and_validated_availability_policy()
    test_sixty_second_baseline_and_session_reuse()
    test_gap_resets_only_missing_modality()
    test_promoted_public_models_reach_ready_with_synthetic_features()
    test_windowed_features_use_scene_duration()
    test_personal_baseline_delta_features_are_derived_for_models()
    test_server_replaces_client_baseline_features()
    test_missing_gsr_uses_complete_lower_priority_variant()
    test_variant_switch_does_not_reuse_smoothing_or_level_state()
    test_hr_only_wrist_uses_validated_hr_variant()
    test_new_modality_baselines_before_automatic_upgrade()
    test_baseline_age_and_three_sample_label_stability()
    print("scene analysis tests passed")


if __name__ == "__main__":
    main()
