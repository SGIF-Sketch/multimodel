from __future__ import annotations

import json
import random
import time

import joblib
import numpy as np
import pandas as pd

from eeg_attention_features import (
    DERIVED_FEATURE_NAMES as EEG_DERIVED_FEATURE_NAMES,
    MODEL_FEATURE_NAMES as EEG_MODEL_FEATURE_NAMES,
    QUALITY_FEATURE_NAMES as EEG_QUALITY_FEATURE_NAMES,
)
from runtime_config import ATTENTION_MODEL_DIR


attention_model = None
feature_names = None
model_loaded = False
eeg_domain_reference = None

WRISTBAND_FEATURE_NAMES = [
    "wrist_samples",
    "wrist_last_age_seconds",
    "wrist_window_seconds",
    "wrist_packet_rate_hz",
    "wrist_bad_checksum_rate",
    "wrist_signal_quality_score",
    "wrist_motion_level_value",
    "wrist_motion_quality",
    "wrist_acc_norm_std",
    "wrist_gyro_norm_std",
    "wrist_baseline_ready",
    "gsr_baseline_ready",
    "hr_baseline_ready",
    "gsr_valid",
    "gsr_quality_good",
    "gsr_raw_median",
    "gsr_raw_mean",
    "gsr_raw_std",
    "gsr_slope_per_min",
    "gsr_delta_baseline",
    "gsr_arousal_z",
    "hr_valid",
    "hr_median",
    "hr_delta_baseline",
]

distracted_start_time = None
IS_DISTRACTED_THRESHOLD = 10

SUGGESTIONS = {
    0: [
        "⚠️ 建议：注意力较低，可能需要休息一下",
        "💡 建议：尝试深呼吸，放松身心",
        "🎯 建议：调整学习环境，减少干扰",
        "⏳ 建议：适当休息5-10分钟再继续",
        "📚 建议：尝试更有趣的学习方式",
    ],
    1: [
        "💪 建议：注意力一般，可以继续保持",
        "🎯 建议：专注于当前任务",
        "💡 建议：适当做一些眼保健操",
        "⏰ 建议：保持规律的学习节奏",
    ],
    2: [
        "✅ 建议：注意力集中，继续保持！",
        "🌟 建议：状态很好，继续高效学习",
        "🎯 建议：可以尝试更有挑战性的任务",
        "💪 建议：保持这种专注状态",
    ],
}


def load_eeg_domain_reference(reference_path):
    global eeg_domain_reference
    eeg_domain_reference = None
    if not reference_path or not reference_path.exists():
        return
    try:
        with reference_path.open("r", encoding="utf-8") as handle:
            eeg_domain_reference = json.load(handle)
        print(f"[INFO] EEG domain reference loaded: {reference_path}")
    except Exception as exc:
        eeg_domain_reference = None
        print(f"[WARN] EEG domain reference load failed: {exc}")


def add_eeg_domain_features(features):
    if not eeg_domain_reference:
        return features
    reference_features = eeg_domain_reference.get("features", {})
    scores = []
    for name in EEG_MODEL_FEATURE_NAMES:
        if name not in features or name not in reference_features:
            return features
        stats = reference_features[name]
        scale = max(float(stats.get("scale_log1p", 1.0)), 1e-9)
        value = max(0.0, float(features.get(name, 0.0)))
        score = abs((float(np.log1p(value)) - float(stats.get("median_log1p", 0.0))) / scale)
        scores.append(score)
    if not scores:
        return features
    shift_score = float(np.mean(scores))
    thresholds = eeg_domain_reference.get("thresholds", {})
    normal_max = float(thresholds.get("normal_max", 2.2))
    severe_min = float(thresholds.get("severe_min", 3.7))
    if shift_score >= severe_min:
        shift_level = "severe"
    elif shift_score > normal_max:
        shift_level = "caution"
    else:
        shift_level = "normal"
    features["eeg_domain_shift_score"] = shift_score
    features["eeg_domain_shift_level"] = shift_level
    features["eeg_domain_in_range"] = 1.0 if shift_level != "severe" else 0.0
    return features


def load_attention_model():
    global attention_model, feature_names, model_loaded
    model_path = ATTENTION_MODEL_DIR / "attention_model.joblib"
    names_path = ATTENTION_MODEL_DIR / "feature_names.joblib"
    reference_path = ATTENTION_MODEL_DIR / "eeg_domain_reference.json"
    if not model_path.exists() or not names_path.exists():
        print(f"[WARN] Attention model artifact missing under {model_path.parent}")
        model_loaded = False
        return
    try:
        attention_model = joblib.load(model_path)
        feature_names = joblib.load(names_path)
        model_loaded = True
        load_eeg_domain_reference(reference_path)
        print(f"[INFO] Attention model loaded: {model_path}")
        return
    except Exception as exc:
        print("[WARN] 加载注意力模型失败: %s" % str(exc))
    model_loaded = False


def calculate_features(eye_data, gsr_data, eeg_data=None):
    features = {}

    if eye_data:
        features["blink_freq"] = eye_data.get("blink_freq", 15)
        features["stability"] = eye_data.get("stability", 0.7)
        features["closed_ratio"] = eye_data.get("closed_ratio", 0.1)
        features["gaze_x"] = eye_data.get("gaze_x", 0)
        features["gaze_y"] = eye_data.get("gaze_y", 0)
        features["gaze_direction"] = eye_data.get("gaze_direction", "中间")
        features["region"] = eye_data.get("region", "")
        features["region_confidence"] = eye_data.get("region_confidence", 0)
        features["region_margin"] = eye_data.get("region_margin", 0)

        left_eye_closed = 1 if eye_data.get("left_eye") == "CLOSED" else 0
        right_eye_closed = 1 if eye_data.get("right_eye") == "CLOSED" else 0
        features["eye_closed"] = (left_eye_closed + right_eye_closed) / 2

    if gsr_data:
        features["gsr"] = gsr_data.get("gsr", 0)
        features["hr"] = gsr_data.get("hr", 75)
        for name in WRISTBAND_FEATURE_NAMES:
            value = gsr_data.get(name)
            if value is None:
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric_value):
                features[name] = numeric_value

    if eeg_data:
        for name in EEG_MODEL_FEATURE_NAMES:
            value = eeg_data.get(name)
            if value is not None and np.isfinite(float(value)):
                features[name] = float(value)
        for name in EEG_DERIVED_FEATURE_NAMES + EEG_QUALITY_FEATURE_NAMES + ["eeg_age_seconds"]:
            value = eeg_data.get(name)
            if value is not None and np.isfinite(float(value)):
                features[name] = float(value)

    if features.get("gsr_quality_good") and features.get("wrist_baseline_ready") and "gsr_arousal_z" in features:
        features["stress_level"] = max(0.0, min(1.0, (features.get("gsr_arousal_z", 0.0) + 1.0) / 4.0))
    else:
        features["stress_level"] = min(1, features.get("gsr", 0) / 2000)
    features["engagement"] = 1 - features.get("closed_ratio", 0.1)
    add_eeg_domain_features(features)

    return features


def get_missing_model_features(features):
    if not feature_names:
        return []
    return [name for name in feature_names if name not in features]


def build_attention_meta(features, mode, fallback_reason=None, missing_features=None):
    eeg_valid = bool(features.get("eeg_valid"))
    eeg_quality_good = bool(features.get("eeg_quality_good", 1.0 if eeg_valid else 0.0))
    eeg_domain_shift_level = str(features.get("eeg_domain_shift_level", "unknown"))
    eeg_domain_in_range = bool(features.get("eeg_domain_in_range", 1.0 if eeg_valid else 0.0))
    eeg_used = eeg_valid and eeg_quality_good and eeg_domain_in_range
    eeg_band_relative = {}
    for band_name in ("delta", "theta", "alpha", "beta", "gamma"):
        feature_name = f"eeg_{band_name}_rel_mean"
        value = features.get(feature_name)
        if value is not None and np.isfinite(float(value)):
            eeg_band_relative[band_name] = round(float(value), 6)
    return {
        "analysis_mode": mode,
        "fusion_mode": "eeg_fused" if eeg_used else "non_eeg_or_degraded",
        "fallback_reason": fallback_reason or "",
        "missing_features": missing_features or [],
        "eeg_used": eeg_used,
        "eeg_valid": eeg_valid,
        "eeg_quality_good": eeg_quality_good,
        "eeg_quality_score": round(float(features.get("eeg_quality_score", 0.0)), 3),
        "eeg_age_seconds": round(float(features.get("eeg_age_seconds", -1.0)), 2),
        "eeg_engagement_index": round(float(features.get("eeg_engagement_index", 0.0)), 4),
        "eeg_focus_index": round(float(features.get("eeg_focus_index", 0.0)), 4),
        "eeg_fatigue_index": round(float(features.get("eeg_fatigue_index", 0.0)), 4),
        "eeg_workload_index": round(float(features.get("eeg_workload_index", 0.0)), 4),
        "eeg_line_noise_ratio": round(float(features.get("eeg_line_noise_ratio", 0.0)), 4),
        "eeg_muscle_noise_ratio": round(float(features.get("eeg_muscle_noise_ratio", 0.0)), 4),
        "eeg_baseline_ready": bool(features.get("eeg_baseline_ready")),
        "eeg_baseline_windows": int(float(features.get("eeg_baseline_windows", 0))),
        "eeg_domain_shift_score": round(float(features.get("eeg_domain_shift_score", 0.0)), 3),
        "eeg_domain_shift_level": eeg_domain_shift_level,
        "eeg_domain_in_range": eeg_domain_in_range,
        "eeg_band_relative": eeg_band_relative,
    }


def attach_attention_meta(result, features, mode, fallback_reason=None, missing_features=None):
    result.update(build_attention_meta(features, mode, fallback_reason, missing_features))
    return result


def predict_attention(features, state=None):
    if not model_loaded:
        return attach_attention_meta(analyze_attention_simple(features, state), features, "rule", "model_not_loaded")

    eeg_feature_names = [name for name in feature_names if name in EEG_MODEL_FEATURE_NAMES]
    missing_features = get_missing_model_features(features)
    if missing_features:
        return attach_attention_meta(
            analyze_attention_simple(features, state),
            features,
            "rule",
            "missing_model_features",
            missing_features[:12],
        )
    if eeg_feature_names and not features.get("eeg_quality_good", 1.0):
        return attach_attention_meta(
            analyze_attention_simple(features, state),
            features,
            "rule",
            "low_eeg_quality",
        )
    if eeg_feature_names and features.get("eeg_domain_shift_level") == "severe":
        return attach_attention_meta(
            analyze_attention_simple(features, state),
            features,
            "rule",
            "eeg_domain_shift",
        )

    try:
        input_features = []
        for name in feature_names:
            input_features.append(features.get(name, 0))

        input_array = pd.DataFrame([input_features], columns=feature_names)
        level = attention_model.predict(input_array)[0]
        probabilities = attention_model.predict_proba(input_array)[0]
        confidence = float(np.max(probabilities))
        model_classes = list(getattr(attention_model, "classes_", []))
        if set(model_classes) == {0, 2} and confidence < 0.62:
            level = 1

        score = (level * 0.333 + confidence * 0.333 + features.get("engagement", 0.5) * 0.334)

        return attach_attention_meta(
            {
                "level": int(level),
                "score": round(score, 2),
                "confidence": round(confidence, 2),
                "suggestion": get_suggestion(int(level)),
                "eeg_used": bool(eeg_feature_names),
            },
            features,
            "model",
        )
    except Exception as exc:
        print(f"⚠️ 模型预测失败: {exc}")
        return attach_attention_meta(analyze_attention_simple(features, state), features, "rule", "model_error")


def analyze_attention_simple(features, state=None):
    global distracted_start_time

    score = 0.5
    states = []
    tension_factor = 0
    is_distracted = False

    stability = features.get("stability", 0.7)
    blink_freq = features.get("blink_freq", 15)

    if stability > 0.8 and blink_freq < 10:
        current_time = time.time()
        current_start_time = state.distracted_start_time if state is not None else distracted_start_time
        if current_start_time is None:
            if state is not None:
                state.distracted_start_time = current_time
            else:
                distracted_start_time = current_time
        elif current_time - current_start_time >= IS_DISTRACTED_THRESHOLD:
            is_distracted = True
    else:
        if state is not None:
            state.distracted_start_time = None
        else:
            distracted_start_time = None

    if blink_freq < 5:
        score -= 0.25
    elif blink_freq < 10:
        score -= 0.15
    elif blink_freq > 35:
        score -= 0.25
    elif blink_freq > 25:
        score -= 0.15

    eye_closed = features.get("eye_closed", 0)
    score -= eye_closed * 0.4

    wrist_motion_high = features.get("wrist_motion_level_value", 0.0) >= 2.0
    if wrist_motion_high:
        states.append("手环运动伪迹偏高")

    gsr = features.get("gsr", 0)
    gsr_quality_known = "gsr_quality_good" in features
    gsr_quality_good = bool(features.get("gsr_quality_good", 1.0 if not gsr_quality_known else 0.0))
    if gsr > 0 and gsr_quality_good and not wrist_motion_high:
        if features.get("wrist_baseline_ready") and "gsr_arousal_z" in features:
            gsr_tension = max(0.0, min((features.get("gsr_arousal_z", 0.0) + 1.0) / 4.0, 1.0))
        else:
            gsr_tension = min(gsr / 4000, 1)
        tension_factor = max(tension_factor, gsr_tension)

        tension_score = max(0.1, -4 * gsr_tension * gsr_tension + 4 * gsr_tension)
        score += tension_score * 0.15
    elif gsr > 0 and gsr_quality_known:
        states.append("GSR质量不足")

    hr_valid_known = "hr_valid" in features
    hr_valid = bool(features.get("hr_valid", 1.0 if not hr_valid_known else 0.0))
    hr = features.get("hr_median", features.get("hr", 75)) if hr_valid else features.get("hr", 0)
    if hr > 0 and hr_valid and not wrist_motion_high:
        if features.get("wrist_baseline_ready") and "hr_delta_baseline" in features:
            hr_tension = max(0.0, min((features.get("hr_delta_baseline", 0.0) + 10.0) / 50.0, 1.0))
        else:
            hr_tension = max(0, min((hr - 60) / 80, 1))
        tension_factor = max(tension_factor, hr_tension)

        hr_score = max(0.1, -4 * hr_tension * hr_tension + 4 * hr_tension)
        score += hr_score * 0.15
    elif features.get("hr", 0) > 0 and hr_valid_known:
        states.append("心率质量不足")

    stability = features.get("stability", 0.7)
    score += (stability - 0.5) * 0.2

    if features.get("eeg_valid") and features.get("eeg_quality_good", 1.0):
        eeg_focus = features.get("eeg_engagement_index", features.get("eeg_focus_index"))
        eeg_fatigue = features.get("eeg_fatigue_index")
        eeg_workload = features.get("eeg_workload_index")
        if eeg_focus is not None:
            focus_adjust = max(-0.08, min(0.08, (float(eeg_focus) - 0.35) * 0.12))
            score += focus_adjust
            if focus_adjust > 0.03:
                states.append("脑电专注趋势")
            elif focus_adjust < -0.03:
                states.append("脑电专注趋势偏低")
        if eeg_fatigue is not None and float(eeg_fatigue) > 4.0:
            score -= 0.04
            states.append("脑电疲劳趋势")
        if eeg_workload is not None:
            workload_adjust = max(-0.04, min(0.04, float(eeg_workload) * 0.015))
            score += workload_adjust
            if workload_adjust > 0.025:
                states.append("脑电认知负荷上升")

    region_confidence = features.get("region_confidence", 0)
    region_margin = features.get("region_margin", 0)
    if region_confidence and region_confidence < 0.45:
        score -= 0.08
        states.append("注视区域置信度低")
    elif region_margin and region_margin < 0.08:
        score -= 0.04
        states.append("注视区域边界不稳定")

    engagement = features.get("engagement", 0.9)
    score += (engagement - 0.5) * 0.15

    if is_distracted:
        score = min(0.3, score)

    base_score = max(0.1, min(1.0, score))
    if tension_factor > 0 and score > 1.0:
        score = min(1.2, score)
    else:
        score = base_score

    if score < 0.4:
        level = 0
    elif score < 0.7:
        level = 1
    else:
        level = 2

    if is_distracted:
        attention_state = "走神"
    elif score >= 1.1:
        attention_state = "高度紧张"
    elif score >= 1.0:
        attention_state = "紧张"
    elif tension_factor > 0.7:
        attention_state = "紧张"
    elif tension_factor > 0.4:
        attention_state = "适度紧张"
    elif tension_factor > 0:
        attention_state = "放松"
    else:
        attention_state = "正常"

    return {
        "level": level,
        "score": round(score, 2),
        "confidence": min(0.9, round(0.5 + score * 0.3, 2)),
        "suggestion": get_suggestion(level),
        "stability": round(features.get("stability", 0.7), 2),
        "state": attention_state,
        "states": states,
        "eeg_used": bool(features.get("eeg_valid") and features.get("eeg_quality_good", 1.0)),
    }


def get_suggestion(level):
    suggestions = SUGGESTIONS.get(level, SUGGESTIONS[1])
    return random.choice(suggestions)
