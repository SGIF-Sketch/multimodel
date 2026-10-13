import math
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
LEGACY_GAZE_DIR = PROJECT_ROOT / "code" / "app_with_analysis" / "yandong"
if str(LEGACY_GAZE_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_GAZE_DIR))

import gaze_mapping_benchmark as point_benchmark  # noqa: E402


DEFAULT_MAPPER_SPECS = {
    "realtime_mediapipe": {
        "name": "region_mp536_et160",
        "label": "mp53.6-et160",
        "path": PROJECT_ROOT
        / "models"
        / "gaze_region_pretrain"
        / "realtime_mediapipe_all_extra_trees_160_shots4_v1"
        / "realtime_mediapipe_all_extra_trees_160_shots4_v1.joblib",
        "color": (0, 255, 90),
    },
    "fast_l2cs": {
        "name": "region_l2cs732_et160",
        "label": "l2cs73.2-et160",
        "path": PROJECT_ROOT
        / "models"
        / "gaze_region_pretrain"
        / "realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1"
        / "realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1.joblib",
        "color": (0, 220, 255),
    },
    "current_best": {
        "name": "region_best75",
        "label": "best75.8",
        "path": PROJECT_ROOT
        / "models"
        / "gaze_region_pretrain"
        / "reprocessed_no_prevideo_l2cs_all_mediapipe_all_soft_vote_tree_svc_shots4_v1"
        / "reprocessed_no_prevideo_l2cs_all_mediapipe_all_soft_vote_tree_svc_shots4_v1.joblib",
        "color": (0, 255, 255),
    },
    "runner_up": {
        "name": "region_stack72",
        "label": "stack72.5",
        "path": PROJECT_ROOT
        / "models"
        / "gaze_region_pretrain"
        / "reprocessed_no_prevideo_l2cs_all_mediapipe_all_stack_tree_svc_logistic_shots4_v1"
        / "reprocessed_no_prevideo_l2cs_all_mediapipe_all_stack_tree_svc_logistic_shots4_v1.joblib",
        "color": (255, 80, 255),
    },
}


@dataclass
class RegionMapperPrediction:
    name: str
    label: str
    pred_region: str = ""
    max_prob: float | None = None
    second_prob: float | None = None
    prob_margin: float | None = None
    valid_samples: dict[str, int] | None = None
    status: str = "no_prediction"
    reason: str = ""


def parse_combo(value):
    parts = []
    for item in str(value or "").split("+"):
        item = item.strip()
        if not item:
            continue
        backend, feature_set = item.split("/", 1)
        parts.append((backend.strip(), feature_set.strip()))
    return parts


def summarize_frame_features(features):
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or len(features) == 0:
        return None
    median = np.median(features, axis=0)
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0)
    q25 = np.percentile(features, 25, axis=0)
    q75 = np.percentile(features, 75, axis=0)
    spread = q75 - q25
    count = np.asarray([math.log1p(len(features))], dtype=float)
    return np.concatenate([median, mean, std, spread, count])


def class_probabilities(estimator, x):
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(x)
        classes = list(getattr(estimator, "classes_", []))
        return probabilities, classes
    if hasattr(estimator, "named_steps"):
        last = list(estimator.named_steps.values())[-1]
        if hasattr(last, "classes_") and hasattr(estimator, "predict_proba"):
            return estimator.predict_proba(x), list(last.classes_)
    return None, None


class LiveRegionMapper:
    def __init__(self, name, label, path, color):
        self.name = str(name)
        self.label = str(label or name)
        self.path = Path(path)
        self.color = tuple(color)
        payload = joblib.load(self.path)
        if isinstance(payload, dict) and "estimator" in payload:
            self.estimator = payload["estimator"]
            self.combo = payload.get("combo", "l2cs/all+mediapipe/all")
            self.feature_dim = int(payload.get("feature_dim", 0) or 0)
            self.region_order = list(payload.get("region_order") or [])
        else:
            self.estimator = payload
            self.combo = "l2cs/all+mediapipe/all"
            self.feature_dim = 0
            self.region_order = []
        self.parts = parse_combo(self.combo)

    def required_backends(self):
        return sorted({backend for backend, _feature_set in self.parts})

    def _transformed_features(self, outputs, backend, feature_set):
        rows = []
        for output in outputs:
            if not output.valid or output.feature is None:
                continue
            transformed = point_benchmark.transform_features(backend, output.feature, feature_set)
            if transformed is None or len(transformed) == 0:
                continue
            rows.append(np.asarray(transformed[0], dtype=float))
        if not rows:
            return None
        return np.asarray(rows, dtype=float)

    def build_feature(self, records_by_backend):
        summaries = []
        valid_samples = {}
        for backend, feature_set in self.parts:
            outputs = records_by_backend.get(backend, [])
            features = self._transformed_features(outputs, backend, feature_set)
            if features is None:
                return None, valid_samples, f"missing {backend}/{feature_set}"
            summary = summarize_frame_features(features)
            if summary is None or not np.all(np.isfinite(summary)):
                return None, valid_samples, f"bad summary {backend}/{feature_set}"
            summaries.append(summary)
            valid_samples[f"{backend}/{feature_set}"] = int(len(features))
        feature = np.concatenate(summaries).reshape(1, -1)
        if self.feature_dim and feature.shape[1] != self.feature_dim:
            return None, valid_samples, f"feature_dim {feature.shape[1]} != {self.feature_dim}"
        return feature, valid_samples, ""

    def predict(self, records_by_backend):
        feature, valid_samples, reason = self.build_feature(records_by_backend)
        if feature is None:
            return RegionMapperPrediction(
                name=self.name,
                label=self.label,
                valid_samples=valid_samples,
                status="no_features",
                reason=reason,
            )
        pred = str(self.estimator.predict(feature)[0])
        probabilities, classes = class_probabilities(self.estimator, feature)
        max_prob = None
        second_prob = None
        margin = None
        if probabilities is not None and classes:
            probs = np.asarray(probabilities[0], dtype=float)
            order = np.argsort(probs)[::-1]
            pred = str(classes[order[0]])
            max_prob = float(probs[order[0]])
            second_prob = float(probs[order[1]]) if len(order) > 1 else 0.0
            margin = max_prob - second_prob
        return RegionMapperPrediction(
            name=self.name,
            label=self.label,
            pred_region=pred,
            max_prob=max_prob,
            second_prob=second_prob,
            prob_margin=margin,
            valid_samples=valid_samples,
            status="ok",
        )


def resolve_mapper_specs(requested):
    names = [item.strip() for item in str(requested or "").split(",") if item.strip()]
    if not names or names == ["none"]:
        return []
    if "top2" in names:
        names = ["current_best", "runner_up"] + [name for name in names if name != "top2"]
    specs = []
    for name in names:
        if name in DEFAULT_MAPPER_SPECS:
            specs.append(DEFAULT_MAPPER_SPECS[name])
            continue
        path = Path(name)
        if path.exists():
            specs.append(
                {
                    "name": path.stem[:40],
                    "label": path.stem[:18],
                    "path": path,
                    "color": (200, 200, 200),
                }
            )
            continue
        raise FileNotFoundError(f"Unknown region mapper '{name}'")
    return specs


def load_region_mappers(requested):
    mappers = []
    for spec in resolve_mapper_specs(requested):
        mappers.append(
            LiveRegionMapper(
                name=spec["name"],
                label=spec.get("label") or spec["name"],
                path=spec["path"],
                color=spec.get("color", (200, 200, 200)),
            )
        )
    return mappers
