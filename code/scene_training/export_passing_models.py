"""Copy only independently validated inference assets into runtime model roots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any


RELEASE_VERSION = "public-multimodal-2026.09.01"

EXPORTS: dict[str, list[dict[str, Any]]] = {
    "driving_simulation": [
        {
            "artifact": "mpddf-eeg-eye-wrist-v2",
            "variant_id": "eeg_eye_wrist_mpddf",
            "modalities": ["eeg", "eye", "wrist"],
            "priority": 10,
        },
        {
            "artifact": "mpddf-eeg-wrist-v2",
            "variant_id": "eeg_wrist_mpddf",
            "modalities": ["eeg", "wrist"],
            "priority": 20,
        },
        {
            "artifact": "mpddf-eeg-risk-v1",
            "variant_id": "eeg_mpddf_risk",
            "modalities": ["eeg"],
            "priority": 50,
        },
    ],
    "smart_classroom": [
        {
            "artifact": "bbbd-eeg-eye-wrist-v3",
            "variant_id": "eeg_eye_wrist_bbbd",
            "modalities": ["eeg", "eye", "wrist"],
            "priority": 10,
        },
        {
            "artifact": "bbbd-eeg-eye-v2",
            "variant_id": "eeg_eye_bbbd",
            "modalities": ["eeg", "eye"],
            "priority": 20,
        },
        {
            "artifact": "bbbd-eeg-wrist-v2",
            "variant_id": "eeg_wrist_bbbd",
            "modalities": ["eeg", "wrist"],
            "priority": 30,
        },
        {
            "artifact": "bbbd-eye-wrist-v2",
            "variant_id": "eye_wrist_bbbd",
            "modalities": ["eye", "wrist"],
            "priority": 40,
        },
        {
            "artifact": "bbbd-eeg-v1",
            "variant_id": "eeg_bbbd",
            "modalities": ["eeg"],
            "priority": 50,
        },
    ],
    "office_state": [
        {
            "artifact": "cogwear-eeg-wrist-v1",
            "variant_id": "eeg_wrist_cogwear",
            "modalities": ["eeg", "wrist"],
            "priority": 10,
        },
        {
            "artifact": "cogwear-eeg-v1",
            "variant_id": "eeg_cogwear",
            "modalities": ["eeg"],
            "priority": 15,
        },
        {
            "artifact": "cldrive-eeg-eye-wrist-v1",
            "variant_id": "eeg_eye_wrist_cldrive_office",
            "modalities": ["eeg", "eye", "wrist"],
            "priority": 20,
        },
        {
            "artifact": "physionet-eeg-eye-wrist-v1",
            "variant_id": "eeg_eye_wrist_physionet",
            "modalities": ["eeg", "eye", "wrist"],
            "priority": 25,
        },
        {
            "artifact": "dryad-eeg-wrist-v1",
            "variant_id": "eeg_wrist_dryad",
            "modalities": ["eeg", "wrist"],
            "priority": 30,
        },
        {
            "artifact": "dryad-eeg-v1",
            "variant_id": "eeg_dryad",
            "modalities": ["eeg"],
            "priority": 40,
        },
        {
            "artifact": "dryad-wrist-v1",
            "variant_id": "wrist_dryad",
            "modalities": ["wrist"],
            "priority": 50,
        },
        {
            "artifact": "wesad-wrist-v1",
            "variant_id": "wrist_wesad",
            "modalities": ["wrist"],
            "priority": 60,
        },
    ],
    "rest_recovery": [
        {
            "artifact": "qol-stress-wrist-v1",
            "variant_id": "wrist_qol_stress",
            "modalities": ["wrist"],
            "priority": 10,
        },
        {
            "artifact": "cldrive-eeg-eye-wrist-v1",
            "variant_id": "eeg_eye_wrist_cldrive",
            "modalities": ["eeg", "eye", "wrist"],
            "priority": 20,
        },
        {
            "artifact": "physionet-eeg-eye-wrist-v1",
            "variant_id": "eeg_eye_wrist_physionet",
            "modalities": ["eeg", "eye", "wrist"],
            "priority": 25,
        },
        {
            "artifact": "dryad-eeg-wrist-v1",
            "variant_id": "eeg_wrist_dryad",
            "modalities": ["eeg", "wrist"],
            "priority": 30,
        },
        {
            "artifact": "dryad-eeg-v1",
            "variant_id": "eeg_dryad",
            "modalities": ["eeg"],
            "priority": 40,
        },
        {
            "artifact": "dryad-wrist-v1",
            "variant_id": "wrist_dryad",
            "modalities": ["wrist"],
            "priority": 50,
        },
        {
            "artifact": "wesad-wrist-v1",
            "variant_id": "wrist_wesad",
            "modalities": ["wrist"],
            "priority": 60,
        },
    ],
}


def _copy_artifact(
    scene_id: str,
    config: dict[str, Any],
    artifact_root: Path,
    model_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    artifact_name = str(config["artifact"])
    source_dir = artifact_root / scene_id / artifact_name
    metrics_path = source_dir / "metrics.json"
    model_path = source_dir / "model.joblib"
    if not metrics_path.exists():
        print(f"skip {scene_id}/{artifact_name}: metrics missing")
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("status") != "passed" or not model_path.exists():
        print(f"skip {scene_id}/{artifact_name}: validation did not pass")
        return None
    if metrics.get("variant_id") != config["variant_id"]:
        raise ValueError(
            f"variant mismatch for {scene_id}/{artifact_name}: "
            f"{metrics.get('variant_id')} != {config['variant_id']}"
        )

    selected_name = str(metrics["selected_model"])
    selected_metrics = metrics["candidates"][selected_name]
    version_dir = model_root / scene_id / artifact_name
    version_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "model.joblib",
        "metrics.json",
        "feature_names.json",
        "feature_importance.csv",
    ):
        source_path = source_dir / name
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        shutil.copy2(source_path, version_dir / name)

    limitations = [
        "Public-dataset population, task, and device differ from the local demonstration hardware.",
        "Output is a statistical association for research demonstration, not a causal, clinical, or safety conclusion.",
    ]
    source = dict(metrics.get("source", {}))
    if source.get("known_domain_gap"):
        limitations.append(str(source["known_domain_gap"]))
    if source.get("target_gap"):
        limitations.append(str(source["target_gap"]))
    if metrics.get("label_semantics"):
        limitations.append(str(metrics["label_semantics"]))
    source_card = {
        "scene_id": scene_id,
        "version": artifact_name,
        "source": source,
        "feature_names": metrics["feature_names"],
        "validation": {
            "split": selected_metrics["validation"],
            "calibration": selected_metrics["calibration"],
            "macro_f1": selected_metrics["macro_f1"],
            "roc_auc": selected_metrics["roc_auc"],
            "ece": selected_metrics["ece"],
            "subjects": selected_metrics["subjects"],
            "samples": selected_metrics["samples"],
            "decision_threshold": selected_metrics.get("decision_threshold"),
            "no_subject_overlap": metrics["no_subject_overlap"],
        },
        "limitations": limitations,
    }
    (version_dir / "model_card.json").write_text(
        json.dumps(source_card, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    validation = {
        "status": "passed",
        "method": selected_metrics["validation"],
        "calibration": selected_metrics["calibration"],
        "grouped_macro_f1": selected_metrics["macro_f1"],
        "roc_auc": selected_metrics["roc_auc"],
        "ece": selected_metrics["ece"],
        "subjects": selected_metrics["subjects"],
        "samples": selected_metrics["samples"],
        "selected_model": selected_name,
    }
    if selected_metrics.get("decision_threshold") is not None:
        validation["decision_threshold"] = selected_metrics["decision_threshold"]
        classes = list(selected_metrics.get("classes", []))
        score_map = metrics.get("class_score_map", {})
        if len(classes) == 2 and all(str(label) in score_map for label in classes):
            threshold = float(selected_metrics["decision_threshold"])
            validation["decision_boundary_score"] = round(
                (1.0 - threshold) * float(score_map[str(classes[0])])
                + threshold * float(score_map[str(classes[1])]),
                3,
            )
    variant = {
        "variant_id": metrics["variant_id"],
        "priority": int(config["priority"]),
        "modalities": list(config["modalities"]),
        "model_path": f"../{artifact_name}/model.joblib",
        "feature_names": metrics["feature_names"],
        "class_score_map": metrics["class_score_map"],
        "confidence_middle_threshold": 0.55,
        "feature_importance_path": f"../{artifact_name}/feature_importance.csv",
        "validation": validation,
    }
    boundary = validation.get("decision_boundary_score")
    score_values = sorted(
        set(float(value) for value in metrics.get("class_score_map", {}).values())
    )
    if boundary is not None:
        boundary = float(boundary)
        if scene_id == "driving_simulation":
            variant["level_thresholds"] = [
                round(min(40.0, boundary - 1.0), 3),
                round(boundary, 3),
            ]
        else:
            variant["level_thresholds"] = [
                round(max(0.0, boundary - 10.0), 3),
                round(min(100.0, boundary + 10.0), 3),
            ]
    elif len(score_values) >= 3:
        variant["level_thresholds"] = [
            round((score_values[0] + score_values[1]) / 2.0, 3),
            round((score_values[-2] + score_values[-1]) / 2.0, 3),
        ]
    elif len(score_values) == 2:
        midpoint = (score_values[0] + score_values[1]) / 2.0
        variant["level_thresholds"] = [
            round(max(0.0, midpoint - 10.0), 3),
            round(min(100.0, midpoint + 10.0), 3),
        ]
    print(f"exported {scene_id}/{artifact_name}")
    return variant, metrics


def export_scene(
    scene_id: str,
    configs: list[dict[str, Any]],
    artifact_root: Path,
    model_root: Path,
) -> list[str]:
    current_manifest_path = model_root / scene_id / "current" / "manifest.json"
    if not current_manifest_path.exists():
        raise FileNotFoundError(current_manifest_path)
    manifest = json.loads(current_manifest_path.read_text(encoding="utf-8"))
    managed_ids = {str(config["variant_id"]) for config in configs}
    retained = [
        item
        for item in manifest.get("variants", [])
        if str(item.get("variant_id")) not in managed_ids
    ]

    exported: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for config in configs:
        result = _copy_artifact(scene_id, config, artifact_root, model_root)
        if result is not None:
            exported.append(result)
    variants = [item[0] for item in exported] + retained
    variants.sort(key=lambda item: int(item.get("priority", 999)))
    manifest["variants"] = variants
    manifest["version"] = RELEASE_VERSION
    manifest["unavailable_reason"] = "" if variants else "尚无通过验证的模型资产"
    if exported:
        first_artifact = next(
            config["artifact"]
            for config in configs
            if config["variant_id"] == exported[0][0]["variant_id"]
        )
        manifest["feature_importance_path"] = (
            f"../{first_artifact}/feature_importance.csv"
        )

    if scene_id == "driving_simulation":
        for variant, _ in exported:
            threshold = variant["validation"].get("decision_threshold")
            if threshold is not None:
                manifest["level_thresholds"] = [40.0, round(float(threshold) * 100.0, 1)]
                break
    elif scene_id in {"office_state", "rest_recovery"}:
        for variant, _ in exported:
            boundary = variant["validation"].get("decision_boundary_score")
            if boundary is not None:
                boundary = float(boundary)
                manifest["level_thresholds"] = [
                    round(max(0.0, boundary - 10.0), 1),
                    round(min(100.0, boundary + 10.0), 1),
                ]
                break

    if scene_id == "office_state":
        manifest.update(
            {
                "name": "认知负荷代理",
                "description": "展示与公开认知负荷任务相似的负荷相关状态趋势。",
                "score_label": "负荷相关状态",
                "boundary": (
                    "仅用于认知负荷相关趋势的科研展示；当前首选模型比较 CogWear "
                    "静息基线与 Stroop 任务，尚未在真实办公室外部验证，不评价心理健康、"
                    "工作表现或疾病。"
                ),
            }
        )
    elif scene_id == "rest_recovery":
        manifest.update(
            {
                "name": "静息放松",
                "description": "展示当前状态与公开数据中引导放松或压力条件的相似趋势。",
                "score_label": "放松状态",
                "boundary": (
                    "仅表示与公开引导放松/压力条件的统计相似性，不测量纵向恢复速度、"
                    "睡眠质量或健康状态，也不提供医疗结论。"
                ),
            }
        )

    provenance = []
    seen_sources = set()
    for _, metrics in exported:
        source = metrics.get("source", {})
        name = str(source.get("dataset", "public dataset"))
        url = str(source.get("url", ""))
        identity = (name, url)
        if identity in seen_sources:
            continue
        seen_sources.add(identity)
        provenance.append(
            {
                "name": name,
                "url": url,
                "license": str(source.get("license", "未登记")),
                "participants": source.get("participants"),
                "source_task": str(source.get("source_task", "")),
                "target_gap": str(
                    source.get("target_gap", source.get("known_domain_gap", ""))
                ),
                "intended_role": "公开数据内部受试者分组验证来源",
            }
        )
    if provenance:
        manifest["provenance"] = provenance

    current_manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return [str(config["artifact"]) for config in configs if any(
        variant["variant_id"] == config["variant_id"] for variant, _ in exported
    )]


def export_all(artifact_root: Path, model_root: Path) -> dict[str, list[str]]:
    return {
        scene_id: export_scene(scene_id, configs, artifact_root, model_root)
        for scene_id, configs in EXPORTS.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("data/public_scene_training/artifacts"),
    )
    parser.add_argument(
        "--model-root", type=Path, default=Path("models/scenes")
    )
    parser.add_argument("--also-model-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    targets = [args.model_root, *args.also_model_root]
    summaries = {str(target): export_all(args.artifact_root, target) for target in targets}
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
