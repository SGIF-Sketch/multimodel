"""Training worker: persist every successful evaluated model, not just a winner."""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from .engine import ALGORITHMS, train_models
from .storage import Store, new_id, read_json, write_json


def run(root, owner, job_id):
    store = Store(root)
    directory = store.directory(owner, "jobs", job_id)
    request = read_json(directory / "request.json")
    metadata = store.metadata(owner, "jobs", job_id)

    def update(fraction, message):
        metadata.update(status="training", progress=round(float(fraction), 3), message=message, updated_at=time.time())
        write_json(directory / "metadata.json", metadata)

    try:
        metadata.update(status="preparing", message="检查数据、划分训练与测试样本。", updated_at=time.time())
        write_json(directory / "metadata.json", metadata)
        dataset = store.metadata(owner, "datasets", request["dataset_id"])
        frame = pd.read_pickle(store.directory(owner, "datasets", request["dataset_id"]) / "frame.pkl")
        experiment = train_models(frame, request["config"], progress=update)
        metadata.update(status="evaluating", progress=0.95, message="保存各模型和独立测试结果。")
        write_json(directory / "metadata.json", metadata)
        write_json(directory / "split.json", dict(train=experiment["train_indices"], test=experiment["test_indices"]))
        labels = {item["id"]: item["label"] for item in ALGORITHMS[experiment["task"]]}
        for algorithm, result in experiment["results"].items():
            model_id = new_id()
            model_directory = store.directory(owner, "models", model_id)
            model_directory.mkdir(parents=True)
            bundle = {key: experiment[key] for key in ("task", "target", "features", "feature_schema", "config")}
            bundle.update(pipeline=result["pipeline"], algorithm=algorithm, sklearn_version=sklearn.__version__)
            temporary = model_directory / "model.tmp.joblib"
            joblib.dump(bundle, temporary, compress=3)
            os.replace(temporary, model_directory / "model.joblib")
            model = dict(model_id=model_id, job_id=job_id, name=labels[algorithm] + " · " + dataset["name"],
                         algorithm=algorithm, algorithm_label=labels[algorithm], task=experiment["task"],
                         target=experiment["target"], features=experiment["features"],
                         feature_schema=experiment["feature_schema"], config=experiment["config"],
                         train_metrics=result["train_metrics"], test_metrics=result["test_metrics"],
                         confusion_matrix=result.get("confusion_matrix"), labels=result.get("labels"),
                         seconds=result["seconds"], created_at=time.time(), dataset_name=dataset["name"],
                         dataset_fingerprint=dataset["fingerprint"], sklearn_version=sklearn.__version__,
                         train_rows=len(experiment["train_indices"]), test_rows=len(experiment["test_indices"]),
                         warnings=experiment.get("warnings", []),
                         artifact_sha256=hashlib.sha256((model_directory / "model.joblib").read_bytes()).hexdigest())
            write_json(model_directory / "metadata.json", model)
            metadata["models"].append(model)
        metadata.update(failures=experiment["failures"], warnings=experiment.get("warnings", []), progress=1,
                        status="completed" if metadata["models"] else "failed",
                        message=f"完成：{len(metadata['models'])} 个模型可用于预测。", updated_at=time.time())
        if not metadata["models"]:
            metadata["error"] = "所选算法均未完成训练，请查看各算法的失败原因。"
        write_json(directory / "metadata.json", metadata)
    except Exception as exc:
        metadata.update(status="failed", error=str(exc), message=str(exc), updated_at=time.time())
        write_json(directory / "metadata.json", metadata)
        raise


if __name__ == "__main__":
    run(*sys.argv[1:4])
