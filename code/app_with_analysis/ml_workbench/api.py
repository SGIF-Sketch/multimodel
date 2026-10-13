"""Flask endpoints for the independent upload/train/choose/predict workbench."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from flask import Blueprint, jsonify, render_template, request, session

from .data_io import profile_frame, read_table
from .engine import ALGORITHMS, predict_bundle
from .jobs import JobService
from .storage import Store, new_id, write_json


def create_blueprint(root):
    blueprint = Blueprint("workbench", __name__)
    store = Store(root)
    jobs = JobService(store)

    def owner():
        if "workbench_owner" not in session:
            session["workbench_owner"] = new_id()
            session.permanent = True
        return session["workbench_owner"]

    @blueprint.before_request
    def guard_request():
        if request.path.startswith("/api/workbench"):
            if (request.content_length or 0) > 11 * 1024 * 1024:
                return jsonify(error="上传文件超过 10MB 限制。"), 413
            origin = request.headers.get("Origin")
            if request.method == "POST" and origin and origin.rstrip("/") != request.host_url.rstrip("/"):
                return jsonify(error="请从本平台页面提交请求。"), 403
        owner()

    @blueprint.errorhandler(ValueError)
    def bad_input(exc):
        return jsonify(error=str(exc)), 400

    @blueprint.errorhandler(FileNotFoundError)
    def missing_record(exc):
        return jsonify(error=str(exc)), 404

    @blueprint.after_request
    def private_api_response(response):
        if request.path.startswith("/api/workbench"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def uploaded_frame():
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            raise ValueError("请选择一个 CSV 或 XLSX 文件。")
        contents = uploaded.read(10 * 1024 * 1024 + 1)
        return uploaded.filename, contents, read_table(contents, uploaded.filename)

    @blueprint.get("/workbench")
    def page():
        return render_template("workbench.html")

    @blueprint.get("/api/workbench/catalog")
    def catalog():
        return jsonify(algorithms=ALGORITHMS, limits=dict(max_bytes=10 * 1024 * 1024, max_rows=20000,
                        max_columns=60, max_features=30, max_trees=200, max_pending_jobs=8))

    @blueprint.post("/api/workbench/datasets")
    def upload_dataset():
        filename, contents, frame = uploaded_frame()
        dataset_id = new_id()
        directory = store.directory(owner(), "datasets", dataset_id)
        directory.mkdir(parents=True)
        frame.to_pickle(directory / "frame.pkl")
        profile = profile_frame(frame)
        metadata = dict(profile, dataset_id=dataset_id, name=Path(filename.replace("\\", "/")).name,
                        rows=len(frame), created_at=time.time(), fingerprint=hashlib.sha256(contents).hexdigest())
        write_json(directory / "metadata.json", metadata)
        return jsonify(metadata), 201

    @blueprint.post("/api/workbench/train")
    def train():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
            raise ValueError("缺少训练配置。")
        result = jobs.submit(owner(), payload.get("dataset_id"), payload["config"])
        return jsonify(result), 202

    @blueprint.get("/api/workbench/jobs/<job_id>")
    def job(job_id):
        return jsonify(store.metadata(owner(), "jobs", job_id))

    @blueprint.get("/api/workbench/models")
    def models():
        return jsonify(models=store.list_records(owner(), "models"))

    @blueprint.get("/api/workbench/models/<model_id>")
    def model_detail(model_id):
        return jsonify(store.metadata(owner(), "models", model_id))

    def predict(model_id, frame):
        metadata = store.metadata(owner(), "models", model_id)
        if metadata.get("sklearn_version") != sklearn.__version__:
            raise ValueError("该模型的训练环境版本与当前环境不同，请在当前环境重新训练。")
        directory = store.directory(owner(), "models", model_id)
        path = directory / "model.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["artifact_sha256"]:
            raise ValueError("模型文件校验失败，请重新训练。")
        bundle = joblib.load(path)
        result = predict_bundle(bundle, frame)
        # Nulls, rather than NaN/Infinity, keep JSON valid for browser fetch().
        import json
        rows = json.loads(result.to_json(orient="records", force_ascii=False))
        output_columns = [column for column in result.columns if column not in frame.columns]
        prediction_column = result.attrs.get("prediction_column") or next((name for name in output_columns if "prediction" in name.lower() or "预测" in name), output_columns[0] if output_columns else "prediction")
        export_frame = result.copy()
        for column in export_frame.select_dtypes(include=["object", "string"]).columns:
            export_frame[column] = export_frame[column].map(
                lambda value: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else value
            )
        return dict(rows=rows, columns=list(result.columns), count=len(result), prediction_column=prediction_column,
                    probability_columns=[name for name in output_columns if name != prediction_column],
                    csv=export_frame.to_csv(index=False), model_id=model_id)

    @blueprint.post("/api/workbench/models/<model_id>/predict")
    def predict_rows(model_id):
        payload = request.get_json(silent=True)
        rows = payload.get("rows") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not rows or len(rows) > 20000 or any(not isinstance(row, dict) for row in rows):
            raise ValueError("请提交 1～20,000 条有效预测记录。")
        if any(len(row) > 60 for row in rows):
            raise ValueError("预测数据最多支持 60 列。")
        return jsonify(predict(model_id, pd.DataFrame(rows)))

    @blueprint.post("/api/workbench/models/<model_id>/predict-file")
    def predict_file(model_id):
        _, _, frame = uploaded_frame()
        return jsonify(predict(model_id, frame))

    blueprint.workbench_store = store
    blueprint.workbench_jobs = jobs
    return blueprint
