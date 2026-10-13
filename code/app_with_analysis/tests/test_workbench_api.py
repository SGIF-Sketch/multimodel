"""HTTP-to-worker end-to-end tests; real models, no sensor hardware."""
import io
import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd
from flask import Flask

from ml_workbench.api import create_blueprint


class WorkbenchApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.app = Flask(__name__)
        self.app.config.update(SECRET_KEY="test-workbench", TESTING=True)
        self.blueprint = create_blueprint(self.root)
        self.app.register_blueprint(self.blueprint)
        self.client = self.app.test_client()

    def tearDown(self):
        self.blueprint.workbench_jobs.pending.join()
        self.temporary.cleanup()

    def upload(self, client=None, excel=False):
        client = client or self.client
        frame = pd.DataFrame({"person": [f"p{i // 5}" for i in range(80)],
                              "x": [i % 17 for i in range(80)],
                              "category": ["甲" if i % 2 else "乙" for i in range(80)],
                              "label": ["投入" if i % 17 > 7 else "分散" for i in range(80)],
                              "value": [float((i % 17) * 2 + i % 3) for i in range(80)]})
        contents = io.BytesIO()
        if excel:
            frame.to_excel(contents, index=False)
            filename = "samples.xlsx"
        else:
            contents.write(frame.to_csv(index=False).encode("utf-8"))
            filename = "samples.csv"
        contents.seek(0)
        response = client.post("/api/workbench/datasets", data={"file": (contents, filename)})
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.json

    def train(self, dataset, task="classification", algorithms=None):
        config = dict(task=task, target="label" if task == "classification" else "value", features=["x", "category"],
                      algorithms=algorithms or ["extra_trees", "decision_tree", "knn"],
                      split="group", split_column="person", test_size=.25, seed=42,
                      params={"n_estimators": 10, "max_depth": 4, "k": 200})
        response = self.client.post("/api/workbench/train", json={"dataset_id": dataset["dataset_id"], "config": config})
        self.assertEqual(response.status_code, 202, response.get_data(as_text=True))
        deadline = time.monotonic() + 75
        while time.monotonic() < deadline:
            status = self.client.get("/api/workbench/jobs/" + response.json["job_id"]).json
            if status["status"] in {"completed", "failed", "interrupted"}:
                self.assertEqual(status["status"], "completed", status)
                return status
            time.sleep(.1)
        self.fail("Training worker timed out")

    def test_all_success_models_switch_reload_and_batch(self):
        dataset = self.upload()
        status = self.train(dataset)
        self.assertEqual({item["algorithm"] for item in status["models"]}, {"extra_trees", "decision_tree"})
        self.assertIn("knn", status["failures"])
        self.assertEqual(len(self.client.get("/api/workbench/models").json["models"]), 2)
        for model in status["models"]:
            route = "/api/workbench/models/" + model["model_id"]
            result = self.client.post(route + "/predict", json={"rows": [{"x": 12, "category": "全新类别"}]} )
            self.assertEqual(result.status_code, 200, result.get_data(as_text=True))
            self.assertIn(result.json["prediction_column"], result.json["rows"][0])
            self.assertTrue(result.json["probability_columns"])
            batch = self.client.post(route + "/predict-file", data={"file": (io.BytesIO(b'x,category\n3,new\n12,new\n'), "new.csv")})
            self.assertEqual(batch.status_code, 200)
            self.assertEqual(batch.json["count"], 2)
            self.assertIn("wb_prediction", batch.json["csv"])
            missing = self.client.post(route + "/predict", json={"rows": [{"x": 2}]})
            self.assertEqual(missing.status_code, 400)
            other = self.app.test_client()
            self.assertEqual(other.get(route).status_code, 404)
            self.assertEqual(other.get("/api/workbench/jobs/" + status["job_id"]).status_code, 404)
        # A new service instance can load the same stored artifacts and owner cookie.
        with self.client.session_transaction() as stored:
            owner = stored["workbench_owner"]
        restarted = Flask("restarted")
        restarted.config.update(SECRET_KEY="test-workbench", TESTING=True)
        restarted.register_blueprint(create_blueprint(self.root))
        fresh = restarted.test_client()
        with fresh.session_transaction() as stored:
            stored["workbench_owner"] = owner
        self.assertEqual(len(fresh.get("/api/workbench/models").json["models"]), 2)
        route = "/api/workbench/models/" + status["models"][0]["model_id"] + "/predict"
        self.assertEqual(fresh.post(route, json={"rows": [{"x": 9, "category": "甲"}]}).status_code, 200)

    def test_regression_excel_and_invalid_upload(self):
        dataset = self.upload(excel=True)
        status = self.train(dataset, "regression", ["linear_regression", "extra_trees"])
        self.assertEqual(len(status["models"]), 2)
        for model in status["models"]:
            self.assertIn("mae", model["test_metrics"])
            route = "/api/workbench/models/" + model["model_id"] + "/predict"
            response = self.client.post(route, json={"rows": [{"x": 5, "category": "甲"}]})
            self.assertEqual(response.status_code, 200)
            self.assertIsInstance(response.json["rows"][0][response.json["prediction_column"]], (int, float))
            self.assertEqual(response.json["probability_columns"], [])
        invalid = self.client.post("/api/workbench/datasets", data={"file": (io.BytesIO(b'bad'), "model.joblib")})
        self.assertEqual(invalid.status_code, 400)
        hostile = self.client.post("/api/workbench/train", headers={"Origin": "https://example.invalid"}, json={})
        self.assertEqual(hostile.status_code, 403)


if __name__ == "__main__":
    unittest.main()
