"""Run bounded training jobs in separate Python processes, away from sensors."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from .storage import new_id, write_json


class JobService:
    def __init__(self, store):
        self.store = store
        self.pending = queue.Queue(maxsize=8)
        self.store.interrupt_unfinished()
        self.thread = None
        self.lock = threading.Lock()

    def submit(self, owner, dataset_id, config):
        self.store.metadata(owner, "datasets", dataset_id)
        with self.lock:
            if self.pending.full():
                raise ValueError("训练队列已满，请等待已有任务完成。")
            job_id = new_id()
            directory = self.store.directory(owner, "jobs", job_id)
            directory.mkdir(parents=True)
            now = time.time()
            metadata = dict(job_id=job_id, dataset_id=dataset_id, status="queued", progress=0,
                            message="等待训练，所有成功模型都会保存。", created_at=now,
                            updated_at=now, models=[], failures={})
            write_json(directory / "metadata.json", metadata)
            write_json(directory / "request.json", dict(owner=owner, dataset_id=dataset_id, config=config))
            self.pending.put((owner, job_id))
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name="workbench-job-queue", daemon=True)
                self.thread.start()
            return metadata

    def _run(self):
        while True:
            try:
                owner, job_id = self.pending.get(timeout=5)
            except queue.Empty:
                with self.lock:
                    if self.pending.empty():
                        self.thread = None
                        return
                    continue
            directory = self.store.directory(owner, "jobs", job_id)
            try:
                environment = dict(os.environ)
                environment.update(PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
                app_directory = Path(__file__).resolve().parents[1]
                with (directory / "worker.log").open("wb") as output:
                    process = subprocess.Popen(
                        [sys.executable, "-m", "ml_workbench.worker", str(self.store.root), owner, job_id],
                        cwd=app_directory, env=environment, stdin=subprocess.DEVNULL,
                        stdout=output, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    try:
                        process.wait(timeout=20 * 60)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        raise RuntimeError("训练超过 20 分钟，已停止。请减少数据或模型参数后重试。")
                metadata = self.store.metadata(owner, "jobs", job_id)
                if metadata["status"] not in {"completed", "failed"}:
                    raise RuntimeError("训练进程未正常结束，请检查该任务的 worker.log。")
            except Exception as exc:
                metadata = self.store.metadata(owner, "jobs", job_id)
                metadata.update(status="failed", error=str(exc), message=str(exc), updated_at=time.time())
                write_json(directory / "metadata.json", metadata)
            finally:
                self.pending.task_done()
