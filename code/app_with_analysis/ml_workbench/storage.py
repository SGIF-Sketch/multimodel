"""Local, session-scoped storage for datasets and trained pipelines."""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

ID_RE = re.compile(r"^[0-9a-f]{32}$")


def new_id():
    return uuid.uuid4().hex


def checked_id(value):
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ValueError("记录编号无效。")
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + new_id() + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, owner, kind, record_id):
        if kind not in {"datasets", "jobs", "models"}:
            raise ValueError("记录类型无效。")
        return self.root / checked_id(owner) / kind / checked_id(record_id)

    def metadata(self, owner, kind, record_id):
        path = self.directory(owner, kind, record_id) / "metadata.json"
        if not path.is_file():
            raise FileNotFoundError("记录不存在，或不属于当前浏览器会话。")
        return read_json(path)

    def list_records(self, owner, kind):
        base = self.root / checked_id(owner) / kind
        records = []
        if base.exists():
            for path in base.glob("*/metadata.json"):
                try:
                    records.append(read_json(path))
                except (OSError, ValueError):
                    continue
        return sorted(records, key=lambda item: item.get("created_at", 0), reverse=True)

    def interrupt_unfinished(self):
        for path in self.root.glob("*/jobs/*/metadata.json"):
            try:
                metadata = read_json(path)
                if metadata.get("status") in {"queued", "preparing", "training", "evaluating"}:
                    metadata.update(status="interrupted", message="后台重启，训练已中断。请重新提交。", updated_at=time.time())
                    write_json(path, metadata)
            except (OSError, ValueError):
                continue
