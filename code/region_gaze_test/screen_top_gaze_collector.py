"""Collect nine-grid gaze data for a camera mounted above the screen.

The collector deliberately separates eye-only samples from natural small-head-turn
samples and records the mode on every feature sample and video frame.  Its JSON
layout is compatible with the historical region-prompt training readers: labeled
samples use phase="test" and contain target_x/target_y plus a unique trial window.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
GAZE_BACKEND_DIR = PROJECT_ROOT / "code" / "app_with_analysis" / "yandong"
if str(GAZE_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(GAZE_BACKEND_DIR))

import multi_backend_gaze_test as gaze  # noqa: E402


WINDOW_NAME = "Screen Top Camera Gaze Collector"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eye_tracking" / "region_prompt" / "runs"
CAMERA_POSITION = "screen_top_center"
PROTOCOL_NAME = "screen_top_nine_grid_targeted_v1"

HEAD_STABLE = "head_stable_eyes_only"
HEAD_NATURAL = "natural_small_head_turn"

MODE_TITLES = {
    HEAD_STABLE: "HEAD FORWARD - MOVE EYES ONLY",
    HEAD_NATURAL: "NATURAL SMALL HEAD TURN",
}
MODE_HINTS = {
    HEAD_STABLE: "Small natural movement is OK. Keep your face toward screen center.",
    HEAD_NATURAL: "Turn only a little. Keep both eyes visible to the camera.",
}


@dataclass(frozen=True)
class Target:
    name: str
    label: str
    x: float
    y: float
    row: int
    col: int

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.col / 3.0, self.row / 3.0, (self.col + 1) / 3.0, (self.row + 1) / 3.0


@dataclass(frozen=True)
class TrialSpec:
    target: Target
    head_mode: str
    repetition: int
    attempt: int = 1
    retry_of: int | None = None


TARGETS = (
    Target("top_left", "TOP LEFT", 1.0 / 6.0, 1.0 / 6.0, 0, 0),
    Target("top_center", "TOP", 0.5, 1.0 / 6.0, 0, 1),
    Target("top_right", "TOP RIGHT", 5.0 / 6.0, 1.0 / 6.0, 0, 2),
    Target("middle_left", "LEFT", 1.0 / 6.0, 0.5, 1, 0),
    Target("center", "CENTER", 0.5, 0.5, 1, 1),
    Target("middle_right", "RIGHT", 5.0 / 6.0, 0.5, 1, 2),
    Target("bottom_left", "BOTTOM LEFT", 1.0 / 6.0, 5.0 / 6.0, 2, 0),
    Target("bottom_center", "BOTTOM", 0.5, 5.0 / 6.0, 2, 1),
    Target("bottom_right", "BOTTOM RIGHT", 5.0 / 6.0, 5.0 / 6.0, 2, 2),
)

# Counts are valid fixation windows, not adjacent video frames.  They reflect the
# current new-camera confusions and the historically weak middle row.
DEFAULT_TARGET_TOTALS = {
    "top_left": 5,
    "top_center": 10,
    "top_right": 8,
    "middle_left": 8,
    "center": 10,
    "middle_right": 8,
    "bottom_left": 5,
    "bottom_center": 8,
    "bottom_right": 8,
}

TRIAL_FIELDS = [
    "experiment_id",
    "timestamp",
    "trial_index",
    "block_index",
    "target_index",
    "target",
    "target_label",
    "head_mode",
    "repetition",
    "attempt",
    "retry_of",
    "backend",
    "duration_seconds",
    "processed_samples",
    "valid_samples",
    "failure_rate",
    "top_failure_reasons",
    "latency_ms_median",
    "latency_ms_mean",
    "status",
]

FRAME_FIELDS = [
    "video_frame_index",
    "frame_id",
    "timestamp",
    "phase",
    "block_index",
    "trial_index",
    "target_index",
    "target",
    "target_label",
    "target_x",
    "target_y",
    "target_left",
    "target_top",
    "target_right",
    "target_bottom",
    "head_mode",
    "repetition",
    "attempt",
    "retry_of",
    "window_started_at",
]


def sanitize_label(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "").strip())
    return re.sub(r"_+", "_", text).strip("_")[:48] or "session"


def split_mode_counts(total: int, stable_ratio: float) -> tuple[int, int]:
    if total < 2:
        return total, 0
    stable = max(1, min(total - 1, int(total * stable_ratio + 0.5)))
    return stable, total - stable


def shuffle_without_adjacent_duplicates(items: list[TrialSpec], rng: random.Random) -> list[TrialSpec]:
    """Shuffle a mode block while avoiding the same target twice in a row."""
    remaining = list(items)
    result: list[TrialSpec] = []
    while remaining:
        candidates = [item for item in remaining if not result or item.target.name != result[-1].target.name]
        if not candidates:
            # This should not occur for the supplied balanced protocol, but retaining
            # the sample is safer than silently dropping it for a custom plan.
            candidates = remaining
        choice = rng.choice(candidates)
        remaining.remove(choice)
        result.append(choice)
    return result


def build_schedule(
    target_totals: dict[str, int] | None = None,
    stable_ratio: float = 0.70,
    seed: int = 20260728,
) -> list[TrialSpec]:
    totals = dict(DEFAULT_TARGET_TOTALS if target_totals is None else target_totals)
    known = {target.name for target in TARGETS}
    if set(totals) != known:
        missing = sorted(known - set(totals))
        extra = sorted(set(totals) - known)
        raise ValueError(f"target plan mismatch; missing={missing}, extra={extra}")
    if any(int(value) < 2 for value in totals.values()):
        raise ValueError("every target needs at least two trials so both head modes are represented")

    by_mode = {HEAD_STABLE: [], HEAD_NATURAL: []}
    target_by_name = {target.name: target for target in TARGETS}
    for target_name, total in totals.items():
        stable_count, natural_count = split_mode_counts(int(total), stable_ratio)
        repetition = 0
        for mode, count in ((HEAD_STABLE, stable_count), (HEAD_NATURAL, natural_count)):
            for _ in range(count):
                repetition += 1
                by_mode[mode].append(TrialSpec(target_by_name[target_name], mode, repetition))

    rng = random.Random(seed)
    schedule: list[TrialSpec] = []
    for mode in (HEAD_STABLE, HEAD_NATURAL):
        schedule.extend(shuffle_without_adjacent_duplicates(by_mode[mode], rng))
    return schedule


def schedule_summary(schedule: list[TrialSpec]) -> dict[str, Any]:
    per_target = Counter(item.target.name for item in schedule)
    per_mode = Counter(item.head_mode for item in schedule)
    per_target_mode: dict[str, dict[str, int]] = {}
    for target in TARGETS:
        per_target_mode[target.name] = {
            mode: sum(1 for item in schedule if item.target.name == target.name and item.head_mode == mode)
            for mode in (HEAD_STABLE, HEAD_NATURAL)
        }
    return {
        "total_trials": len(schedule),
        "per_target": dict(per_target),
        "per_head_mode": dict(per_mode),
        "per_target_head_mode": per_target_mode,
    }


class LabeledFrameRecorder:
    def __init__(self, output_dir: Path, experiment_id: str, fps: float, frame_stride: int, codec: str):
        self.output_dir = Path(output_dir)
        self.video_path = self.output_dir / f"{experiment_id}_camera.mp4"
        self.index_path = self.output_dir / f"{experiment_id}_frames.csv"
        self.fps = float(fps)
        self.frame_stride = max(1, int(frame_stride))
        self.codec = str(codec)
        self.writer = None
        self.csv_file = None
        self.csv_writer = None
        self.video_frame_index = 0
        self.lock = threading.Lock()

    def _ensure_open(self, frame: np.ndarray) -> None:
        if self.writer is not None:
            return
        height, width = frame.shape[:2]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(str(self.video_path), fourcc, self.fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot open video writer: {self.video_path}")
        self.csv_file = open(self.index_path, "w", newline="", encoding="utf-8")
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=FRAME_FIELDS)
        self.csv_writer.writeheader()

    def record(self, packet, context: dict[str, Any]) -> None:
        if packet.frame_id % self.frame_stride != 0:
            return
        with self.lock:
            self._ensure_open(packet.frame)
            self.writer.write(packet.frame)
            row = {name: context.get(name, "") for name in FRAME_FIELDS}
            row.update(
                {
                    "video_frame_index": self.video_frame_index,
                    "frame_id": packet.frame_id,
                    "timestamp": packet.timestamp,
                }
            )
            self.csv_writer.writerow(row)
            self.video_frame_index += 1

    def manifest(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "video_path": str(self.video_path),
            "frame_index_path": str(self.index_path),
            "fps": self.fps,
            "frame_stride": self.frame_stride,
            "codec": self.codec,
            "recorded_frames": self.video_frame_index,
        }

    def close(self) -> None:
        with self.lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
            if self.csv_file is not None:
                self.csv_file.close()
                self.csv_file = None


def make_context(
    phase: str,
    block_index: int,
    trial_index: int,
    target_index: int,
    spec: TrialSpec,
    window_started_at: float | None = None,
) -> dict[str, Any]:
    left, top, right, bottom = spec.target.bounds
    return {
        "phase": phase,
        "round": block_index,
        "block_index": block_index,
        "trial_index": trial_index,
        "target_index": target_index,
        "target": spec.target.name,
        "target_label": spec.target.label,
        "target_kind": "region",
        "target_x": spec.target.x,
        "target_y": spec.target.y,
        "target_left": left,
        "target_top": top,
        "target_right": right,
        "target_bottom": bottom,
        "head_mode": spec.head_mode,
        "camera_position": CAMERA_POSITION,
        "repetition": spec.repetition,
        "attempt": spec.attempt,
        "retry_of": spec.retry_of if spec.retry_of is not None else "",
        "window_started_at": float(window_started_at or time.time()),
    }


def draw_grid(canvas: np.ndarray, spec: TrialSpec | None, lines: list[str]) -> None:
    height, width = canvas.shape[:2]
    canvas[:] = (12, 12, 12)
    for index in (1, 2):
        cv2.line(canvas, (int(width * index / 3), 0), (int(width * index / 3), height), (48, 48, 48), 1)
        cv2.line(canvas, (0, int(height * index / 3)), (width, int(height * index / 3)), (48, 48, 48), 1)

    if spec is not None:
        left, top, right, bottom = spec.target.bounds
        x0, y0 = int(left * width), int(top * height)
        x1, y1 = int(right * width), int(bottom * height)
        overlay = canvas.copy()
        color = (76, 112, 54) if spec.head_mode == HEAD_STABLE else (116, 78, 42)
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), color, -1)
        cv2.addWeighted(overlay, 0.42, canvas, 0.58, 0, canvas)
        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x1 - 3, y1 - 3), (235, 235, 235), 3, cv2.LINE_AA)
        cx, cy = int(spec.target.x * width), int(spec.target.y * height)
        cv2.circle(canvas, (cx, cy), 28, (230, 230, 230), 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 10, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 3, (0, 0, 0), -1, cv2.LINE_AA)

    banner_height = min(124, max(92, int(height * 0.115)))
    cv2.rectangle(canvas, (0, height - banner_height), (width, height), (0, 0, 0), -1)
    for index, line in enumerate(lines[:4]):
        scale = 0.72 if index == 0 else 0.55
        thickness = 2 if index == 0 else 1
        gaze.draw_text(canvas, line, 28, height - banner_height + 30 + index * 27, scale, (245, 245, 245), thickness)


def wait_for_space(
    workers,
    hub,
    width: int,
    height: int,
    title: str,
    details: list[str],
) -> bool:
    hub.set_context({"phase": "break", "camera_position": CAMERA_POSITION})
    while True:
        gaze.drain_worker_outputs(workers)
        canvas = gaze.make_canvas(width, height)
        lines = [title] + details + ["SPACE: continue     ESC/Q: save and quit"]
        y0 = max(80, height // 2 - len(lines) * 22)
        for index, line in enumerate(lines):
            scale = 0.86 if index == 0 else 0.62
            color = (255, 255, 255) if index == 0 else (205, 205, 205)
            gaze.draw_text(canvas, line, max(40, width // 2 - 430), y0 + index * 42, scale, color, 2 if index == 0 else 1)
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(10) & 0xFF
        if key in (27, ord("q")):
            return False
        if key == 32:
            return True


def settle_for_trial(workers, hub, width, height, spec, block_index, trial_index, target_index, seconds) -> bool:
    context = make_context("settle", block_index, trial_index, target_index, spec)
    hub.set_context(context)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        gaze.drain_worker_outputs(workers)
        remaining = max(0.0, deadline - time.monotonic())
        canvas = gaze.make_canvas(width, height)
        draw_grid(
            canvas,
            spec,
            [
                f"GET READY  {spec.target.label}  ({remaining:.1f}s)",
                MODE_TITLES[spec.head_mode],
                MODE_HINTS[spec.head_mode],
            ],
        )
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(5) & 0xFF
        if key in (27, ord("q")):
            return False
    gaze.drain_worker_outputs(workers)
    return True


def collect_trial(
    workers,
    hub,
    width: int,
    height: int,
    spec: TrialSpec,
    block_index: int,
    trial_index: int,
    target_index: int,
    duration_seconds: float,
    raw_records: list[dict[str, Any]],
) -> tuple[bool, dict[str, list[Any]]]:
    started_at = time.time()
    context = make_context("test", block_index, trial_index, target_index, spec, started_at)
    hub.set_context(context)
    by_backend: dict[str, list[Any]] = {worker.name: [] for worker in workers}
    deadline = time.monotonic() + duration_seconds
    aborted = False

    while time.monotonic() < deadline:
        outputs = gaze.drain_worker_outputs(workers, raw_records=raw_records, context=context)
        for output in outputs:
            by_backend.setdefault(output.backend, []).append(output)
        remaining = max(0.0, deadline - time.monotonic())
        canvas = gaze.make_canvas(width, height)
        status = []
        for worker in workers:
            outputs_for_backend = by_backend.get(worker.name, [])
            valid = sum(1 for output in outputs_for_backend if output.valid and output.feature is not None)
            status.append(f"{worker.name}: {valid} valid")
        draw_grid(
            canvas,
            spec,
            [
                f"LOOK  {spec.target.label}  ({remaining:.1f}s)",
                MODE_TITLES[spec.head_mode],
                "     ".join(status),
            ],
        )
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(5) & 0xFF
        if key in (27, ord("q")):
            aborted = True
            break

    outputs = gaze.drain_worker_outputs(workers, raw_records=raw_records, context=context)
    for output in outputs:
        by_backend.setdefault(output.backend, []).append(output)
    hub.set_context({"phase": "idle", "camera_position": CAMERA_POSITION})
    return not aborted, by_backend


def summarize_trial(experiment_id, trial_index, block_index, target_index, spec, duration, by_backend):
    rows = []
    for backend, outputs in by_backend.items():
        valid = [output for output in outputs if output.valid and output.feature is not None]
        reasons = Counter(reason for output in outputs if not output.valid for reason in (output.reasons or ["invalid"]))
        latencies = [float(output.latency_ms) for output in outputs]
        rows.append(
            {
                "experiment_id": experiment_id,
                "timestamp": time.time(),
                "trial_index": trial_index,
                "block_index": block_index,
                "target_index": target_index,
                "target": spec.target.name,
                "target_label": spec.target.label,
                "head_mode": spec.head_mode,
                "repetition": spec.repetition,
                "attempt": spec.attempt,
                "retry_of": spec.retry_of if spec.retry_of is not None else "",
                "backend": backend,
                "duration_seconds": duration,
                "processed_samples": len(outputs),
                "valid_samples": len(valid),
                "failure_rate": (len(outputs) - len(valid)) / len(outputs) if outputs else 1.0,
                "top_failure_reasons": ";".join(f"{key}:{value}" for key, value in reasons.most_common(3)),
                "latency_ms_median": float(np.median(latencies)) if latencies else "",
                "latency_ms_mean": float(np.mean(latencies)) if latencies else "",
                "status": "ok" if valid else "no_valid_samples",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in TRIAL_FIELDS})


def save_outputs(output_dir, payload, trial_rows, recorder) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = payload["experiment_id"]
    json_path = output_dir / f"{run_id}.json"
    trial_path = output_dir / f"{run_id}_trials.csv"
    config_path = output_dir / "run_config.json"
    readme_path = output_dir / "README.md"

    payload["recording"] = recorder.manifest() if recorder is not None else {"enabled": False}
    json_path.write_text(json.dumps(gaze.to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(trial_path, trial_rows)

    config = {
        "run_id": run_id,
        "folder": output_dir.name,
        "layout": "nine_grid",
        "participant_state": payload["participant_state"],
        "attention_label": payload["attention_label"],
        "camera_position": CAMERA_POSITION,
        "protocol": PROTOCOL_NAME,
        "intended_use": "Top-of-screen camera gaze-region training and held-out evaluation.",
        "created_at": payload["created_at"],
        "finished_at": payload.get("finished_at"),
        "screen": payload["screen"],
        "camera": payload["camera"],
        "recording": payload["recording"],
        "files": {
            "json": json_path.name,
            "trials_csv": trial_path.name,
            **(
                {"frames_csv": recorder.index_path.name, "camera_mp4": recorder.video_path.name}
                if recorder is not None
                else {}
            ),
        },
        "schedule_summary": payload["schedule_summary"],
        "notes": payload.get("notes", []),
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    valid_by_backend = Counter()
    for row in trial_rows:
        valid_by_backend[row["backend"]] += int(row["valid_samples"])
    lines = [
        f"# {run_id}",
        "",
        f"- Protocol: `{PROTOCOL_NAME}`",
        "- Layout: `nine_grid`",
        f"- Camera position: `{CAMERA_POSITION}`",
        f"- Created at: {payload['created_at']}",
        f"- Finished at: {payload.get('finished_at', '')}",
        f"- Completed trials: `{payload.get('completed_trials', 0)}`",
        f"- Aborted: `{payload.get('aborted', False)}`",
        f"- Valid samples: `{dict(valid_by_backend)}`",
        "",
        "Every sample contains `head_mode`; use it for stratified training or evaluation.",
    ]
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {json_path}")
    print(f"[SAVED] {trial_path}")
    print(f"[SAVED] {config_path}")
    if recorder is not None:
        print(f"[SAVED] {recorder.video_path}")
        print(f"[SAVED] {recorder.index_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Targeted nine-grid gaze collector for a camera above the screen.")
    parser.add_argument("--session-label", default="top_camera")
    parser.add_argument("--participant-state", default="alert")
    parser.add_argument("--attention-label", default="normal_attention")
    parser.add_argument("--note", action="append", default=[])
    parser.add_argument("--duration", type=float, default=6.0, help="Seconds recorded per fixation window.")
    parser.add_argument("--settle-seconds", type=float, default=1.2)
    parser.add_argument("--break-every", type=int, default=12)
    parser.add_argument("--stable-ratio", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--min-l2cs-samples", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--backends", default="mediapipe,l2cs")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--camera-api", choices=["auto", "default", "dshow", "msmf"], default="auto")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--l2cs-device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--l2cs-weights", default=None)
    parser.add_argument("--l2cs-arch", default="ResNet50")
    parser.add_argument("--l2cs-confidence", type=float, default=0.5)
    parser.add_argument("--mediapipe-detection-confidence", type=float, default=0.5)
    parser.add_argument("--mediapipe-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-record-video", action="store_true")
    parser.add_argument("--recording-fps", type=float, default=30.0)
    parser.add_argument("--recording-frame-stride", type=int, default=1)
    parser.add_argument("--recording-codec", default="mp4v")
    parser.add_argument("--dry-run", action="store_true", help="Print and validate the schedule without opening hardware.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.duration <= 0 or args.settle_seconds < 0:
        raise ValueError("duration must be positive and settle-seconds cannot be negative")
    if not 0.5 <= args.stable_ratio <= 0.9:
        raise ValueError("stable-ratio must be between 0.5 and 0.9")

    schedule = build_schedule(stable_ratio=args.stable_ratio, seed=args.seed)
    summary = schedule_summary(schedule)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"region_gaze_{timestamp}_{sanitize_label(args.session_label)}"
    output_root = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    backends, unavailable = gaze.build_backends(args)
    backend_names = {backend.name for backend in backends}
    if "l2cs" not in backend_names:
        reasons = "; ".join(item.get("reason", "") for item in unavailable if item.get("name") == "l2cs")
        for backend in backends:
            backend.close()
        raise RuntimeError(f"L2CS is required for this collection but did not start: {reasons}")

    workers = [gaze.BackendWorker(backend) for backend in backends]
    cap = gaze.open_camera(args.cam, args.camera_width, args.camera_height, args.camera_api)
    recorder = None
    if not args.no_record_video:
        recorder = LabeledFrameRecorder(
            output_dir,
            run_id,
            args.recording_fps,
            args.recording_frame_stride,
            args.recording_codec,
        )
    hub = gaze.FrameHub(cap, workers, recorder=recorder)
    screen_width, screen_height = gaze.get_screen_size()
    camera_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or args.camera_width)
    camera_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or args.camera_height)

    payload = {
        "experiment_id": run_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": PROTOCOL_NAME,
        "layout": "nine_grid",
        "participant_state": args.participant_state,
        "attention_label": args.attention_label,
        "camera_position": CAMERA_POSITION,
        "screen": {"width": screen_width, "height": screen_height},
        "camera": {
            "index": args.cam,
            "api": args.camera_api,
            "width": camera_width,
            "height": camera_height,
        },
        "args": {key: value for key, value in vars(args).items()},
        "notes": list(args.note),
        "targets": [asdict(target) | {"bounds": target.bounds} for target in TARGETS],
        "schedule_summary": summary,
        "schedule": [asdict(item) for item in schedule],
        "backends": [
            {
                "name": backend.name,
                "feature_names": backend.feature_names,
                "predict_indices": backend.predict_indices,
                "device": str(getattr(backend, "device", "")),
                "jit_status": getattr(backend, "jit_status", ""),
            }
            for backend in backends
        ],
        "unavailable_backends": unavailable,
        "raw_records": [],
        "trials": [],
        "completed_trials": 0,
        "aborted": False,
    }
    trial_rows: list[dict[str, Any]] = []

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    aborted = False
    trial_index = 0
    current_mode = None
    mode_trial_index = 0
    last_break_at = 0

    try:
        for worker in workers:
            worker.start()
        hub.start()
        if not wait_for_space(
            workers,
            hub,
            screen_width,
            screen_height,
            "TOP-CAMERA NINE-GRID COLLECTION",
            [
                f"{summary['total_trials']} fixation windows, {args.duration:.1f}s each",
                "Camera must stay above the screen. Close the web platform first.",
                "The first block keeps the head forward; a natural-turn block follows.",
            ],
        ):
            aborted = True

        work_queue = list(schedule)
        while work_queue and not aborted:
            spec = work_queue.pop(0)
            if spec.head_mode != current_mode:
                current_mode = spec.head_mode
                mode_trial_index = 0
                if not wait_for_space(
                    workers,
                    hub,
                    screen_width,
                    screen_height,
                    MODE_TITLES[current_mode],
                    [MODE_HINTS[current_mode], "Sit naturally at the normal working distance."],
                ):
                    aborted = True
                    break
            elif args.break_every > 0 and trial_index - last_break_at >= args.break_every:
                last_break_at = trial_index
                if not wait_for_space(
                    workers,
                    hub,
                    screen_width,
                    screen_height,
                    "SHORT BREAK",
                    ["Blink and relax. Keep the camera and chair position unchanged."],
                ):
                    aborted = True
                    break

            trial_index += 1
            mode_trial_index += 1
            block_index = 1 if spec.head_mode == HEAD_STABLE else 2
            if not settle_for_trial(
                workers,
                hub,
                screen_width,
                screen_height,
                spec,
                block_index,
                trial_index,
                mode_trial_index,
                args.settle_seconds,
            ):
                aborted = True
                break
            completed, by_backend = collect_trial(
                workers,
                hub,
                screen_width,
                screen_height,
                spec,
                block_index,
                trial_index,
                mode_trial_index,
                args.duration,
                payload["raw_records"],
            )
            rows = summarize_trial(run_id, trial_index, block_index, mode_trial_index, spec, args.duration, by_backend)
            trial_rows.extend(rows)
            payload["trials"].extend(rows)
            if not completed:
                aborted = True
                break

            l2cs_row = next((row for row in rows if row["backend"] == "l2cs"), None)
            if (
                l2cs_row
                and int(l2cs_row["valid_samples"]) < args.min_l2cs_samples
                and spec.attempt <= args.max_retries
            ):
                work_queue.insert(
                    0,
                    replace(spec, attempt=spec.attempt + 1, retry_of=trial_index),
                )
                print(
                    f"[RETRY] {spec.target.name}/{spec.head_mode}: "
                    f"only {l2cs_row['valid_samples']} valid L2CS samples"
                )

            payload["completed_trials"] = trial_index

        if not aborted:
            wait_for_space(
                workers,
                hub,
                screen_width,
                screen_height,
                "COLLECTION COMPLETE",
                ["Data is being saved. Press SPACE to close."],
            )
    finally:
        payload["aborted"] = aborted
        payload["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        hub.stop()
        for worker in workers:
            worker.stop()
        cap.release()
        cv2.destroyAllWindows()
        if recorder is not None:
            recorder.close()
        save_outputs(output_dir, payload, trial_rows, recorder)

    return 130 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
