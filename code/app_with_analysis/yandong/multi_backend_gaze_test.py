import argparse
import csv
import json
import os
import queue
import random
import sys
import threading
import time
import traceback
import importlib.util
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ["MEDIAPIPE_DISABLE_XNNPACK"] = "1"

import cv2
import numpy as np


WINDOW_NAME = "Multi Backend Gaze Test"
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
L2CS_DIR = PROJECT_ROOT / "code" / "experiments" / "L2CS_Net"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eye_tracking" / "multi_backend"

EAR_THRESHOLD = 0.25
DOT_RADIUS = 12
DOT_RING_RADIUS = 28

LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS = [468, 469, 470, 471, 472]

RIGHT_EYE_OUTER = 362
RIGHT_EYE_INNER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS = [473, 474, 475, 476, 477]

LEFT_EYE_OUTLINE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_OUTLINE = [33, 160, 158, 133, 153, 144]
NOSE_TIP = 1

STANDARD_TARGETS = [
    ("center", 0.50, 0.50),
    ("left", 0.20, 0.50),
    ("right", 0.80, 0.50),
    ("up", 0.50, 0.20),
    ("down", 0.50, 0.80),
    ("left_up", 0.20, 0.20),
    ("right_up", 0.80, 0.20),
    ("left_down", 0.20, 0.80),
    ("right_down", 0.80, 0.80),
]

BACKEND_COLORS = {
    "mediapipe": (0, 255, 90),
    "l2cs": (255, 190, 40),
    "gazefollower": (80, 170, 255),
}

TRIAL_LOG_FIELDS = [
    "experiment_id",
    "timestamp",
    "backend",
    "round",
    "target",
    "nearest",
    "correct",
    "target_x",
    "target_y",
    "pred_x",
    "pred_y",
    "error_px",
    "nearest_error_px",
    "valid_samples",
    "processed_samples",
    "failure_rate",
    "top_failure_reasons",
    "feature_spread",
    "latency_ms_median",
    "latency_ms_mean",
    "accuracy_so_far",
    "median_error_so_far",
    "status",
]


@dataclass
class FramePacket:
    frame_id: int
    timestamp: float
    frame: np.ndarray


@dataclass
class BackendOutput:
    backend: str
    frame_id: int
    timestamp: float
    feature: np.ndarray | None
    valid: bool
    quality: float
    reasons: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


class BackendUnavailable(RuntimeError):
    pass


class GazeBackend:
    name = "base"
    feature_names: list[str] = []
    predict_indices: list[int] | None = None

    def start(self):
        return None

    def process_frame(self, frame: np.ndarray, frame_id: int, timestamp: float) -> BackendOutput:
        raise NotImplementedError

    def close(self):
        return None


def landmark_xy(landmarks, idx):
    point = landmarks.landmark[idx]
    return np.array([point.x, point.y], dtype=float)


def iris_center(landmarks, indices):
    return np.mean([landmark_xy(landmarks, idx) for idx in indices], axis=0)


def eye_feature(landmarks, outer_idx, inner_idx, top_idx, bottom_idx, iris_indices):
    outer = landmark_xy(landmarks, outer_idx)
    inner = landmark_xy(landmarks, inner_idx)
    top = landmark_xy(landmarks, top_idx)
    bottom = landmark_xy(landmarks, bottom_idx)
    iris = iris_center(landmarks, iris_indices)

    eye_center = np.array([(outer[0] + inner[0]) / 2, (top[1] + bottom[1]) / 2])
    eye_width = max(float(np.linalg.norm(outer - inner)), 1e-6)
    eye_height = max(abs(float(bottom[1] - top[1])), 1e-6)

    return np.array(
        [
            (iris[0] - eye_center[0]) / eye_width,
            (iris[1] - eye_center[1]) / eye_height,
        ],
        dtype=float,
    )


def eye_aspect_ratio(landmarks, indices):
    points = np.array([landmark_xy(landmarks, idx) for idx in indices], dtype=float)
    if len(points) < 6:
        return 0.3
    vert1 = np.linalg.norm(points[1] - points[5])
    vert2 = np.linalg.norm(points[2] - points[4])
    horiz = np.linalg.norm(points[0] - points[3])
    if horiz <= 1e-6:
        return 0.3
    return float((vert1 + vert2) / (2.0 * horiz))


def extract_mediapipe_feature(landmarks):
    left_eye = eye_feature(
        landmarks,
        LEFT_EYE_OUTER,
        LEFT_EYE_INNER,
        LEFT_EYE_TOP,
        LEFT_EYE_BOTTOM,
        LEFT_IRIS,
    )
    right_eye = eye_feature(
        landmarks,
        RIGHT_EYE_OUTER,
        RIGHT_EYE_INNER,
        RIGHT_EYE_TOP,
        RIGHT_EYE_BOTTOM,
        RIGHT_IRIS,
    )

    all_points = np.array([[p.x, p.y] for p in landmarks.landmark], dtype=float)
    min_xy = np.min(all_points, axis=0)
    max_xy = np.max(all_points, axis=0)
    face_center = (min_xy + max_xy) / 2
    face_size = np.maximum(max_xy - min_xy, 1e-6)
    nose = landmark_xy(landmarks, NOSE_TIP)
    nose_rel = (nose - face_center) / face_size

    return np.array(
        [
            left_eye[0],
            left_eye[1],
            right_eye[0],
            right_eye[1],
            face_center[0],
            face_center[1],
            face_size[0],
            face_size[1],
            nose_rel[0],
            nose_rel[1],
        ],
        dtype=float,
    )


class MediaPipeBackend(GazeBackend):
    name = "mediapipe"
    feature_names = [
        "left_eye_x",
        "left_eye_y",
        "right_eye_x",
        "right_eye_y",
        "face_center_x",
        "face_center_y",
        "face_width",
        "face_height",
        "nose_rel_x",
        "nose_rel_y",
    ]
    predict_indices = [0, 1, 2, 3]

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.face_mesh = None

    def start(self):
        import mediapipe as mp

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def process_frame(self, frame: np.ndarray, frame_id: int, timestamp: float) -> BackendOutput:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return BackendOutput(
                self.name,
                frame_id,
                timestamp,
                None,
                False,
                0.0,
                ["no_face"],
                {},
            )

        landmarks = results.multi_face_landmarks[0]
        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE_OUTLINE)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE_OUTLINE)
        eyes_open = left_ear >= EAR_THRESHOLD and right_ear >= EAR_THRESHOLD
        feature = extract_mediapipe_feature(landmarks)
        finite = bool(np.all(np.isfinite(feature)))
        reasons = []
        if not eyes_open:
            reasons.append("eyes_closed")
        if not finite:
            reasons.append("invalid_feature")
        valid = eyes_open and finite
        quality = 1.0 if valid else 0.35
        return BackendOutput(
            self.name,
            frame_id,
            timestamp,
            feature if finite else None,
            valid,
            quality,
            reasons,
            {
                "left_ear": left_ear,
                "right_ear": right_ear,
                "eyes_open": eyes_open,
            },
        )

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None


class L2CSBackend(GazeBackend):
    name = "l2cs"
    feature_names = [
        "pitch",
        "yaw",
        "bbox_center_x",
        "bbox_center_y",
        "bbox_width",
        "bbox_height",
        "score",
    ]
    predict_indices = [0, 1]

    def __init__(self, weights: Path | None, arch="ResNet50", device="auto", confidence_threshold=0.5):
        self.weights = weights
        self.arch = arch
        self.device_name = device
        self.confidence_threshold = confidence_threshold
        self.jit_enabled = os.environ.get("L2CS_JIT_ENABLED", "1").lower() not in {"0", "false", "no"}
        try:
            self.torch_threads = int(os.environ.get("L2CS_TORCH_THREADS", "6"))
        except ValueError:
            self.torch_threads = 6
        self.jit_status = "disabled" if not self.jit_enabled else "pending"
        self.model = None
        self.device = None
        self.softmax = None
        self.idx_tensor = None
        self.face_cascade = None
        self.face_detector = None

    def start(self):
        weights = self.weights or find_l2cs_weights()
        if weights is None or not Path(weights).exists():
            raise BackendUnavailable("L2CS weights not found")

        try:
            import torch
            import torch.nn as nn
            from torchvision import models
        except Exception as exc:
            raise BackendUnavailable(f"L2CS torch/torchvision import failed: {exc}") from exc

        model_file = L2CS_DIR / "l2cs" / "model.py"
        try:
            spec = importlib.util.spec_from_file_location("l2cs_local_model", model_file)
            model_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(model_module)
            L2CS = model_module.L2CS
        except Exception as exc:
            raise BackendUnavailable(f"L2CS model.py import failed: {exc}") from exc

        if self.device_name == "cpu":
            self.device = torch.device("cpu")
        elif self.device_name == "cuda":
            if not torch.cuda.is_available():
                raise BackendUnavailable("CUDA requested for L2CS, but torch.cuda is unavailable")
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            if self.device.type == "cpu" and self.torch_threads > 0:
                torch.set_num_threads(self.torch_threads)
                try:
                    torch.set_num_interop_threads(max(1, min(2, self.torch_threads)))
                except RuntimeError:
                    pass
            self.model = self._create_model(L2CS, models, self.arch, bins=90)
            state = torch.load(str(weights), map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.model.load_state_dict(state, strict=False)
            self.model.to(self.device)
            self.model.eval()
            self.softmax = nn.Softmax(dim=1)
            self.idx_tensor = torch.FloatTensor([idx for idx in range(90)]).to(self.device)
            self._try_enable_jit(torch)
        except Exception as exc:
            raise BackendUnavailable(f"L2CS model init failed: {exc}") from exc

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise BackendUnavailable(f"OpenCV Haar cascade not found: {cascade_path}")
        try:
            import mediapipe as mp

            self.face_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=max(0.35, min(0.75, self.confidence_threshold)),
            )
        except Exception as exc:
            print(f"[WARN] L2CS MediaPipe face detector unavailable; using Haar only: {exc}")
            self.face_detector = None

        self.weights = Path(weights)

    def _try_enable_jit(self, torch):
        if not self.jit_enabled:
            return
        try:
            dummy = torch.zeros((1, 3, 448, 448), dtype=torch.float32, device=self.device)
            with torch.inference_mode():
                traced = torch.jit.trace(self.model, dummy, strict=False)
                traced = torch.jit.optimize_for_inference(traced)
            traced.eval()
            self.model = traced
            self.jit_status = "enabled"
            print(f"[OK] L2CS JIT optimized enabled on {self.device} with torch_threads={self.torch_threads}")
        except Exception as exc:
            self.jit_status = "fallback_eager"
            print(f"[WARN] L2CS JIT optimize failed; using eager model: {exc}")

    @staticmethod
    def _create_model(model_cls, torchvision_models, arch, bins):
        if arch == "ResNet18":
            return model_cls(torchvision_models.resnet.BasicBlock, [2, 2, 2, 2], bins)
        if arch == "ResNet34":
            return model_cls(torchvision_models.resnet.BasicBlock, [3, 4, 6, 3], bins)
        if arch == "ResNet101":
            return model_cls(torchvision_models.resnet.Bottleneck, [3, 4, 23, 3], bins)
        if arch == "ResNet152":
            return model_cls(torchvision_models.resnet.Bottleneck, [3, 8, 36, 3], bins)
        return model_cls(torchvision_models.resnet.Bottleneck, [3, 4, 6, 3], bins)

    def _detect_face(self, frame):
        if self.face_detector is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.face_detector.process(rgb)
            detections = result.detections if result and result.detections else []
            if detections:
                height, width = frame.shape[:2]
                detection = max(
                    detections,
                    key=lambda item: float((item.score or [0.0])[0]),
                )
                box = detection.location_data.relative_bounding_box
                x = box.xmin * width
                y = box.ymin * height
                w = box.width * width
                h = box.height * height
                expand_w = int(w * 0.25)
                expand_h = int(h * 0.35)
                x1 = max(0, int(x - expand_w))
                y1 = max(0, int(y - expand_h))
                x2 = min(width, int(x + w + expand_w))
                y2 = min(height, int(y + h + expand_h))
                if x2 > x1 and y2 > y1:
                    return (x1, y1, x2, y2), len(detections), "mediapipe_face_detection"

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return None, 0, "opencv_haar"
        x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
        expand_w = int(w * 0.20)
        expand_h = int(h * 0.30)
        x1 = max(0, int(x - expand_w))
        y1 = max(0, int(y - expand_h))
        x2 = min(frame.shape[1], int(x + w + expand_w))
        y2 = min(frame.shape[0], int(y + h + expand_h))
        return (x1, y1, x2, y2), len(faces), "opencv_haar"

    def _prepare_face_tensor(self, face_img):
        import torch

        rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor.unsqueeze(0).to(self.device)

    def process_frame(self, frame: np.ndarray, frame_id: int, timestamp: float) -> BackendOutput:
        started = time.perf_counter()
        try:
            bbox, face_count, detector_name = self._detect_face(frame)
        except Exception as exc:
            return BackendOutput(
                self.name,
                frame_id,
                timestamp,
                None,
                False,
                0.0,
                ["backend_error"],
                {"error": str(exc), "traceback": traceback.format_exc(limit=4)},
                (time.perf_counter() - started) * 1000.0,
            )

        if bbox is None:
            return BackendOutput(
                self.name,
                frame_id,
                timestamp,
                None,
                False,
                0.0,
                ["no_face"],
                {"detector": "mediapipe_face_detection+opencv_haar", "face_count": 0},
                (time.perf_counter() - started) * 1000.0,
            )

        x1, y1, x2, y2 = bbox
        face_img = frame[y1:y2, x1:x2]
        if face_img.size == 0:
            return BackendOutput(
                self.name,
                frame_id,
                timestamp,
                None,
                False,
                0.0,
                ["invalid_face_crop"],
                {"detector": detector_name, "bbox": [x1, y1, x2, y2], "face_count": face_count},
                (time.perf_counter() - started) * 1000.0,
            )

        try:
            import torch

            img = self._prepare_face_tensor(face_img)
            inference_started = time.perf_counter()
            with torch.inference_mode():
                gaze_pitch, gaze_yaw = self.model(img)
                pitch_predicted = self.softmax(gaze_pitch)
                yaw_predicted = self.softmax(gaze_yaw)
                pitch = torch.sum(pitch_predicted * self.idx_tensor, dim=1) * 4 - 180
                yaw = torch.sum(yaw_predicted * self.idx_tensor, dim=1) * 4 - 180
                pitch = float((pitch.cpu().numpy() * np.pi / 180.0)[0])
                yaw = float((yaw.cpu().numpy() * np.pi / 180.0)[0])
            model_inference_ms = (time.perf_counter() - inference_started) * 1000.0
        except Exception as exc:
            return BackendOutput(
                self.name,
                frame_id,
                timestamp,
                None,
                False,
                0.0,
                ["backend_error"],
                {"error": str(exc), "traceback": traceback.format_exc(limit=4)},
                (time.perf_counter() - started) * 1000.0,
            )

        height, width = frame.shape[:2]
        bbox_width = max(float(x2 - x1), 1.0)
        bbox_height = max(float(y2 - y1), 1.0)
        score = 1.0
        feature = np.array(
            [
                pitch,
                yaw,
                ((x1 + x2) / 2.0) / max(width, 1),
                ((y1 + y2) / 2.0) / max(height, 1),
                bbox_width / max(width, 1),
                bbox_height / max(height, 1),
                score,
            ],
            dtype=float,
        )
        finite = bool(np.all(np.isfinite(feature)))
        valid = finite and score >= self.confidence_threshold
        reasons = []
        if score < self.confidence_threshold:
            reasons.append("low_confidence")
        if not finite:
            reasons.append("invalid_feature")
        return BackendOutput(
            self.name,
            frame_id,
            timestamp,
            feature if finite else None,
            valid,
            score if finite else 0.0,
            reasons,
            {
                "device": str(self.device),
                "bbox": [x1, y1, x2, y2],
                "score": score,
                "detector": detector_name,
                "face_count": face_count,
                "jit_status": self.jit_status,
                "model_inference_ms": round(model_inference_ms, 1),
            },
            (time.perf_counter() - started) * 1000.0,
        )

    def close(self):
        if self.face_detector is not None:
            self.face_detector.close()
            self.face_detector = None


class GazeFollowerBackend(GazeBackend):
    name = "gazefollower"
    feature_names = []
    predict_indices = None

    def start(self):
        try:
            import gazefollower  # noqa: F401
        except Exception as exc:
            raise BackendUnavailable(f"GazeFollower package is not installed/importable: {exc}") from exc
        raise BackendUnavailable("GazeFollower adapter is not wired yet; use L2CS and MediaPipe first")


class BackendWorker:
    def __init__(self, backend: GazeBackend):
        self.backend = backend
        self.input_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=1)
        self.output_queue: queue.Queue[BackendOutput] = queue.Queue()
        self.latest_lock = threading.Lock()
        self.latest: BackendOutput | None = None
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._loop, name=f"{backend.name}-worker", daemon=True)

    @property
    def name(self):
        return self.backend.name

    def start(self):
        self.running.set()
        self.thread.start()

    def submit(self, packet: FramePacket):
        if not self.running.is_set():
            return
        while True:
            try:
                self.input_queue.put_nowait(packet)
                return
            except queue.Full:
                try:
                    self.input_queue.get_nowait()
                except queue.Empty:
                    return

    def _loop(self):
        while self.running.is_set():
            try:
                packet = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            started = time.perf_counter()
            try:
                output = self.backend.process_frame(packet.frame, packet.frame_id, packet.timestamp)
            except Exception as exc:
                output = BackendOutput(
                    self.backend.name,
                    packet.frame_id,
                    packet.timestamp,
                    None,
                    False,
                    0.0,
                    ["backend_error"],
                    {"error": str(exc), "traceback": traceback.format_exc(limit=4)},
                )
            output.latency_ms = (time.perf_counter() - started) * 1000.0
            with self.latest_lock:
                self.latest = output
            self.output_queue.put(output)

    def get_latest(self) -> BackendOutput | None:
        with self.latest_lock:
            return self.latest

    def drain_outputs(self) -> list[BackendOutput]:
        outputs = []
        while True:
            try:
                outputs.append(self.output_queue.get_nowait())
            except queue.Empty:
                return outputs

    def stop(self):
        self.running.clear()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.backend.close()


class FrameHub:
    def __init__(self, cap, workers: list[BackendWorker], recorder=None):
        self.cap = cap
        self.workers = workers
        self.recorder = recorder
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="camera-frame-hub", daemon=True)
        self.frame_id = 0
        self.latest_lock = threading.Lock()
        self.latest_frame: FramePacket | None = None
        self.read_failures = 0
        self.context_lock = threading.Lock()
        self.context = {"phase": "unlabeled"}

    def start(self):
        self.running.set()
        self.thread.start()

    def set_context(self, context):
        with self.context_lock:
            self.context = dict(context or {"phase": "unlabeled"})

    def get_context(self):
        with self.context_lock:
            return dict(self.context)

    def _loop(self):
        while self.running.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self.read_failures += 1
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            packet = FramePacket(self.frame_id, time.time(), frame)
            with self.latest_lock:
                self.latest_frame = packet
            if self.recorder is not None:
                try:
                    self.recorder.record(packet, self.get_context())
                except Exception as exc:
                    print(f"[WARN] Frame recording disabled: {exc}")
                    self.recorder = None
            for worker in self.workers:
                worker.submit(packet)
            self.frame_id += 1

    def stop(self):
        self.running.clear()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.recorder is not None:
            self.recorder.close()


class FrameRecorder:
    def __init__(self, output_dir: Path, experiment_id: str, fps=30.0, frame_stride=1, codec="mp4v"):
        self.output_dir = Path(output_dir)
        self.experiment_id = experiment_id
        self.fps = float(fps)
        self.frame_stride = max(1, int(frame_stride))
        self.codec = codec
        self.video_path = self.output_dir / f"{experiment_id}_camera.mp4"
        self.index_path = self.output_dir / f"{experiment_id}_frames.csv"
        self.writer = None
        self.csv_file = None
        self.csv_writer = None
        self.video_frame_index = 0
        self.lock = threading.Lock()

    def _ensure_open(self, frame):
        if self.writer is not None:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(str(self.video_path), fourcc, self.fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot open video writer: {self.video_path}")
        self.csv_file = open(self.index_path, "w", newline="", encoding="utf-8")
        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                "video_frame_index",
                "frame_id",
                "timestamp",
                "phase",
                "round",
                "target_index",
                "target",
                "target_x",
                "target_y",
                "window_started_at",
            ],
        )
        self.csv_writer.writeheader()

    def record(self, packet: FramePacket, context: dict[str, Any]):
        if packet.frame_id % self.frame_stride != 0:
            return
        with self.lock:
            self._ensure_open(packet.frame)
            self.writer.write(packet.frame)
            row = {
                "video_frame_index": self.video_frame_index,
                "frame_id": packet.frame_id,
                "timestamp": packet.timestamp,
                "phase": context.get("phase", "unlabeled"),
                "round": context.get("round", ""),
                "target_index": context.get("target_index", ""),
                "target": context.get("target", ""),
                "target_x": context.get("target_x", ""),
                "target_y": context.get("target_y", ""),
                "window_started_at": context.get("window_started_at", ""),
            }
            self.csv_writer.writerow(row)
            self.video_frame_index += 1

    def manifest(self):
        return {
            "enabled": True,
            "video_path": str(self.video_path),
            "frame_index_path": str(self.index_path),
            "fps": self.fps,
            "frame_stride": self.frame_stride,
            "codec": self.codec,
            "recorded_frames": self.video_frame_index,
        }

    def close(self):
        with self.lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
            if self.csv_file is not None:
                self.csv_file.close()
                self.csv_file = None
                self.csv_writer = None


def find_l2cs_weights():
    candidates = [
        PROJECT_ROOT / "models" / "gaze" / "L2CSNet_gaze360.pkl",
        L2CS_DIR / "models" / "L2CSNet_gaze360.pkl",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def get_screen_size():
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        width = root.winfo_screenwidth()
        height = root.winfo_screenheight()
        root.destroy()
        return int(width), int(height)
    except Exception:
        return 1920, 1080


def open_camera(camera_index, camera_width, camera_height, camera_api="auto"):
    backend_map = {
        "default": (None, "Default"),
        "dshow": (cv2.CAP_DSHOW, "DirectShow"),
        "msmf": (cv2.CAP_MSMF, "Media Foundation"),
    }
    if camera_api and camera_api != "auto":
        backends = [backend_map[camera_api]]
    else:
        backends = [
            backend_map["default"],
            backend_map["dshow"],
            backend_map["msmf"],
        ]
    for backend, name in backends:
        print(f"[INFO] Trying camera {camera_index} with {name}...")
        cap = cv2.VideoCapture(camera_index, backend) if backend is not None else cv2.VideoCapture(camera_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(30):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    print(f"[OK] Camera {camera_index} opened with {name}")
                    return cap
                time.sleep(0.03)
            print(f"[WARN] Camera {camera_index} opened with {name}, but no frames were readable.")
        cap.release()
    raise RuntimeError(f"Cannot open camera {camera_index}. Close other camera apps and retry.")


def make_canvas(width, height):
    return np.zeros((height, width, 3), dtype=np.uint8)


def draw_text(canvas, text, x, y, scale=0.65, color=(220, 220, 220), thickness=1):
    cv2.putText(canvas, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def to_pixel(point, width, height):
    return int(float(point[0]) * width), int(float(point[1]) * height)


def draw_dot(canvas, nx, ny, color=(255, 255, 255), radius=DOT_RADIUS, ring=True):
    height, width = canvas.shape[:2]
    x = int(float(nx) * width)
    y = int(float(ny) * height)
    if ring:
        cv2.circle(canvas, (x, y), DOT_RING_RADIUS, (70, 70, 70), 2, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), radius, color, -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 3, (0, 0, 0), -1, cv2.LINE_AA)


def draw_target(canvas, target, status_lines=None, predictions=None, target_set=None, dot_color=(255, 255, 255)):
    if target_set:
        for _, tx, ty in target_set:
            draw_dot(canvas, tx, ty, (45, 45, 45), radius=5, ring=False)

    _, nx, ny = target
    draw_dot(canvas, nx, ny, dot_color, radius=DOT_RADIUS, ring=True)

    if predictions:
        height, width = canvas.shape[:2]
        tx, ty = to_pixel((nx, ny), width, height)
        for backend, pred in predictions.items():
            color = BACKEND_COLORS.get(backend, (180, 180, 180))
            px, py = to_pixel(pred, width, height)
            cv2.line(canvas, (tx, ty), (px, py), color, 2, cv2.LINE_AA)
            draw_dot(canvas, pred[0], pred[1], color, radius=8, ring=False)
            draw_text(canvas, backend, min(px + 10, width - 160), min(py + 8, height - 20), 0.48, color, 1)

    if status_lines:
        draw_text(canvas, status_lines[0], 28, 42, 0.75, (255, 255, 255), 2)
        for i, line in enumerate(status_lines[1:], start=1):
            draw_text(canvas, line, 28, 42 + i * 30, 0.58, (190, 190, 190), 1)


def polynomial_features(features, degree=2):
    x = np.asarray(features, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    rows = [np.ones((x.shape[0], 1)), x]
    if degree < 2:
        return np.hstack(rows)
    quadratic = []
    for i in range(x.shape[1]):
        for j in range(i, x.shape[1]):
            quadratic.append((x[:, i] * x[:, j]).reshape(-1, 1))
    rows.extend(quadratic)
    return np.hstack(rows)


def select_prediction_features(features, indices):
    x = np.asarray(features, dtype=float)
    if indices is not None:
        x = x[..., indices]
    return x


def fit_regression(features, screen_points, indices, ridge=1e-2, degree=2):
    selected = select_prediction_features(np.asarray(features, dtype=float), indices)
    mean = np.mean(selected, axis=0)
    std = np.std(selected, axis=0)
    std[std < 1e-6] = 1.0
    design = polynomial_features((selected - mean) / std, degree=degree)
    target = np.asarray(screen_points, dtype=float)
    penalty = ridge * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    coeffs = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    return {
        "kind": "ridge",
        "degree": degree,
        "feature_indices": indices,
        "mean": mean,
        "std": std,
        "coeffs": coeffs,
    }


def fit_rbf_interpolator(features, screen_points, target_names, indices, k=6, power=2.0):
    groups = {}
    for feature, screen_point, target_name in zip(features, screen_points, target_names):
        groups.setdefault(target_name, {"features": [], "screen": screen_point})
        groups[target_name]["features"].append(select_prediction_features(feature, indices))

    centers = []
    screens = []
    names = []
    for target_name, group in groups.items():
        centers.append(np.median(np.asarray(group["features"], dtype=float), axis=0))
        screens.append(group["screen"])
        names.append(target_name)

    centers = np.asarray(centers, dtype=float)
    screens = np.asarray(screens, dtype=float)
    mean = np.mean(centers, axis=0)
    std = np.std(centers, axis=0)
    std[std < 1e-6] = 1.0
    return {
        "kind": "rbf",
        "feature_indices": indices,
        "mean": mean,
        "std": std,
        "centers": centers,
        "screens": screens,
        "names": names,
        "k": int(max(1, min(k, len(centers)))),
        "power": float(power),
    }


def fit_predictor(features, screen_points, target_names, indices, method="rbf", ridge=1e-2, rbf_k=6):
    features = np.asarray(features, dtype=float)
    screen_points = np.asarray(screen_points, dtype=float)
    if method == "ridge":
        return fit_regression(features, screen_points, indices, ridge=ridge, degree=2)
    return fit_rbf_interpolator(features, screen_points, target_names, indices, k=rbf_k)


def predict_screen(feature, model):
    indices = model.get("feature_indices")
    feature = select_prediction_features(feature, indices)

    if model.get("kind") == "rbf":
        center_z = (model["centers"] - model["mean"]) / model["std"]
        feature_z = (feature - model["mean"]) / model["std"]
        distances = np.linalg.norm(center_z - feature_z, axis=1)
        order = np.argsort(distances)[: model["k"]]
        local_distances = distances[order]
        if len(local_distances) and local_distances[0] < 1e-8:
            pred = model["screens"][order[0]]
        else:
            weights = 1.0 / (np.power(local_distances, model["power"]) + 1e-5)
            pred = np.sum(model["screens"][order] * weights[:, None], axis=0) / np.sum(weights)
        return np.clip(pred, 0.0, 1.0)

    normalized = (feature - model["mean"]) / model["std"]
    pred = polynomial_features(normalized, degree=model["degree"]) @ model["coeffs"]
    return np.clip(pred[0], 0.0, 1.0)


def summarize_features(features):
    array = np.asarray(features, dtype=float)
    center = np.median(array, axis=0)
    spread = float(np.median(np.linalg.norm(array - center, axis=1)))
    return center, spread


def calibration_separation_report(summaries, indices):
    items = list(summaries.items())
    warnings = []
    for name, summary in items:
        feature = select_prediction_features(summary["feature_median"], indices)
        own_spread = max(float(summary.get("spread", 0.0)), 1e-6)
        nearest_name = None
        nearest_distance = None
        for other_name, other_summary in items:
            if other_name == name:
                continue
            other_feature = select_prediction_features(other_summary["feature_median"], indices)
            distance = float(np.linalg.norm(feature - other_feature))
            if nearest_distance is None or distance < nearest_distance:
                nearest_distance = distance
                nearest_name = other_name
        ratio = (nearest_distance or 0.0) / own_spread
        if ratio < 1.5:
            warnings.append(
                {
                    "target": name,
                    "nearest": nearest_name,
                    "distance": nearest_distance or 0.0,
                    "spread": own_spread,
                    "ratio": ratio,
                }
            )
    return warnings


def nearest_target_name(point, targets, width, height):
    px, py = to_pixel(point, width, height)
    best = None
    best_dist = None
    for name, sx, sy in targets:
        tx, ty = to_pixel((sx, sy), width, height)
        dist = float(np.hypot(px - tx, py - ty))
        if best_dist is None or dist < best_dist:
            best = name
            best_dist = dist
    return best, best_dist if best_dist is not None else 0.0


def output_to_record(output: BackendOutput, context: dict[str, Any]):
    record = {
        "backend": output.backend,
        "frame_id": int(output.frame_id),
        "timestamp": float(output.timestamp),
        "latency_ms": float(output.latency_ms),
        "valid": bool(output.valid),
        "quality": float(output.quality),
        "reasons": list(output.reasons),
        "feature": output.feature.tolist() if output.feature is not None else None,
        "debug": to_jsonable(output.debug),
    }
    record.update(context)
    return record


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def drain_worker_outputs(workers, raw_records=None, context=None):
    outputs = []
    for worker in workers:
        worker_outputs = worker.drain_outputs()
        outputs.extend(worker_outputs)
        if raw_records is not None and context is not None:
            for output in worker_outputs:
                raw_records.append(output_to_record(output, context))
    return outputs


def backend_status_lines(workers):
    lines = []
    for worker in workers:
        latest = worker.get_latest()
        if latest is None:
            lines.append(f"{worker.name}: warming up")
            continue
        reason = "good" if latest.valid else ",".join(latest.reasons or ["invalid"])
        lines.append(
            f"{worker.name}: {reason} q={latest.quality:.2f} "
            f"lat={latest.latency_ms:.0f}ms frame={latest.frame_id}"
        )
    return lines


def show_intro(workers, width, height, args, unavailable):
    while True:
        drain_worker_outputs(workers)
        canvas = make_canvas(width, height)
        lines = [
            "Multi-backend gaze calibration and test",
            f"Backends: {', '.join(worker.name for worker in workers)}",
            f"Calibration: {args.calibration_rounds} rounds x {len(STANDARD_TARGETS)} points x {args.calibration_samples} samples",
            f"Test: {args.rounds} rounds x {len(STANDARD_TARGETS)} points, primary count={args.test_samples}",
            f"Method: {args.method}; SPACE starts; ESC/Q quits",
        ]
        if unavailable:
            lines.append("Unavailable: " + "; ".join(f"{item['name']}({item['reason']})" for item in unavailable))
        lines.extend(backend_status_lines(workers))
        for i, line in enumerate(lines):
            draw_text(canvas, line, 60, 86 + i * 36, 0.76 if i == 0 else 0.58)
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            return False
        if key == 32:
            return True


def wait_or_abort(
    seconds,
    workers,
    width,
    height,
    target,
    lines,
    targets,
    frame_hub=None,
    round_index="",
    target_index="",
):
    if frame_hub is not None:
        frame_hub.set_context(
            {
                "phase": "settle",
                "round": round_index,
                "target_index": target_index,
                "target": target[0],
                "target_x": float(target[1]),
                "target_y": float(target[2]),
                "window_started_at": time.time(),
            }
        )
    end_time = time.time() + seconds
    while time.time() < end_time:
        drain_worker_outputs(workers)
        canvas = make_canvas(width, height)
        remaining = max(0.0, end_time - time.time())
        draw_target(canvas, target, lines + [f"Starting in {remaining:.1f}s"], target_set=targets)
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            return False
    drain_worker_outputs(workers)
    return True


def collect_target_records(
    workers,
    width,
    height,
    target,
    targets,
    phase,
    round_index,
    target_index,
    required_counts,
    timeout_seconds,
    title_lines,
    raw_records,
    models=None,
    frame_hub=None,
):
    started_at = time.time()
    context = {
        "phase": phase,
        "round": int(round_index),
        "target_index": int(target_index),
        "target": target[0],
        "target_x": float(target[1]),
        "target_y": float(target[2]),
        "window_started_at": float(started_at),
    }
    if frame_hub is not None:
        frame_hub.set_context(context)
    records_by_backend = defaultdict(list)
    valid_counts = Counter()
    processed_counts = Counter()
    reason_counts = defaultdict(Counter)
    latest_predictions = {}
    last_hints = {worker.name: "waiting" for worker in workers}

    drain_worker_outputs(workers)
    while True:
        outputs = drain_worker_outputs(workers, raw_records=raw_records, context=context)
        for output in outputs:
            records_by_backend[output.backend].append(output)
            processed_counts[output.backend] += 1
            if output.valid and output.feature is not None:
                valid_counts[output.backend] += 1
                last_hints[output.backend] = "good"
                if models and output.backend in models:
                    latest_predictions[output.backend] = predict_screen(output.feature, models[output.backend])
            else:
                reasons = output.reasons or ["invalid"]
                for reason in reasons:
                    reason_counts[output.backend][reason] += 1
                last_hints[output.backend] = ",".join(reasons)

        complete = all(valid_counts[name] >= count for name, count in required_counts.items())
        timed_out = timeout_seconds is not None and (time.time() - started_at) >= timeout_seconds
        if complete or timed_out:
            break

        status = title_lines.copy()
        for worker in workers:
            need = required_counts.get(worker.name)
            suffix = f"/{need}" if need is not None else ""
            status.append(
                f"{worker.name}: valid {valid_counts[worker.name]}{suffix}, "
                f"processed {processed_counts[worker.name]}, {last_hints[worker.name]}"
            )
        if timeout_seconds is not None:
            status.append(f"Timeout in {max(0.0, timeout_seconds - (time.time() - started_at)):.1f}s")
        status.append("ESC/Q quits")

        canvas = make_canvas(width, height)
        draw_target(canvas, target, status, predictions=latest_predictions, target_set=targets)
        progress_values = []
        for backend, required in required_counts.items():
            if required:
                progress_values.append(min(valid_counts[backend] / required, 1.0))
        progress = min(progress_values) if progress_values else 0.0
        cv2.rectangle(canvas, (28, height - 48), (int(28 + progress * 360), height - 36), (255, 255, 255), -1)
        cv2.rectangle(canvas, (28, height - 48), (388, height - 36), (120, 120, 120), 1)
        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            if frame_hub is not None:
                frame_hub.set_context({"phase": "idle"})
            return None

    if frame_hub is not None:
        frame_hub.set_context({"phase": "idle"})
    return {
        "records_by_backend": dict(records_by_backend),
        "valid_counts": dict(valid_counts),
        "processed_counts": dict(processed_counts),
        "reason_counts": {name: dict(counts) for name, counts in reason_counts.items()},
        "timed_out": bool(timeout_seconds is not None and (time.time() - started_at) >= timeout_seconds),
        "duration_seconds": time.time() - started_at,
    }


def build_backends(args):
    requested = [name.strip().lower() for name in args.backends.split(",") if name.strip()]
    backends = []
    unavailable = []
    for name in requested:
        if name == "mediapipe":
            backend = MediaPipeBackend(
                min_detection_confidence=args.mediapipe_detection_confidence,
                min_tracking_confidence=args.mediapipe_tracking_confidence,
            )
        elif name == "l2cs":
            weights = Path(args.l2cs_weights) if args.l2cs_weights else None
            backend = L2CSBackend(
                weights=weights,
                arch=args.l2cs_arch,
                device=args.l2cs_device,
                confidence_threshold=args.l2cs_confidence,
            )
        elif name == "gazefollower":
            backend = GazeFollowerBackend()
        else:
            unavailable.append({"name": name, "reason": "unknown backend"})
            continue

        try:
            backend.start()
            backends.append(backend)
            print(f"[OK] Backend ready: {backend.name}")
        except BackendUnavailable as exc:
            unavailable.append({"name": name, "reason": str(exc)})
            print(f"[WARN] Backend unavailable: {name}: {exc}")
        except Exception as exc:
            unavailable.append({"name": name, "reason": f"startup error: {exc}"})
            print(f"[WARN] Backend startup error: {name}: {exc}")

    if not backends:
        raise RuntimeError("No gaze backend is available.")
    return backends, unavailable


def backend_predict_indices(worker):
    indices = worker.backend.predict_indices
    if indices is None:
        return None
    return list(indices)


def calibrate_all(workers, width, height, targets, args, raw_records):
    calibration_data = {
        worker.name: {"features": [], "screen_points": [], "target_names": [], "target_counts": Counter()}
        for worker in workers
    }
    point_summaries = []

    for round_index in range(1, args.calibration_rounds + 1):
        target_order = targets.copy()
        if round_index > 1:
            random.shuffle(target_order)

        for target_index, target in enumerate(target_order, start=1):
            name, sx, sy = target
            if not wait_or_abort(
                args.settle_seconds,
                workers,
                width,
                height,
                target,
                [
                    f"Calibration round {round_index}/{args.calibration_rounds}",
                    f"Point {target_index}/{len(targets)}: {name}",
                    "Look at the white dot. Keep camera and head as stable as possible.",
                ],
                targets,
                frame_hub=args.frame_hub,
                round_index=round_index,
                target_index=target_index,
            ):
                return None

            required = {worker.name: args.calibration_samples for worker in workers}
            result = collect_target_records(
                workers,
                width,
                height,
                target,
                targets,
                "calibration",
                round_index,
                target_index,
                required,
                args.calibration_timeout,
                [f"Calibration round {round_index}/{args.calibration_rounds}", f"Point {target_index}/{len(targets)}: {name}"],
                raw_records,
                frame_hub=args.frame_hub,
            )
            if result is None:
                return None

            point_summary = {
                "round": round_index,
                "target": name,
                "timed_out": result["timed_out"],
                "duration_seconds": result["duration_seconds"],
                "valid_counts": result["valid_counts"],
                "processed_counts": result["processed_counts"],
                "reason_counts": result["reason_counts"],
            }
            point_summaries.append(point_summary)

            for worker in workers:
                outputs = result["records_by_backend"].get(worker.name, [])
                valid_features = [output.feature for output in outputs if output.valid and output.feature is not None]
                calibration_data[worker.name]["features"].extend(valid_features)
                calibration_data[worker.name]["screen_points"].extend([[sx, sy]] * len(valid_features))
                calibration_data[worker.name]["target_names"].extend([name] * len(valid_features))
                calibration_data[worker.name]["target_counts"][name] += len(valid_features)
                print(
                    f"[CAL] backend={worker.name:10s} round={round_index} target={name:12s} "
                    f"valid={len(valid_features):3d} processed={len(outputs):3d} timeout={result['timed_out']}"
                )

    models = {}
    calibration_summary = {}
    target_names = [name for name, _, _ in targets]
    worker_by_name = {worker.name: worker for worker in workers}

    for backend_name, data in calibration_data.items():
        counts = {target_name: int(data["target_counts"][target_name]) for target_name in target_names}
        missing = {target_name: count for target_name, count in counts.items() if count < args.min_calibration_samples}
        summary = {
            "status": "not_calibrated",
            "feature_names": worker_by_name[backend_name].backend.feature_names,
            "predict_indices": backend_predict_indices(worker_by_name[backend_name]),
            "target_counts": counts,
            "min_calibration_samples": args.min_calibration_samples,
            "summaries": {},
            "separation_warnings": [],
        }

        if missing:
            summary["reason"] = f"too few valid samples for targets: {missing}"
            calibration_summary[backend_name] = summary
            print(f"[WARN] {backend_name} not calibrated: {summary['reason']}")
            continue

        features = np.asarray(data["features"], dtype=float)
        screen_points = np.asarray(data["screen_points"], dtype=float)
        indices = backend_predict_indices(worker_by_name[backend_name])
        try:
            model = fit_predictor(
                features,
                screen_points,
                data["target_names"],
                indices,
                method=args.method,
                rbf_k=args.rbf_k,
            )
        except Exception as exc:
            summary["reason"] = f"fit failed: {exc}"
            calibration_summary[backend_name] = summary
            print(f"[WARN] {backend_name} fit failed: {exc}")
            continue

        grouped = defaultdict(list)
        for feature, target_name in zip(data["features"], data["target_names"]):
            grouped[target_name].append(feature)

        for target_name in target_names:
            center, spread = summarize_features(grouped[target_name])
            sx, sy = next((x, y) for name, x, y in targets if name == target_name)
            summary["summaries"][target_name] = {
                "screen_x": sx,
                "screen_y": sy,
                "feature_median": center,
                "spread": spread,
                "samples": len(grouped[target_name]),
            }

        summary["status"] = "calibrated"
        summary["model"] = model
        summary["separation_warnings"] = calibration_separation_report(summary["summaries"], indices)
        calibration_summary[backend_name] = summary
        models[backend_name] = model

        warning_count = len(summary["separation_warnings"])
        print(
            f"[OK] Calibrated {backend_name}: samples={len(features)}, "
            f"overlap_warnings={warning_count}"
        )
        if warning_count:
            for warning in summary["separation_warnings"][:5]:
                print(
                    f"     {warning['target']} close to {warning['nearest']}: "
                    f"ratio={warning['ratio']:.2f}"
                )

    return models, calibration_summary, point_summaries


def append_trial_log(path, row):
    file_exists = Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in TRIAL_LOG_FIELDS})


def initialize_trial_log(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_LOG_FIELDS)
        writer.writeheader()


def summarize_reason_counts(outputs):
    counts = Counter()
    for output in outputs:
        if output.valid:
            continue
        for reason in output.reasons or ["invalid"]:
            counts[reason] += 1
    return counts


def make_trial_row(
    experiment_id,
    backend_name,
    round_index,
    target,
    outputs,
    model,
    width,
    height,
    targets,
    running_stats,
):
    name, sx, sy = target
    valid_outputs = [output for output in outputs if output.valid and output.feature is not None]
    processed = len(outputs)
    valid_count = len(valid_outputs)
    reason_counts = summarize_reason_counts(outputs)
    latency_values = [output.latency_ms for output in outputs]

    row = {
        "experiment_id": experiment_id,
        "timestamp": time.time(),
        "backend": backend_name,
        "round": round_index,
        "target": name,
        "target_x": sx,
        "target_y": sy,
        "valid_samples": valid_count,
        "processed_samples": processed,
        "failure_rate": (processed - valid_count) / processed if processed else 1.0,
        "top_failure_reasons": ";".join(f"{key}:{value}" for key, value in reason_counts.most_common(3)),
        "latency_ms_median": float(np.median(latency_values)) if latency_values else "",
        "latency_ms_mean": float(np.mean(latency_values)) if latency_values else "",
    }

    if model is None:
        row["status"] = "no_model"
        return row
    if not valid_outputs:
        row["status"] = "no_valid_samples"
        return row

    predictions = np.array([predict_screen(output.feature, model) for output in valid_outputs])
    pred = np.median(predictions, axis=0)
    features = np.array([output.feature for output in valid_outputs])
    _, spread = summarize_features(features)
    nearest_name, nearest_error = nearest_target_name(pred, targets, width, height)
    correct = nearest_name == name
    tx, ty = to_pixel((sx, sy), width, height)
    px, py = to_pixel(pred, width, height)
    error_px = float(np.hypot(px - tx, py - ty))

    running_stats[backend_name]["total"] += 1
    running_stats[backend_name]["correct"] += int(correct)
    running_stats[backend_name]["errors"].append(error_px)

    row.update(
        {
            "nearest": nearest_name,
            "correct": int(correct),
            "pred_x": float(pred[0]),
            "pred_y": float(pred[1]),
            "error_px": error_px,
            "nearest_error_px": nearest_error,
            "feature_spread": spread,
            "accuracy_so_far": running_stats[backend_name]["correct"] / running_stats[backend_name]["total"],
            "median_error_so_far": float(np.median(running_stats[backend_name]["errors"])),
            "status": "ok",
        }
    )
    return row


def run_accuracy_test(workers, width, height, targets, models, args, raw_records, trial_log_path, experiment_id):
    running_stats = defaultdict(lambda: {"correct": 0, "total": 0, "errors": []})
    trial_rows = []
    calibrated_names = [worker.name for worker in workers if worker.name in models]
    if not calibrated_names:
        print("[WARN] No backend was calibrated; skipping accuracy test.")
        return trial_rows

    primary = args.primary_backend if args.primary_backend in calibrated_names else calibrated_names[0]
    print(f"[INFO] Test progress uses primary backend: {primary}")

    for round_index in range(1, args.rounds + 1):
        target_order = targets.copy()
        random.shuffle(target_order)

        for target_index, target in enumerate(target_order, start=1):
            name, _, _ = target
            if not wait_or_abort(
                args.test_settle_seconds,
                workers,
                width,
                height,
                target,
                [f"Test round {round_index}/{args.rounds}", f"Target {target_index}/{len(target_order)}: {name}"],
                targets,
                frame_hub=args.frame_hub,
                round_index=round_index,
                target_index=target_index,
            ):
                return trial_rows

            result = collect_target_records(
                workers,
                width,
                height,
                target,
                targets,
                "test",
                round_index,
                target_index,
                {primary: args.test_samples},
                args.test_timeout,
                [f"Test round {round_index}/{args.rounds}", f"Target {target_index}/{len(target_order)}: {name}"],
                raw_records,
                models=models,
                frame_hub=args.frame_hub,
            )
            if result is None:
                return trial_rows

            predictions_for_display = {}
            result_lines = [f"Result for target: {name}"]
            for worker in workers:
                backend_name = worker.name
                outputs = result["records_by_backend"].get(backend_name, [])
                row = make_trial_row(
                    experiment_id,
                    backend_name,
                    round_index,
                    target,
                    outputs,
                    models.get(backend_name),
                    width,
                    height,
                    targets,
                    running_stats,
                )
                trial_rows.append(row)
                append_trial_log(trial_log_path, row)

                if row.get("status") == "ok":
                    predictions_for_display[backend_name] = np.array([row["pred_x"], row["pred_y"]], dtype=float)
                    result_lines.append(
                        f"{backend_name}: nearest={row['nearest']} err={row['error_px']:.0f}px "
                        f"acc={row['accuracy_so_far'] * 100:.1f}%"
                    )
                else:
                    result_lines.append(
                        f"{backend_name}: {row.get('status')} valid={row.get('valid_samples', 0)} "
                        f"processed={row.get('processed_samples', 0)}"
                    )

            canvas = make_canvas(width, height)
            draw_target(
                canvas,
                target,
                result_lines,
                predictions=predictions_for_display,
                target_set=targets,
                dot_color=(160, 255, 160),
            )
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(750) & 0xFF
            if key in (27, ord("q")):
                return trial_rows

    return trial_rows


def compute_metrics(trial_rows, raw_records, targets):
    metrics = {}
    target_names = [name for name, _, _ in targets]
    rows_by_backend = defaultdict(list)
    for row in trial_rows:
        rows_by_backend[row["backend"]].append(row)

    raw_counts = defaultdict(lambda: {"processed": 0, "valid": 0, "reasons": Counter()})
    for record in raw_records:
        if record.get("phase") != "test":
            continue
        backend = record["backend"]
        raw_counts[backend]["processed"] += 1
        if record.get("valid"):
            raw_counts[backend]["valid"] += 1
        else:
            for reason in record.get("reasons") or ["invalid"]:
                raw_counts[backend]["reasons"][reason] += 1

    for backend, rows in rows_by_backend.items():
        ok_rows = [row for row in rows if row.get("status") == "ok" and row.get("error_px") != ""]
        errors = [float(row["error_px"]) for row in ok_rows]
        correct = sum(int(row.get("correct", 0)) for row in ok_rows)
        confusion = {target_name: Counter() for target_name in target_names}
        per_target_errors = defaultdict(list)
        for row in ok_rows:
            confusion[row["target"]][row["nearest"]] += 1
            per_target_errors[row["target"]].append(float(row["error_px"]))
        processed = raw_counts[backend]["processed"]
        valid = raw_counts[backend]["valid"]
        metrics[backend] = {
            "trial_count": len(ok_rows),
            "hit_rate": correct / len(ok_rows) if ok_rows else 0.0,
            "median_error_px": float(np.median(errors)) if errors else None,
            "mean_error_px": float(np.mean(errors)) if errors else None,
            "sample_failure_rate": (processed - valid) / processed if processed else None,
            "raw_test_processed_samples": processed,
            "raw_test_valid_samples": valid,
            "top_failure_reasons": dict(raw_counts[backend]["reasons"].most_common(5)),
            "per_target_median_error_px": {
                target: float(np.median(values)) for target, values in per_target_errors.items()
            },
            "confusion_matrix": {target: dict(counter) for target, counter in confusion.items()},
        }
    return metrics


def save_experiment(path, experiment):
    Path(path).write_text(json.dumps(to_jsonable(experiment), indent=2), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Synchronized multi-backend gaze calibration and accuracy test.")
    parser.add_argument("--backends", default="mediapipe,l2cs", help="Comma-separated: mediapipe,l2cs,gazefollower")
    parser.add_argument("--method", choices=["rbf", "ridge"], default="rbf")
    parser.add_argument("--calibration-samples", type=int, default=50)
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--min-calibration-samples", type=int, default=10)
    parser.add_argument("--test-samples", type=int, default=80)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--rbf-k", type=int, default=6)
    parser.add_argument("--calibration-timeout", type=float, default=45.0)
    parser.add_argument("--test-timeout", type=float, default=12.0)
    parser.add_argument("--settle-seconds", type=float, default=1.2)
    parser.add_argument("--test-settle-seconds", type=float, default=0.8)
    parser.add_argument("--primary-backend", default="mediapipe")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--l2cs-weights", default=None)
    parser.add_argument("--l2cs-arch", default="ResNet50")
    parser.add_argument("--l2cs-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--l2cs-confidence", type=float, default=0.5)
    parser.add_argument("--mediapipe-detection-confidence", type=float, default=0.5)
    parser.add_argument("--mediapipe-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-record-video", action="store_true")
    parser.add_argument("--recording-fps", type=float, default=30.0)
    parser.add_argument("--recording-frame-stride", type=int, default=1)
    parser.add_argument("--recording-codec", default="mp4v")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    targets = STANDARD_TARGETS
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_prefix = args.output_prefix or f"multi_backend_gaze_{timestamp}"
    output_base_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR / "runs"
    output_dir = output_base_dir / output_prefix
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{output_prefix}.json"
    trial_log_path = output_dir / f"{output_prefix}_trials.csv"
    initialize_trial_log(trial_log_path)
    recorder = None
    if not args.no_record_video:
        recorder = FrameRecorder(
            output_dir,
            output_prefix,
            fps=args.recording_fps,
            frame_stride=args.recording_frame_stride,
            codec=args.recording_codec,
        )

    print("=" * 78)
    print("Synchronized multi-backend gaze calibration + accuracy test")
    print(f"Backends requested: {args.backends}")
    print(f"Method: {args.method}")
    print(f"Calibration: rounds={args.calibration_rounds}, samples={args.calibration_samples}")
    print(f"Test: rounds={args.rounds}, primary samples={args.test_samples}")
    print(f"Output JSON: {json_path}")
    print(f"Output CSV:  {trial_log_path}")
    print("SPACE starts, ESC/Q quits.")
    print("=" * 78)

    width, height = get_screen_size()
    backends, unavailable = build_backends(args)
    workers = [BackendWorker(backend) for backend in backends]
    cap = open_camera(args.cam, args.camera_width, args.camera_height)
    hub = FrameHub(cap, workers, recorder=recorder)
    saved_args = vars(args).copy()

    experiment = {
        "experiment_id": output_prefix,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "screen": {"width": width, "height": height},
        "camera": {"index": args.cam, "width": args.camera_width, "height": args.camera_height},
        "args": saved_args,
        "recording": recorder.manifest() if recorder is not None else {"enabled": False},
        "targets": [{"name": name, "x": x, "y": y} for name, x, y in targets],
        "backends": [
            {
                "name": backend.name,
                "feature_names": backend.feature_names,
                "predict_indices": backend.predict_indices,
            }
            for backend in backends
        ],
        "unavailable_backends": unavailable,
        "calibration": {},
        "calibration_points": [],
        "trials": [],
        "raw_records": [],
        "metrics": {},
    }

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        for worker in workers:
            worker.start()
        hub.start()
        args.frame_hub = hub
        hub.set_context({"phase": "intro"})

        if not show_intro(workers, width, height, args, unavailable):
            return

        calibration = calibrate_all(workers, width, height, targets, args, experiment["raw_records"])
        if calibration is None:
            return
        models, calibration_summary, point_summaries = calibration
        experiment["calibration"] = calibration_summary
        experiment["calibration_points"] = point_summaries

        trial_rows = run_accuracy_test(
            workers,
            width,
            height,
            targets,
            models,
            args,
            experiment["raw_records"],
            trial_log_path,
            output_prefix,
        )
        experiment["trials"] = trial_rows
        experiment["metrics"] = compute_metrics(trial_rows, experiment["raw_records"], targets)
    finally:
        experiment["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        hub.stop()
        for worker in workers:
            worker.stop()
        cap.release()
        cv2.destroyAllWindows()
        if recorder is not None:
            experiment["recording"] = recorder.manifest()
        save_experiment(json_path, experiment)
        print(f"[SAVED] {json_path}")
        print(f"[SAVED] {trial_log_path}")
        if recorder is not None:
            print(f"[SAVED] {recorder.video_path}")
            print(f"[SAVED] {recorder.index_path}")

    print("=" * 78)
    for backend, metric in experiment["metrics"].items():
        median = metric["median_error_px"]
        mean = metric["mean_error_px"]
        median_text = f"{median:.1f}px" if median is not None else "n/a"
        mean_text = f"{mean:.1f}px" if mean is not None else "n/a"
        print(
            f"[RESULT] {backend}: hit={metric['hit_rate'] * 100:.1f}% "
            f"median={median_text} mean={mean_text} "
            f"sample_fail={metric['sample_failure_rate']}"
        )
    print("=" * 78)


if __name__ == "__main__":
    main()
