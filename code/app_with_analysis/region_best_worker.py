import queue
import sys
import time
import traceback
import warnings
from collections import defaultdict, deque
from pathlib import Path

import numpy as np


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
REGION_GAZE_DIR = PROJECT_ROOT / "code" / "region_gaze_test"
LEGACY_GAZE_DIR = APP_DIR / "yandong"
for import_dir in (REGION_GAZE_DIR, LEGACY_GAZE_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

import live_region_mappers  # noqa: E402
import multi_backend_gaze_test as gaze_backends  # noqa: E402


warnings.filterwarnings(
    "ignore",
    message="Loky-backed parallel loops cannot be called in a multiprocessing.*",
    category=UserWarning,
)


def _trim_records(records_by_backend, history_seconds):
    cutoff = time.time() - history_seconds
    for records in records_by_backend.values():
        while records and getattr(records[0], "timestamp", 0.0) < cutoff:
            records.popleft()


def _put_latest(result_queue, payload):
    try:
        result_queue.put_nowait(payload)
        return
    except queue.Full:
        pass

    try:
        result_queue.get_nowait()
    except queue.Empty:
        pass

    try:
        result_queue.put_nowait(payload)
    except queue.Full:
        pass


def _status_payload(status, reason="", **extra):
    payload = {
        "type": "status",
        "region_status": status,
        "region_reason": reason,
        "worker_timestamp": time.time(),
    }
    payload.update(extra)
    return payload


def _valid_sample_counts(mapper, records_by_backend):
    counts = {}
    for backend, feature_set in getattr(mapper, "parts", []):
        outputs = records_by_backend.get(backend, [])
        counts[f"{backend}/{feature_set}"] = int(
            sum(1 for output in outputs if output.valid and output.feature is not None)
        )
    return counts


def region_best_worker_main(
    request_queue,
    result_queue,
    stop_event,
    mapper_request="current_best",
    history_seconds=3.0,
    confidence_threshold=0.5,
    min_samples=4,
):
    records_by_backend = defaultdict(lambda: deque(maxlen=120))
    l2cs_backend = None
    mapper = None

    try:
        mappers = live_region_mappers.load_region_mappers(mapper_request)
        mapper = mappers[0] if mappers else None
        if mapper is None:
            _put_latest(result_queue, _status_payload("error", f"no mapper for {mapper_request}"))
            return

        _put_latest(
            result_queue,
            _status_payload(
                "warming_up",
                "best worker loading L2CS",
                mapper_label=mapper.label,
                required_backends=mapper.required_backends(),
            ),
        )

        l2cs_backend = gaze_backends.L2CSBackend(
            weights=None,
            arch="ResNet50",
            device="auto",
            confidence_threshold=confidence_threshold,
        )
        l2cs_backend.start()
        _put_latest(
            result_queue,
            _status_payload(
                "warming_up",
                "best worker ready",
                mapper_label=mapper.label,
                required_backends=mapper.required_backends(),
            ),
        )

        while not stop_event.is_set():
            try:
                item = request_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if not isinstance(item, dict):
                continue
            if item.get("type") == "stop":
                break
            if item.get("type") != "frame":
                continue

            frame = item.get("frame")
            frame_id = int(item.get("frame_id", 0))
            timestamp = float(item.get("timestamp", time.time()))
            eyes_open = bool(item.get("eyes_open", True))
            mediapipe_feature = item.get("mediapipe_feature")
            started = time.perf_counter()
            l2cs_latency_ms = None
            l2cs_model_inference_ms = None
            l2cs_jit_status = ""

            if mediapipe_feature is not None:
                feature = np.asarray(mediapipe_feature, dtype=float)
                finite = bool(np.all(np.isfinite(feature)))
                records_by_backend["mediapipe"].append(
                    gaze_backends.BackendOutput(
                        "mediapipe",
                        frame_id,
                        timestamp,
                        feature if finite else None,
                        bool(eyes_open and finite),
                        1.0 if eyes_open and finite else 0.35,
                        [] if eyes_open and finite else (["eyes_closed"] if not eyes_open else ["invalid_feature"]),
                        {},
                    )
                )

            if frame is not None:
                l2cs_output = l2cs_backend.process_frame(frame, frame_id, timestamp)
                records_by_backend[l2cs_output.backend].append(l2cs_output)
                l2cs_latency_ms = l2cs_output.latency_ms
                l2cs_model_inference_ms = l2cs_output.debug.get("model_inference_ms")
                l2cs_jit_status = str(l2cs_output.debug.get("jit_status") or "")

            _trim_records(records_by_backend, history_seconds)
            valid_samples = _valid_sample_counts(mapper, records_by_backend)
            if valid_samples and any(count < min_samples for count in valid_samples.values()):
                _put_latest(
                    result_queue,
                    {
                        "type": "prediction",
                        "region_status": "warming_up",
                        "region_reason": f"need {min_samples} samples per backend",
                        "region_raw": "",
                        "region_confidence": None,
                        "region_margin": None,
                        "region_valid_samples": valid_samples,
                        "mapper_label": mapper.label,
                        "frame_id": frame_id,
                        "worker_latency_ms": (time.perf_counter() - started) * 1000.0,
                        "l2cs_latency_ms": l2cs_latency_ms,
                        "l2cs_model_inference_ms": l2cs_model_inference_ms,
                        "l2cs_jit_status": l2cs_jit_status,
                        "worker_timestamp": time.time(),
                    },
                )
                continue

            prediction = mapper.predict({name: list(records) for name, records in records_by_backend.items()})
            latency_ms = (time.perf_counter() - started) * 1000.0

            payload = {
                "type": "prediction",
                "region_status": prediction.status,
                "region_reason": prediction.reason,
                "region_raw": prediction.pred_region,
                "region_confidence": prediction.max_prob,
                "region_margin": prediction.prob_margin,
                "region_valid_samples": prediction.valid_samples or {},
                "mapper_label": mapper.label,
                "frame_id": frame_id,
                "worker_latency_ms": latency_ms,
                "l2cs_latency_ms": l2cs_latency_ms,
                "l2cs_model_inference_ms": l2cs_model_inference_ms,
                "l2cs_jit_status": l2cs_jit_status,
                "worker_timestamp": time.time(),
            }
            _put_latest(result_queue, payload)

    except Exception as exc:
        _put_latest(
            result_queue,
            _status_payload(
                "error",
                str(exc),
                traceback=traceback.format_exc(limit=8),
                mapper_label=getattr(mapper, "label", ""),
            ),
        )
    finally:
        if l2cs_backend is not None:
            try:
                l2cs_backend.close()
            except Exception:
                pass
        _put_latest(result_queue, _status_payload("stopped", "best worker stopped"))
