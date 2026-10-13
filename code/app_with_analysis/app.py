from collections import defaultdict, deque
import base64
import binascii
import json
import multiprocessing
import queue as queue_module
import re
import threading
import time
import uuid

from runtime_config import (
    ALLOW_UNSAFE_WERKZEUG,
    ATTENTION_MODEL_DIR,
    BACKEND_DEVICE_ENABLED,
    CALIBRATION_DIRECTIONS,
    CALIBRATION_FILE,
    CALIBRATION_SAMPLES,
    DEFAULT_FILTER_CONFIG,
    DEFAULT_GANGLION_MAC_ADDRESS,
    DEFAULT_GANGLION_OTHER_INFO,
    DEFAULT_GANGLION_SERIAL_PORT,
    DEFAULT_WRISTBAND_SERIAL_PORT,
    EEG_BRIDGE_TOKEN,
    EEG_FEATURE_MAX_AGE_SECONDS,
    GANGLION_CONNECT_RETRIES,
    GANGLION_ENABLE_SERIAL_RESET,
    GANGLION_FIRST_PACKET_TIMEOUT_SECONDS,
    GANGLION_NO_CLIENT_STOP_GRACE_SECONDS,
    GANGLION_NO_DATA_TIMEOUT_SECONDS,
    GANGLION_RETRY_DELAY_SECONDS,
    GANGLION_SERIAL_RESET_SECONDS,
    GANGLION_SESSION_RELEASE_SECONDS,
    GANGLION_STALE_THREAD_JOIN_SECONDS,
    GANGLION_STREAM_POLL_INTERVAL_SECONDS,
    GANGLION_STREAM_RECOVERY_CONNECT_RETRIES,
    GANGLION_STREAM_RECOVERY_DELAY_SECONDS,
    GANGLION_STREAM_RECOVERY_RETRIES,
    GANGLION_STREAM_WARMUP_SECONDS,
    PROJECT_ROOT,
    REGION_HISTORY_SECONDS,
    REGION_LABELS_ZH,
    REGION_L2CS_INTERVAL_SECONDS,
    REGION_LOW_CONFIDENCE,
    REGION_LOW_MARGIN,
    REGION_MAPPER_MIN_SAMPLES,
    REGION_MAPPER_REQUEST,
    REGION_PREDICT_INTERVAL_SECONDS,
    REGION_WORKER_ENABLED,
    REGION_WORKER_HISTORY_SECONDS,
    REGION_WORKER_INTERVAL_SECONDS,
    REGION_WORKER_MIN_SAMPLES,
    REGION_WORKER_RESULT_MAX_AGE_SECONDS,
    REMOTE_EYE_MAX_FPS,
    REMOTE_EYE_MAX_FRAME_BYTES,
    SECURITY_HEADERS_ENABLED,
    SECURITY_REFERRER_POLICY,
    SERVER_SECRET_KEY,
    SERVER_HOST,
    SERVER_PORT,
    SCENE_MODEL_DIR,
    SESSION_COOKIE_SAMESITE,
    SESSION_COOKIE_SECURE,
    SOCKETIO_CORS_ORIGINS,
    WRISTBAND_BACKEND_AUTO_START,
    ZH_TO_REGION,
    add_runtime_import_paths,
    configure_process_environment,
)

configure_process_environment()
add_runtime_import_paths()

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter
import cv2
import mediapipe as mp
import numpy as np

import attention_analysis
from attention_analysis import (
    add_eeg_domain_features,
    analyze_attention_simple,
    attach_attention_meta,
    calculate_features,
    load_attention_model,
    predict_attention,
)
from eeg_attention_features import EegFeatureExtractor
from scene_analysis import SceneModelRegistry, SceneSessionRuntime, analyze_scene
from wristband_backend import WristbandBackend
from ml_workbench.api import create_blueprint as create_workbench_blueprint

try:
    import multi_backend_gaze_test as gaze_backends
    import live_region_mappers
    from region_best_worker import region_best_worker_main
except Exception as exc:
    gaze_backends = None
    live_region_mappers = None
    region_best_worker_main = None
    print(f"[WARN] Region gaze runtime unavailable: {exc}")

# 校准全局变量
calibration_running = False
calibration_data = {}
calibration_current_direction = ""
calibration_samples_collected = 0
calibration_thresholds = None
calibration_points = None
calibration_region_votes = {}
region_session_calibration = None

app = Flask(__name__)
app.config.update(
    SECRET_KEY=SERVER_SECRET_KEY,
    SESSION_COOKIE_SECURE=SESSION_COOKIE_SECURE,
    SESSION_COOKIE_SAMESITE=SESSION_COOKIE_SAMESITE,
)
socketio = SocketIO(app, cors_allowed_origins=SOCKETIO_CORS_ORIGINS, async_mode='threading')
app.register_blueprint(create_workbench_blueprint(PROJECT_ROOT / 'data' / 'user_workbench'))


@app.after_request
def add_security_headers(response):
    if not SECURITY_HEADERS_ENABLED:
        return response
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", SECURITY_REFERRER_POLICY)
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(self), serial=(self), bluetooth=(self), fullscreen=(self)",
    )
    return response

# Global variables
board = None
is_running = False
stream_thread = None
stream_ready = False
board_lock = threading.RLock()
stream_control_lock = threading.Lock()
active_client_sids = set()
active_client_lock = threading.Lock()

wristband_backend = WristbandBackend(socketio)
build_wristband_status = wristband_backend.build_status
start_wristband_backend = wristband_backend.start
stop_wristband_backend = wristband_backend.stop
is_wristband_backend_alive = wristband_backend.is_alive

# 眼动仪全局变量
eye_tracking_running = False
eye_tracking_thread = None
gaze_direction = "中间"
blink_count = 0

filter_config = DEFAULT_FILTER_CONFIG.copy()
eeg_feature_extractor = EegFeatureExtractor()
scene_registry = SceneModelRegistry(SCENE_MODEL_DIR)
latest_eeg_features = {}
latest_eeg_features_at = 0.0
eeg_feature_lock = threading.Lock()
last_eeg_feature_warning_at = 0.0

CLIENT_CALIBRATION_DIR = PROJECT_ROOT / "data" / "calibrations"
REMOTE_EYE_MIN_INTERVAL_SECONDS = 1.0 / max(float(REMOTE_EYE_MAX_FPS or 1.0), 1.0)
SESSION_ID_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")
client_states = {}
client_state_lock = threading.RLock()

def _stop_board_stream_safely(target):
    if target is None:
        return
    try:
        target.stop_stream()
    except Exception as exc:
        print(f"停止板卡数据流时出错（可能未在采集）: {exc}")

def _release_board_session_safely(target):
    if target is None:
        return
    try:
        target.release_session()
    except Exception as exc:
        print(f"释放板卡会话时出错（可能已释放）: {exc}")

def release_board_safely(reason="", target=None, clear_global=True):
    """尽量释放 BrainFlow 会话，避免 BLED112/Ganglion 卡在半连接状态。"""
    global board
    with board_lock:
        target_board = target if target is not None else board
        if target_board is None:
            return
        if reason:
            print(f"释放板卡资源: {reason}")
        _stop_board_stream_safely(target_board)
        time.sleep(0.15)
        _release_board_session_safely(target_board)
        time.sleep(GANGLION_SESSION_RELEASE_SECONDS)
        if GANGLION_ENABLE_SERIAL_RESET:
            reset_serial_adapter(DEFAULT_GANGLION_SERIAL_PORT)
        if clear_global and (target is None or board is target_board):
            board = None

def reset_serial_adapter(serial_port):
    """打开并关闭一次 BLED112 串口，缓解偶发的发现/prepare 失败。"""
    if not serial_port:
        return
    try:
        import serial
    except Exception as exc:
        print(f"[WARN] pyserial 不可用，跳过串口轻重置: {exc}")
        return
    try:
        with serial.Serial(serial_port, baudrate=115200, timeout=0.2):
            time.sleep(GANGLION_SERIAL_RESET_SECONDS)
        print(f"[INFO] 已轻重置串口适配器 {serial_port}")
    except Exception as exc:
        print(f"[WARN] 串口轻重置失败 {serial_port}: {exc}")

def prepare_ganglion_board(serial_port, mac_address, other_info=None):
    params = BrainFlowInputParams()
    if serial_port:
        params.serial_port = serial_port
    if mac_address:
        params.mac_address = mac_address
    if other_info:
        params.other_info = other_info
    candidate = BoardShim(BoardIds.GANGLION_BOARD.value, params)
    candidate.prepare_session()
    return candidate

def init_board(serial_port=None, mac_address=None, other_info=None, retries=None):
    """初始化 OpenBCI Ganglion 板卡，带 BLED112 重置和重试。"""
    global board
    BoardShim.enable_dev_board_logger()

    serial_port = serial_port or DEFAULT_GANGLION_SERIAL_PORT
    mac_address = mac_address or DEFAULT_GANGLION_MAC_ADDRESS
    other_info = other_info if other_info is not None else DEFAULT_GANGLION_OTHER_INFO
    retry_count = max(1, retries if retries is not None else GANGLION_CONNECT_RETRIES)
    release_board_safely("开始新连接前清理旧会话")

    last_error = None
    for attempt in range(1, retry_count + 1):
        candidate = None
        try:
            print(f"正在连接 OpenBCI Ganglion: {serial_port}, {mac_address}, 第 {attempt} 次")
            if GANGLION_ENABLE_SERIAL_RESET:
                reset_serial_adapter(serial_port)
            candidate = prepare_ganglion_board(serial_port, mac_address, other_info)
            with board_lock:
                board = candidate
            print("OpenBCI Ganglion 会话准备完成")
            return
        except Exception as exc:
            last_error = exc
            print(f"[WARN] Ganglion 连接第 {attempt} 次失败: {exc}")
            if candidate is not None:
                release_board_safely("连接失败后清理候选会话", candidate, clear_global=False)
            if attempt < retry_count:
                time.sleep(GANGLION_RETRY_DELAY_SECONDS)

    raise last_error if last_error else RuntimeError("OpenBCI Ganglion 连接失败")

# 滤波器类型常量（BrainFlow 新版本使用整数常量）
BUTTERWORTH = 0

def apply_filters(data, sampling_rate):
    """对 EEG 数据应用滤波器（参考官方 GUI 设置）"""
    global filter_config
    eeg_channels = BoardShim.get_eeg_channels(BoardIds.GANGLION_BOARD.value)
    
    for channel in eeg_channels:
        # 1. 50Hz 陷波滤波（去除电源干扰）
        # 使用低频截止和高频截止（中心频率 ± 带宽/2）
        if filter_config['notch50_enabled']:
            notch50_low = 50.0 - filter_config['notch50_bw'] / 2
            notch50_high = 50.0 + filter_config['notch50_bw'] / 2
            DataFilter.perform_bandstop(
                data[channel],
                sampling_rate,
                notch50_low,   # 低频截止
                notch50_high,  # 高频截止
                4,             # 阶数
                BUTTERWORTH,
                0              # 波纹
            )
        
        # 2. 60Hz 陷波滤波（针对某些地区的电源频率）
        if filter_config['notch60_enabled']:
            notch60_low = 60.0 - filter_config['notch60_bw'] / 2
            notch60_high = 60.0 + filter_config['notch60_bw'] / 2
            DataFilter.perform_bandstop(
                data[channel],
                sampling_rate,
                notch60_low,   # 低频截止
                notch60_high,  # 高频截止
                4,             # 阶数
                BUTTERWORTH,
                0              # 波纹
            )
        
        # 3. 带通滤波
        if filter_config['bandpass_enabled']:
            DataFilter.perform_bandpass(
                data[channel],
                sampling_rate,
                filter_config['bp_low'],   # 低频截止
                filter_config['bp_high'],  # 高频截止
                4,     # 阶数
                BUTTERWORTH,
                0      # 波纹
            )

    return data

def compute_eeg_band_features(data, sampling_rate, eeg_channels):
    return eeg_feature_extractor.compute(data, sampling_rate, eeg_channels)


def build_eeg_visual_features(features):
    band_relative = {}
    for band_name in ("delta", "theta", "alpha", "beta", "gamma"):
        value = features.get(f"eeg_{band_name}_rel_mean") if features else None
        if value is not None and np.isfinite(float(value)):
            band_relative[band_name] = round(float(value), 6)
    return {"eeg_band_relative": band_relative}


def update_latest_eeg_features(data, sampling_rate, eeg_channels):
    global latest_eeg_features, latest_eeg_features_at, last_eeg_feature_warning_at
    try:
        features = compute_eeg_band_features(data, sampling_rate, eeg_channels)
        if not features:
            return {}
        with eeg_feature_lock:
            latest_eeg_features = features
            latest_eeg_features_at = time.time()
        return features
    except Exception as exc:
        now = time.time()
        if now - last_eeg_feature_warning_at > 5.0:
            print(f"[WARN] EEG feature update failed: {exc}")
            last_eeg_feature_warning_at = now
        return {}

def get_latest_eeg_features(max_age=EEG_FEATURE_MAX_AGE_SECONDS, state=None):
    if state is not None and state.latest_eeg_features:
        age = time.time() - state.latest_eeg_features_at
        if age <= max_age:
            features = dict(state.latest_eeg_features)
            features["eeg_age_seconds"] = age
            return features
    with eeg_feature_lock:
        if not latest_eeg_features:
            return {}
        age = time.time() - latest_eeg_features_at
        if age > max_age:
            return {}
        features = dict(latest_eeg_features)
    features["eeg_age_seconds"] = age
    add_eeg_domain_features(features)
    return features

def stream_data(serial_port=None, mac_address=None, other_info=None):
    """数据流线程：持续获取并发送数据，掉线时尽量自动恢复。"""
    global board, is_running, stream_thread, stream_ready
    active_board = None
    sampling_rate = BoardShim.get_sampling_rate(BoardIds.GANGLION_BOARD.value)
    serial_port = serial_port or DEFAULT_GANGLION_SERIAL_PORT
    mac_address = mac_address or DEFAULT_GANGLION_MAC_ADDRESS
    other_info = other_info if other_info is not None else DEFAULT_GANGLION_OTHER_INFO
    first_packet_deadline = 0.0
    last_packet_at = 0.0

    def start_active_stream():
        nonlocal active_board, sampling_rate, first_packet_deadline, last_packet_at
        global stream_ready
        with board_lock:
            active_board = board
        if active_board is None:
            raise RuntimeError("板卡会话不存在，请重新开始采集")
        stream_ready = False
        active_board.start_stream()
        socketio.emit(
            'stream_status',
            {'status': 'connecting', 'message': '脑电设备已连接，正在预热数据流...'}
        )
        warmup_until = time.time() + GANGLION_STREAM_WARMUP_SECONDS
        while is_running and time.time() < warmup_until:
            time.sleep(0.1)
        if not is_running:
            return False
        sampling_rate = BoardShim.get_sampling_rate(BoardIds.GANGLION_BOARD.value)
        print("开始数据流...")
        print(f"采样率: {sampling_rate} Hz")
        first_packet_deadline = time.time() + GANGLION_FIRST_PACKET_TIMEOUT_SECONDS
        last_packet_at = time.time()
        return True

    def recover_stream(original_error):
        nonlocal active_board
        global stream_ready
        stream_ready = False
        for attempt in range(1, max(0, GANGLION_STREAM_RECOVERY_RETRIES) + 1):
            if not is_running:
                return False
            print(f"[WARN] 数据流中断，尝试自动恢复 {attempt}/{GANGLION_STREAM_RECOVERY_RETRIES}: {original_error}")
            socketio.emit(
                'stream_status',
                {'status': 'connecting', 'message': '脑电连接中断，正在自动重连...'}
            )
            release_board_safely("数据流异常后准备重连", active_board)
            active_board = None
            time.sleep(GANGLION_STREAM_RECOVERY_DELAY_SECONDS)
            try:
                init_board(serial_port, mac_address, other_info, retries=GANGLION_STREAM_RECOVERY_CONNECT_RETRIES)
                if not is_running:
                    return False
                return start_active_stream()
            except Exception as reconnect_error:
                print(f"[WARN] 数据流自动恢复第 {attempt} 次失败: {reconnect_error}")
        return False

    try:
        if not start_active_stream():
            return

        while is_running:
            try:
                data = active_board.get_board_data()

                if data is not None and data.shape[1] > 0:
                    last_packet_at = time.time()
                    if not stream_ready:
                        stream_ready = True
                        socketio.emit('stream_status', {'status': 'started'})
                    eeg_channels = BoardShim.get_eeg_channels(BoardIds.GANGLION_BOARD.value)
                    raw_data = data.copy()
                    latest_features = update_latest_eeg_features(raw_data, sampling_rate, eeg_channels)

                    filtered_data = apply_filters(data, sampling_rate)

                    eeg_data = {}
                    for channel in eeg_channels:
                        filtered_raw = filtered_data[channel]
                        voltage_data = filtered_raw * 1.0
                        eeg_data[f'ch{channel}'] = voltage_data.tolist()

                    socketio.emit('eeg_data', eeg_data)
                    if latest_features:
                        socketio.emit('eeg_visual_features', build_eeg_visual_features(latest_features))
                elif not stream_ready and time.time() > first_packet_deadline:
                    raise RuntimeError("脑电设备已连接，但数据流没有返回 EEG 数据")

                if (
                    stream_ready
                    and (data is None or data.shape[1] == 0)
                    and time.time() - last_packet_at > GANGLION_NO_DATA_TIMEOUT_SECONDS
                ):
                    raise RuntimeError("OpenBCI data stream stopped producing new samples")

                time.sleep(GANGLION_STREAM_POLL_INTERVAL_SECONDS)
            except Exception as e:
                if not is_running:
                    print(f"数据流停止中忽略错误: {e}")
                    break
                if recover_stream(e):
                    continue
                if not is_running:
                    break
                print(f"数据流错误: {e}")
                socketio.emit('stream_status', {'status': 'error', 'message': str(e)})
                break
    except Exception as e:
        if is_running:
            print(f"数据流启动失败: {e}")
            socketio.emit('stream_status', {'status': 'error', 'message': str(e)})
    finally:
        release_board_safely("数据流线程结束", active_board)
        stream_ready = False
        if stream_thread is threading.current_thread():
            is_running = False
            stream_thread = None
        print("停止数据流")

@socketio.on('start_stream')
def handle_start_stream(config=None):
    """处理客户端启动数据流请求"""
    global is_running, stream_thread, stream_ready

    if not BACKEND_DEVICE_ENABLED:
        emit('stream_status', {
            'status': 'error',
            'message': '远程部署模式下已禁用服务器端 OpenBCI 直连，请使用本地 EEG 采集桥或先用眼动/手环分析。'
        })
        return

    with stream_control_lock:
        if is_running and stream_thread is not None and stream_thread.is_alive():
            if stream_ready:
                emit('stream_status', {'status': 'started'})
            else:
                emit('stream_status', {'status': 'connecting', 'message': '脑电设备正在连接或预热...'})
            return

        if stream_thread is not None and stream_thread.is_alive():
            emit('stream_status', {'status': 'connecting', 'message': '正在清理上一次采集...'})
            is_running = False
            stream_thread.join(timeout=GANGLION_STALE_THREAD_JOIN_SECONDS)
            if stream_thread is not None and stream_thread.is_alive():
                emit('stream_status', {'status': 'error', 'message': '上一次采集还在释放设备，请稍后再试'})
                return

        try:
            serial_port = (config or {}).get('serial_port') or DEFAULT_GANGLION_SERIAL_PORT
            mac_address = (config or {}).get('mac_address') or DEFAULT_GANGLION_MAC_ADDRESS
            other_info = (config or {}).get('other_info')
            if other_info is None:
                other_info = DEFAULT_GANGLION_OTHER_INFO
            emit('stream_status', {'status': 'connecting', 'message': '正在连接脑电设备...'})
            init_board(serial_port, mac_address, other_info)
            is_running = True
            stream_ready = False
            stream_thread = threading.Thread(target=stream_data, args=(serial_port, mac_address, other_info), name="openbci-stream")
            stream_thread.daemon = True
            stream_thread.start()
        except Exception as e:
            is_running = False
            stream_ready = False
            stream_thread = None
            release_board_safely("启动失败后清理")
            emit('stream_status', {'status': 'error', 'message': str(e)})
            print(f"启动失败: {e}")

@socketio.on('stop_stream')
def handle_stop_stream():
    """处理客户端停止数据流请求"""
    global is_running, stream_thread, stream_ready

    with stream_control_lock:
        is_running = False
        stream_ready = False
        thread = stream_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=4)
        if stream_thread is None:
            release_board_safely("停止采集后确认释放")
    emit('stream_status', {'status': 'stopped'})
    print("数据流已停止")

def stop_stream_if_no_clients():
    """没有前端页面时延迟停采集，避免刷新页面造成设备残留占用。"""
    global is_running, stream_thread, stream_ready
    time.sleep(GANGLION_NO_CLIENT_STOP_GRACE_SECONDS)
    with active_client_lock:
        has_clients = bool(active_client_sids)
    if has_clients:
        return

    with stream_control_lock:
        if not is_running and stream_thread is None:
            return
        print("没有活动客户端，自动停止脑电采集")
        is_running = False
        stream_ready = False
        thread = stream_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=GANGLION_STALE_THREAD_JOIN_SECONDS)
        if stream_thread is None:
            release_board_safely("无活动客户端后确认释放")
    socketio.emit('stream_status', {'status': 'stopped'})

@socketio.on('scan_devices')
def handle_scan_devices():
    """扫描可用的蓝牙设备"""
    try:
        devices = BoardShim.get_board_device_list(BoardIds.GANGLION_BOARD.value)
        print(f"扫描到设备: {devices}")
        emit('device_list', {'devices': devices})
    except Exception as e:
        print(f"扫描设备失败: {e}")
        emit('device_list', {'devices': [], 'error': str(e)})

@socketio.on('update_filter_config')
def handle_update_filter_config(config):
    """更新滤波器配置"""
    global filter_config
    
    if 'bandpass_enabled' in config:
        filter_config['bandpass_enabled'] = config['bandpass_enabled']
    if 'bp_low' in config:
        filter_config['bp_low'] = float(config['bp_low'])
    if 'bp_high' in config:
        filter_config['bp_high'] = float(config['bp_high'])
    if 'notch50_enabled' in config:
        filter_config['notch50_enabled'] = config['notch50_enabled']
    if 'notch50_bw' in config:
        filter_config['notch50_bw'] = float(config['notch50_bw'])
    if 'notch60_enabled' in config:
        filter_config['notch60_enabled'] = config['notch60_enabled']
    if 'notch60_bw' in config:
        filter_config['notch60_bw'] = float(config['notch60_bw'])
    
    print(f"滤波器配置已更新: {filter_config}")
    emit('filter_config_updated', {'success': True})

@socketio.on('connect')
def handle_connect(auth=None):
    session_id = None
    if isinstance(auth, dict):
        session_id = auth.get("session_id")
    state = get_client_state(request.sid, session_id)
    with active_client_lock:
        active_client_sids.add(request.sid)
    if not BACKEND_DEVICE_ENABLED:
        emit('wristband_status', build_wristband_status('stopped', 'browser serial primary'))
    elif is_wristband_backend_alive():
        emit('wristband_status', build_wristband_status('connected', 'backend serial already running'))
    elif WRISTBAND_BACKEND_AUTO_START:
        emit('wristband_status', build_wristband_status('connecting', 'backend serial connecting'))
        start_wristband_backend(DEFAULT_WRISTBAND_SERIAL_PORT)
    else:
        emit('wristband_status', build_wristband_status('stopped', 'backend serial auto start disabled'))
    emit('session_ready', {
        'session_id': state.session_id,
        'backend_device_enabled': BACKEND_DEVICE_ENABLED,
        'remote_eye_max_fps': REMOTE_EYE_MAX_FPS,
    })
    print(f"客户端已连接: sid={request.sid}, session={state.session_id}")

@socketio.on('disconnect')
def handle_disconnect():
    sid = request.sid
    with active_client_lock:
        active_client_sids.discard(sid)
        has_clients = bool(active_client_sids)
    remove_client_state(sid)
    print(f"客户端已断开连接: sid={sid}")
    if not has_clients:
        socketio.start_background_task(stop_stream_if_no_clients)
        socketio.start_background_task(stop_wristband_backend)

@socketio.on('start_wristband_backend')
def handle_start_wristband_backend(config=None):
    if not BACKEND_DEVICE_ENABLED:
        emit('wristband_status', build_wristband_status('error', '服务器端手环直连已禁用，请使用浏览器 Web Serial。'))
        return
    config = config or {}
    port = config.get('serial_port') or DEFAULT_WRISTBAND_SERIAL_PORT
    if is_wristband_backend_alive():
        emit('wristband_status', build_wristband_status('connected', 'backend serial already running', port))
        return
    emit('wristband_status', build_wristband_status('connecting', 'backend serial connecting', port))
    start_wristband_backend(port)

@socketio.on('stop_wristband_backend')
def handle_stop_wristband_backend():
    stop_wristband_backend()
    emit('wristband_status', build_wristband_status('stopped', 'backend serial stopped'))

# 眼睛关键点索引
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

class StrongSmoother:
    def __init__(self, window_size=15, alpha1=0.4, alpha2=0.1):
        self.window_size = window_size
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.left_history = []
        self.right_history = []
        self.left_smooth1 = None
        self.right_smooth1 = None
        self.left_smooth2 = None
        self.right_smooth2 = None
    
    def smooth(self, left_gaze, right_gaze):
        left_arr = np.array(left_gaze, dtype=np.float64)
        right_arr = np.array(right_gaze, dtype=np.float64)
        
        self.left_history.append(left_arr)
        self.right_history.append(right_arr)
        if len(self.left_history) > self.window_size:
            self.left_history.pop(0)
            self.right_history.pop(0)
        
        window_left = np.mean(self.left_history, axis=0)
        window_right = np.mean(self.right_history, axis=0)
        
        if self.left_smooth1 is None:
            self.left_smooth1 = window_left
            self.right_smooth1 = window_right
        else:
            self.left_smooth1 = self.alpha1 * window_left + (1 - self.alpha1) * self.left_smooth1
            self.right_smooth1 = self.alpha1 * window_right + (1 - self.alpha1) * self.right_smooth1

        if self.left_smooth2 is None:
            self.left_smooth2 = self.left_smooth1
            self.right_smooth2 = self.right_smooth1
        else:
            self.left_smooth2 = self.alpha2 * self.left_smooth1 + (1 - self.alpha2) * self.left_smooth2
            self.right_smooth2 = self.alpha2 * self.right_smooth1 + (1 - self.alpha2) * self.right_smooth2

        return self.left_smooth2, self.right_smooth2


def make_region_runtime_placeholder():
    return {
        "enabled": False,
        "mapper": None,
        "l2cs_backend": None,
        "l2cs_thread": None,
        "running": threading.Event(),
        "lock": threading.Lock(),
        "frame_lock": threading.Lock(),
        "records": defaultdict(lambda: deque(maxlen=120)),
        "latest_frame": None,
        "latest_frame_id": 0,
        "latest_frame_timestamp": 0.0,
        "next_l2cs_submit_at": 0.0,
        "last_predict_at": 0.0,
        "cached_payload": None,
        "frame_id": 0,
        "last_payload": None,
        "required_backends": set(),
        "mode": "local",
        "worker_process": None,
        "worker_input_queue": None,
        "worker_output_queue": None,
        "worker_stop_event": None,
        "worker_last_submit_at": 0.0,
        "worker_frame_id": 0,
        "worker_status": "warming_up",
        "worker_error": "",
        "worker_mapper_label": "",
        "worker_last_result_at": 0.0,
        "min_samples": REGION_MAPPER_MIN_SAMPLES,
        "l2cs_status": "warming_up",
        "error": "",
        "session_calibration": None,
    }


class ClientSessionState:
    def __init__(self, sid, session_id):
        self.sid = sid
        self.session_id = session_id
        self.lock = threading.RLock()
        self.eye_frame_lock = threading.Lock()
        self.eye_active = False
        self.face_mesh = None
        self.region_runtime = make_region_runtime_placeholder()
        self.region_runtime_active = False
        self.region_runtime_init_thread = None
        self.last_eye_frame_at = 0.0
        self.latest_wrist_payload = {}
        self.latest_wrist_features = {}
        self.latest_wrist_features_at = 0.0
        self.latest_eeg_features = {}
        self.latest_eeg_features_at = 0.0
        self.browser_eeg_batches = 0
        self.browser_eeg_samples = 0
        self.browser_eye_frames = 0
        self.distracted_start_time = None
        self.scene_runtime = SceneSessionRuntime()
        self.calibration_thresholds = None
        self.calibration_points = None
        self.region_session_calibration = None
        self.reset_eye_metrics()
        self.reset_calibration_progress()
        load_session_calibration(self)

    def reset_eye_metrics(self):
        self.smoother = StrongSmoother(window_size=15, alpha1=0.1, alpha2=0.05)
        self.left_ear_history = []
        self.right_ear_history = []
        self.left_blink_in_progress = False
        self.blink_count = 0
        self.gaze_history = []
        self.blink_times = []
        self.blink_freq_started_at = time.time()
        self.last_blink_count_for_freq = 0

    def reset_calibration_progress(self):
        self.calibration_running = False
        self.calibration_data = {}
        self.calibration_current_direction = ""
        self.calibration_samples_collected = 0
        self.calibration_region_votes = {}

    def start_eye(self):
        with self.lock:
            if self.eye_active:
                return
            mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.reset_eye_metrics()
            self.region_runtime = make_region_runtime_placeholder()
            self.region_runtime["session_calibration"] = self.region_session_calibration
            self.region_runtime_active = True
            self.eye_active = True

            def init_region_runtime_async():
                runtime = create_region_runtime()
                runtime["session_calibration"] = self.region_session_calibration
                with self.lock:
                    if self.region_runtime_active:
                        self.region_runtime = runtime
                    else:
                        stop_region_runtime(runtime)

            self.region_runtime_init_thread = threading.Thread(
                target=init_region_runtime_async,
                name=f"region-runtime-init-{self.sid}",
                daemon=True,
            )
            self.region_runtime_init_thread.start()

    def stop_eye(self):
        with self.eye_frame_lock:
            with self.lock:
                self.eye_active = False
                self.region_runtime_active = False
                runtime = self.region_runtime
                self.region_runtime = make_region_runtime_placeholder()
                face_mesh = self.face_mesh
                self.face_mesh = None
        stop_region_runtime(runtime)
        if self.region_runtime_init_thread is not None and self.region_runtime_init_thread.is_alive():
            self.region_runtime_init_thread.join(timeout=2)
        self.region_runtime_init_thread = None
        if face_mesh is not None:
            try:
                face_mesh.close()
            except Exception as exc:
                print(f"[WARN] Failed to close session FaceMesh: {exc}")
        self.reset_eye_metrics()

    def close(self):
        self.stop_eye()


def sanitize_session_id(raw):
    value = str(raw or "").strip()
    if not value:
        value = uuid.uuid4().hex
    value = SESSION_ID_PATTERN.sub("_", value)[:80]
    return value or uuid.uuid4().hex


def session_calibration_path(session_id):
    return CLIENT_CALIBRATION_DIR / f"{sanitize_session_id(session_id)}.json"


def load_session_calibration(state):
    path = session_calibration_path(state.session_id)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        state.calibration_thresholds = data.get("thresholds")
        state.calibration_points = data.get("calibration_data")
        state.region_session_calibration = data.get("region_session_calibration")
        return data
    except Exception as exc:
        print(f"[WARN] Failed to load session calibration {path}: {exc}")
        return None


def save_session_calibration(state, calib_data, thresholds, region_calibration=None):
    CLIENT_CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "session_id": state.session_id,
        "calibration_data": calib_data,
        "thresholds": thresholds,
    }
    if region_calibration is not None:
        output["region_session_calibration"] = region_calibration
    path = session_calibration_path(state.session_id)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    state.calibration_thresholds = thresholds
    state.calibration_points = calib_data
    state.region_session_calibration = region_calibration
    if state.region_runtime:
        state.region_runtime["session_calibration"] = region_calibration
    return output


def get_client_state(sid=None, session_id=None):
    sid = sid or request.sid
    with client_state_lock:
        state = client_states.get(sid)
        if state is None:
            state = ClientSessionState(sid, sanitize_session_id(session_id or sid))
            client_states[sid] = state
        elif session_id:
            state.session_id = sanitize_session_id(session_id)
        return state


def remove_client_state(sid):
    with client_state_lock:
        state = client_states.pop(sid, None)
    if state is not None:
        state.close()


def compute_eyelid_vertical_score(landmarks, image_shape):
    def get_eye_opening_and_iris_ratio(upper_idx, lower_idx, upper_extra, lower_extra, iris_indices):
        upper_y = np.mean([landmarks.landmark[i].y for i in [upper_idx] + upper_extra])
        lower_y = np.mean([landmarks.landmark[i].y for i in [lower_idx] + lower_extra])
        iris_y = np.mean([landmarks.landmark[i].y for i in iris_indices])
        opening = lower_y - upper_y
        if opening > 0.001:
            ratio = (iris_y - upper_y) / opening
        else:
            ratio = 0.5
        return opening, ratio

    _, left_ratio = get_eye_opening_and_iris_ratio(159, 145, [158, 160], [153, 154], LEFT_IRIS)
    _, right_ratio = get_eye_opening_and_iris_ratio(386, 374, [384, 385], [373, 380], RIGHT_IRIS)
    avg_ratio = (left_ratio + right_ratio) / 2
    vertical_score = (avg_ratio - 0.5) * 20
    return vertical_score

def classify_gaze_direction(left_gaze, right_gaze, landmarks=None, image_shape=None):
    avg_x = (left_gaze[0] + right_gaze[0]) / 2
    iris_y = (left_gaze[1] + right_gaze[1]) / 2
    eyelid_y = 0
    if landmarks is not None and image_shape is not None:
        eyelid_y = compute_eyelid_vertical_score(landmarks, image_shape)
    combined_y = iris_y * 0.7 + eyelid_y * 0.3

    threshold_x = 2.0
    threshold_y = 1.0

    if avg_x < -threshold_x:
        h_dir = "LEFT"
    elif avg_x > threshold_x:
        h_dir = "RIGHT"
    else:
        h_dir = "CENTER"

    if combined_y < -threshold_y:
        v_dir = "UP"
    elif combined_y > threshold_y:
        v_dir = "DOWN"
    else:
        v_dir = "CENTER"
    
    direction_map = {
        ("UP", "LEFT"): "左上",
        ("UP", "CENTER"): "正上",
        ("UP", "RIGHT"): "右上",
        ("CENTER", "LEFT"): "正左",
        ("CENTER", "CENTER"): "中间",
        ("CENTER", "RIGHT"): "正右",
        ("DOWN", "LEFT"): "左下",
        ("DOWN", "CENTER"): "正下",
        ("DOWN", "RIGHT"): "右下"
    }

    return direction_map[(v_dir, h_dir)]

def calculate_eye_aspect_ratio(landmarks, eye_indices, image_shape):
    points = []
    for idx in eye_indices:
        if idx < len(landmarks.landmark):
            landmark = landmarks.landmark[idx]
            points.append((landmark.x, landmark.y))
    
    if len(points) < 6:
        return 0.3
    
    points = np.array(points)
    vert1 = np.linalg.norm(points[1] - points[5])
    vert2 = np.linalg.norm(points[2] - points[4])
    horiz = np.linalg.norm(points[0] - points[3])
    
    if horiz == 0:
        return 0.3
    
    ear = (vert1 + vert2) / (2.0 * horiz)
    return ear

def get_eye_center(landmarks, outer_idx, inner_idx, top_idx, bottom_idx, image_shape):
    outer = landmarks.landmark[outer_idx]
    inner = landmarks.landmark[inner_idx]
    top = landmarks.landmark[top_idx]
    bottom = landmarks.landmark[bottom_idx]
    
    center_norm_x = (outer.x + inner.x) / 2
    center_norm_y = (top.y + bottom.y) / 2
    center_norm = np.array([center_norm_x, center_norm_y])
    
    outer_pixel = (int(outer.x * image_shape[1]), int(outer.y * image_shape[0]))
    inner_pixel = (int(inner.x * image_shape[1]), int(inner.y * image_shape[0]))
    top_pixel = (int(top.x * image_shape[1]), int(top.y * image_shape[0]))
    bottom_pixel = (int(bottom.x * image_shape[1]), int(bottom.y * image_shape[0]))
    center_pixel = (int(center_norm_x * image_shape[1]), int(center_norm_y * image_shape[0]))
    
    return center_norm, center_pixel, outer_pixel, inner_pixel, top_pixel, bottom_pixel

def get_iris_center(landmarks, iris_indices, image_shape):
    iris_points = []
    num_landmarks = len(landmarks.landmark)
    
    for idx in iris_indices:
        if idx < num_landmarks:
            landmark = landmarks.landmark[idx]
            iris_points.append((landmark.x, landmark.y))
    
    if len(iris_points) == 0:
        return None, None
    
    iris_points = np.array(iris_points)
    center_norm = np.mean(iris_points, axis=0)
    center_pixel = (int(center_norm[0] * image_shape[1]), int(center_norm[1] * image_shape[0]))
    return center_norm, center_pixel

def calculate_gaze_direction(iris_center_norm, eye_center_norm):
    return iris_center_norm - eye_center_norm

def normalize_region_name(value):
    text = str(value or "").strip()
    if not text:
        return ""
    if text in REGION_LABELS_ZH:
        return text
    if text in ZH_TO_REGION:
        return ZH_TO_REGION[text]
    normalized = text.lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "left_up": "top_left",
        "up": "top_center",
        "right_up": "top_right",
        "left": "middle_left",
        "middle": "center",
        "right": "middle_right",
        "left_down": "bottom_left",
        "down": "bottom_center",
        "right_down": "bottom_right",
    }
    return aliases.get(normalized, normalized if normalized in REGION_LABELS_ZH else "")

def region_label_zh(region_name):
    return REGION_LABELS_ZH.get(normalize_region_name(region_name), "中间")

def start_region_worker(runtime, mapper_request):
    if region_best_worker_main is None:
        runtime["error"] = "region worker import failed"
        runtime["worker_status"] = "error"
        return False
    try:
        ctx = multiprocessing.get_context("spawn")
        input_queue = ctx.Queue(maxsize=1)
        output_queue = ctx.Queue(maxsize=4)
        stop_event = ctx.Event()
        process = ctx.Process(
            target=region_best_worker_main,
            args=(
                input_queue,
                output_queue,
                stop_event,
                mapper_request,
                REGION_WORKER_HISTORY_SECONDS,
                0.5,
                REGION_WORKER_MIN_SAMPLES,
            ),
            name="region-best-worker",
            daemon=True,
        )
        process.start()
        runtime["min_samples"] = REGION_WORKER_MIN_SAMPLES
        runtime["worker_input_queue"] = input_queue
        runtime["worker_output_queue"] = output_queue
        runtime["worker_stop_event"] = stop_event
        runtime["worker_process"] = process
        runtime["mode"] = "worker"
        runtime["worker_status"] = "warming_up"
        runtime["l2cs_status"] = "warming_up"
        print(f"[OK] Region best worker started: pid={process.pid}, mapper={mapper_request}")
        return True
    except Exception as exc:
        runtime["error"] = str(exc)
        runtime["worker_error"] = str(exc)
        runtime["worker_status"] = "error"
        runtime["l2cs_status"] = "error"
        print(f"[WARN] Failed to start region best worker: {exc}")
        return False

def create_region_runtime():
    runtime = make_region_runtime_placeholder()
    if gaze_backends is None or live_region_mappers is None:
        runtime["error"] = "region runtime import failed"
        runtime["l2cs_status"] = "l2cs_unavailable"
        return runtime
    try:
        mappers = live_region_mappers.load_region_mappers(REGION_MAPPER_REQUEST)
        runtime["mapper"] = mappers[0] if mappers else None
        if runtime["mapper"] is not None:
            required_backends = set(runtime["mapper"].required_backends())
            runtime["required_backends"] = required_backends
            print(
                f"[OK] Region mapper ready in web app: "
                f"{runtime['mapper'].label} ({'+'.join(sorted(required_backends)) or 'none'})"
            )

        runtime["enabled"] = runtime["mapper"] is not None
        if "l2cs" in runtime["required_backends"] and REGION_WORKER_ENABLED:
            runtime["worker_mapper_label"] = runtime["mapper"].label if runtime["mapper"] is not None else ""
            runtime["mapper"] = None
            start_region_worker(runtime, REGION_MAPPER_REQUEST)
            return runtime

        if "l2cs" not in runtime["required_backends"]:
            runtime["l2cs_status"] = "ok" if runtime["enabled"] else "no_mapper"
            return runtime

        l2cs_backend = gaze_backends.L2CSBackend(
            weights=None,
            arch="ResNet50",
            device="auto",
            confidence_threshold=0.5,
        )
        l2cs_backend.start()
        runtime["l2cs_backend"] = l2cs_backend
        runtime["l2cs_status"] = "warming_up"
        runtime["running"].set()

        thread = threading.Thread(target=region_l2cs_loop, args=(runtime,), name="region-l2cs-lowfreq", daemon=True)
        runtime["l2cs_thread"] = thread
        thread.start()
    except Exception as exc:
        runtime["error"] = str(exc)
        runtime["l2cs_status"] = "l2cs_unavailable"
        print(f"[WARN] Region gaze runtime failed to start: {exc}")
    return runtime

def stop_region_runtime(runtime):
    if not runtime:
        return
    worker_stop_event = runtime.get("worker_stop_event")
    if worker_stop_event is not None:
        try:
            worker_stop_event.set()
        except Exception:
            pass
    worker_queue = runtime.get("worker_input_queue")
    if worker_queue is not None:
        try:
            worker_queue.put_nowait({"type": "stop"})
        except Exception:
            pass
    worker_process = runtime.get("worker_process")
    if worker_process is not None and worker_process.is_alive():
        worker_process.join(timeout=3)
        if worker_process.is_alive():
            worker_process.terminate()
            worker_process.join(timeout=2)
    running = runtime.get("running")
    if running is not None:
        running.clear()
    thread = runtime.get("l2cs_thread")
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)
    backend = runtime.get("l2cs_backend")
    if backend is not None:
        try:
            backend.close()
        except Exception as exc:
            print(f"[WARN] Failed to stop L2CS backend: {exc}")

def trim_region_records(runtime, now):
    cutoff = now - REGION_HISTORY_SECONDS
    for records in runtime["records"].values():
        while records and getattr(records[0], "timestamp", 0) < cutoff:
            records.popleft()

def make_region_empty_payload(runtime, status=None, reason=""):
    status = status or runtime.get("l2cs_status") or "warming_up"
    return {
        "direction": "中间",
        "region": "center",
        "region_label": "中间",
        "region_raw": "",
        "region_status": status,
        "region_reason": reason or runtime.get("error", ""),
        "region_confidence": None,
        "region_margin": None,
        "region_corrected": False,
        "region_valid_samples": {},
    }

def region_l2cs_loop(runtime):
    backend = runtime.get("l2cs_backend")
    running = runtime.get("running")
    last_processed_frame_id = -1
    while running is not None and running.is_set():
        if backend is None:
            time.sleep(0.1)
            continue

        with runtime["frame_lock"]:
            frame = runtime.get("latest_frame")
            frame_id = int(runtime.get("latest_frame_id", 0))
            timestamp = float(runtime.get("latest_frame_timestamp", 0.0))

        if frame is None or frame_id == last_processed_frame_id:
            time.sleep(0.05)
            continue

        last_processed_frame_id = frame_id
        try:
            output = backend.process_frame(frame, frame_id, timestamp)
            with runtime["lock"]:
                runtime["records"][output.backend].append(output)
                runtime["l2cs_status"] = "ok" if output.valid else "no_features"
                trim_region_records(runtime, time.time())
        except Exception as exc:
            with runtime["lock"]:
                runtime["l2cs_status"] = "error"
                runtime["error"] = str(exc)
        time.sleep(0.02)

def submit_region_frame(runtime, frame, timestamp):
    if not runtime or runtime.get("l2cs_backend") is None:
        return
    now = time.time()
    if now < float(runtime.get("next_l2cs_submit_at", 0.0)):
        return
    runtime["next_l2cs_submit_at"] = now + REGION_L2CS_INTERVAL_SECONDS
    frame_id = int(runtime.get("frame_id", 0)) + 1
    runtime["frame_id"] = frame_id
    with runtime["frame_lock"]:
        runtime["latest_frame"] = frame.copy()
        runtime["latest_frame_id"] = frame_id
        runtime["latest_frame_timestamp"] = timestamp

def build_region_payload_from_raw(runtime, raw_region, confidence, margin, valid_samples, status="ok", reason=""):
    if status != "ok":
        last_payload = runtime.get("last_payload")
        if last_payload:
            payload = dict(last_payload)
            payload["region_status"] = status
            payload["region_reason"] = reason
            payload["region_from_last"] = True
            return payload
        return {
            "direction": "涓棿",
            "region": "center",
            "region_label": "涓棿",
            "region_raw": "",
            "region_status": status,
            "region_reason": reason,
            "region_confidence": confidence,
            "region_margin": margin,
            "region_corrected": False,
            "region_valid_samples": valid_samples or {},
        }

    valid_samples = valid_samples or {}
    min_samples = int(runtime.get("min_samples", REGION_MAPPER_MIN_SAMPLES) or REGION_MAPPER_MIN_SAMPLES)
    if valid_samples and any(int(count) < min_samples for count in valid_samples.values()):
        last_payload = runtime.get("last_payload")
        if last_payload:
            payload = dict(last_payload)
            payload["region_status"] = "warming_up"
            payload["region_reason"] = f"need {min_samples} samples per backend"
            payload["region_valid_samples"] = valid_samples
            payload["region_from_last"] = True
            return payload
        return {
            "direction": "涓棿",
            "region": "center",
            "region_label": "涓棿",
            "region_raw": "",
            "region_status": "warming_up",
            "region_reason": f"need {min_samples} samples per backend",
            "region_confidence": confidence,
            "region_margin": margin,
            "region_corrected": False,
            "region_valid_samples": valid_samples,
        }

    raw_region = normalize_region_name(raw_region)
    corrected_region, corrected = apply_region_session_calibration(
        raw_region,
        confidence,
        margin,
        runtime.get("session_calibration"),
    )
    payload = {
        "direction": region_label_zh(corrected_region),
        "region": corrected_region,
        "region_label": region_label_zh(corrected_region),
        "region_raw": raw_region,
        "region_status": "ok",
        "region_reason": reason,
        "region_confidence": confidence,
        "region_margin": margin,
        "region_corrected": corrected,
        "region_valid_samples": valid_samples,
    }
    runtime["last_payload"] = payload
    return payload

def handle_region_worker_message(runtime, message):
    if not isinstance(message, dict):
        return
    message_type = message.get("type")
    status = message.get("region_status", "warming_up")
    reason = message.get("region_reason", "")
    runtime["worker_status"] = status
    runtime["l2cs_status"] = status
    runtime["worker_error"] = reason if status == "error" else ""
    if message.get("mapper_label"):
        runtime["worker_mapper_label"] = message.get("mapper_label")

    if message_type == "prediction":
        payload = build_region_payload_from_raw(
            runtime,
            message.get("region_raw"),
            message.get("region_confidence"),
            message.get("region_margin"),
            message.get("region_valid_samples") or {},
            status=status,
            reason=reason,
        )
        payload["region_backend"] = "best_worker"
        payload["region_mapper_label"] = runtime.get("worker_mapper_label", "")
        payload["region_worker_latency_ms"] = message.get("worker_latency_ms")
        payload["region_l2cs_latency_ms"] = message.get("l2cs_latency_ms")
        payload["region_l2cs_model_inference_ms"] = message.get("l2cs_model_inference_ms")
        payload["region_l2cs_jit_status"] = message.get("l2cs_jit_status")
        runtime["cached_payload"] = payload
        runtime["last_predict_at"] = time.time()
        runtime["worker_last_result_at"] = time.time()
    elif status == "error":
        runtime["error"] = reason
        runtime["cached_payload"] = make_region_empty_payload(runtime, "error", reason)

def poll_region_worker(runtime):
    output_queue = runtime.get("worker_output_queue")
    if output_queue is None:
        return
    while True:
        try:
            message = output_queue.get_nowait()
        except queue_module.Empty:
            break
        except Exception as exc:
            runtime["worker_status"] = "error"
            runtime["worker_error"] = str(exc)
            runtime["error"] = str(exc)
            break
        handle_region_worker_message(runtime, message)

def update_region_worker_runtime(runtime):
    poll_region_worker(runtime)
    cached = runtime.get("cached_payload")
    if cached:
        payload = dict(cached)
        last_result_at = float(runtime.get("worker_last_result_at", 0.0))
        if last_result_at and time.time() - last_result_at > REGION_WORKER_RESULT_MAX_AGE_SECONDS:
            payload["region_status"] = "warming_up"
            payload["region_reason"] = "waiting best worker result"
            payload["region_from_last"] = True
        return payload

    status = runtime.get("worker_status") or "warming_up"
    reason = runtime.get("worker_error") or runtime.get("error", "")
    process = runtime.get("worker_process")
    if process is not None and not process.is_alive() and status not in ("stopped", "error"):
        status = "error"
        reason = "best worker exited"
        runtime["worker_status"] = status
        runtime["worker_error"] = reason
    return make_region_empty_payload(runtime, status, reason)

def submit_region_worker_frame(runtime, frame, timestamp, mediapipe_output):
    if not runtime or runtime.get("mode") != "worker":
        return
    input_queue = runtime.get("worker_input_queue")
    process = runtime.get("worker_process")
    if input_queue is None or process is None or not process.is_alive():
        return
    if mediapipe_output is None or mediapipe_output.feature is None:
        return
    now = time.time()
    if now < float(runtime.get("worker_last_submit_at", 0.0)) + REGION_WORKER_INTERVAL_SECONDS:
        return

    frame_id = int(runtime.get("worker_frame_id", 0)) + 1
    runtime["worker_frame_id"] = frame_id
    runtime["worker_last_submit_at"] = now
    payload = {
        "type": "frame",
        "frame_id": frame_id,
        "timestamp": float(timestamp),
        "frame": frame.copy(),
        "mediapipe_feature": np.asarray(mediapipe_output.feature, dtype=float),
        "eyes_open": bool(mediapipe_output.valid),
    }
    try:
        input_queue.put_nowait(payload)
    except queue_module.Full:
        try:
            input_queue.get_nowait()
        except queue_module.Empty:
            pass
        try:
            input_queue.put_nowait(payload)
        except queue_module.Full:
            pass
    except Exception as exc:
        runtime["worker_status"] = "error"
        runtime["worker_error"] = str(exc)

def add_region_mediapipe_feature(runtime, landmarks, frame_id, timestamp, eyes_open=True):
    if not runtime or gaze_backends is None or landmarks is None:
        return None
    try:
        feature = gaze_backends.extract_mediapipe_feature(landmarks)
        finite = bool(np.all(np.isfinite(feature)))
        output = gaze_backends.BackendOutput(
            "mediapipe",
            int(frame_id),
            float(timestamp),
            feature if finite else None,
            bool(eyes_open and finite),
            1.0 if eyes_open and finite else 0.35,
            [] if eyes_open and finite else (["eyes_closed"] if not eyes_open else ["invalid_feature"]),
            {},
        )
        with runtime["lock"]:
            runtime["records"][output.backend].append(output)
            trim_region_records(runtime, time.time())
        return output
    except Exception as exc:
        with runtime["lock"]:
            runtime["error"] = str(exc)
    return None

def apply_region_session_calibration(raw_region, confidence, margin, calibration=None):
    if calibration is None:
        calibration = region_session_calibration
    calibration = calibration or {}
    corrections = calibration.get("corrections") or {}
    item = corrections.get(raw_region)
    if not item:
        return raw_region, False
    corrected_region = normalize_region_name(item.get("region"))
    if not corrected_region or corrected_region == raw_region:
        return raw_region, False
    try:
        calibration_confidence = float(item.get("confidence", 0.0))
    except (TypeError, ValueError):
        calibration_confidence = 0.0
    low_model_confidence = confidence is None or confidence < REGION_LOW_CONFIDENCE
    low_model_margin = margin is None or margin < REGION_LOW_MARGIN
    if calibration_confidence >= 0.60 or low_model_confidence or low_model_margin:
        return corrected_region, True
    return raw_region, False

def build_region_payload(runtime):
    mapper = runtime.get("mapper")
    if mapper is None:
        return make_region_empty_payload(runtime, "l2cs_unavailable" if runtime.get("error") else "warming_up")

    with runtime["lock"]:
        records_by_backend = {name: list(records) for name, records in runtime["records"].items()}
        l2cs_status = runtime.get("l2cs_status", "warming_up")
        error = runtime.get("error", "")

    required_backends = set(runtime.get("required_backends") or [])
    if "l2cs" in required_backends and l2cs_status in ("l2cs_unavailable", "error") and not records_by_backend.get("l2cs"):
        return make_region_empty_payload(runtime, l2cs_status, error)

    prediction = mapper.predict(records_by_backend)
    if prediction.status != "ok":
        last_payload = runtime.get("last_payload")
        if last_payload:
            payload = dict(last_payload)
            payload["region_status"] = prediction.status
            payload["region_reason"] = prediction.reason
            payload["region_from_last"] = True
            return payload
        return {
            "direction": "中间",
            "region": "center",
            "region_label": "中间",
            "region_raw": "",
            "region_status": prediction.status,
            "region_reason": prediction.reason,
            "region_confidence": prediction.max_prob,
            "region_margin": prediction.prob_margin,
            "region_corrected": False,
            "region_valid_samples": prediction.valid_samples or {},
        }

    valid_samples = prediction.valid_samples or {}
    if valid_samples and any(int(count) < REGION_MAPPER_MIN_SAMPLES for count in valid_samples.values()):
        last_payload = runtime.get("last_payload")
        if last_payload:
            payload = dict(last_payload)
            payload["region_status"] = "warming_up"
            payload["region_reason"] = f"need {REGION_MAPPER_MIN_SAMPLES} samples per backend"
            payload["region_valid_samples"] = valid_samples
            payload["region_from_last"] = True
            return payload
        return {
            "direction": "中间",
            "region": "center",
            "region_label": "中间",
            "region_raw": "",
            "region_status": "warming_up",
            "region_reason": f"need {REGION_MAPPER_MIN_SAMPLES} samples per backend",
            "region_confidence": prediction.max_prob,
            "region_margin": prediction.prob_margin,
            "region_corrected": False,
            "region_valid_samples": valid_samples,
        }

    raw_region = normalize_region_name(prediction.pred_region)
    corrected_region, corrected = apply_region_session_calibration(
        raw_region,
        prediction.max_prob,
        prediction.prob_margin,
        runtime.get("session_calibration"),
    )
    payload = {
        "direction": region_label_zh(corrected_region),
        "region": corrected_region,
        "region_label": region_label_zh(corrected_region),
        "region_raw": raw_region,
        "region_status": "ok",
        "region_reason": "",
        "region_confidence": prediction.max_prob,
        "region_margin": prediction.prob_margin,
        "region_corrected": corrected,
        "region_valid_samples": prediction.valid_samples or {},
    }
    runtime["last_payload"] = payload
    return payload

def update_region_runtime(runtime):
    if not runtime:
        return make_region_empty_payload({"error": "runtime unavailable"}, "error")
    if runtime.get("mode") == "worker":
        return update_region_worker_runtime(runtime)
    now = time.time()
    cached = runtime.get("cached_payload")
    if cached is not None and now - float(runtime.get("last_predict_at", 0.0)) < REGION_PREDICT_INTERVAL_SECONDS:
        return cached
    try:
        with runtime["lock"]:
            trim_region_records(runtime, now)
        payload = build_region_payload(runtime)
        runtime["cached_payload"] = payload
        runtime["last_predict_at"] = now
        return payload
    except Exception as exc:
        print(f"[WARN] Region prediction failed: {exc}")
        payload = runtime.get("last_payload") or {
            "direction": "中间",
            "region": "center",
            "region_label": "中间",
            "region_raw": "",
            "region_confidence": None,
            "region_margin": None,
            "region_corrected": False,
            "region_valid_samples": {},
        }
        payload = dict(payload)
        payload["region_status"] = "error"
        payload["region_reason"] = str(exc)
        return payload

def build_region_session_calibration(votes_by_direction):
    weighted = defaultdict(lambda: defaultdict(float))
    target_counts = {}
    for direction, samples in (votes_by_direction or {}).items():
        target_region = normalize_region_name(direction)
        if not target_region:
            continue
        target_counts[target_region] = len(samples)
        for sample in samples:
            raw_region = normalize_region_name(sample.get("region"))
            if not raw_region:
                continue
            try:
                confidence = float(sample.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            weight = max(0.1, min(confidence, 1.0))
            weighted[raw_region][target_region] += weight

    corrections = {}
    for raw_region, target_weights in weighted.items():
        ranked = sorted(target_weights.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            continue
        total = sum(target_weights.values())
        best_region, best_weight = ranked[0]
        confidence = best_weight / total if total else 0.0
        second_weight = ranked[1][1] if len(ranked) > 1 else 0.0
        if confidence >= 0.45 and (best_weight - second_weight) >= 0.5:
            corrections[raw_region] = {
                "region": best_region,
                "label": region_label_zh(best_region),
                "confidence": round(confidence, 4),
                "samples": int(sum(1 for samples in votes_by_direction.values() for sample in samples if normalize_region_name(sample.get("region")) == raw_region)),
            }

    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "type": "quick_region_session_correction",
        "samples_per_direction": target_counts,
        "corrections": corrections,
    }

def eye_tracking_loop():
    """眼动仪主循环（完整MediaPipe实现）"""
    global gaze_direction, blink_count, eye_tracking_running, eye_tracking_thread
    
    # 初始化MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    region_runtime_holder = {
        "active": True,
        "runtime": make_region_runtime_placeholder(),
    }
    region_runtime_init_thread = None
    
    # 打开摄像头
    backends = [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation"), (0, "Default")]
    cap = None
    for backend, _ in backends:
        cap = cv2.VideoCapture(0 + backend)
        if cap.isOpened():
            break
        if cap is not None:
            cap.release()
    
    if cap is None or not cap.isOpened():
        print("[ERROR] 无法打开摄像头")
        eye_tracking_running = False
        face_mesh.close()
        socketio.emit('eye_tracking_status', {'status': 'error', 'message': '无法打开摄像头'})
        return

    def init_region_runtime_async():
        runtime = create_region_runtime()
        if region_runtime_holder["active"]:
            region_runtime_holder["runtime"] = runtime
        else:
            stop_region_runtime(runtime)

    region_runtime_init_thread = threading.Thread(target=init_region_runtime_async, name="region-runtime-init", daemon=True)
    region_runtime_init_thread.start()
    
    # 初始化变量
    EAR_THRESHOLD = 0.25
    BLINK_FRAMES_THRESHOLD = 3
    left_ear_history = []
    right_ear_history = []
    left_blink_in_progress = False
    smoother = StrongSmoother(window_size=15, alpha1=0.1, alpha2=0.05)
    
    # 视线稳定度计算相关
    gaze_history = []
    GAZE_HISTORY_SIZE = 20
    blink_times = []
    blink_freq_started_at = time.time()
    last_blink_count_for_freq = blink_count
    
    try:
        while eye_tracking_running:
            success, image = cap.read()
            if not success:
                time.sleep(0.033)
                continue

            image = cv2.flip(image, 1)
            frame_timestamp = time.time()
            region_worker_frame = image.copy()
            submit_region_frame(region_runtime_holder["runtime"], image, frame_timestamp)
            image_shape = image.shape
            
            # 处理图像
            image.flags.writeable = False
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(image_rgb)
            image.flags.writeable = True
            
            current_gaze = "中间"
            current_blinks = blink_count
            left_gaze = np.array([0.0, 0.0])
            right_gaze = np.array([0.0, 0.0])
            region_landmarks = None
            region_eyes_open = False
            region_mediapipe_output = None

            if results.multi_face_landmarks:
                for landmarks in results.multi_face_landmarks:
                    # 处理左眼
                    left_eye_norm, left_eye_pixel, left_outer, left_inner, left_top, left_bottom = get_eye_center(
                        landmarks, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, image_shape)
                    left_iris_norm, left_iris_pixel = get_iris_center(landmarks, LEFT_IRIS, image_shape)
                    
                    # 处理右眼
                    right_eye_norm, right_eye_pixel, right_outer, right_inner, right_top, right_bottom = get_eye_center(
                        landmarks, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, image_shape)
                    right_iris_norm, right_iris_pixel = get_iris_center(landmarks, RIGHT_IRIS, image_shape)
                    
                    if left_iris_norm is None:
                        left_iris_norm = left_eye_norm
                        left_iris_pixel = left_eye_pixel
                    if right_iris_norm is None:
                        right_iris_norm = right_eye_norm
                        right_iris_pixel = right_eye_pixel
                    
                    # 计算视线方向
                    left_gaze = calculate_gaze_direction(left_iris_norm, left_eye_norm)
                    right_gaze = calculate_gaze_direction(right_iris_norm, right_eye_norm)
                    left_gaze, right_gaze = smoother.smooth(left_gaze, right_gaze)
                    
                    # 可视化左眼区域
                    cv2.circle(image, left_outer, 3, (0, 255, 0), -1)
                    cv2.circle(image, left_inner, 3, (0, 255, 0), -1)
                    cv2.circle(image, left_top, 3, (0, 255, 0), -1)
                    cv2.circle(image, left_bottom, 3, (0, 255, 0), -1)
                    cv2.circle(image, left_eye_pixel, 4, (255, 0, 0), -1)
                    cv2.circle(image, left_iris_pixel, 6, (0, 0, 255), -1)
                    
                    # 绘制左眼视线箭头
                    left_gaze_end = (left_iris_pixel[0] + int(left_gaze[0] * 50), 
                                     left_iris_pixel[1] + int(left_gaze[1] * 50))
                    cv2.arrowedLine(image, left_iris_pixel, left_gaze_end, (0, 255, 255), 2, tipLength=0.3)
                    
                    # 可视化右眼区域
                    cv2.circle(image, right_outer, 3, (0, 255, 0), -1)
                    cv2.circle(image, right_inner, 3, (0, 255, 0), -1)
                    cv2.circle(image, right_top, 3, (0, 255, 0), -1)
                    cv2.circle(image, right_bottom, 3, (0, 255, 0), -1)
                    cv2.circle(image, right_eye_pixel, 4, (255, 0, 0), -1)
                    cv2.circle(image, right_iris_pixel, 6, (0, 0, 255), -1)
                    
                    # 绘制右眼视线箭头
                    right_gaze_end = (right_iris_pixel[0] + int(right_gaze[0] * 50), 
                                      right_iris_pixel[1] + int(right_gaze[1] * 50))
                    cv2.arrowedLine(image, right_iris_pixel, right_gaze_end, (0, 255, 255), 2, tipLength=0.3)
                    
                    # 显示视线方向信息（左上角红色字）
                    gaze_info = f"Left: ({left_gaze[0]*1000:+.1f}, {left_gaze[1]*1000:+.1f}) | Right: ({right_gaze[0]*1000:+.1f}, {right_gaze[1]*1000:+.1f})"
                    cv2.putText(image, gaze_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    
                    # 计算注视方向（用于统计显示）
                    eyelid_v = compute_eyelid_vertical_score(landmarks, image_shape)
                    current_gaze = classify_gaze_with_calibration(
                        left_gaze * 1000, right_gaze * 1000,
                        landmarks=landmarks, image_shape=image_shape
                    )
                    
                    # 眨眼检测
                    left_ear = calculate_eye_aspect_ratio(landmarks, LEFT_EYE_OUTLINE, image_shape)
                    right_ear = calculate_eye_aspect_ratio(landmarks, RIGHT_EYE_OUTLINE, image_shape)
                    
                    left_ear_history.append(left_ear)
                    right_ear_history.append(right_ear)
                    if len(left_ear_history) > BLINK_FRAMES_THRESHOLD:
                        left_ear_history.pop(0)
                        right_ear_history.pop(0)
                    
                    left_eye_closed = (left_ear < EAR_THRESHOLD)
                    right_eye_closed = (right_ear < EAR_THRESHOLD)
                    both_eyes_closed = left_eye_closed and right_eye_closed
                    region_landmarks = landmarks
                    region_eyes_open = not both_eyes_closed

                    if both_eyes_closed and not left_blink_in_progress:
                        left_blink_in_progress = True
                    elif not both_eyes_closed and left_blink_in_progress:
                        blink_count += 1
                        left_blink_in_progress = False
                        current_blinks = blink_count

            if region_landmarks is not None:
                region_mediapipe_output = add_region_mediapipe_feature(
                    region_runtime_holder["runtime"],
                    region_landmarks,
                    int(region_runtime_holder["runtime"].get("frame_id", 0)),
                    frame_timestamp,
                    eyes_open=region_eyes_open,
                )
                submit_region_worker_frame(
                    region_runtime_holder["runtime"],
                    region_worker_frame,
                    frame_timestamp,
                    region_mediapipe_output,
                )
            region_payload = update_region_runtime(region_runtime_holder["runtime"])

            if region_payload.get('region_status') == 'ok' or region_payload.get('region_from_last'):
                current_gaze = region_payload.get('direction') or current_gaze
            if region_payload.get('region_status') != 'no_mapper':
                region_text = current_gaze
                if region_payload.get('region_confidence') is not None:
                    region_text += f" {region_payload.get('region_confidence'):.2f}"
                if region_payload.get('region_corrected'):
                    region_text += " calibrated"
                cv2.putText(image, f"Region: {region_text}", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            
            # 显示眨眼状态（左下角）
            if 'left_eye_closed' in locals():
                left_status_text = "CLOSED" if left_eye_closed else "OPEN"
                right_status_text = "CLOSED" if right_eye_closed else "OPEN"
                left_color = (0, 0, 255) if left_eye_closed else (0, 255, 0)
                right_color = (0, 0, 255) if right_eye_closed else (0, 255, 0)
                
                cv2.putText(image, f"Left Eye: {left_status_text}", (10, image_shape[0]-60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, left_color, 2)
                cv2.putText(image, f"Right Eye: {right_status_text}", (10, image_shape[0]-40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, right_color, 2)
                cv2.putText(image, f"Blinks: {current_blinks}", (10, image_shape[0]-20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
            # 获取眼睛状态
            left_status = "CLOSED" if 'left_eye_closed' in locals() and left_eye_closed else "OPEN"
            right_status = "CLOSED" if 'right_eye_closed' in locals() and right_eye_closed else "OPEN"
            
            # 计算平均视线坐标（用于校准）
            normalized_gaze_x = (left_gaze[0] + right_gaze[0]) / 2
            normalized_gaze_y = (left_gaze[1] + right_gaze[1]) / 2
            # Keep the legacy 0..1000 payload coordinates for compatibility,
            # but compute scene stability in the normalized coordinate space
            # used by the public-data training pipeline.
            avg_gaze_x = normalized_gaze_x * 1000
            avg_gaze_y = normalized_gaze_y * 1000
            
            # 计算视线稳定度
            gaze_history.append((normalized_gaze_x, normalized_gaze_y))
            if len(gaze_history) > GAZE_HISTORY_SIZE:
                gaze_history.pop(0)
            
            stability = 0.7  # 默认稳定度
            if len(gaze_history) >= 10:
                gaze_array = np.array(gaze_history)
                # 计算平均位置
                mean_pos = np.mean(gaze_array, axis=0)
                # 计算每个点到中心点的距离
                distances = np.sqrt(np.sum((gaze_array - mean_pos)**2, axis=1))
                # 计算平均距离
                avg_distance = np.mean(distances)
                # 根据平均距离计算稳定度（距离越小越稳定）
                # 调整归一化系数，使稳定度能够正常变化
                stability = max(0.2, min(0.98, 1 - avg_distance / 0.5))
            
            # 计算眨眼频率（每分钟眨眼次数）
            current_time = frame_timestamp
            new_blinks = max(0, int(current_blinks - last_blink_count_for_freq))
            if new_blinks:
                blink_times.extend([current_time] * new_blinks)
                last_blink_count_for_freq = current_blinks
            elif current_blinks < last_blink_count_for_freq:
                last_blink_count_for_freq = current_blinks
                blink_times = []
                blink_freq_started_at = current_time

            # 只保留最近30秒的真实眨眼记录
            blink_times = [t for t in blink_times if current_time - t <= 30]
            blink_freq = 0.0
            if len(blink_times) >= 2:
                window_seconds = min(max(current_time - blink_freq_started_at, 1.0), 30.0)
                blink_freq = len(blink_times) / window_seconds * 60.0
            
            # 编码并发送
            _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            eye_payload = {
                'frame': frame_base64,
                'direction': current_gaze,
                'blinks': current_blinks,
                'blink_freq': round(blink_freq, 1),
                'stability': round(stability, 2),
                'left_eye': left_status,
                'right_eye': right_status,
                'gaze_x': avg_gaze_x,
                'gaze_y': avg_gaze_y
            }
            eye_payload.update(region_payload)
            eye_payload['direction'] = current_gaze
            socketio.emit('eye_tracking_data', eye_payload)
            
            time.sleep(0.033)
    
    finally:
        region_runtime_holder["active"] = False
        stop_region_runtime(region_runtime_holder["runtime"])
        if region_runtime_init_thread is not None and region_runtime_init_thread.is_alive():
            region_runtime_init_thread.join(timeout=2)
        cap.release()
        face_mesh.close()
        eye_tracking_running = False
        eye_tracking_thread = None
        socketio.emit('eye_tracking_status', {'status': 'stopped'})


def decode_remote_eye_frame(data):
    raw_frame = (data or {}).get("frame", "")
    if not isinstance(raw_frame, str) or not raw_frame:
        raise ValueError("missing frame")
    if "," in raw_frame:
        raw_frame = raw_frame.split(",", 1)[1]
    try:
        frame_bytes = base64.b64decode(raw_frame, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid frame encoding: {exc}") from exc
    if len(frame_bytes) > REMOTE_EYE_MAX_FRAME_BYTES:
        raise ValueError("frame too large")
    image_array = np.frombuffer(frame_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("frame decode failed")
    return image


def process_remote_eye_frame(state, image):
    with state.lock:
        if not state.eye_active or state.face_mesh is None:
            return None
        face_mesh = state.face_mesh
        runtime = state.region_runtime
        if runtime:
            runtime["session_calibration"] = state.region_session_calibration

    image = cv2.flip(image, 1)
    frame_timestamp = time.time()
    region_worker_frame = image.copy()
    submit_region_frame(runtime, image, frame_timestamp)
    image_shape = image.shape

    image.flags.writeable = False
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)
    image.flags.writeable = True

    current_gaze = "中间"
    current_blinks = state.blink_count
    left_gaze = np.array([0.0, 0.0])
    right_gaze = np.array([0.0, 0.0])
    left_eye_closed = False
    right_eye_closed = False
    region_landmarks = None
    region_eyes_open = False
    region_mediapipe_output = None

    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            left_eye_norm, left_eye_pixel, left_outer, left_inner, left_top, left_bottom = get_eye_center(
                landmarks, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, image_shape)
            left_iris_norm, left_iris_pixel = get_iris_center(landmarks, LEFT_IRIS, image_shape)

            right_eye_norm, right_eye_pixel, right_outer, right_inner, right_top, right_bottom = get_eye_center(
                landmarks, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, image_shape)
            right_iris_norm, right_iris_pixel = get_iris_center(landmarks, RIGHT_IRIS, image_shape)

            if left_iris_norm is None:
                left_iris_norm = left_eye_norm
                left_iris_pixel = left_eye_pixel
            if right_iris_norm is None:
                right_iris_norm = right_eye_norm
                right_iris_pixel = right_eye_pixel

            left_gaze = calculate_gaze_direction(left_iris_norm, left_eye_norm)
            right_gaze = calculate_gaze_direction(right_iris_norm, right_eye_norm)
            left_gaze, right_gaze = state.smoother.smooth(left_gaze, right_gaze)

            cv2.circle(image, left_outer, 3, (0, 255, 0), -1)
            cv2.circle(image, left_inner, 3, (0, 255, 0), -1)
            cv2.circle(image, left_top, 3, (0, 255, 0), -1)
            cv2.circle(image, left_bottom, 3, (0, 255, 0), -1)
            cv2.circle(image, left_eye_pixel, 4, (255, 0, 0), -1)
            cv2.circle(image, left_iris_pixel, 6, (0, 0, 255), -1)
            left_gaze_end = (left_iris_pixel[0] + int(left_gaze[0] * 50),
                             left_iris_pixel[1] + int(left_gaze[1] * 50))
            cv2.arrowedLine(image, left_iris_pixel, left_gaze_end, (0, 255, 255), 2, tipLength=0.3)

            cv2.circle(image, right_outer, 3, (0, 255, 0), -1)
            cv2.circle(image, right_inner, 3, (0, 255, 0), -1)
            cv2.circle(image, right_top, 3, (0, 255, 0), -1)
            cv2.circle(image, right_bottom, 3, (0, 255, 0), -1)
            cv2.circle(image, right_eye_pixel, 4, (255, 0, 0), -1)
            cv2.circle(image, right_iris_pixel, 6, (0, 0, 255), -1)
            right_gaze_end = (right_iris_pixel[0] + int(right_gaze[0] * 50),
                              right_iris_pixel[1] + int(right_gaze[1] * 50))
            cv2.arrowedLine(image, right_iris_pixel, right_gaze_end, (0, 255, 255), 2, tipLength=0.3)

            gaze_info = f"Left: ({left_gaze[0]*1000:+.1f}, {left_gaze[1]*1000:+.1f}) | Right: ({right_gaze[0]*1000:+.1f}, {right_gaze[1]*1000:+.1f})"
            cv2.putText(image, gaze_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            current_gaze = classify_gaze_with_calibration(
                left_gaze * 1000,
                right_gaze * 1000,
                landmarks=landmarks,
                image_shape=image_shape,
                thresholds=state.calibration_thresholds,
                points=state.calibration_points,
                use_global=False,
            )

            left_ear = calculate_eye_aspect_ratio(landmarks, LEFT_EYE_OUTLINE, image_shape)
            right_ear = calculate_eye_aspect_ratio(landmarks, RIGHT_EYE_OUTLINE, image_shape)

            state.left_ear_history.append(left_ear)
            state.right_ear_history.append(right_ear)
            if len(state.left_ear_history) > 3:
                state.left_ear_history.pop(0)
                state.right_ear_history.pop(0)

            left_eye_closed = left_ear < 0.25
            right_eye_closed = right_ear < 0.25
            both_eyes_closed = left_eye_closed and right_eye_closed
            region_landmarks = landmarks
            region_eyes_open = not both_eyes_closed

            if both_eyes_closed and not state.left_blink_in_progress:
                state.left_blink_in_progress = True
            elif not both_eyes_closed and state.left_blink_in_progress:
                state.blink_count += 1
                state.left_blink_in_progress = False
                current_blinks = state.blink_count
            break

    if region_landmarks is not None:
        region_mediapipe_output = add_region_mediapipe_feature(
            runtime,
            region_landmarks,
            int(runtime.get("frame_id", 0)) if runtime else 0,
            frame_timestamp,
            eyes_open=region_eyes_open,
        )
        submit_region_worker_frame(runtime, region_worker_frame, frame_timestamp, region_mediapipe_output)
    region_payload = update_region_runtime(runtime)

    if region_payload.get("region_status") == "ok" or region_payload.get("region_from_last"):
        current_gaze = region_payload.get("direction") or current_gaze
    if region_payload.get("region_status") != "no_mapper":
        region_text = current_gaze
        if region_payload.get("region_confidence") is not None:
            region_text += f" {region_payload.get('region_confidence'):.2f}"
        if region_payload.get("region_corrected"):
            region_text += " calibrated"
        cv2.putText(image, f"Region: {region_text}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    left_status = "CLOSED" if left_eye_closed else "OPEN"
    right_status = "CLOSED" if right_eye_closed else "OPEN"
    left_color = (0, 0, 255) if left_eye_closed else (0, 255, 0)
    right_color = (0, 0, 255) if right_eye_closed else (0, 255, 0)
    cv2.putText(image, f"Left Eye: {left_status}", (10, image_shape[0] - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, left_color, 2)
    cv2.putText(image, f"Right Eye: {right_status}", (10, image_shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, right_color, 2)
    cv2.putText(image, f"Blinks: {current_blinks}", (10, image_shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

    normalized_gaze_x = (left_gaze[0] + right_gaze[0]) / 2
    normalized_gaze_y = (left_gaze[1] + right_gaze[1]) / 2
    avg_gaze_x = normalized_gaze_x * 1000
    avg_gaze_y = normalized_gaze_y * 1000

    state.gaze_history.append((normalized_gaze_x, normalized_gaze_y))
    if len(state.gaze_history) > 20:
        state.gaze_history.pop(0)

    stability = 0.7
    if len(state.gaze_history) >= 10:
        gaze_array = np.array(state.gaze_history)
        mean_pos = np.mean(gaze_array, axis=0)
        distances = np.sqrt(np.sum((gaze_array - mean_pos) ** 2, axis=1))
        avg_distance = np.mean(distances)
        stability = max(0.2, min(0.98, 1 - avg_distance / 0.5))

    current_time = frame_timestamp
    new_blinks = max(0, int(current_blinks - state.last_blink_count_for_freq))
    if new_blinks:
        state.blink_times.extend([current_time] * new_blinks)
        state.last_blink_count_for_freq = current_blinks
    elif current_blinks < state.last_blink_count_for_freq:
        state.last_blink_count_for_freq = current_blinks
        state.blink_times = []
        state.blink_freq_started_at = current_time

    state.blink_times = [t for t in state.blink_times if current_time - t <= 30]
    blink_freq = 0.0
    if len(state.blink_times) >= 2:
        window_seconds = min(max(current_time - state.blink_freq_started_at, 1.0), 30.0)
        blink_freq = len(state.blink_times) / window_seconds * 60.0

    _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    frame_base64 = base64.b64encode(buffer).decode("utf-8")
    eye_payload = {
        "frame": frame_base64,
        "direction": current_gaze,
        "blinks": current_blinks,
        "blink_freq": round(blink_freq, 1),
        "stability": round(stability, 2),
        "left_eye": left_status,
        "right_eye": right_status,
        "gaze_x": avg_gaze_x,
        "gaze_y": avg_gaze_y,
        "face_detected": bool(results.multi_face_landmarks),
        "capture_mode": "browser",
    }
    eye_payload.update(region_payload)
    eye_payload["direction"] = current_gaze
    return eye_payload


@socketio.on('start_eye_tracking')
def handle_start_eye_tracking(config=None):
    global eye_tracking_running, eye_tracking_thread, gaze_direction, blink_count

    if eye_tracking_thread is not None and not eye_tracking_thread.is_alive():
        eye_tracking_thread = None
        eye_tracking_running = False

    if not eye_tracking_running:
        gaze_direction = "中间"
        blink_count = 0
        eye_tracking_running = True
        eye_tracking_thread = threading.Thread(
            target=eye_tracking_loop,
            name="eye-tracking",
            daemon=True,
        )
        eye_tracking_thread.start()

    emit('eye_tracking_status', {
        'status': 'started' if eye_tracking_running else 'stopped',
        'capture_mode': 'backend',
    })

@socketio.on('stop_eye_tracking')
def handle_stop_eye_tracking():
    global eye_tracking_running, eye_tracking_thread, gaze_direction, blink_count

    state = get_client_state()
    state.stop_eye()
    eye_tracking_running = False
    thread = eye_tracking_thread
    if thread:
        thread.join(timeout=2)
        if not thread.is_alive() and eye_tracking_thread is thread:
            eye_tracking_thread = None
    gaze_direction = "中间"
    blink_count = 0
    emit('eye_tracking_status', {'status': 'stopped', 'capture_mode': 'backend'})

@socketio.on('check_eye_tracking_status')
def handle_check_eye_tracking_status():
    global eye_tracking_running, eye_tracking_thread

    if eye_tracking_thread is not None and not eye_tracking_thread.is_alive():
        eye_tracking_running = False
        eye_tracking_thread = None
    emit('eye_tracking_status', {
        'status': 'started' if eye_tracking_running else 'stopped',
        'capture_mode': 'backend',
    })


@socketio.on('eye_frame')
def handle_eye_frame(data):
    state = get_client_state()
    now = time.time()
    if not state.eye_active:
        return {"accepted": False, "reason": "eye_tracking_not_started"}
    if now - state.last_eye_frame_at < REMOTE_EYE_MIN_INTERVAL_SECONDS:
        return {"accepted": False, "reason": "rate_limited"}
    if not state.eye_frame_lock.acquire(blocking=False):
        return {"accepted": False, "reason": "busy"}
    try:
        state.last_eye_frame_at = now
        image = decode_remote_eye_frame(data)
        payload = process_remote_eye_frame(state, image)
        if payload:
            state.browser_eye_frames += 1
            if state.browser_eye_frames == 1 or state.browser_eye_frames % 50 == 0:
                print(
                    f"[INFO] Browser eye frames: sid={state.sid}, "
                    f"processed={state.browser_eye_frames}"
                )
            socketio.emit('eye_tracking_data', payload, to=state.sid)
        return {"accepted": bool(payload)}
    except Exception as exc:
        socketio.emit('eye_tracking_status', {'status': 'error', 'message': str(exc)}, to=state.sid)
        return {"accepted": False, "reason": "processing_error"}
    finally:
        state.eye_frame_lock.release()

# 校准相关函数
def summarize_calibration_samples(samples):
    """用中位数汇总校准样本，降低眨眼和关键点抖动的影响。"""
    x_values = np.array(samples.get('x', []), dtype=float)
    y_values = np.array(samples.get('y', []), dtype=float)
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[valid]
    y_values = y_values[valid]
    if len(x_values) == 0:
        return 0.0, 0.0
    return float(np.median(x_values)), float(np.median(y_values))

def load_calibration():
    """加载校准数据"""
    global calibration_thresholds, calibration_points, region_session_calibration
    if CALIBRATION_FILE.exists():
        try:
            with open(CALIBRATION_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                calibration_thresholds = data.get('thresholds')
                calibration_points = data.get('calibration_data')
                region_session_calibration = data.get('region_session_calibration')
                return data
        except Exception as e:
            print(f"加载校准文件失败: {e}")
    return None

def save_calibration(calib_data, thresholds, region_calibration=None):
    """保存校准数据"""
    global calibration_thresholds, calibration_points, region_session_calibration
    CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "calibration_data": calib_data,
        "thresholds": thresholds,
    }
    if region_calibration is not None:
        output["region_session_calibration"] = region_calibration
    with open(CALIBRATION_FILE, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    calibration_thresholds = thresholds
    calibration_points = calib_data
    region_session_calibration = region_calibration

def classify_gaze_with_calibration(
    left_gaze,
    right_gaze,
    landmarks=None,
    image_shape=None,
    thresholds=None,
    points=None,
    use_global=True,
):
    """使用校准数据分类注视方向"""
    avg_x = (left_gaze[0] + right_gaze[0]) / 2
    avg_y = (left_gaze[1] + right_gaze[1]) / 2
    active_points = calibration_points if use_global else points
    active_thresholds = calibration_thresholds if use_global else thresholds
    
    if active_points:
        nearest_direction = None
        nearest_distance = None
        for direction, point in active_points.items():
            if not isinstance(point, dict) or 'x' not in point or 'y' not in point:
                continue
            distance = (avg_x - point['x']) ** 2 + (avg_y - point['y']) ** 2
            if nearest_distance is None or distance < nearest_distance:
                nearest_distance = distance
                nearest_direction = direction
        if nearest_direction:
            return nearest_direction

    if active_thresholds is None:
        return classify_gaze_direction(left_gaze, right_gaze, landmarks, image_shape)
    
    t = active_thresholds
    
    if avg_x < t['left_x']:
        h_dir = "LEFT"
    elif avg_x > t['right_x']:
        h_dir = "RIGHT"
    else:
        h_dir = "CENTER"
    
    if avg_y < t['up_y']:
        v_dir = "UP"
    elif avg_y > t['down_y']:
        v_dir = "DOWN"
    else:
        v_dir = "CENTER"
    
    direction_map = {
        ("UP", "LEFT"): "左上",
        ("UP", "CENTER"): "正上",
        ("UP", "RIGHT"): "右上",
        ("CENTER", "LEFT"): "正左",
        ("CENTER", "CENTER"): "中间",
        ("CENTER", "RIGHT"): "正右",
        ("DOWN", "LEFT"): "左下",
        ("DOWN", "CENTER"): "正下",
        ("DOWN", "RIGHT"): "右下"
    }
    
    return direction_map[(v_dir, h_dir)]

@socketio.on('start_calibration')
def handle_start_calibration():
    state = get_client_state()

    if state.calibration_running:
        emit('calibration_status', {'status': 'error', 'message': '校准已在进行中'})
        return

    state.calibration_running = True
    state.calibration_data = {}
    state.calibration_region_votes = {}
    state.calibration_current_direction = CALIBRATION_DIRECTIONS[0]
    state.calibration_samples_collected = 0

    emit('calibration_status', {
        'status': 'started',
        'direction': state.calibration_current_direction,
        'progress': 0,
        'samples_collected': 0,
        'target_index': 1,
        'target_count': len(CALIBRATION_DIRECTIONS),
        'total_samples': CALIBRATION_SAMPLES
    })

@socketio.on('collect_calibration_sample')
def handle_collect_calibration_sample(data):
    state = get_client_state()

    if not state.calibration_running:
        return
    
    if data.get('left_eye') == 'CLOSED' or data.get('right_eye') == 'CLOSED':
        return

    try:
        x = float(data.get('x', 0))
        y = float(data.get('y', 0))
    except (TypeError, ValueError):
        return

    if not np.isfinite(x) or not np.isfinite(y):
        return

    current_direction_value = state.calibration_current_direction
    if current_direction_value not in state.calibration_data:
        state.calibration_data[current_direction_value] = {'x': [], 'y': []}

    state.calibration_data[current_direction_value]['x'].append(x)
    state.calibration_data[current_direction_value]['y'].append(y)
    raw_region = normalize_region_name(data.get('region_raw') or data.get('region'))
    if raw_region:
        try:
            confidence = float(data.get('region_confidence', 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        try:
            margin = float(data.get('region_margin', 0.0))
        except (TypeError, ValueError):
            margin = 0.0
        state.calibration_region_votes.setdefault(current_direction_value, []).append({
            "region": raw_region,
            "confidence": confidence,
            "margin": margin,
        })
    state.calibration_samples_collected += 1

    progress = int((state.calibration_samples_collected / CALIBRATION_SAMPLES) * 100)

    if state.calibration_samples_collected >= CALIBRATION_SAMPLES:
        # 当前方向采集完成
        avg_x, avg_y = summarize_calibration_samples(state.calibration_data[current_direction_value])
        state.calibration_data[current_direction_value] = {'x': float(avg_x), 'y': float(avg_y)}

        # 定义校准顺序
        current_idx = CALIBRATION_DIRECTIONS.index(current_direction_value)

        if current_idx < len(CALIBRATION_DIRECTIONS) - 1:
            # 继续下一个方向
            state.calibration_current_direction = CALIBRATION_DIRECTIONS[current_idx + 1]
            state.calibration_samples_collected = 0
            emit('calibration_status', {
                'status': 'direction_changed',
                'direction': state.calibration_current_direction,
                'progress': 0,
                'samples_collected': 0,
                'target_index': current_idx + 2,
                'target_count': len(CALIBRATION_DIRECTIONS),
                'total_samples': CALIBRATION_SAMPLES
            })
        else:
            # 所有方向采集完成，计算阈值
            c = state.calibration_data

            # 推算其他方向
            if "左上" not in state.calibration_data:
                state.calibration_data["左上"] = {
                    "x": (c["左"]["x"] + c["上"]["x"]) / 2,
                    "y": (c["左"]["y"] + c["上"]["y"]) / 2
                }
            if "右上" not in state.calibration_data:
                state.calibration_data["右上"] = {
                    "x": (c["右"]["x"] + c["上"]["x"]) / 2,
                    "y": (c["右"]["y"] + c["上"]["y"]) / 2
                }
            if "左下" not in state.calibration_data:
                state.calibration_data["左下"] = {
                    "x": (c["左"]["x"] + c["下"]["x"]) / 2,
                    "y": (c["左"]["y"] + c["下"]["y"]) / 2
                }
            if "右下" not in state.calibration_data:
                state.calibration_data["右下"] = {
                    "x": (c["右"]["x"] + c["下"]["x"]) / 2,
                    "y": (c["右"]["y"] + c["下"]["y"]) / 2
                }

            # 计算阈值
            center = state.calibration_data["中间"]
            thresholds = {
                "left_x": (center["x"] + c["左"]["x"]) / 2,
                "right_x": (center["x"] + c["右"]["x"]) / 2,
                "up_y": (center["y"] + c["上"]["y"]) / 2,
                "down_y": (center["y"] + c["下"]["y"]) / 2
            }

            # 保存校准数据，并生成新九宫格模型的轻量会话校正层
            region_calibration = build_region_session_calibration(state.calibration_region_votes)
            save_session_calibration(state, state.calibration_data, thresholds, region_calibration)

            state.calibration_running = False

            emit('calibration_status', {
                'status': 'completed',
                'calibration_data': state.calibration_data,
                'thresholds': thresholds,
                'region_session_calibration': region_calibration
            })
    else:
        emit('calibration_status', {
            'status': 'collecting',
            'direction': state.calibration_current_direction,
            'progress': progress,
            'samples_collected': state.calibration_samples_collected,
            'target_index': CALIBRATION_DIRECTIONS.index(state.calibration_current_direction) + 1,
            'target_count': len(CALIBRATION_DIRECTIONS),
            'total_samples': CALIBRATION_SAMPLES
        })

@socketio.on('stop_calibration')
def handle_stop_calibration():
    state = get_client_state()
    state.calibration_running = False
    emit('calibration_status', {'status': 'stopped'})

@socketio.on('load_calibration')
def handle_load_calibration():
    state = get_client_state()
    data = load_session_calibration(state)
    if data:
        emit('calibration_loaded', data)
    else:
        emit('calibration_loaded', {'error': '未找到校准文件'})

load_calibration()


@socketio.on('sensor_sample')
def handle_sensor_sample(data):
    state = get_client_state()
    payload = data if isinstance(data, dict) else {}
    features = payload.get("features") if isinstance(payload.get("features"), dict) else {}
    raw = payload.get("raw") if isinstance(payload.get("raw"), dict) else {}
    state.latest_wrist_payload = raw or payload
    state.latest_wrist_features = features
    state.latest_wrist_features_at = time.time()
    emit('sensor_status', {
        'status': 'ok',
        'sensor': payload.get('sensor', 'wristband'),
        'source': payload.get('source', 'browser_serial'),
        'features_age_seconds': 0,
    })


@socketio.on('eeg_feature_sample')
def handle_eeg_feature_sample(data):
    state = get_client_state()
    payload = data if isinstance(data, dict) else {}
    if EEG_BRIDGE_TOKEN and payload.get("token") != EEG_BRIDGE_TOKEN:
        emit('sensor_status', {'status': 'error', 'sensor': 'eeg', 'message': 'invalid bridge token'})
        return
    raw_features = payload.get("features") if isinstance(payload.get("features"), dict) else payload
    features = {}
    for key, value in raw_features.items():
        if key == "token":
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric_value):
            features[key] = numeric_value
    if not features:
        emit('sensor_status', {'status': 'error', 'sensor': 'eeg', 'message': 'no numeric EEG features'})
        return
    features.setdefault("eeg_valid", 1.0)
    features.setdefault("eeg_quality_good", 1.0)
    features.setdefault("eeg_quality_score", 1.0)
    state.latest_eeg_features = features
    state.latest_eeg_features_at = time.time()
    emit('sensor_status', {'status': 'ok', 'sensor': 'eeg', 'source': 'local_bridge'})


@socketio.on('browser_device_lifecycle')
def handle_browser_device_lifecycle(data):
    payload = data if isinstance(data, dict) else {}
    sensor = str(payload.get('sensor', ''))[:24]
    event = str(payload.get('event', ''))[:40]
    details = payload.get('details') if isinstance(payload.get('details'), dict) else {}
    safe_details = {
        str(key)[:40]: value
        for key, value in list(details.items())[:8]
        if isinstance(value, (str, int, float, bool)) or value is None
    }
    print(
        f"[INFO] Browser device lifecycle: sid={request.sid}, "
        f"sensor={sensor}, event={event}, details={safe_details}"
    )


@socketio.on('eeg_browser_samples')
def handle_eeg_browser_samples(data):
    state = get_client_state()
    payload = data if isinstance(data, dict) else {}
    channels = payload.get("channels")
    if not isinstance(channels, list) or len(channels) < 4:
        emit('sensor_status', {'status': 'error', 'sensor': 'eeg', 'message': 'missing EEG channels'})
        return

    clean_channels = []
    min_len = None
    for channel in channels[:4]:
        if not isinstance(channel, list):
            emit('sensor_status', {'status': 'error', 'sensor': 'eeg', 'message': 'invalid EEG channel'})
            return
        values = []
        for value in channel:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(numeric_value):
                values.append(numeric_value)
        clean_channels.append(values)
        min_len = len(values) if min_len is None else min(min_len, len(values))

    if min_len is None or min_len < 8:
        emit('sensor_status', {'status': 'error', 'sensor': 'eeg', 'message': 'not enough EEG samples'})
        return

    clean_channels = [values[-min_len:] for values in clean_channels]
    state.browser_eeg_batches += 1
    state.browser_eeg_samples += int(min_len)
    if state.browser_eeg_batches == 1 or state.browser_eeg_batches % 20 == 0:
        print(
            f"[INFO] Browser EEG samples: sid={state.sid}, "
            f"batches={state.browser_eeg_batches}, samples={state.browser_eeg_samples}, "
            f"source={payload.get('source', 'browser_bluetooth')}"
        )
    try:
        sampling_rate = float(payload.get("sampling_rate", 200))
    except (TypeError, ValueError):
        sampling_rate = 200.0
    sampling_rate = sampling_rate if np.isfinite(sampling_rate) and sampling_rate > 0 else 200.0

    eeg_data = {
        f"ch{idx + 1}": [float(value) for value in clean_channels[idx]]
        for idx in range(4)
    }
    socketio.emit('eeg_data', eeg_data, to=state.sid)

    feature_window = np.asarray(clean_channels, dtype=np.float64)
    try:
        features = compute_eeg_band_features(feature_window, sampling_rate, [0, 1, 2, 3])
    except Exception as exc:
        print(f"[WARN] Browser EEG feature update failed: {exc}")
        emit('sensor_status', {
            'status': 'error',
            'sensor': 'eeg',
            'source': payload.get('source', 'browser_bluetooth'),
            'message': 'EEG feature extraction failed',
            'samples': int(min_len),
        })
        return
    if features:
        add_eeg_domain_features(features)
        state.latest_eeg_features = features
        state.latest_eeg_features_at = time.time()
        emit('eeg_visual_features', build_eeg_visual_features(features))
        emit('sensor_status', {
            'status': 'ok',
            'sensor': 'eeg',
            'source': payload.get('source', 'browser_bluetooth'),
            'samples': int(min_len),
            'firmware': payload.get('firmware', ''),
        })
    else:
        emit('sensor_status', {
            'status': 'waiting',
            'sensor': 'eeg',
            'source': payload.get('source', 'browser_bluetooth'),
            'message': 'collecting EEG feature window',
            'samples': int(min_len),
        })


@socketio.on('check_attention_model')
def handle_check_model():
    """Legacy model-status event retained for one delivery cycle."""
    classroom = scene_registry.get("smart_classroom")
    emit('attention_model_status', {
        'loaded': bool(classroom and classroom.available),
        'model_dir': str(SCENE_MODEL_DIR / "smart_classroom" / "current"),
        'feature_count': len(attention_analysis.feature_names or []),
        'deprecated': True,
    })


def build_scene_inputs(state, data):
    payload = data if isinstance(data, dict) else {}
    eye_data = payload.get('eye') if isinstance(payload.get('eye'), dict) else {}
    wrist_data = payload.get('gsr') if isinstance(payload.get('gsr'), dict) else {}
    eeg_data = get_latest_eeg_features(state=state)
    if state.latest_wrist_features:
        merged_wrist_data = dict(state.latest_wrist_features)
        merged_wrist_data['wrist_last_age_seconds'] = max(0.0, time.time() - state.latest_wrist_features_at)
        merged_wrist_data.update(wrist_data)
        wrist_data = merged_wrist_data
    features = calculate_features(eye_data, wrist_data, eeg_data)
    return eye_data, wrist_data, features


@socketio.on('get_scene_catalog')
def handle_get_scene_catalog():
    emit('scene_catalog', scene_registry.catalog())


@socketio.on('select_scene')
def handle_select_scene(data):
    state = get_client_state()
    payload = data if isinstance(data, dict) else {}
    scene_id = str(payload.get('scene_id') or '').strip()
    scene = scene_registry.get(scene_id)
    if scene is None:
        emit('scene_selected', {'ok': False, 'scene_id': scene_id, 'message': '未知场景'})
        return
    state.scene_runtime.select(scene_id)
    emit('scene_selected', {
        'ok': True,
        'scene_id': scene_id,
        'available': scene.available,
        'version': scene.version,
    })


@socketio.on('analyze_scene')
def handle_analyze_scene(data):
    state = get_client_state()
    payload = data if isinstance(data, dict) else {}
    requested_scene_id = str(payload.get('scene_id') or state.scene_runtime.selected_scene_id)
    if scene_registry.get(requested_scene_id) is not None:
        state.scene_runtime.select(requested_scene_id)
    eye_data, _, features = build_scene_inputs(state, payload)
    result = analyze_scene(
        scene_registry,
        state.scene_runtime,
        requested_scene_id,
        features,
        eye_data,
    )
    emit('scene_result', result)


@socketio.on('analyze_attention')
def handle_analyze_attention(data):
    """Compatibility adapter: old attention requests map to smart classroom."""
    state = get_client_state()
    eye_data, _, features = build_scene_inputs(state, data)
    scene_result = analyze_scene(
        scene_registry,
        state.scene_runtime,
        "smart_classroom",
        features,
        eye_data,
    )
    result = {
        **scene_result,
        'analysis_mode': 'scene_model',
        'eeg_used': scene_result.get('model_variant') == 'legacy_eeg',
        'eeg_valid': bool(scene_result.get('modalities', {}).get('eeg', {}).get('available')),
        'eeg_quality_score': scene_result.get('modalities', {}).get('eeg', {}).get('quality', 0.0),
        'fallback_reason': '' if scene_result.get('status') == 'ready' else scene_result.get('status', ''),
    }
    emit('attention_result', result)

# 启动时加载模型
load_attention_model()

@app.route('/')
def index():
    return render_template(
        'index.html',
        backend_device_enabled=BACKEND_DEVICE_ENABLED,
        remote_eye_max_fps=REMOTE_EYE_MAX_FPS,
    )


def truthy_request_arg(value):
    return str(value or "").strip().lower() in {"1", "true", "yes", "on", "strict"}


def build_model_health():
    core_models = {
        "scene_driving_manifest": SCENE_MODEL_DIR / "driving_simulation" / "current" / "manifest.json",
        "scene_classroom_manifest": SCENE_MODEL_DIR / "smart_classroom" / "current" / "manifest.json",
        "scene_office_manifest": SCENE_MODEL_DIR / "office_state" / "current" / "manifest.json",
        "scene_recovery_manifest": SCENE_MODEL_DIR / "rest_recovery" / "current" / "manifest.json",
    }
    optional_models = {
        "gaze_l2cs_weights": PROJECT_ROOT / "models" / "gaze" / "L2CSNet_gaze360.pkl",
        "region_realtime_mapper": PROJECT_ROOT / "models" / "gaze_region_pretrain" / "realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1" / "realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1.joblib",
    }
    core_status = {name: path.exists() for name, path in core_models.items()}
    optional_status = {name: path.exists() for name, path in optional_models.items()}
    return {
        "core": core_status,
        "optional": optional_status,
        "missing_core": [name for name, exists in core_status.items() if not exists],
        "missing_optional": [name for name, exists in optional_status.items() if not exists],
        "scene_runtime": scene_registry.health(),
    }


def build_health_payload(strict=False):
    model_status = build_model_health()
    core_ready = all(model_status["core"].values()) and bool(model_status["scene_runtime"]["all_available"])
    optional_ready = all(model_status["optional"].values())
    ok = bool(core_ready and optional_ready) if strict else True
    warnings = []
    if SERVER_SECRET_KEY == "multimodel-dev-secret":
        warnings.append("SERVER_SECRET_KEY uses the development default")
    if SOCKETIO_CORS_ORIGINS == "*":
        warnings.append("SOCKETIO_CORS_ORIGINS allows all origins")
    payload = {
        "ok": ok,
        "status": "ok" if core_ready and optional_ready else "degraded",
        "service": "multimodel",
        "strict": bool(strict),
        "socketio_async_mode": socketio.async_mode,
        "socketio_cors_origins": SOCKETIO_CORS_ORIGINS,
        "backend_device_enabled": BACKEND_DEVICE_ENABLED,
        "remote_eye_max_fps": REMOTE_EYE_MAX_FPS,
        "attention_model_loaded": bool(scene_registry.get("smart_classroom") and scene_registry.get("smart_classroom").available),
        "scene_models_ready": model_status["scene_runtime"]["all_available"],
        "models": model_status,
        "warnings": warnings,
    }
    return payload


@app.route('/healthz')
def healthz():
    strict = truthy_request_arg(request.args.get("strict"))
    payload = build_health_payload(strict=strict)
    return jsonify(payload), 200 if payload["ok"] else 503


@app.route('/readyz')
def readyz():
    payload = build_health_payload(strict=True)
    return jsonify(payload), 200 if payload["ok"] else 503

@app.route('/api/wristband/status')
def wristband_status_api():
    now = time.time()
    payload = wristband_backend.payload(now)
    payload["backend"] = True
    payload["backend_device_enabled"] = BACKEND_DEVICE_ENABLED
    payload["capture_mode"] = "backend_serial" if BACKEND_DEVICE_ENABLED else "browser_serial_primary"
    payload["running"] = is_wristband_backend_alive()
    payload["port"] = DEFAULT_WRISTBAND_SERIAL_PORT
    payload["emit_interval_seconds"] = wristband_backend.emit_interval_seconds
    return jsonify(payload)

if __name__ == '__main__':
    socketio.run(
        app,
        host=SERVER_HOST,
        port=SERVER_PORT,
        debug=False,
        use_reloader=False,
        allow_unsafe_werkzeug=ALLOW_UNSAFE_WERKZEUG,
    )
