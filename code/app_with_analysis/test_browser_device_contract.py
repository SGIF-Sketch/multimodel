"""Static guardrails for the zero-install browser device capture path."""

from __future__ import annotations

from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = APP_DIR.parents[1]


def main() -> None:
    template = (APP_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    app_source = (APP_DIR / "app.py").read_text(encoding="utf-8")
    attention_source = (APP_DIR / "attention_analysis.py").read_text(encoding="utf-8")
    compose = (RUNTIME_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    nginx = (RUNTIME_DIR / "deploy" / "nginx" / "multimodel.conf").read_text(encoding="utf-8")

    assert "window.isSecureContext" in template
    assert "navigator.serial.getPorts()" in template
    assert "navigator.serial.requestPort" in template
    assert "navigator.mediaDevices.getUserMedia" in template
    assert "socket.timeout(10000).emit('eye_frame'" in template
    assert "waitForBrowserEegSamples" in template
    assert "requestBrowserEegStartCancel" in template
    assert "multimodel_eeg_needs_bled_reset" in template
    assert "if (browserEeg.stopping) return;" in template
    assert "browserEeg.acceptSamples = false" in template
    assert "const reader = browserEeg.serialPort.readable.getReader()" in template
    assert "if (browserEeg.serialReader === reader)" in template
    assert "reportBrowserDeviceLifecycle('eeg', 'started'" in template
    assert "reportBrowserDeviceLifecycle('eeg', 'stopped'" in template
    assert "服务器连接中断，脑电仍在本机采集并等待自动重连" in template
    assert "if (!socket.connected) return;" in template
    assert "BLED_SCAN_MAX_BROADCASTS" not in template
    assert 'id="macAddress" class="mac-input" value=""' in template
    assert 'id="eegTopomapCanvas"' in template
    assert 'id="eegBandCanvas"' in template
    assert '<div class="device-panel eeg-panel">' in template
    assert '<section class="eeg-raw-panel"' in template
    assert 'id="eegRawTitle">原始通道波形</h3>' in template
    assert '<details class="eeg-raw-panel">' not in template
    assert 'id="wristQualityValue"' in template
    assert 'id="wristSampleRate"' in template
    assert 'id="wristMotionQualityFill"' in template
    assert 'id="wristPacketQualityFill"' in template
    assert 'id="eyeTrackingQuality"' in template
    assert 'id="sceneInferenceModel"' in template
    assert 'function updateWristbandDiagnostic(wristFeatures)' in template
    assert 'function updateEyeTrackingDiagnostic()' in template
    assert 'function renderSceneInference(data = {})' in template
    assert "updateEegChannelVisualsFromBuffers();" in template
    assert "updateEegBandVisuals(data);" in template
    assert "socket.on('eeg_visual_features'" in template
    assert "四通道热力图" in template
    assert "δ / θ / α / β / γ 相对强度" in template
    assert "deriveBandsFromChannels" not in template
    assert 'data-scene-id="driving_simulation"' in template
    assert 'data-scene-id="smart_classroom"' in template
    assert 'data-scene-id="office_state"' in template
    assert 'data-scene-id="rest_recovery"' in template
    assert "socket.emit('analyze_scene'" in template
    assert "socket.on('scene_result'" in template
    assert "const WRIST_BASELINE_WINDOW_MS = 60000;" in template
    assert "baselineWindowSeconds >= WRIST_BASELINE_WINDOW_MS / 1000 - 1" in template
    assert "0.995 * wristbandBaseline" not in template
    assert "公开数据内部验证" in template
    assert "当前场景平均指数" in template
    assert "当前场景高等级占比" in template
    assert "模态状态与相对敏感度" in template
    assert "sceneScoreLabel').textContent = `${scoreLabel} · 模型指数`;" in template
    assert "sceneScore').innerHTML = `${isReady ? Math.round(Number(data.score)) : '--'}<small>指数</small>`;" in template
    assert "analysisModeBtn" not in template
    assert "规则分析" not in template

    assert "bluetooth=(self)" in app_source
    assert "@socketio.on('browser_device_lifecycle')" in app_source
    assert "emit('eeg_visual_features', build_eeg_visual_features(features))" in app_source
    assert "socketio.emit('eeg_visual_features', build_eeg_visual_features(latest_features))" in app_source
    assert 'return {"accepted": bool(payload)}' in app_source
    assert "@socketio.on('get_scene_catalog')" in app_source
    assert "@socketio.on('select_scene')" in app_source
    assert "@socketio.on('analyze_scene')" in app_source
    assert '"eeg_band_relative": eeg_band_relative' in attention_source
    assert 'feature_name = f"eeg_{band_name}_rel_mean"' in attention_source
    assert 'PORT: "8000"' in compose
    assert '- "8000:8000"' in compose
    assert 'BACKEND_DEVICE_ENABLED: "0"' in compose
    assert "Strict-Transport-Security" in nginx
    assert "bluetooth=(self)" in nginx

    print("browser device contract tests passed")


if __name__ == "__main__":
    main()
