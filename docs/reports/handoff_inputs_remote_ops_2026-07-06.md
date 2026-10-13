# Remote Ops Handoff Inputs

Date: 2026-07-06

Use this as source material for the final handoff document.

## Completed Remote Work

- Added production-safe runtime configuration for Flask secret, Socket.IO CORS, secure cookie mode, security headers, and Werkzeug launch behavior.
- Split health checks into `/healthz` for liveness and `/readyz` or `/healthz?strict=1` for strict model readiness.
- Added no-hardware remote health smoke test.
- Added Ganglion/BLED112 reconnect guardrail test and notes to protect previous stabilization work.
- Added deployment preflight script and PowerShell wrapper.
- Added browser-side remote session recording with CSV/JSON export for attention, gaze, wristband, and EEG quality evidence.
- Added remote operations runbook and deployment documentation updates.

## Important Files

- `code/app_with_analysis/deployment_preflight.py`
- `deploy/run_remote_preflight.ps1`
- `code/app_with_analysis/test_deployment_preflight.py`
- `code/app_with_analysis/test_session_record_template.py`
- `code/app_with_analysis/test_remote_health.py`
- `code/app_with_analysis/test_ganglion_reconnect_guardrails.py`
- `docs/remote_operations_runbook.md`
- `docs/deployment_server.md`
- `docs/reports/remote_optimization_guardrails_2026-07-06.md`

## Suggested Acceptance Commands

```powershell
python code\app_with_analysis\deployment_preflight.py --require-full-demo
python code\app_with_analysis\test_deployment_preflight.py
python code\app_with_analysis\test_session_record_template.py
python code\app_with_analysis\test_remote_health.py
python code\app_with_analysis\test_ganglion_reconnect_guardrails.py
python code\app_with_analysis\test_wristband_signal.py
python code\app_with_analysis\test_eeg_quality_scenarios.py --output "$env:TEMP\eeg_quality_scenarios.json"
```

PowerShell wrapper:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\run_remote_preflight.ps1 -RequireFullDemo
```

## Expected Local Warnings

- Windows local environment may warn that `gunicorn` is missing. That is expected when not running the Linux/Docker deployment path.
- Development defaults warn until production sets `SERVER_SECRET_KEY`, `SOCKETIO_CORS_ORIGINS`, and `SESSION_COOKIE_SECURE=1`.

## Visible Demo Feature

Use the "远程会话记录" panel at the bottom of the attention section. During a demo, let it record for several minutes, then export CSV or JSON. The export is local to the browser and can be attached to the handoff as evidence of multimodal operation.

## Risk Boundary

Do not change the Ganglion/BLED112 reconnect flow without hardware regression testing:

- `release_board_safely`
- `init_board`
- `stream_data`
- `stop_stream_if_no_clients`
- Ganglion discovery timeout behavior
- Default serial reset behavior

## Remaining Work For Production

- Set real production values for `SERVER_SECRET_KEY`, `SOCKETIO_CORS_ORIGINS`, and `SESSION_COOKIE_SECURE`.
- Run preflight against the live HTTPS URL with `--health-url`.
- Confirm the public origin has camera, serial, and fullscreen permissions if embedded in another platform.
