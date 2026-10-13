# Remote Operations Runbook

Date: 2026-07-06

This runbook covers remote-only deployment checks. It deliberately avoids the Ganglion/BLED112 reconnect path.

## Day 1 Deliverable: Preflight And Readiness

Run a local preflight from the project root:

```powershell
python code\app_with_analysis\deployment_preflight.py --require-full-demo
```

Or use the wrapper:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\run_remote_preflight.ps1 -RequireFullDemo
```

Expected local Windows result:

- `error=0`
- `warn` may include missing `gunicorn`, because local Windows runs Flask directly while Linux/Docker uses Gunicorn.
- `warn` may include development security settings until production env vars are configured.

For production HTTPS deployment, set:

```powershell
$env:SERVER_SECRET_KEY = "<random-secret>"
$env:SOCKETIO_CORS_ORIGINS = "https://multimodel.<your-domain>"
$env:SESSION_COOKIE_SECURE = "1"
$env:BACKEND_DEVICE_ENABLED = "0"
```

Then run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\run_remote_preflight.ps1 `
  -RequireFullDemo `
  -RequireProductionSecurity `
  -ProductionOrigin "https://multimodel.<your-domain>" `
  -FailOnError
```

After the service is running:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\run_remote_preflight.ps1 `
  -RequireFullDemo `
  -RequireProductionSecurity `
  -ProductionOrigin "https://multimodel.<your-domain>" `
  -HealthUrl "https://multimodel.<your-domain>" `
  -FailOnError
```

## Day 2 Deliverable: No-Hardware Regression Suite

Run these before handing a build to someone else:

```powershell
python code\app_with_analysis\test_deployment_preflight.py
python code\app_with_analysis\test_session_record_template.py
python code\app_with_analysis\test_remote_health.py
python code\app_with_analysis\test_ganglion_reconnect_guardrails.py
python code\app_with_analysis\test_wristband_signal.py
python code\app_with_analysis\test_eeg_quality_scenarios.py --output "$env:TEMP\eeg_quality_scenarios.json"
```

The guardrail test is important: it documents and protects earlier Ganglion/BLED112 reconnect stabilization choices without touching hardware.

## Remote Session Evidence

The attention panel now includes a browser-side remote session recorder. It starts recording attention results as they arrive and keeps the data in the browser only. Use the controls in the "远程会话记录" panel to pause, clear, or export:

- CSV for spreadsheet review.
- JSON for structured handoff or later analysis.

The exported rows include attention level/score/confidence, gaze region, blink/stability metrics, wristband quality fields, EEG fusion quality, fallback reasons, and timestamps.

## Production Health Endpoints

- `/healthz`: process liveness. It should return HTTP 200 even if optional full-demo artifacts are missing.
- `/readyz`: strict readiness. It should return HTTP 200 only when core and full-demo artifacts are present.
- `/healthz?strict=1`: same strict behavior as `/readyz`.

Use `/healthz` in container health checks. Use `/readyz` before demos or handoff.

## Remote Device Model

For remote deployment:

- Browser camera uses `getUserMedia`.
- Wristband uses browser Web Serial by default.
- EEG should use the local bridge if remote OpenBCI is needed.
- Server-side serial/camera access stays disabled with `BACKEND_DEVICE_ENABLED=0`.

## Guarded Area

Do not change these without physical Ganglion/BLED112 hardware regression:

- `release_board_safely`
- `init_board`
- `stream_data`
- `stop_stream_if_no_clients`
- Ganglion discovery timeout behavior
- Default serial reset behavior

Details are in `docs/reports/remote_optimization_guardrails_2026-07-06.md`.
