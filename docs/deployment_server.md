# Multimodel server deployment

This deployment runs the multimodal feature as an HTTPS web service behind Nginx. In production, user devices are captured from the browser: camera frames use `getUserMedia`, wristband data uses Web Serial, and server-side COM/camera access stays disabled unless `BACKEND_DEVICE_ENABLED=1` is explicitly set for a lab machine.

The container runs Flask through Gunicorn with one threaded worker. Keep a single worker unless a Socket.IO message queue is added.

## Build and run

Before building, run the no-hardware preflight:

```bash
python code/app_with_analysis/deployment_preflight.py --require-full-demo
```

For an HTTPS production handoff, set `SERVER_SECRET_KEY`, `SOCKETIO_CORS_ORIGINS`, and `SESSION_COOKIE_SECURE=1`, then run:

```bash
python code/app_with_analysis/deployment_preflight.py \
  --require-full-demo \
  --require-production-security \
  --production-origin https://multimodel.<your-domain> \
  --fail-on-error
```

```bash
docker compose build
docker compose up -d
docker compose ps
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/readyz
```

The compose file mounts:

- `./models:/app/models:ro` for required model artifacts.
- `./data:/app/data` for logs and per-browser calibration files.

`/healthz` is a liveness check for the web process and returns `200` even when optional model artifacts are missing. Use `/readyz` or `/healthz?strict=1` before a production handoff to verify the attention model and gaze mapper artifacts are mounted.

Make sure the server has the required model files before starting a full demo. The current local model artifacts are about 211 MB and include `models/attention/current/*.joblib`, `models/gaze/L2CSNet_gaze360.pkl`, and the realtime region mapper under `models/gaze_region_pretrain/`.

## Nginx and platform entry

Use `deploy/nginx/multimodel.conf` as the reverse proxy template. Replace `multimodel.example.com` and certificate paths, then reload Nginx.

Add the existing platform menu entry as a normal link to:

```text
https://multimodel.<your-domain>/
```

Do not iframe the page for v1 unless the platform also sets camera, serial, and fullscreen permissions for the frame.

## Production defaults

- `HOST=0.0.0.0`
- `PORT=8000`
- `MULTIMODEL_PROJECT_ROOT=/app`
- `SERVER_SECRET_KEY=<random secret>`
- `SOCKETIO_CORS_ORIGINS=https://multimodel.<your-domain>`
- `SESSION_COOKIE_SECURE=1`
- `SECURITY_HEADERS_ENABLED=1`
- `REGION_MAPPER_REQUEST=fast_l2cs`
- `BACKEND_DEVICE_ENABLED=0`
- `WRISTBAND_BACKEND_AUTO_START=0`
- `GUNICORN_THREADS=8`
- `GUNICORN_TIMEOUT=300`

With these defaults, cloud users can use their own browser camera and Web Serial devices. Server-side OpenBCI/Ganglion serial and backend wristband serial are disabled by design.

For local HTTP testing, leave `SESSION_COOKIE_SECURE=0` and `SOCKETIO_CORS_ORIGINS=*`. For HTTPS deployment, set a random `SERVER_SECRET_KEY`, restrict `SOCKETIO_CORS_ORIGINS` to the public origin, and set `SESSION_COOKIE_SECURE=1`.

## Optional EEG bridge

Remote OpenBCI cannot be read directly by the cloud container. For EEG, run a local bridge on the user's computer that reads BrainFlow locally and emits `eeg_feature_sample` over Socket.IO. If `EEG_BRIDGE_TOKEN` is set on the server, the bridge must include the same token in each message.

```bash
python code/app_with_analysis/eeg_bridge_client.py \
  --server https://multimodel.<your-domain> \
  --session-id <browser-session-id> \
  --token <optional-token> \
  --serial-port COM5
```

The browser session id is stored in localStorage as `multimodel_client_session_id`.

## No-hardware regression checks

Run these before packaging a remote deployment build:

```bash
python code/app_with_analysis/test_deployment_preflight.py
python code/app_with_analysis/test_remote_health.py
python code/app_with_analysis/test_ganglion_reconnect_guardrails.py
```

The Ganglion guardrail check is static. It protects earlier BLED112 reconnect stabilization choices without opening serial ports or changing reconnect timing.

## Rollback

Tag each release image, for example:

```bash
docker tag multimodel:latest multimodel:2026-07-03
```

Rollback by updating the compose image tag and running:

```bash
docker compose up -d
```
