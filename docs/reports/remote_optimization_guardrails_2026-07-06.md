# Remote Optimization Guardrails

Date: 2026-07-06

## Why This Exists

Remote deployment cleanup is useful, but the OpenBCI Ganglion/BLED112 reconnect path is fragile and has already been stabilized through several iterations. Treat it as a guarded area unless hardware is available for regression testing.

## Git History Checked

- `be1376a Stabilize Ganglion BLED112 connection`
- `6852813 Make Ganglion discovery timeout configurable`
- `e024976 Revert "Make Ganglion discovery timeout configurable"`

## Do Not Change Without Hardware Regression

- Do not reintroduce `BrainFlowInputParams.timeout` for Ganglion discovery.
- Do not enable BLED112 serial light-reset by default.
- Do not change the `release_board_safely`, `init_board`, `stream_data`, or `stop_stream_if_no_clients` state flow for remote-only cleanup.
- Do not change the default Ganglion identity fields unless the lab device changes:
  - `GANGLION_SERIAL_PORT=COM5`
  - `GANGLION_MAC_ADDRESS=EA:C7:BB:A3:B3:D9`
  - `GANGLION_OTHER_INFO=fw:2`

## Safe Remote Work Areas

- Deployment security and health endpoints.
- Artifact and model readiness checks.
- Browser-side camera/Web Serial usability notes.
- Documentation, launch scripts, and no-hardware smoke tests.
- Passive metrics that do not alter connection timing or retry state.

## Added Guardrail Test

Run this before changing deployment or device-adjacent code:

```powershell
python code\app_with_analysis\test_ganglion_reconnect_guardrails.py
```

The test is intentionally static and does not access hardware.
