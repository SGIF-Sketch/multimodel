# Project Slimming Log

Date: 2026-07-02

## Save Point

- Branch: `codex/project-slimming`
- Pre-slimming commit: `9e93a6b Save integrated multimodal runtime before slimming`

That commit preserves the integrated runtime source, small metadata, reports, and previous experiment scripts before cleanup. Large local data and binary model artifacts remain intentionally outside git.

## Kept Runtime Assets

- Main app: `code/app_with_analysis/`
- L2CS model definition: `code/experiments/L2CS_Net/l2cs/model.py`
- Live region mapper loader: `code/region_gaze_test/live_region_mappers.py`
- Gaze feature transform helper: `code/app_with_analysis/yandong/gaze_mapping_benchmark.py`
- L2CS runtime weights: `models/gaze/L2CSNet_gaze360.pkl`
- Current EEG attention runtime model: `models/attention/current/`
- Runtime gaze-region mappers:
  - `realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1`
  - `realtime_mediapipe_all_extra_trees_160_shots4_v1`
  - `reprocessed_no_prevideo_l2cs_all_mediapipe_all_soft_vote_tree_svc_shots4_v1`
  - `reprocessed_no_prevideo_l2cs_all_mediapipe_all_stack_tree_svc_logistic_shots4_v1`

## Removed From Active Tree

- Generated data under `data/`, including saved eye-tracking runs, public EEG/gaze datasets, OpenBCI dataset clones, and feature outputs.
- Historical local backups under `archive/`.
- Old standalone apps and demos:
  - `code/collector_only/`
  - `code/gaze_pretraining/`
  - `code/region_gaze_demos/`
  - most of `code/region_gaze_test/`
  - old standalone scripts in `code/app_with_analysis/yandong/`
- Old training/check scripts and fallback artifacts in `code/app_with_analysis/`.
- Old attention experiment model directories under `models/attention/`.
- Old gaze pretraining reports, model sweeps, duplicate L2CS payloads, and unused mapper artifacts under `models/gaze_region_pretrain/`.

## Notes

- `.git/` is still large because earlier commits already contain large objects. This cleanup reduces the active workspace size but does not rewrite history.
- Do not rerun large public dataset downloads or saved-video reprocessing inside the active project tree unless the outputs are stored externally or cleaned afterward.

## Post-Slimming Runtime Cleanup

- The attention model loader now uses only `models/attention/current`, so removed legacy app-local model files cannot be loaded accidentally.
- The web attention model status now reports the current model directory and feature count.
- The L2CS gaze worker now passes through total L2CS latency, model-inference latency, and JIT status, and the front end stores those fields on the latest gaze sample for runtime tuning.

## Portability And Main-File Split

- Runtime paths, ports, device defaults, calibration path, and worker tuning values now live in `code/app_with_analysis/runtime_config.py` instead of the top of `app.py`.
- `MULTIMODEL_PROJECT_ROOT` can override project-root discovery, and `open_platform.ps1` now sets it automatically before starting Python.
- `GAZE_CALIBRATION_FILE` can override the calibration file path; by default it resolves to the app folder instead of depending on the current working directory.
