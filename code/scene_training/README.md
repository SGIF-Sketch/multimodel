# scene_training｜本层交接说明

公共场景数据下载、预处理、训练、分组评估和达标制品导出。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/code/scene_training`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

本层没有子目录。

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [download_clare.py](download_clare.py) | 获取 CLARE 或 CL-Drive 数据文件与元数据，为后续解压、特征准备提供输入。 |
| [download_public_scene_data.py](download_public_scene_data.py) | 按数据源下载场景训练原始数据、校验归档并保存下载状态；通过 --only 选择来源。 |
| [eeg_scene_features.py](eeg_scene_features.py) | 场景训练与实时四通道 EEG 推理共用的特征接口。 |
| [export_passing_models.py](export_passing_models.py) | 读取候选模型及验证结果，仅将达标的模型、特征顺序、来源和指标复制到运行模型目录。 |
| [mat_v5_memmap.py](mat_v5_memmap.py) | 直接定位未压缩 MATLAB v5 数值数组，以内存映射读取大体积 EEG 数据，减少整体载入内存。 |
| [multimodal_scene_features.py](multimodal_scene_features.py) | 提取可在现场复现的眼动、眨眼、稳定度和心率特征，避免训练依赖现场没有的传感器指标。 |
| [prepare_dryad_stress_multimodal.py](prepare_dryad_stress_multimodal.py) | 从 Dryad EEG/ECG Excel 工作簿提取同步休息/算术压力观测，转换为可部署的 EEG 和心率特征。 |
| [prepare_physionet_three_device.py](prepare_physionet_three_device.py) | 从 PhysioNet 压缩成员提取同步 EEG/粗粒度眼动及事件信息，按参与者写入约简结果。 |
| [requirements-training.txt](requirements-training.txt) | Python 依赖及版本约束；按本目录功能安装，运行/训练/可选模型环境需区分。 |
| [test_clare_office.py](test_clare_office.py) | CLARE 办公候选标签、预处理和训练路径的确定性回归。 |
| [test_cldrive_recovery.py](test_cldrive_recovery.py) | CL-Drive 基线/负荷标签、同步特征和恢复候选路径回归。 |
| [test_cogwear_office.py](test_cogwear_office.py) | CogWear EEG/手环窗口、基线和负荷模型数据契约回归。 |
| [test_exported_scene_models.py](test_exported_scene_models.py) | 已晋级场景运行制品的路径、特征、指标和模型完整性检查。 |
| [test_multimodal_scene_features.py](test_multimodal_scene_features.py) | 可部署眨眼/稳定度/心率特征提取的合成信号回归。 |
| [test_physionet_three_device.py](test_physionet_three_device.py) | PhysioNet 三设备数据准备、对齐和训练输入的确定性回归。 |
| [test_qol_stress_relaxation.py](test_qol_stress_relaxation.py) | QoL_Stress 放松/压力阶段、手环特征与基线处理回归。 |
| [test_training_common.py](test_training_common.py) | 分组训练、校准、指标门槛和导出选择的确定性回归。 |
| [train_bbbd_classroom.py](train_bbbd_classroom.py) | BBBD 课堂 EEG 模型候选的预处理、切窗、标签构建、训练与分组评估。 |
| [train_bbbd_eye_classroom.py](train_bbbd_eye_classroom.py) | BBBD 课堂眼动降级候选训练，使用眼动/眨眼等可部署特征。 |
| [train_bbbd_multimodal.py](train_bbbd_multimodal.py) | 从 BBBD 同步 EEG、眼动和 ECG 心率构建课堂多模态候选并按参与者验证。 |
| [train_clare_office.py](train_clare_office.py) | CLARE 同步 EEG/眼动/ECG/EDA 办公候选训练；保留失败候选作为实验依据，不代表已晋级运行。 |
| [train_cldrive_recovery.py](train_cldrive_recovery.py) | CL-Drive 安静基线与驾驶负荷数据上的恢复/办公代理模型训练；源任务与目标场景的差异见来源元数据。 |
| [train_cogwear_office.py](train_cogwear_office.py) | CogWear Muse S EEG 与 Empatica 手环的负荷模型训练，复用在线特征提取并按参与者隔离验证。 |
| [train_dryad_stress_multimodal.py](train_dryad_stress_multimodal.py) | 使用 Dryad EEG 和心率特征训练负荷/静息候选，生成分组验证结果和模型制品。 |
| [train_mpddf_driving.py](train_mpddf_driving.py) | MPD-DF 模拟驾驶 EEG 疲劳/风险候选训练，保留不同标签方案的实验比较。 |
| [train_mpddf_multimodal.py](train_mpddf_multimodal.py) | MPD-DF 同步 EEG、EOG 眨眼与 ECG 心率的模拟驾驶多模态模型训练。 |
| [train_physionet_scenes.py](train_physionet_scenes.py) | 使用 PhysioNet HCI 实验的 Empatica 手环数据训练办公/恢复候选。 |
| [train_physionet_three_device.py](train_physionet_three_device.py) | 对 PhysioNet 同步 EEG、粗粒度眼动和 Empatica 手环特征进行办公/恢复模型训练。 |
| [train_qol_stress_relaxation.py](train_qol_stress_relaxation.py) | QoL_Stress 放松/压力阶段的 GSR 和心率特征、个人基线及静息模型训练。 |
| [train_wesad_scenes.py](train_wesad_scenes.py) | WESAD 腕部 EDA/BVP/ACC 的负荷和静息降级模型训练。 |
| [training_common.py](training_common.py) | 统一模型候选、受试者分组外层验证/内层校准、指标门槛、特征重要性、模型选择和制品导出。 |

## 脚本接口与参数

### download_clare.py

主要接口/类：`md5`, `download_one`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --dataset | `'clare'` | 输入目录或文件 |
| --root | `按 argparse 默认/位置参数规则` | 输入目录或文件 |
| --workers | `4` | 训练或处理参数，具体分支见本脚本 |

### download_public_scene_data.py

主要接口/类：`md5`, `sha256`, `sha1`, `download`, `download_archive`, `download_archive_sha256`, `download_archive_sha1`, `download_ranged`, `download_ranged_curl`, `download_physionet_ppg`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `Path('data/public_scene_training/downloads')` | 输入目录或文件 |
| --only | `'all'` | 训练或处理参数，具体分支见本脚本 |
| --workers | `8` | 训练或处理参数，具体分支见本脚本 |

### eeg_scene_features.py

主要接口/类：`extract_eeg_scene_features`, `extract_eeg_scene_features_batch`。

### export_passing_models.py

主要接口/类：`export_scene`, `export_all`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --artifact-root | `Path('data/public_scene_training/artifacts')` | 输入目录或文件 |
| --model-root | `Path('models/scenes')` | 输入目录或文件 |
| --also-model-root | `[]` | 输入目录或文件 |

### mat_v5_memmap.py

主要接口/类：`Tag`, `open_numeric_array`。

### multimodal_scene_features.py

主要接口/类：`ecg_hr_median`, `eog_blink_frequency`, `gaze_stability`, `rate_hz_to_blinks_per_minute`。

### prepare_dryad_stress_multimodal.py

主要接口/类：`prepare`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `必填` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/cache/dryad_stress_multimodal_features.csv')` | 输出文件或目录 |

### prepare_physionet_three_device.py

主要接口/类：`HTTPRangeReader`, `synchronized_members`, `prepare_subject`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --compressed-root | `Path('data/public_scene_training/downloads/physionet_members')` | 输入目录或文件 |
| --output-root | `Path('data/public_scene_training/extracted/physionet_three_device')` | 输出文件或目录 |
| --workers | `22` | 训练或处理参数，具体分支见本脚本 |
| --subject | `[]` | prepare only the selected synchronized subject(s) |
| --keep-compressed | `按 argparse 默认/位置参数规则` | 训练或处理参数，具体分支见本脚本 |

### test_clare_office.py

主要接口/类：`ClareOfficeTests`。

### test_cldrive_recovery.py

主要接口/类：`CLDriveRecoveryTests`。

### test_cogwear_office.py

主要接口/类：`CogWearOfficeTests`。

### test_exported_scene_models.py

主要接口/类：`ExportedSceneModelTests`。

### test_multimodal_scene_features.py

主要接口/类：`MultimodalFeatureTests`。

### test_physionet_three_device.py

主要接口/类：`PhysioNetThreeDeviceTests`。

### test_qol_stress_relaxation.py

主要接口/类：`QoLStressRelaxationTests`。

### test_training_common.py

主要接口/类：`TrainingCommonTests`。

### train_bbbd_classroom.py

主要接口/类：`find_filtered_bdf`, `prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `必填` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |
| --cache | `Path('data/public_scene_training/cache/bbbd_eeg_features.pkl')` | 输入目录或文件 |

### train_bbbd_eye_classroom.py

主要接口/类：`prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `必填` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |
| --cache | `Path('data/public_scene_training/cache/bbbd_eye_features.pkl')` | 输入目录或文件 |

### train_bbbd_multimodal.py

主要接口/类：`prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `必填` | 输入目录或文件 |
| --eeg-cache | `Path('data/public_scene_training/cache/bbbd_eeg_features.pkl')` | 输入目录或文件 |
| --cache | `Path('data/public_scene_training/cache/bbbd_multimodal_features.pkl')` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |

### train_clare_office.py

主要接口/类：`cognitive_load_label`, `prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `Path('data/public_scene_training/extracted/clare')` | 输入目录或文件 |
| --cache | `Path('data/public_scene_training/cache/clare_office.pkl')` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |
| --rebuild-cache | `按 argparse 默认/位置参数规则` | 输入目录或文件 |

### train_cldrive_recovery.py

主要接口/类：`prepare`, `train`, `train_office`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `Path('data/public_scene_training/extracted/cldrive')` | 输入目录或文件 |
| --scene | `'recovery'` | 训练或处理参数，具体分支见本脚本 |
| --cache | `按 argparse 默认/位置参数规则` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |
| --rebuild-cache | `按 argparse 默认/位置参数规则` | 输入目录或文件 |

### train_cogwear_office.py

主要接口/类：`prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --archive | `Path('data/public_scene_training/downloads/cogwear.zip')` | 训练或处理参数，具体分支见本脚本 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |
| --cache | `Path('data/public_scene_training/features/cogwear_windows.csv')` | 输入目录或文件 |
| --refresh | `按 argparse 默认/位置参数规则` | 训练或处理参数，具体分支见本脚本 |

### train_dryad_stress_multimodal.py

主要接口/类：`train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --cache | `Path('data/public_scene_training/cache/dryad_stress_multimodal_features.csv')` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |

### train_mpddf_driving.py

主要接口/类：`fatigue_class`, `subject_id`, `prepare`, `train`, `train_binary`, `train_risk_binary`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `必填` | 输入目录或文件 |
| --task | `'three-level'` | 训练或处理参数，具体分支见本脚本 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |
| --cache | `Path('data/public_scene_training/cache/mpddf_eeg_features.pkl')` | 输入目录或文件 |

### train_mpddf_multimodal.py

主要接口/类：`prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `必填` | 输入目录或文件 |
| --eeg-cache | `Path('data/public_scene_training/cache/mpddf_eeg_features.pkl')` | 输入目录或文件 |
| --cache | `Path('data/public_scene_training/cache/mpddf_multimodal_features.pkl')` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |

### train_physionet_scenes.py

主要接口/类：`read_empatica`, `values_between`, `phase_for`, `build_windows`, `prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `Path('data/public_scene_training/downloads/physionet_ppg')` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |

### train_physionet_three_device.py

主要接口/类：`read_empatica`, `values_between`, `phase_for`, `infer_working_start`, `gaze_stability_direction`, `build_subject_windows`, `prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --neuro-root | `Path('data/public_scene_training/extracted/physionet_three_device')` | 输入目录或文件 |
| --ppg-root | `Path('data/public_scene_training/downloads/physionet_ppg')` | 输入目录或文件 |
| --cache-root | `Path('data/public_scene_training/cache')` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |

### train_qol_stress_relaxation.py

主要接口/类：`prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --archive | `Path('data/public_scene_training/downloads/qol_stress.zip')` | 训练或处理参数，具体分支见本脚本 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |

### train_wesad_scenes.py

主要接口/类：`estimate_hr`, `slice_time`, `prepare_subject`, `prepare`, `train`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --root | `必填` | 输入目录或文件 |
| --output | `Path('data/public_scene_training/artifacts')` | 输出文件或目录 |
| --cache | `Path('data/public_scene_training/cache/wesad_wrist_features.pkl')` | 输入目录或文件 |

### training_common.py

主要接口/类：`Gate`, `expected_calibration_error`, `evaluate_candidate`, `standardized_feature_effects`, `train_select_export`。



<!-- HANDOFF_ORIGINAL_DOCUMENT -->

## 原有说明（整理前正文）

以下保留整理前 README 内容，用于追溯已有操作说明与历史结论；其中日期、旧路径、旧版本和过去的测试结果不代表本次重新验证。新增的层级索引与原理说明以本文前部为入口。

# Public-data scene model training

This directory contains the reproducible **development-only** pipeline for the
four passive scene models. Public datasets, extracted signals, feature caches,
failed candidates, and cross-validation outputs stay below
`data/public_scene_training/`. They are ignored by Git and must never be copied
into `delivery/`.

## Public sources

- MPD-DF (CC BY 4.0): 50-participant synchronized EEG/EOG/ECG simulated-driving
  fatigue data.
- BBBD experiment 2 (CC BY 4.0): 31-participant synchronized EEG, gaze/blink,
  and ECG educational-video conditions. Two participants without complete
  deployable windows are excluded by preprocessing.
- Dryad ECG and EEG stress features (CC0 1.0, DOI
  `10.5061/dryad.kd51c5bbf`): 40-participant synchronized eyes-open rest,
  low-stress arithmetic, and high-stress arithmetic observations.
- PhysioNet Neurophysiological Dataset of Stress Resilience During HCI
  (ODbL 1.0): synchronized EEG, coarse gaze direction, and Empatica
  EDA/HR/ACC office and recovery candidates. Only p01--p24 have eye and EEG at
  the same 250 Hz rate; source-excluded p14/p23 and windows with missing gaze
  direction are rejected.
- CL-Drive (CC BY-NC 4.0, DOI `10.5683/SP3/JJ2YZZ`): 21-participant
  synchronized Muse EEG, Tobii gaze/blink, ECG-derived heart rate, and
  EDA-derived GSR during quiet baselines and graded simulated-driving load.
  Twenty participants remain after signal-quality filtering.
- CLARE (CC BY-NC 4.0, DOI `10.5683/SP3/H0AELT`): synchronized EEG, eye, and
  peripheral physiology office candidate. The candidate failed the fixed
  validation gates and is retained only as a development artifact.
- WESAD (scientific, non-commercial use with attribution): wrist EDA/BVP/ACC
  office and recovery degradation models.
- QoL_Stress (CC BY 4.0, DOI `10.5281/zenodo.20757481`): 66 healthy adults
  completed guided relaxation followed by Stroop and Geometry Dash stress
  induction. Sixty participants have valid EDA and heart-rate data in both
  phases and contribute 30-second windows to the promoted relaxation-state
  model.
- CogWear (ODbL 1.0, PhysioNet `consumer-grade-wearables/1.0.0`): Muse S
  AF7/AF8/TP9/TP10 and Empatica E4 recordings from relaxed baseline and
  Stroop cognitive-load conditions. It is evaluated as the preferred
  hardware-aligned replacement candidate for the current office proxy; it is
  exported only if participant-grouped gates pass.

Only features produced by the local application are allowed as required model
inputs. Pupil diameter, precise gaze point, HRV, gender, SpO2, and unavailable
channels are excluded. Missing modalities are handled by independently trained
variants; no value imputation is used to pretend that a modality is present.

## Current validated release

| Scene | Runtime variant | Modalities | Subjects / samples | grouped macro-F1 | ROC-AUC | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Driving | `eeg_eye_wrist_mpddf` | EEG + eye + heart rate | 50 / 35,781 | 0.671 | 0.860 | 0.008 |
| Classroom | `eeg_eye_wrist_bbbd` | EEG + eye + heart rate | 29 / 4,211 | 0.667 | 0.716 | 0.026 |
| Cognitive-load proxy | `eeg_wrist_cogwear` | EEG + GSR/heart rate | 22 / 1,215 | 0.782 | 0.864 | 0.026 |
| Relaxation state | `wrist_qol_stress` | GSR + heart rate | 60 / 1,068 | 0.941 | 0.958 | 0.017 |

The classroom release uses a compact, pre-defined EEG engagement index with
blink frequency, coarse gaze stability, and personal-baseline heart-rate
change. The full 12-feature EEG candidate remains a failed development
artifact; it is not exported. The cognitive-load release now uses CogWear raw
Muse S AF7/AF8/TP9/TP10 signals passed through the same Welch feature extractor
as the live application, plus Empatica EDA/BVP features. It compares relaxed
baseline with a Stroop task across 22 participants and 30 sessions. Separate
recordings and the AF7/AF8 versus local frontal-position difference remain
explicit domain gaps; the former CL-Drive model stays as a lower-priority
three-device fallback. The
relaxation release instead uses QoL_Stress 30-second windows and a fixed first
60-second personal baseline. Its fixed phase order and phase-level heart-rate
measurement support relaxation-versus-stress association, not longitudinal
recovery speed, sleep quality, or a medical conclusion. Dryad, WESAD, and the
older CL-Drive rest model remain independently validated degradation paths.

Every candidate uses participant-grouped outer validation and grouped inner
calibration. Binary candidates require macro-F1 >= 0.65, ROC-AUC >= 0.70, and
ECE <= 0.15. Three-class candidates require macro-F1 >= 0.60, ROC-AUC >= 0.70,
ECE <= 0.15, and at least +0.10 macro-F1 over the majority baseline.

## Reproduction

```powershell
python code/scene_training/download_public_scene_data.py --only all
python code/scene_training/train_mpddf_multimodal.py --root "data/public_scene_training/extracted/mpddf/Preprocessed Dataset"
python code/scene_training/train_bbbd_multimodal.py --root data/public_scene_training/extracted/bbbd
python code/scene_training/prepare_dryad_stress_multimodal.py --root data/public_scene_training/extracted/stress_eeg_ecg_features
python code/scene_training/train_dryad_stress_multimodal.py
python code/scene_training/prepare_physionet_three_device.py --workers 22
python code/scene_training/train_physionet_three_device.py
python code/scene_training/download_clare.py --dataset cldrive
python code/scene_training/train_cldrive_recovery.py
python code/scene_training/download_clare.py --dataset clare
python code/scene_training/train_clare_office.py
python code/scene_training/train_wesad_scenes.py --root data/public_scene_training/extracted/WESAD
python code/scene_training/train_qol_stress_relaxation.py
python code/scene_training/download_public_scene_data.py --only cogwear
python code/scene_training/train_cogwear_office.py
python code/scene_training/export_passing_models.py --model-root models/scenes
python -m unittest discover code/scene_training -p "test_*.py"
```

`export_passing_models.py` checks each `metrics.json` and copies only `passed`
inference pipelines, feature order, metrics, feature importance, model card,
source/license metadata, and manifest entries. It can update a delivery test
copy with `--also-model-root delivery/multimodel_server_runtime/models/scenes`.
