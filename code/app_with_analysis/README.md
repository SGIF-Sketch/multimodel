# app_with_analysis｜本层交接说明

多模态 Flask/Socket.IO 主应用、设备后端、场景推理和契约测试。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/code/app_with_analysis`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

| 子目录 | 用途 |
| --- | --- |
| [static/](static/README.md) | 浏览器加载的 CSS、JavaScript、图标、配置或演示媒体。 |
| [templates/](templates/README.md) | 由 Flask/Jinja 渲染的页面模板；页面行为由相邻 static 脚本和后端 API 配合。 |
| [yandong/](yandong/README.md) | 眼动后端特征提取、校准和区域映射辅助实现；运行程序也依赖这些文件。 |

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [app.py](app.py) | 多模态 Flask/Socket.IO 服务入口，编排 EEG、手环、眼动、场景分析、页面和健康接口。 |
| [attention_analysis.py](attention_analysis.py) | 加载 EEG 注意力模型和特征/域参考，校验特征与信号质量，生成注意力预测及不可用说明。 |
| [deployment_preflight.py](deployment_preflight.py) | 不占用硬件的部署预检：检查 Python/依赖、模型、目录、环境配置及可选健康接口，输出可部署性报告。 |
| [download_milimbeeg_mendeley.py](download_milimbeeg_mendeley.py) | 下载 MILimbEEG 公共 OpenBCI 数据并记录可恢复下载清单；用于设备域验证，不是注意力真值数据。 |
| [eeg_attention_features.py](eeg_attention_features.py) | 在线与离线共用 EEG 特征提取：信号预处理、Welch 功率谱、频段功率/比值及伪迹质量指标。 |
| [eeg_bridge_client.py](eeg_bridge_client.py) | 本地 EEG 设备桥接客户端：读取 BrainFlow 板卡，将本机采集的脑电送到配置的服务端。需要实际设备及连接参数。 |
| [fit_eeg_domain_reference.py](fit_eeg_domain_reference.py) | 从公共训练特征拟合稳健参考范围，生成 EEG 域参考配置。 |
| [gaze_calibration.json](gaze_calibration.json) | 眼动映射校准参数，关联个体和机位。 顶层字段：`calibration_data`, `thresholds`, `region_session_calibration`。 |
| [prepare_eegmat_public_dataset.py](prepare_eegmat_public_dataset.py) | 下载/读取 EEGMAT EDF，选取通道、切窗并生成与在线 EEG 特征契约一致的标注表。 |
| [prepare_milimbeeg_openbci_features.py](prepare_milimbeeg_openbci_features.py) | 将 MILimbEEG CSV 转换为 EEG 时间窗特征，用于设备域质量和分布检查。 |
| [prepare_stew_public_dataset.py](prepare_stew_public_dataset.py) | 下载/转换 STEW 工作负荷数据，生成 EEG 频段特征与标签表。 |
| [public_eeg_datasets.json](public_eeg_datasets.json) | 结构化运行配置、样本索引或实验记录。 顶层字段：`datasets`, `standardized_csv_contract`。 |
| [region_best_worker.py](region_best_worker.py) | 独立进程中的低频眼动区域推理；保留最新结果与延迟状态，降低重模型对 Web 视频刷新循环的影响。 |
| [run_eeg_attention_experiments.py](run_eeg_attention_experiments.py) | 对指定模型进行公共标注数据和 OpenBCI 域数据上的推理比较，输出质量、分布及分类评估报告。 |
| [runtime_config.py](runtime_config.py) | 集中解析项目路径、端口、设备串口、环境变量、眼动 worker 与模型位置；迁移机器时优先检查本文件。 |
| [scene_analysis.py](scene_analysis.py) | 四场景推理与会话基线：读取场景 manifest，按质量和确切特征选择已验证的模态组合；缺少有效组合时返回数据不足。 |
| [start_server.bat](start_server.bat) | 本机服务启动入口：设置项目目录/端口，启动对应应用并写运行日志。BAT 包装调用同目录 PowerShell 或 Python，具体页面看脚本。 |
| [start_server.ps1](start_server.ps1) | 本机服务启动入口：设置项目目录/端口，启动对应应用并写运行日志。参数与进程处理逻辑见下方脚本说明。 |
| [test_browser_device_contract.py](test_browser_device_contract.py) | 浏览器设备采集与实时事件接口的静态契约检查。 |
| [test_deployment_preflight.py](test_deployment_preflight.py) | 用临时构造的依赖/模型/配置检查部署预检结果，无需启动硬件。 |
| [test_eeg_quality_scenarios.py](test_eeg_quality_scenarios.py) | 以合成未佩戴和伪迹脑电检查信号质量门控。 |
| [test_ganglion_reconnect_guardrails.py](test_ganglion_reconnect_guardrails.py) | 固定 Ganglion/BLED112 串口重连的已知约束，避免改动重新引入连接问题。 |
| [test_local_eye_capture_contract.py](test_local_eye_capture_contract.py) | 桌面本地眼动采集路径与前端事件接线检查。 |
| [test_openbci_public_model.py](test_openbci_public_model.py) | 读取公共 OpenBCI 数据并执行已安装 EEG 模型的推理冒烟检查，输出质量与预测分布，不训练模型。 |
| [test_remote_health.py](test_remote_health.py) | 部署健康/就绪接口的无硬件检查，不能代替目标设备现场验收。 |
| [test_scene_analysis.py](test_scene_analysis.py) | 不占用硬件的场景推理回归：60 秒基线、特征质量、模型变体选择/切换、缺模态与数据不足。 |
| [test_scene_socket_contract.py](test_scene_socket_contract.py) | 四场景 Socket.IO 请求/响应、会话隔离和数据可用性契约检查。 |
| [test_session_record_template.py](test_session_record_template.py) | 网页会话记录控件、字段和模板连接的静态检查。 |
| [test_wristband_serial.py](test_wristband_serial.py) | 实际 CH340 手环串口读数与包质量检查；需要硬件，不是纯单元测试。 |
| [test_wristband_signal.py](test_wristband_signal.py) | 用合成数据包检查手环分包重组、校验和、异常值与个人基线逻辑。 |
| [train_eeg_attention_fusion.py](train_eeg_attention_fusion.py) | 训练 EEG 注意力模型，合并标准化特征表、进行分组评估/消融并导出模型；历史默认输入数据未必在当前目录。 |
| [wristband_backend.py](wristband_backend.py) | 手环串口后台读取、数据缓存与对外状态接口，调用 wristband_signal.py 解析数据包和统计特征。 |
| [wristband_signal.py](wristband_signal.py) | 手环二进制帧重组、校验、数值解析、质量门控和心率/GSR 基线特征计算。 |

## 脚本接口与参数

### app.py

主要接口/类：`add_security_headers`, `release_board_safely`, `reset_serial_adapter`, `prepare_ganglion_board`, `init_board`, `apply_filters`, `compute_eeg_band_features`, `build_eeg_visual_features`, `update_latest_eeg_features`, `get_latest_eeg_features`, `stream_data`, `handle_start_stream`, `handle_stop_stream`, `stop_stream_if_no_clients`。

### attention_analysis.py

主要接口/类：`load_eeg_domain_reference`, `add_eeg_domain_features`, `load_attention_model`, `calculate_features`, `get_missing_model_features`, `build_attention_meta`, `attach_attention_meta`, `predict_attention`, `analyze_attention_simple`, `get_suggestion`。

### deployment_preflight.py

主要接口/类：`CheckResult`, `add_result`, `parse_requirements`, `distribution_version`, `check_python`, `check_requirements`, `file_summary`, `check_artifacts`, `check_scene_models`, `check_writable_dir`, `check_directories`, `env_bool`, `check_security_env`, `read_json_url`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --project-root | `str(PROJECT_ROOT)` | Project root to inspect |
| --health-url | `''` | Optional running service base URL, for example http://127.0.0.1:8000 |
| --timeout | `3.0` | HTTP timeout seconds |
| --production-origin | `''` | Expected HTTPS origin, for example https://multimodel.example.com |
| --require-production-security | `按 argparse 默认/位置参数规则` | Treat dev secrets/open CORS/insecure cookies as errors |
| --require-full-demo | `按 argparse 默认/位置参数规则` | Require all four scene models and gaze model artifacts |
| --skip-requirements | `按 argparse 默认/位置参数规则` | Skip installed Python distribution checks |
| --json | `按 argparse 默认/位置参数规则` | Print JSON instead of text |
| --fail-on-error | `按 argparse 默认/位置参数规则` | Return nonzero when any error is present |

### download_milimbeeg_mendeley.py

主要接口/类：`get_json`, `fetch_folder_files`, `fetch_metadata`, `write_manifest`, `download_one`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --dataset-id | `DEFAULT_DATASET_ID` | 输入目录或文件 |
| --version | `DEFAULT_VERSION` | 训练或处理参数，具体分支见本脚本 |
| --output-dir | `DEFAULT_OUTPUT_DIR` | 输出文件或目录 |
| --workers | `8` | 训练或处理参数，具体分支见本脚本 |
| --metadata-only | `按 argparse 默认/位置参数规则` | 训练或处理参数，具体分支见本脚本 |
| --csv-only | `按 argparse 默认/位置参数规则` | 训练或处理参数，具体分支见本脚本 |

### eeg_attention_features.py

主要接口/类：`largest_power_of_two_at_most`, `prepare_signal`, `raw_channel_artifact_metrics`, `welch_psd`, `band_power`, `EegFeatureExtractor`。

### eeg_bridge_client.py

主要接口/类：`build_board`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --server | `必填` | Socket.IO server URL, for example https://multimodel.example.com |
| --session-id | `必填` | Browser session id shown by the web app/localStorage |
| --token | `''` | Optional EEG_BRIDGE_TOKEN configured on the server |
| --serial-port | `DEFAULT_GANGLION_SERIAL_PORT` | 训练或处理参数，具体分支见本脚本 |
| --mac-address | `DEFAULT_GANGLION_MAC_ADDRESS` | 训练或处理参数，具体分支见本脚本 |
| --other-info | `DEFAULT_GANGLION_OTHER_INFO` | 训练或处理参数，具体分支见本脚本 |
| --emit-interval | `1.0` | 训练或处理参数，具体分支见本脚本 |

### fit_eeg_domain_reference.py

主要接口/类：`load_public_training`, `compute_scores`, `fit_reference`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --standardized-dir | `[]` | 训练或处理参数，具体分支见本脚本 |
| --output | `DEFAULT_OUTPUT` | 输出文件或目录 |

### prepare_eegmat_public_dataset.py

主要接口/类：`EdfData`, `download`, `list_records`, `read_ascii_field`, `read_edf`, `normalize_label`, `select_channels`, `window_features`, `convert_records`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --raw-dir | `DEFAULT_RAW_DIR` | 训练或处理参数，具体分支见本脚本 |
| --output-dir | `DEFAULT_OUTPUT_DIR` | 输出文件或目录 |
| --limit-subjects | `None` | 训练或处理参数，具体分支见本脚本 |

### prepare_milimbeeg_openbci_features.py

主要接口/类：`parse_milimbeeg_task`, `iter_windows`, `process_file`, `collect_csvs`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --input-dir | `DEFAULT_INPUT_DIR` | 输入目录或文件 |
| --output | `DEFAULT_OUTPUT_PATH` | 输出文件或目录 |
| --workers | `8` | 训练或处理参数，具体分支见本脚本 |
| --limit-files | `None` | 训练或处理参数，具体分支见本脚本 |

### prepare_stew_public_dataset.py

主要接口/类：`download`, `read_subject_ids`, `selected_stew_channels`, `convert_stew`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --raw-dir | `DEFAULT_RAW_DIR` | 训练或处理参数，具体分支见本脚本 |
| --output-dir | `DEFAULT_OUTPUT_DIR` | 输出文件或目录 |
| --limit-samples | `None` | 训练或处理参数，具体分支见本脚本 |

### region_best_worker.py

主要接口/类：`region_best_worker_main`。

### run_eeg_attention_experiments.py

主要接口/类：`load_model`, `read_json`, `load_labeled_frames`, `clean_for_model`, `predict_levels`, `evaluate_labeled`, `count_values`, `evaluate_milimbeeg`, `group_counts`, `subject_top_counts`, `domain_shift`, `write_markdown`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --output-dir | `DEFAULT_OUTPUT_DIR` | 输出文件或目录 |
| --milimbeeg-features | `DEFAULT_MILIMBEEG_FEATURES` | 输入目录或文件 |
| --model-dir | `[]` | 模型/配置选择 |

### runtime_config.py

主要接口/类：`configure_process_environment`, `add_runtime_import_paths`。

### scene_analysis.py

主要接口/类：`BaselineTracker`, `SceneSessionRuntime`, `ModelVariant`, `SceneDefinition`, `SceneModelRegistry`, `modality_state`, `modality_features`, `update_baselines`, `analyze_scene`。

### test_browser_device_contract.py

主要接口/类：`main`。

### test_deployment_preflight.py

主要接口/类：`make_file`, `make_scene_manifests`, `add_promoted_scene`, `make_args`, `statuses`, `with_env`, `test_core_ready_optional_warns`, `test_full_demo_missing_is_error_when_required`, `test_promoted_scene_requires_validation_metadata`, `test_production_security_env_passes`, `test_production_http_origin_is_rejected`, `main`。

### test_eeg_quality_scenarios.py

主要接口/类：`scenario_data`, `evaluate_scenario`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --output | `DEFAULT_OUTPUT` | 输出文件或目录 |
| --sampling-rate | `250.0` | 训练或处理参数，具体分支见本脚本 |
| --samples | `512` | 训练或处理参数，具体分支见本脚本 |

### test_ganglion_reconnect_guardrails.py

主要接口/类：`main`。

### test_local_eye_capture_contract.py

主要接口/类：`section`, `main`。

### test_openbci_public_model.py

主要接口/类：`numeric_prefix`, `infer_openbci_eeg_channel_count`, `load_openbci_raw`, `load_milimbeeg_csv`, `parse_milimbeeg_task`, `load_eeg_file`, `channel_health`, `select_channels`, `choose_channels`, `iter_windows`, `clean_float`, `predict_features`, `summarize_predictions`, `evaluate_file`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --input | `DEFAULT_INPUT_DIR` | 输入目录或文件 |
| --model-dir | `DEFAULT_MODEL_DIR` | 模型/配置选择 |
| --output | `DEFAULT_OUTPUT_PATH` | 输出文件或目录 |
| --window-samples | `256` | 训练或处理参数，具体分支见本脚本 |
| --step-samples | `128` | 训练或处理参数，具体分支见本脚本 |
| --csv-sample-rate | `125.0` | 训练或处理参数，具体分支见本脚本 |
| --channel-preset | `'auto'` | 训练或处理参数，具体分支见本脚本 |
| --sample-predictions-per-file | `3` | 训练或处理参数，具体分支见本脚本 |
| --allow-unusable-channels | `按 argparse 默认/位置参数规则` | Run feature extraction even when fewer than four physically usable channels were detected. |

### test_remote_health.py

主要接口/类：`main`。

### test_scene_analysis.py

主要接口/类：`eeg_features`, `wrist_features`, `eye_features`, `test_catalog_and_validated_availability_policy`, `test_sixty_second_baseline_and_session_reuse`, `test_gap_resets_only_missing_modality`, `test_promoted_public_models_reach_ready_with_synthetic_features`, `test_windowed_features_use_scene_duration`, `test_personal_baseline_delta_features_are_derived_for_models`, `test_server_replaces_client_baseline_features`, `test_missing_gsr_uses_complete_lower_priority_variant`, `test_variant_switch_does_not_reuse_smoothing_or_level_state`, `test_hr_only_wrist_uses_validated_hr_variant`, `test_new_modality_baselines_before_automatic_upgrade`。

### test_scene_socket_contract.py

主要接口/类：`event_payload`, `main`。

### test_session_record_template.py

主要接口/类：`main`。

### test_wristband_serial.py

主要接口/类：`to_int16`, `stats`, `parse_packet`, `read_packets`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --port | `'COM6'` | 训练或处理参数，具体分支见本脚本 |
| --baud | `115200` | 训练或处理参数，具体分支见本脚本 |
| --seconds | `8.0` | 训练或处理参数，具体分支见本脚本 |
| --output | `None` | 输出文件或目录 |

### test_wristband_signal.py

主要接口/类：`int16_bytes`, `make_packet`, `test_split_packet_reassembles`, `test_bad_checksum_is_dropped`, `test_quality_features_accept_stable_physiology`, `test_baseline_requires_time_window`, `test_hr_baseline_does_not_create_bad_gsr_baseline`, `main`。

### train_eeg_attention_fusion.py

主要接口/类：`read_feature_tables`, `load_training_data`, `make_labels`, `augment_eeg_features`, `clean_for_features`, `split_grouped`, `build_model`, `evaluate_feature_set`, `train_final_model`, `write_json`, `copy_to_runtime`, `main`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --eeg-dir | `DEFAULT_EEG_DIR` | 训练或处理参数，具体分支见本脚本 |
| --multimodal-dir | `DEFAULT_MULTIMODAL_DIR` | 训练或处理参数，具体分支见本脚本 |
| --standardized-dir | `DEFAULT_STANDARDIZED_DIR` | 训练或处理参数，具体分支见本脚本 |
| --extra-standardized-dir | `[]` | Additional public standardized feature directory. Can be passed multiple times. |
| --output-root | `DEFAULT_OUTPUT_ROOT` | 输出文件或目录 |
| --run-name | `None` | 训练或处理参数，具体分支见本脚本 |
| --include-local-eeg | `按 argparse 默认/位置参数规则` | Also read data/eeg_features. Off by default to avoid using project-local datasets. |
| --include-synthetic-multimodal | `按 argparse 默认/位置参数规则` | Also read data/multimodal_features. These rows include generated non-EEG features. |
| --final-feature-set | `'eeg_only'` | Feature set used by the installed/final model. |
| --install | `按 argparse 默认/位置参数规则` | Copy the trained model into models/attention/current. |

### wristband_backend.py

主要接口/类：`WristbandBackend`。

### wristband_signal.py

主要接口/类：`to_int16`, `summarize`, `mean`, `is_valid_hr`, `WristbandFrame`, `WristbandSignalProcessor`。
