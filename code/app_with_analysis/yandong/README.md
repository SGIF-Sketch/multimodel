# yandong｜本层交接说明

眼动后端特征提取、校准和区域映射辅助实现；运行程序也依赖这些文件。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/code/app_with_analysis/yandong`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

本层没有子目录。

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [gaze_mapping_benchmark.py](gaze_mapping_benchmark.py) | 眼动校准样本、区域映射训练/预测与评估辅助函数；运行 mapper 也引用其中功能。 |
| [multi_backend_gaze_test.py](multi_backend_gaze_test.py) | L2CS、MediaPipe 等眼动后端的特征提取与推理支持；虽含 test 字样，仍被运行路径使用，不能按测试文件删除。 |

## 脚本接口与参数

### gaze_mapping_benchmark.py

主要接口/类：`CustomPredictor`, `parse_args`, `load_run_folders`, `transform_features`, `valid_feature_sets`, `downsample_training`, `extract_backend_data`, `build_sklearn_model`, `available_models`, `fit_model`, `predict_estimator`, `evaluate_model`, `write_summary_csv`, `write_trial_csv`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --runs-dir | `str(RUNS_DIR)` | 训练或处理参数，具体分支见本脚本 |
| --run | `None` | Run folder name or run_id. Can be repeated. |
| --attention-label | `None` | Filter by run_config attention_label. |
| --backends | `'mediapipe,l2cs'` | 训练或处理参数，具体分支见本脚本 |
| --feature-sets | `'default,all,compact'` | 训练或处理参数，具体分支见本脚本 |
| --models | `'all'` | 模型/配置选择 |
| --max-train-per-target | `250` | 训练或处理参数，具体分支见本脚本 |
| --min-train-per-target | `20` | 训练或处理参数，具体分支见本脚本 |
| --random-seed | `7` | 训练或处理参数，具体分支见本脚本 |
| --rbf-k | `6` | 训练或处理参数，具体分支见本脚本 |
| --output-dir | `None` | 输出文件或目录 |
| --output-prefix | `None` | 输出文件或目录 |

### multi_backend_gaze_test.py

主要接口/类：`FramePacket`, `BackendOutput`, `BackendUnavailable`, `GazeBackend`, `landmark_xy`, `iris_center`, `eye_feature`, `eye_aspect_ratio`, `extract_mediapipe_feature`, `MediaPipeBackend`, `L2CSBackend`, `GazeFollowerBackend`, `BackendWorker`, `FrameHub`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --backends | `'mediapipe,l2cs'` | Comma-separated: mediapipe,l2cs,gazefollower |
| --method | `'rbf'` | 训练或处理参数，具体分支见本脚本 |
| --calibration-samples | `50` | 训练或处理参数，具体分支见本脚本 |
| --calibration-rounds | `2` | 训练或处理参数，具体分支见本脚本 |
| --min-calibration-samples | `10` | 训练或处理参数，具体分支见本脚本 |
| --test-samples | `80` | 训练或处理参数，具体分支见本脚本 |
| --rounds | `5` | 训练或处理参数，具体分支见本脚本 |
| --rbf-k | `6` | 训练或处理参数，具体分支见本脚本 |
| --calibration-timeout | `45.0` | 训练或处理参数，具体分支见本脚本 |
| --test-timeout | `12.0` | 训练或处理参数，具体分支见本脚本 |
| --settle-seconds | `1.2` | 训练或处理参数，具体分支见本脚本 |
| --test-settle-seconds | `0.8` | 训练或处理参数，具体分支见本脚本 |
| --primary-backend | `'mediapipe'` | 训练或处理参数，具体分支见本脚本 |
| --cam | `0` | 训练或处理参数，具体分支见本脚本 |
| --camera-width | `640` | 训练或处理参数，具体分支见本脚本 |
| --camera-height | `480` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-weights | `None` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-arch | `'ResNet50'` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-device | `'auto'` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-confidence | `0.5` | 训练或处理参数，具体分支见本脚本 |
| --mediapipe-detection-confidence | `0.5` | 训练或处理参数，具体分支见本脚本 |
| --mediapipe-tracking-confidence | `0.5` | 训练或处理参数，具体分支见本脚本 |
| --output-prefix | `None` | 输出文件或目录 |
| --output-dir | `None` | 输出文件或目录 |
| --no-record-video | `按 argparse 默认/位置参数规则` | 输入目录或文件 |
| --recording-fps | `30.0` | 训练或处理参数，具体分支见本脚本 |
| --recording-frame-stride | `1` | 训练或处理参数，具体分支见本脚本 |
| --recording-codec | `'mp4v'` | 训练或处理参数，具体分支见本脚本 |
