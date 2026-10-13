# region_gaze_test｜本层交接说明

眼动区域 mapper 的运行加载及屏幕上方机位采集/验证工具。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/code/region_gaze_test`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

本层没有子目录。

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [live_region_mappers.py](live_region_mappers.py) | 装载和组合九宫格眼动区域 mapper，连接 L2CS/MediaPipe 特征与已保存的分类器。 |
| [screen_top_gaze_collector.py](screen_top_gaze_collector.py) | 屏幕上方机位的眼动校准/采样工具，按目标点收集特征、试次和元数据，供区域映射评估使用。 |
| [test_screen_top_gaze_collector.py](test_screen_top_gaze_collector.py) | 屏幕上方机位采集工具的校准/试次与数据契约回归。 |

## 脚本接口与参数

### live_region_mappers.py

主要接口/类：`RegionMapperPrediction`, `parse_combo`, `summarize_frame_features`, `class_probabilities`, `LiveRegionMapper`, `resolve_mapper_specs`, `load_region_mappers`。

### screen_top_gaze_collector.py

主要接口/类：`Target`, `TrialSpec`, `sanitize_label`, `split_mode_counts`, `shuffle_without_adjacent_duplicates`, `build_schedule`, `schedule_summary`, `LabeledFrameRecorder`, `make_context`, `draw_grid`, `wait_for_space`, `settle_for_trial`, `collect_trial`, `summarize_trial`。


下表从源码 `add_argument` 声明读取；含常量名的默认值在脚本顶部定义。说明的是调用方式，本次没有执行。

| 参数 | 默认值/要求 | 说明 |
| --- | --- | --- |
| --session-label | `'top_camera'` | 训练或处理参数，具体分支见本脚本 |
| --participant-state | `'alert'` | 训练或处理参数，具体分支见本脚本 |
| --attention-label | `'normal_attention'` | 训练或处理参数，具体分支见本脚本 |
| --note | `[]` | 训练或处理参数，具体分支见本脚本 |
| --duration | `6.0` | Seconds recorded per fixation window. |
| --settle-seconds | `1.2` | 训练或处理参数，具体分支见本脚本 |
| --break-every | `12` | 训练或处理参数，具体分支见本脚本 |
| --stable-ratio | `0.7` | 训练或处理参数，具体分支见本脚本 |
| --seed | `20260728` | 训练或处理参数，具体分支见本脚本 |
| --min-l2cs-samples | `5` | 训练或处理参数，具体分支见本脚本 |
| --max-retries | `1` | 训练或处理参数，具体分支见本脚本 |
| --backends | `'mediapipe,l2cs'` | 训练或处理参数，具体分支见本脚本 |
| --cam | `0` | 训练或处理参数，具体分支见本脚本 |
| --camera-api | `'auto'` | 训练或处理参数，具体分支见本脚本 |
| --camera-width | `640` | 训练或处理参数，具体分支见本脚本 |
| --camera-height | `480` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-device | `'cuda'` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-weights | `None` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-arch | `'ResNet50'` | 训练或处理参数，具体分支见本脚本 |
| --l2cs-confidence | `0.5` | 训练或处理参数，具体分支见本脚本 |
| --mediapipe-detection-confidence | `0.5` | 训练或处理参数，具体分支见本脚本 |
| --mediapipe-tracking-confidence | `0.5` | 训练或处理参数，具体分支见本脚本 |
| --output-dir | `None` | 输出文件或目录 |
| --no-record-video | `按 argparse 默认/位置参数规则` | 输入目录或文件 |
| --recording-fps | `30.0` | 训练或处理参数，具体分支见本脚本 |
| --recording-frame-stride | `1` | 训练或处理参数，具体分支见本脚本 |
| --recording-codec | `'mp4v'` | 训练或处理参数，具体分支见本脚本 |
| --dry-run | `按 argparse 默认/位置参数规则` | Print and validate the schedule without opening hardware. |

### test_screen_top_gaze_collector.py

主要接口/类：`ScreenTopGazeCollectorTests`。
