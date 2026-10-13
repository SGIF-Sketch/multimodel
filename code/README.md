# code｜本层交接说明

服务端 Python 模块和前端资源的代码根；应用入口见下层 app.py，数据/模型由相对项目根加载。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/code`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

| 子目录 | 用途 |
| --- | --- |
| [app_with_analysis/](app_with_analysis/README.md) | 多模态 Flask/Socket.IO 主应用、设备后端、场景推理和契约测试。 |
| [experiments/](experiments/README.md) | `experiments` 在 `Multimodel/code` 中的子模块/数据分组；本层的实际文件和下级职责如下，保留原路径供代码引用。 |
| [region_gaze_test/](region_gaze_test/README.md) | 眼动区域 mapper 的运行加载及屏幕上方机位采集/验证工具。 |
| [scene_training/](scene_training/README.md) | 公共场景数据下载、预处理、训练、分组评估和达标制品导出。 |

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
