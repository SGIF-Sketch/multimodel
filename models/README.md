# models｜本层交接说明

运行或研究模型及元数据；具体是否用于默认路径见每项用途和上层项目说明。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/models`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

| 子目录 | 用途 |
| --- | --- |
| [attention/](attention/README.md) | EEG 注意力模型及其特征、质量和域参考元数据。 |
| [gaze/](gaze/README.md) | L2CS 眼动预训练权重。 |
| [gaze_backbone_pretrain/](gaze_backbone_pretrain/README.md) | 眼动骨干预训练模型的预留路径；当前文件是否存在以下表为准。 |
| [gaze_region_pretrain/](gaze_region_pretrain/README.md) | 九宫格区域 mapper 与最佳模型指针，需和对应 L2CS/MediaPipe 特征匹配。 |
| [scenes/](scenes/README.md) | 四类场景的运行清单、模型变体、指标、特征顺序和来源说明。 |

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
