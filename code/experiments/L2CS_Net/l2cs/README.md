# l2cs｜本层交接说明

L2CS 神经网络结构模块，用于加载对应预训练眼动权重。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/code/experiments/L2CS_Net/l2cs`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

本层没有子目录。

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [model.py](model.py) | L2CS 眼动网络结构（骨干及 gaze 输出头），用于加载 gaze360 预训练权重。 |

## 脚本接口与参数

### model.py

主要接口/类：`L2CS`。
