# gaze_region_pretrain｜本层交接说明

九宫格区域 mapper 与最佳模型指针，需和对应 L2CS/MediaPipe 特征匹配。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/models/gaze_region_pretrain`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

| 子目录 | 用途 |
| --- | --- |
| [realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1/](realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1/README.md) | 眼动区域 mapper `realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1` 的训练后模型制品，对应特征/shot/分类器组合由名称及最佳模型指针说明。 |
| [realtime_mediapipe_all_extra_trees_160_shots4_v1/](realtime_mediapipe_all_extra_trees_160_shots4_v1/README.md) | 眼动区域 mapper `realtime_mediapipe_all_extra_trees_160_shots4_v1` 的训练后模型制品，对应特征/shot/分类器组合由名称及最佳模型指针说明。 |
| [reprocessed_no_prevideo_l2cs_all_mediapipe_all_soft_vote_tree_svc_shots4_v1/](reprocessed_no_prevideo_l2cs_all_mediapipe_all_soft_vote_tree_svc_shots4_v1/README.md) | 眼动区域 mapper `reprocessed_no_prevideo_l2cs_all_mediapipe_all_soft_vote_tree_svc_shots4_v1` 的训练后模型制品，对应特征/shot/分类器组合由名称及最佳模型指针说明。 |
| [reprocessed_no_prevideo_l2cs_all_mediapipe_all_stack_tree_svc_logistic_shots4_v1/](reprocessed_no_prevideo_l2cs_all_mediapipe_all_stack_tree_svc_logistic_shots4_v1/README.md) | 眼动区域 mapper `reprocessed_no_prevideo_l2cs_all_mediapipe_all_stack_tree_svc_logistic_shots4_v1` 的训练后模型制品，对应特征/shot/分类器组合由名称及最佳模型指针说明。 |

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [CURRENT_BEST_REGION_GAZE.json](CURRENT_BEST_REGION_GAZE.json) | 最佳眼动区域模型及候选/运行制品路径指针。 顶层字段：`name`, `created_at`, `hard_accuracy`, `hard_accuracy_percent`, `accepted_windows`, `total_windows`, `coverage`, `protocol`, `shots_per_region` 等。 |
