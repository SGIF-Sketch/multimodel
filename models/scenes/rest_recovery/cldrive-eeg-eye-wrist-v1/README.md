# cldrive-eeg-eye-wrist-v1｜本层交接说明

`cldrive-eeg-eye-wrist-v1` 场景模型变体/实验结果，模型、特征顺序、指标和来源卡共同组成制品。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/models/scenes/rest_recovery/cldrive-eeg-eye-wrist-v1`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

本层没有子目录。

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [feature_importance.csv](feature_importance.csv) | 模型各输入特征的重要性/效应统计，列名与 feature_names 对照。 首行列/标记：feature, importance。 |
| [feature_names.json](feature_names.json) | 推理输入特征名称及严格排列顺序，须与同目录模型一致。 顶层为列表，共 6 项。 |
| [metrics.json](metrics.json) | 该制品的训练/分组验证指标和选择结果，不表示本次复测。 顶层字段：`scene_id`, `variant_id`, `window_seconds`, `stride_seconds_training`, `class_score_map`, `source`, `label_semantics`, `status`, `selected_model` 等。 |
| [model.joblib](model.joblib) | 场景运行模型制品；加载时严格使用同目录 feature_names、metrics、model_card 及 current/manifest 的选择约束。 |
| [model_card.json](model_card.json) | 模型用途、来源、标签、数据划分、指标及适用/许可边界。 顶层字段：`scene_id`, `version`, `source`, `feature_names`, `validation`, `limitations`。 |
