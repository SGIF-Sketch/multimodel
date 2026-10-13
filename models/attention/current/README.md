# current｜本层交接说明

当前模型/清单指针；manifest 指定实际制品及优先级，应连同目标目录整体交接。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/models/attention/current`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

本层没有子目录。

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| `attention_model.joblib`（本地：`attention_model.joblib`） | EEG 注意力推理模型，与本目录特征列和元数据共同加载。 |
| [eeg_domain_reference.json](eeg_domain_reference.json) | 结构化运行配置、样本索引或实验记录。 顶层字段：`version`, `feature_transform`, `score`, `feature_names`, `features`, `thresholds`, `training_score_summary`。 |
| [feature_importance.csv](feature_importance.csv) | 模型各输入特征的重要性/效应统计，列名与 feature_names 对照。 首行列/标记：feature, importance。 |
| `feature_names.joblib`（本地：`feature_names.joblib`） | EEG 注意力推理模型，与本目录特征列和元数据共同加载。 |
| [metrics.json](metrics.json) | 该制品的训练/分组验证指标和选择结果，不表示本次复测。 顶层字段：`run_name`, `final_feature_set`, `final_features`, `input_rows`, `sources`, `feature_sets`。 |
