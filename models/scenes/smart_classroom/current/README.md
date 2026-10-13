# current｜本层交接说明

当前模型/清单指针；manifest 指定实际制品及优先级，应连同目标目录整体交接。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/models/scenes/smart_classroom/current`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../../../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

本层没有子目录。

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [manifest.json](manifest.json) | 文件/样本/模型清单，记录路径、版本、划分或可用模型选择。 顶层字段：`schema_version`, `scene_id`, `name`, `description`, `icon`, `version`, `score_label`, `score_direction`, `window_seconds` 等。 |

## 使用与数据约定

本清单保存的模型选择记录（字段缺失时不推测）：

| 变体 | 优先级 | 需要的模态 | 模型位置 |
| --- | --- | --- |
| eeg_eye_wrist_bbbd | 10 | ['eeg', 'eye', 'wrist'] | ../bbbd-eeg-eye-wrist-v3/model.joblib |
| eye_wrist_bbbd | 40 | ['eye', 'wrist'] | ../bbbd-eye-wrist-v2/model.joblib |
| legacy_eeg | 50 | ['eeg'] | ../../../attention/current/attention_model.joblib |
