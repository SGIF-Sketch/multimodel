# 场景与公开数据优化记录（2026-09-01）

## 已实施结果

| 场景 | 当前首选模型 | 公开数据与许可证 | 受试者 / 窗口 | grouped macro-F1 / ROC-AUC / ECE | 适用边界 |
| --- | --- | --- | ---: | ---: | --- |
| 模拟驾驶状态 | `eeg_eye_wrist_mpddf` | MPD-DF，CC BY 4.0 | 50 / 35,781 | 0.671 / 0.860 / 0.008 | 模拟驾驶科研展示，不是车辆安全告警 |
| 智慧课堂 | `eeg_eye_wrist_bbbd` | BBBD experiment 2，CC BY 4.0 | 29 / 4,211 | 0.667 / 0.716 / 0.026 | 教育视频条件关联，不判断知识掌握或是否走神 |
| 认知负荷代理 | `eeg_wrist_cogwear` | [CogWear / PhysioNet](https://physionet.org/content/consumer-grade-wearables/1.0.0/)，ODbL 1.0 | 22 / 1,215 | 0.782 / 0.864 / 0.026 | 静息基线与 Stroop 任务关联，不是办公绩效验证 |
| 静息放松 | `wrist_qol_stress` | [QoL_Stress / Zenodo](https://zenodo.org/records/20757481)，CC BY 4.0 | 60 / 1,068 | 0.941 / 0.958 / 0.017 | 引导放松与随后压力任务关联，不是恢复速度、睡眠或医疗结论 |

所有指标均来自按参与者隔离的外层验证，并在训练折内部按参与者完成概率校准；同一人的不同时间窗不会同时进入训练折和测试折。

## 为什么替换原场景数据

原“办公状态”和“休息恢复”首选都来自 CL-Drive 模拟驾驶。它的同步 EEG、眼动、EDA 和 ECG 很完整，但源任务与两个目标场景均有明显语义距离。

- 认知负荷改用 CogWear。数据直接包含静息基线和 Stroop 认知负荷，Muse S 的 AF7/AF8/TP9/TP10 与本机四通道额区/颞区布局近似，并同时提供 Empatica E4 EDA/BVP。原始 EEG 重新经过项目线上同一套 Welch 特征提取器，没有使用只在公开数据中存在的特征。
- “休息恢复”改名为“静息放松”，改用 QoL_Stress。该数据的引导放松条件比模拟驾驶安静端点更贴近展示目标；固定阶段顺序不能支持纵向恢复速度，所以界面、标签和边界说明均不再作恢复表述。
- CL-Drive 仍保留为通过验证的低优先级降级模型，不删除其可用价值。

## 其他公开数据评估

| 数据集 | 匹配度 | 当前决定 |
| --- | --- | --- |
| [Neurophysiological Dataset of Stress Resilience During HCI](https://www.physionet.org/content/neuro-stress-resilience-hci/1.0.0/) | 35 人，Rest/Working/Stress/Recovery，多设备同步，语义很好 | 已完成项目内严格候选训练，但完整三设备候选未过固定验证门槛，不晋级 |
| [SWELL-KW](https://www.cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html) | 25 人、真实知识工作、打断/时间压力/放松，办公语义最佳 | DANS 下载端点在当前网络触发自动访问挑战；保留为以后可人工取得原文件时的候选，不用绕过访问保护 |
| [WESAD](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) | 15 人，腕带胸带，静息/压力/愉悦 | 已作为腕带降级路径；人数和任务匹配度低于本次新首选 |
| [TILES-2018](https://tiles-data.isi.edu/) | 212 名医院工作人员、约 10 周，真实工作环境 | 需要数据使用协议且体量约百 GB，更适合后续正式研究，不适合作为当前可复现交付依赖 |
| [Wearable Device Dataset from Induced Stress and Structured Exercise Sessions](https://physionet.org/content/wearable-device-dataset/1.0.0/) | 36 名压力参与者、E4、压力任务与静息交替 | 是可行的腕带备选；QoL_Stress 人数更多且已有放松条件，因此暂不替换当前首选 |

## 运行逻辑同步优化

- 眼动稳定度统一在归一化坐标上计算，旧的乘 1000 坐标只保留给兼容输出。
- 浏览器与服务端都采用首次 60 秒固定腕带基线；服务端重新计算 `hr_delta_baseline` 和 `gsr_arousal_z`，不信任客户端残留或漂移基线。
- 模型选择同时检查模态质量和确切特征完整性；缺少 GSR 时可以选择 CogWear EEG-only，而不会先选中 EEG+腕带模型再报错。
- 平滑分数、连续等级状态按“场景 + 模型变体”隔离；模型升级或降级不再继承另一模型的分数尺度。
- 等级阈值按模型变体的校准决策边界生成，不再让不同标签映射的模型共用一个全局阈值。
- 页面把输出称为“模型指数”和“相对敏感度”，展示数据来源、许可证与目标域差距；会话平均值只在当前场景内计算。

## 无本地真实数据时的使用原则

当前版本可以用于设备联调、交互演示、趋势探索和公开数据方法复现。公开数据的跨人内部验证不能替代本机硬件、目标人群和真实使用环境的外部验证，因此不能把指数解释为生产力、知识掌握、驾驶安全、康复速度或健康诊断。未来一旦能取得少量本地数据，优先用途应是外部验证和校准，而不是立即重新训练复杂模型。
