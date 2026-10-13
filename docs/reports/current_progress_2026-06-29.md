# Multimodel 当前进度交接

日期：2026-06-29

## 一句话状态

项目已进入集成原型阶段：主平台可以本地运行，已经接入 GSR 手环、OpenBCI EEG、USB 摄像头眼动、九宫格眼动区域识别、EEG 注意力模型和质量降级逻辑。下一阶段重点不是继续堆实验，而是固化演示版本、做真实设备闭环采集，并把可版本化资产和本地数据产物分开。

## 已确认可用

- 主平台入口：`E:\project\Multimodel\open_platform.ps1`
- 本地页面：`http://127.0.0.1:5000/`
- 当前服务检查：2026-06-29 已确认端口 5000 返回 HTTP 200，页面包含 OpenBCI 与注意力模块。
- 语法检查：`app.py`、`eeg_attention_features.py`、`live_region_mappers.py` 已通过 `py_compile`；旧 benchmark 脚本已从当前运行树移除。
- EEG 质量门控 smoke test：`test_eeg_quality_scenarios.py` 已跑通；无佩戴、饱和、低幅噪声、工频干扰会降级，类生理信号会进入模型。

## 主平台

核心文件：

- `code/app_with_analysis/app.py`
- `code/app_with_analysis/templates/index.html`
- `code/app_with_analysis/eeg_attention_features.py`
- `open_platform.ps1`

当前能力：

- GSR、心率、血氧由浏览器 Web Serial 解析并展示。
- OpenBCI Ganglion 由 BrainFlow 后端采集，通过 Socket.IO 推送 EEG 波形。
- EEG 在线提取 20 个 band-power 特征，并附带质量分、基线状态、工频/肌电干扰指标、domain shift 指标。
- 眼动支持 MediaPipe 基础方向、九宫格校准、区域 mapper 输出、校准纠偏。
- 注意力分析支持规则模式和模型模式；当 EEG 缺失、低质量或 domain shift 严重时自动降级到规则分析。

注意：

- 主平台默认 `REGION_MAPPER_REQUEST=fast_l2cs`，使用 L2CS/all + MediaPipe/all 的实时九宫格 mapper；L2CS 在独立 worker 中低频运行，并默认启用 TorchScript/JIT 推理优化。
- L2CS worker 默认提交间隔为 `REGION_WORKER_INTERVAL_SECONDS=0.5`。保存视频主循环压测里 `0.5s` 比 `0.8s` 更新更快且不卡；`0.2s` 额外提交较多但完成结果没有明显增加，不建议默认使用。
- 前端注意力分析不再固定等待 8 秒；眼动坐标、眨眼统计和 `region_status=ok` 到齐后立即开始，8 秒仅作为区域 worker 仍在预热时的兜底。
- 眼动最新样本已收敛到单一前端状态，避免画面显示、校准采样、注意力输入各自维护状态；后端眨眼频率只在真实新增眨眼时写入 30 秒滑动窗口。
- 手环生理数据 gate 已允许 GSR 基线或 HR 基线任一可用时参与兜底，同时仍拦截高运动和严重低质量信号。
- 若要临时回退旧的 eager PyTorch L2CS，可在启动前设置：`$env:L2CS_JIT_ENABLED = "0"`。
- 若要展示最高精度眼动区域模型，可在启动前设置：

```powershell
$env:REGION_MAPPER_REQUEST = "current_best"
.\open_platform.ps1
```

- 若要同时看前两名融合模型，可设置：

```powershell
$env:REGION_MAPPER_REQUEST = "top2"
.\open_platform.ps1
```

## 眼动区域模型

当前最佳指针：

- `models/gaze_region_pretrain/CURRENT_BEST_REGION_GAZE.json`

当前最佳结果：

- hard accuracy：75.8%
- coverage：306/306 windows
- 协议：leave-run-out / few-shot
- shots_per_region：4
- 特征：`l2cs/all+mediapipe/all`
- 模型：`soft_vote_tree_svc`
- 数据策略：排除低质量 pre-video baseline `20260616_114324`

主要短板：

- 中间一行仍弱，尤其 `middle_left`、`center`、`middle_right`。
- 后续若继续采集眼动数据，优先补中间一行，并保持摄像头、坐姿、屏幕位置稳定。

替换 current-best 的规则：

- 必须沿用当前 no-pre-video 数据策略。
- 必须覆盖 306/306 windows。
- hard accuracy 必须超过 75.8%。

## EEG 注意力模型

当前运行模型：

- `models/attention/current`
- run name：`public_eegmat_stew_eeg_only_v1`
- 特征：20 个 EEG band-power 特征
- 训练来源：EEGMAT + STEW 公共数据
- grouped public macro F1：约 0.683

工程定位：

- 当前 EEG 模型是公共数据弱监督基线，不应宣称为本地课堂注意力真实准确率。
- MILimbEEG/OpenBCI 公共数据主要用于设备域鲁棒性和质量门控验证，不是注意力标签准确率验证。
- `eeg_domain_reference.json` 用于运行时 domain shift 检查；严重偏移时降级到规则分析。

建议的真实设备下一步：

- 采集 60 秒睁眼静息。
- 采集 60 秒安静专注任务。
- 采集 60 秒放松或分心任务。
- 先只做质量和标签同步验证，不立刻混入训练集。

## 版本边界

建议纳入版本管理：

- 应用代码、实验脚本和启动脚本。
- `code/app_with_analysis/static/vendor/` 下的本地浏览器依赖。
- `models/**/metrics.json`、`feature_importance.csv`、`metadata.json`、current-best 指针 JSON。
- `data/**/README.md` 这类轻量 provenance 文档。

继续保持本地或外部 artifact：

- 原始公共数据、摄像头视频、EEG 原始导出。
- `data/public_openbci_test/repos/` 下的第三方仓库缓存。
- `.joblib`、`.pt`、`.pth`、`.onnx` 等模型权重。
- `data/logs/` 运行日志和 PID 文件。

本次已补充：

- `.gitignore` 增加 `data/public_openbci_test/repos/**`，避免第三方数据仓库 README 重新冒出来。
- `README.md` 增加当前状态、推荐启动方式、眼动 mapper 切换方式和版本边界说明。

## 待确认入库清单

优先考虑：

- `code/app_with_analysis/eeg_attention_features.py`
- `code/app_with_analysis/train_eeg_attention_fusion.py`
- `code/app_with_analysis/run_eeg_attention_experiments.py`
- `code/app_with_analysis/test_eeg_quality_scenarios.py`
- `code/app_with_analysis/test_openbci_public_model.py`
- `code/app_with_analysis/prepare_*_public_dataset.py`
- `code/app_with_analysis/static/vendor/`
- `open_platform.ps1`
- `open_platform.bat`
- `models/attention/**/metrics.json`
- `models/attention/**/feature_importance.csv`
- `models/attention/current/eeg_domain_reference.json`
- `models/gaze_region_pretrain/CURRENT_BEST_REGION_GAZE.json`

暂不确定：

- `fake_model_runner.py` 看起来是终端演示氛围脚本，不属于主平台能力；是否保留等后续指示。
- 大量 reprocessed run 的 `README.md` 是否全部入库，取决于是否要把每次数据采集 provenance 都纳入 git。

## 建议下一步

用户下一次指示前建议停在这里。后续可以按以下顺序推进：

1. 选择一批文件做正式 staging，不提交大数据和模型权重。
2. 做一次真实设备端到端验收：GSR + OpenBCI + 摄像头 + 注意力输出。
3. 采集个人 EEG 三段基线，先做质量报告。
4. 保持主平台默认 eye mapper 为 `fast_l2cs`；只有做最高精度离线式演示时再临时切到 `current_best`。
