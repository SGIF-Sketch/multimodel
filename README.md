# Multimodel｜多模态平台交接

主程序在 `code/app_with_analysis/app.py`，集成手环、OpenBCI EEG、眼动及四场景状态分析。以本机研发目录为主线，部署副本和历史交付包单独阅读。实现链、质量门控、模型选择和实验路线见 [原理说明](原理说明.md)。

## 自定义训练与预测工作台（新增）

启动主服务后，点击首页“自定义训练与预测”，或访问 `http://127.0.0.1:5000/workbench`。

1. 上传 CSV（UTF-8 / GB18030）或 Excel `.xlsx` 特征表：每行一个样本，每列一个字段。
2. 选择分类或回归、真实目标列、输入特征及划分方式。受试者/设备重复测量建议按组划分，预测未来建议按时间划分。
3. 同时勾选多个算法进行真实训练。后台单任务进程队列运行，预处理仅在训练子集上拟合，所有算法使用相同划分。
4. 查看训练/测试指标，任选成功训练的模型，填写新样本或上传预测表；可直接切换另一个模型，无需重新训练。
5. 成功模型连同预处理、输入规则和指标自动保存到 `data/user_workbench/`，同一浏览器会话重启服务后仍可访问。模型不会覆盖四场景内置模型。

工作台不要求连接硬件；目前上传的是已经整理好的特征表，不接收原始脑电包、视频或外部 pickle/joblib 模型。测试指标用于比较所选算法，选择/调参后的业务效果仍需新数据检验。现有场景导出的预测等级不是人工真值标签。

首次安装或更新运行依赖：`python -m pip install -r requirements.txt`。单文件上限 10MB、20,000 行、60 列，输入最多 30 个特征。模型及数据按浏览器会话隔离；清除浏览器 Cookie 后会形成新会话，本版不提供账号恢复。

详细说明见 [自定义训练工作台](docs/custom_training_workbench.md)。

## 四个应用场景

| 场景 | 主要用途 | 当前首选输入 | 输出 |
| --- | --- | --- | --- |
| [模拟驾驶状态](应用场景-模拟驾驶.md) | 观察清醒度与疲劳风险变化 | EEG、眼动、手环 | 高疲劳风险 / 疲劳上升 / 清醒 |
| [智慧课堂](应用场景-智慧课堂.md) | 展示学习投入相关趋势 | EEG、眼动、手环 | 可能分散 / 状态波动 / 投入 |
| [认知负荷代理](应用场景-认知负荷.md) | 展示认知负荷任务相关状态趋势 | EEG、手环 | 稳定 / 激活 / 高负荷 |
| [静息放松](应用场景-静息放松.md) | 展示放松或压力条件的相似趋势 | 手环 | 压力激活 / 状态不确定 / 趋于放松 |

四个场景都先经过数据质量检查，并在需要时使用本次会话建立的 60 秒个人基线。系统只会选择当前可用模态对应的已验证模型；条件不足时显示“数据不足”，不会用规则分数代替模型结果。以上结果用于科研演示和趋势观察，不构成驾驶安全、教学评价、工作绩效、心理或医疗结论。

## 启动与运行输入

在本目录执行 `open_platform.bat` 或 `open_platform.ps1`，默认 `http://127.0.0.1:5000/`。Python 3.10 依赖见 `requirements.txt`；所有可覆盖路径与设备参数见 `code/app_with_analysis/runtime_config.py`。迁移设备时核对 `GANGLION_SERIAL_PORT`、`WRISTBAND_SERIAL_PORT`、`GANGLION_MAC_ADDRESS`、校准文件和模型位置，旧电脑 COM 编号不是硬件自动发现结果。

当前运行模型分为 EEG 注意力、眼动区域 mapper 和 `models/scenes` 场景模型。默认 Web 眼动 mapper 为 `fast_l2cs`，重模型在独立 worker 运行。场景分析先建立 60 秒个人基线，并按特征可用性和质量选择已验证的模型组合。

## 数据与版本

`code/scene_training` 是公开数据准备、训练和验证代码；`data/public_scene_training` 中原始归档、解压数据、特征缓存、失败候选和结果均服务于实习成果复现。`models/scenes` 是已经晋级的运行制品，不能用任意训练输出直接覆盖。各模型的特征顺序、来源、许可证和指标必须一起交接。

截至原 2026-09-01 记录，首选四场景来源分别为 MPD-DF、BBBD、CogWear、QoL_Stress；以本次读取的各场景 manifest 为最终配置依据。`delivery/multimodel_server_runtime` 及顶层 `deliverables` 快照具有各自配置，不自动代表此主版本。

既有 README 和报告中包含旧场景名称、旧模型优先级和日期性指标，保留供历史溯源。SpO₂ 已从当前场景融合和显示中移除；质量不足时展示“数据不足”，不能以设备连通或页面有图表代替模型可用性检查。运维细节见 `docs` 中已有说明，本次没有执行远程部署。

## GitHub 与本机文件清单

本 README 同时用于本机交接与 GitHub 阅读。上层 `project` 总览、原始数据、个人/设备校准、运行日志、训练图片/视频、未发布大模型和历史归档可能只在本机保留；没有纳入本仓库的路径标为“本地”，不能仅靠克隆仓库取得。各层索引保留其用途，Git 不自动上传这些材料。

本次同步包含已积累的设备/网页/四场景实现、公开数据训练脚本、达标运行模型及交接文档。`models/scenes` 和部署副本中的场景 joblib 随仓库保存；公开原始数据和其他大权重继续按 .gitignore 留在本机。新机器仍须按模型目录说明补齐被忽略的注意力/眼动大权重。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel`。返回 `上层说明`（本地：`../README.md`）；`交接总览`（本地：`../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

| 子目录 | 用途 |
| --- | --- |
| `.git/`（本地：`.git`） | Git 版本历史和索引（工具内部目录，保持原状）。 |
| [code/](code/README.md) | 服务端 Python 模块和前端资源的代码根；应用入口见下层 app.py，数据/模型由相对项目根加载。 |
| [data/](data/README.md) | 本模块所需的数据、配置、日志或实验输入/输出；逐项标明用途，不能整体当缓存删除。 |
| [delivery/](delivery/README.md) | `delivery` 在 `Multimodel` 中的子模块/数据分组；本层的实际文件和下级职责如下，保留原路径供代码引用。 |
| [deploy/](deploy/README.md) | 服务器运行、预检与反向代理配置和脚本。 |
| [docs/](docs/README.md) | 设计、部署、采集和交接说明。 |
| [models/](models/README.md) | 运行或研究模型及元数据；具体是否用于默认路径见每项用途和上层项目说明。 |
| [reference/](reference/README.md) | 设备手册与研究论文，解释信号、协议和方案依据。 |
| [部署相关/](%E9%83%A8%E7%BD%B2%E7%9B%B8%E5%85%B3/README.md) | 历史容器部署材料及依赖副本；与当前 deploy/delivery 目录分别核对，保留版本背景。 |

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [.dockerignore](.dockerignore) | Docker 构建上下文排除规则，控制拷入镜像的范围。 |
| [.gitignore](.gitignore) | Git 跟踪排除规则，不决定本地运行文件是否有用。 |
| [collect_top_camera_gaze.bat](collect_top_camera_gaze.bat) | 设置工作目录并启动屏幕上方机位眼动数据采集 Python 工具。 |
| [desktop_icon_platform.ico](desktop_icon_platform.ico) | 应用桌面图标/启动器视觉资源。 |
| [desktop_icon_platform.png](desktop_icon_platform.png) | 应用桌面图标/启动器视觉资源。 |
| [docker-compose.yml](docker-compose.yml) | Docker Compose 服务编排：端口、环境变量、数据/模型挂载、健康检查及可选 GPU。 |
| [Dockerfile](Dockerfile) | Docker 镜像构建步骤：基础环境、系统库/Python 依赖、代码复制和容器启动入口。 |
| [open_platform.bat](open_platform.bat) | 本机服务启动入口：设置项目目录/端口，启动对应应用并写运行日志。BAT 包装调用同目录 PowerShell 或 Python，具体页面看脚本。 |
| [open_platform.ps1](open_platform.ps1) | 本机服务启动入口：设置项目目录/端口，启动对应应用并写运行日志。参数与进程处理逻辑见下方脚本说明。 |
| [requirements.txt](requirements.txt) | Python 依赖及版本约束；按本目录功能安装，运行/训练/可选模型环境需区分。 |
| [原理说明.md](%E5%8E%9F%E7%90%86%E8%AF%B4%E6%98%8E.md) | 该项目/阶段的实现机制、模块协作、输入输出、版本与验证边界。 |
| `多模态演示平台demo.mp4`（本地：`多模态演示平台demo.mp4`） | 项目成果演示、采集或屏幕录制视频；用于交接展示与原始工作过程回溯，不自动等同在线识别输入。 |
| `屏幕录制 2026-07-24 135943.mp4`（本地：`屏幕录制 2026-07-24 135943.mp4`） | 项目成果演示、采集或屏幕录制视频；用于交接展示与原始工作过程回溯，不自动等同在线识别输入。 |
| `部署相关.zip`（本地：`部署相关.zip`） | 项目部署或演示材料的原始压缩归档，保留当时封装内容用于回溯；不代表当前主版本。 |

<!-- HANDOFF_ORIGINAL_DOCUMENT -->

## 原有说明（整理前正文）

以下保留整理前 README 内容，用于追溯已有操作说明与历史结论；其中日期、旧路径、旧版本和过去的测试结果不代表本次重新验证。新增的层级索引与原理说明以本文前部为入口。

# Multimodel 项目

这是已经减重后的多模态集成运行工作区。

## 当前状态

截至 2026-09-01，本机工作区是主运行版本，`delivery` 暂保留为部署兼容和代码测试副本：

- 主平台是 Flask + Socket.IO 本地 Web 应用，默认运行在 `http://127.0.0.1:5000/`。
- GSR 手环、OpenBCI Ganglion EEG、浏览器摄像头眼动、眼动校准和四场景被动状态分析已经接入主应用。
- 页面上方保留手环、脑电、眼动及脑地形图；下方可切换“模拟驾驶状态、智慧课堂、认知负荷代理、静息放松”。首次有效数据需要 60 秒个人基线，基线在本次会话的场景间复用，并由服务端固定后统一计算心率/GSR 基线特征。
- 手环血氧 SpO₂ 当前读数不可靠，已从前端显示和场景融合特征中移除；底层仍保留原始字节解析，方便以后硬件修复后恢复。
- 当前最佳九宫格眼动区域模型记录在 `models/gaze_region_pretrain/CURRENT_BEST_REGION_GAZE.json`：在当前 no-pre-video 策略下，306/306 个窗口覆盖，hard accuracy 为 75.8%。
- 主应用默认使用 `REGION_MAPPER_REQUEST=fast_l2cs`：这是 73.2% hard accuracy 的实时九宫格 mapper。它把 JIT 优化后的 L2CS 放到独立低频 worker 进程里运行，让摄像头、MediaPipe、眨眼、稳定度、JPEG 视频流和现有网页布局继续保持轻量主循环。
- 场景模型清单位于 `models/scenes`。模拟驾驶使用 MPD-DF，智慧课堂使用 BBBD；认知负荷代理已由模拟驾驶数据替换为 CogWear 的 Muse S 四通道脑电 + Empatica E4，静息放松已替换为 QoL_Stress 的手环 GSR+心率模型。
- 当前四个首选模型的受试者分组 macro-F1 依次为 0.671、0.667、0.782、0.941；对应 ROC-AUC 为 0.860、0.716、0.864、0.958，ECE 为 0.008、0.026、0.026、0.017。CogWear 使用 22 人、30 个会话、1,215 个 20 秒窗；QoL_Stress 使用 60 人、1,068 个 30 秒窗。训练和外层验证均按参与者隔离。每个运行目录同时保留指标、特征顺序、特征重要性、数据来源、许可证和适用边界；未达标候选只留在忽略的研发输出目录，不进入运行清单。
- 智慧课堂在 EEG 缺失或质量不合格时可降级到已验证的 BBBD 眼动+心率模型；历史 public EEGMAT + STEW EEG-only 模型继续作为 EEG 单模态降级路径。认知负荷代理首选 CogWear EEG+腕带模型，并保留 CogWear EEG-only、CL-Drive 三设备、Dryad 与 WESAD 降级模型；运行时会逐个核对模型所需的确切特征，再选择优先级最高的完整组合。
- 场景运行时只选择清单中实际存在且通过验证的模态组合；质量不合格或没有可用组合时显示“数据不足”，不会用规则分数冒充模型结果。
- 只有在做高精度测试时再使用 `REGION_MAPPER_REQUEST=current_best`。它的 hard accuracy 是 75.8%，但实时运行更重。想要最顺滑的 MediaPipe-only fallback，可以用 `REGION_MAPPER_REQUEST=realtime_mediapipe`。

当前交接说明在 `docs/reports/current_progress_2026-06-29.md`。
远程部署预检与运维检查见 `docs/remote_operations_runbook.md`，服务器部署步骤见 `docs/deployment_server.md`。

## 目录说明

- `code/app_with_analysis/` - 主 Flask + Socket.IO 应用，包含 EEG、GSR、眼动和四场景分析。
- `code/scene_training/` - 公开数据下载、特征提取、受试者分组验证和模型导出代码；不参与日常一键启动。
- `code/app_with_analysis/runtime_config.py` - 运行路径、端口、设备默认值、worker 调参项。
- `code/experiments/L2CS_Net/l2cs/model.py` - 运行时 L2CS 后端需要的最小模型定义。
- `code/region_gaze_test/live_region_mappers.py` - 运行时九宫格眼动区域 mapper 加载器。
- `models/attention/current/` - 当前运行用 EEG 注意力模型和元数据。
- `models/scenes/` - 四场景模型清单、通过验证的推理模型、特征顺序、指标和来源说明。
- `models/gaze/` - 本地 L2CS 运行权重。
- `models/gaze_region_pretrain/` - 当前运行用眼动区域 mapper 和 current-best 指针。
- `reference/manuals/` - OpenBCI 和设备手册。
- `reference/papers/` - EEG 与注意力检测相关论文。
- `docs/proposals/` - 方案和规划文档。
- `docs/reports/` - 工作总结和交接文档。

已从活跃目录移除：

- 旧 standalone app、只采集流程、眼动预训练实验、公共数据集准备输出、保存的视频/眼动运行记录、历史本地备份。
- 减重前的源码状态已保存在 git commit `9e93a6b`。

## 启动主应用

建议使用 Python 3.10。第一次部署或换机器时先安装依赖：

```powershell
cd E:\project\Multimodel
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如果部署到 Linux 服务器，摄像头/OpenCV/MediaPipe 可能还需要系统库，例如 `libgl1`、`libglib2.0-0`。如果服务器要用 GPU 跑 L2CS，先按服务器 CUDA 版本安装对应的 `torch` 和 `torchvision`，再装其余依赖。

打开 PowerShell：

```powershell
cd E:\project\Multimodel
.\open_platform.ps1
```

然后打开：

```text
http://127.0.0.1:5000/
```

当前默认眼动 mapper 是 `fast_l2cs`，所以正常 Web 演示不需要额外设置环境变量：

```powershell
cd E:\project\Multimodel
.\open_platform.ps1
```

L2CS 后端默认启用 TorchScript/JIT 优化。如果要临时对比旧的 eager PyTorch 路径：

```powershell
$env:L2CS_JIT_ENABLED = "0"
.\open_platform.ps1
```

这仍然使用 `5000` 端口；当前 Web 路径不使用 `5001`。

可移植运行配置集中在 `code/app_with_analysis/runtime_config.py`。常用覆盖项如下：

```powershell
$env:MULTIMODEL_PROJECT_ROOT = "E:\project\Multimodel"
$env:PORT = "5000"
$env:GANGLION_SERIAL_PORT = "COM5"
$env:GANGLION_MAC_ADDRESS = "EA:C7:BB:A3:B3:D9"
$env:GANGLION_OTHER_INFO = "fw:2"
$env:WRISTBAND_SERIAL_PORT = "COM6"
$env:GAZE_CALIBRATION_FILE = "code\app_with_analysis\gaze_calibration.json"
```

`open_platform.ps1` 启动服务时会自动设置 `MULTIMODEL_PROJECT_ROOT`。

如果要强制使用更重但精度更高的 current-best 眼动区域模型：

```powershell
cd E:\project\Multimodel
$env:REGION_MAPPER_REQUEST = "current_best"
.\open_platform.ps1
```

如果要使用最顺滑的 MediaPipe-only fallback：

```powershell
$env:REGION_MAPPER_REQUEST = "realtime_mediapipe"
.\open_platform.ps1
```

如果想在不在意运行速度时同时比较前两个融合 mapper：

```powershell
$env:REGION_MAPPER_REQUEST = "top2"
.\open_platform.ps1
```

## 眼动运行逻辑

- 点击“启动眼动”后由浏览器申请摄像头权限并发送限频 JPEG 帧；允许权限后，画面、眨眼、稳定度和九宫格结果均通过同一 Socket.IO 会话返回。
- `fast_l2cs` 是默认 Web mapper。它融合 L2CS/all 和 MediaPipe/all 特征，使用 `extra_trees_160`，默认启用 JIT 优化后的 L2CS 推理，并且不把 L2CS 放在 Flask 主线程里跑。
- 服务端负责 MediaPipe FaceMesh、眨眼次数、眨眼频率、稳定度和九宫格特征处理，不保存摄像头原始画面。
- L2CS worker 低频运行，并返回最新有效九宫格结果，不阻塞视频刷新。`REGION_WORKER_INTERVAL_SECONDS=0.5` 是默认提交间隔，`L2CS_JIT_ENABLED=0` 可关闭 JIT，`L2CS_TORCH_THREADS=6` 是默认 CPU 线程数。
- 最新眼动样本会在前端 data attributes 中携带 worker latency、L2CS end-to-end latency、L2CS model-inference latency 和 JIT status，方便快速检查运行负载。
- 场景分析只使用通过质量门控的最新眼动特征；设备缺失时仅可降级到模型清单中已经通过验证的组合。
- 前端眼动面板布局保持不变。校准仍然使用全屏九点流程，并等待 Space 后采样。
- 本地模型 artifact：`models/gaze_region_pretrain/realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1/realtime_l2cs_all_mediapipe_all_extra_trees_160_shots4_v1.joblib`。

当前本地运行测量：

- `fast_l2cs`：73.2% hard accuracy，覆盖 306/306 个窗口；特征就绪后 mapper prediction median 约 16 ms。
- `current_best`：75.8% hard accuracy，覆盖 306/306 个窗口；特征就绪后 mapper prediction median 约 285 ms。
- 之前 eager L2CS full-frame inference 约 290 ms/frame；JIT 优化路径在本地隔离测试中约 183-197 ms/frame，输出差异约 1e-6。保存视频主循环压测里，`0.5s` 是当前默认的平衡点；`0.2s` 没有带来足够多的完成结果，CPU 压力更大，不建议默认使用。

## 版本边界

建议纳入 git：

- 主应用源码和最小运行 helper。
- 启动脚本，例如 `open_platform.ps1` 和 `code/app_with_analysis/start_server.ps1`。
- 轻量模型元数据、metrics、feature-importance CSV、current-best JSON 指针。
- `models/scenes/` 下已经晋级的场景推理模型；这些小型 `.joblib` 是本机主应用的必需依赖，已在 `.gitignore` 中单独放行。
- 应用需要的本地浏览器 vendor 依赖。

建议保留在本地或外部 artifact 存储：

- 原始 EEG、摄像头、公共数据集文件。
- 第三方数据集仓库 clone 和生成的 feature/data 目录。
- 运行日志、生成媒体、缓存、虚拟环境。
- 除 `models/scenes/` 已晋级模型外的 `.joblib`、`.pkl`、`.pt`、`.pth`、`.onnx` 等大型权重和 checkpoint；当前眼动等本地 artifact 仍留在工作区，不纳入 git。

## 注意事项

- OpenBCI GUI 和这个 Web 应用不能同时占用同一个 Ganglion/BLED112 串口连接。
- 手环通常是 `COM6`。
- OpenBCI BLED112 适配器通常是 `COM5`。
- 办公状态和休息恢复的 CL-Drive 三设备首选模型使用 CC BY-NC 4.0 数据，WESAD 手环降级模型也受科研、非商业使用及署名限制；商业交付必须移除这些路径，或使用许可兼容/自有数据重新训练。
- 办公模型把 CL-Drive 中安静基线与 Paas 5-9 高负荷窗口迁移为被动负荷代理；恢复模型把安静基线端点与高负荷窗口迁移为回稳准备度代理。源任务不是办公室或医学恢复，界面结果不能解释为工作绩效、心理状态或医疗结论。
- 四场景结果仅用于科研演示和工程原型：模拟驾驶不能作为真实车辆告警，办公状态和休息恢复不能作为医疗或心理诊断。
