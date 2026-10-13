# 手环信号处理现状与优化建议

日期：2026-06-29

## 当前代码链路

手环相关逻辑主要在 `code/app_with_analysis/templates/index.html`：

- 浏览器通过 Web Serial 直连串口，串口参数为 `115200 8N1`。
- 数据帧按 19 字节解析：`0xFA` 头、16 字节 payload、1 字节 checksum、`0xAF` 尾。
- payload 当前解释为：
  - bytes 1-2：`gsrRaw`
  - bytes 3-8：三轴加速度
  - bytes 9-14：三轴陀螺仪
  - byte 15：HR
  - byte 16：SpO2
- 前端每 50 ms 左右更新数字显示；折线图保留 200 个点。
- 注意力分析每秒读取页面上的 `gsr/hr/spo2` 当前值，发给后端 `analyze_attention`。

后端相关逻辑在 `code/app_with_analysis/app.py`：

- `calculate_features()` 直接保存当前 `gsr/hr/spo2`。
- `stress_level = min(1, gsr / 2000)`。
- 规则分析中，GSR 按 `gsr / 4000` 映射为紧张因子，再用倒 U 形曲线加分。
- HR 按 `(hr - 60) / 80` 映射为紧张因子，同样倒 U 加分。
- SpO2 当前基本只是入特征，不在规则分析里真正参与。

## 主要问题

1. checksum 只计算了 `sumOk`，没有拒绝坏包。
2. 现在用的是瞬时原始值，没有时间戳、采样率估计、窗口统计、滤波、基线或质量分。
3. GSR 单位不明确。代码把 `gsrRaw` 当 0-4000 的生理强度使用，但没有转换到皮肤电导单位或做个人归一化。
4. 加速度和陀螺仪只显示，不参与运动伪迹判定。
5. HR/SpO2 的 0 值、佩戴不良、手指未放好、运动期间读数不稳，当前都会被当成有效输入。
6. 手环数据没有持久化，后面无法复盘“这一段注意力结果为什么变化”。
7. GSR 表示的是自主神经唤醒，不等同于注意力。直接给注意力加分风险较高。

## 文献要点

- EDA/GSR 通常要区分 tonic/SCL 和 phasic/SCR。推荐特征包括 SCR 幅度、SCR 频率、恢复时间、SCL 均值等，而不是只看一个原始瞬时值。
- 常见 EDA 信号调理包括降采样、tonic/phasic 分解、低通去高频噪声、伪迹检测、缺失值处理和个体内标准化。
- cvxEDA 将皮肤电导建模为 phasic、tonic 和噪声三部分，适合离线或准实时提取更可靠的 phasic/tonic 指标。
- 可穿戴 EDA 在真实场景中很容易受运动、皮肤-电极接触和温度影响；运动伪迹检测应进入处理管线。
- PPG/HR 和 SpO2 也高度受运动、低灌注、传感器错位影响；没有 PPG 原始波形或 IBI 时，不应声称已经有 HRV。

## 优化路线

### 第一阶段：低风险修正

- checksum 不通过时丢包，并显示坏包率。
- 为每个样本保存 `timestamp`、`gsrRaw`、`hr`、`spo2`、`acc/gyro`。
- 估计实际采样率和丢包率。
- 对 HR/SpO2 做基本有效性门控：
  - HR：例如 35-220 bpm 内才作为候选有效值。
  - SpO2：例如 70-100% 内才作为候选有效值；0 或异常值标为无效。
- 加入运动强度特征：
  - `acc_norm = sqrt(x^2 + y^2 + z^2)`
  - `gyro_norm = sqrt(x^2 + y^2 + z^2)`
  - 最近 2-5 秒 RMS/标准差作为 motion level。
- 运动强时，降低 GSR/HR/SpO2 的可信度，而不是继续强行融合。

### 第二阶段：窗口特征

新增手环特征提取器，建议类似 EEG 的 `EegFeatureExtractor`：

- 输入：最近 10-60 秒 ring buffer。
- 输出：
  - `gsr_valid`
  - `gsr_quality_score`
  - `gsr_clean`
  - `gsr_scl_mean`
  - `gsr_scl_slope`
  - `gsr_phasic_mean`
  - `gsr_phasic_peak_count_per_min`
  - `gsr_phasic_peak_amp_mean`
  - `gsr_delta_baseline`
  - `hr_valid`
  - `hr_median`
  - `hr_delta_baseline`
  - `spo2_valid`
  - `spo2_median`
  - `wrist_motion_level`

实时算法可以先用轻量版本：

- GSR 清洗：中值滤波或指数滑动平均。
- tonic/SCL：20-60 秒慢 EMA。
- phasic/SCR：`clean_gsr - tonic`，再做峰值检测。
- baseline：前 60 秒静息段估计 median/IQR，输出 robust z-score。

离线复盘可考虑 NeuroKit2 或 cvxEDA。

### 第三阶段：融合逻辑

- 规则分析不再使用 `gsr / 4000` 这种全局阈值。
- 改用个人内归一化特征：
  - `gsr_arousal_z`
  - `scr_rate_delta`
  - `hr_delta_baseline`
  - `motion_quality`
- GSR 只作为“唤醒/紧张维度”，不要单独代表注意力。
- SpO2 主要作为质量和异常状态提示；一般不应给注意力加分。
- UI 增加手环融合状态：
  - 数据有效
  - 运动伪迹
  - HR/SpO2 无效
  - GSR 基线未完成
  - 手环是否参与融合

## 推荐下一步实现

1. 前端先修 checksum 与有效性门控。
2. 把手环原始样本通过 Socket.IO 发给后端或至少支持 CSV 导出。
3. 新增 `wristband_features.py`，实现 30 秒窗口特征和质量分。
4. 修改 `analyze_attention_simple()`，只使用窗口化、基线化后的手环特征。
5. 采集三段真实基线：静息、专注、分心，验证特征是否按预期变化。

## 已完成的第一阶段改动

- 新增 `code/app_with_analysis/test_wristband_serial.py`，可直接读取 COM6 并输出帧率、checksum、GSR、HR、SpO2 和运动统计。
- 前端解析层开始丢弃 checksum 不通过的数据帧。
- 前端保留 60 秒手环样本 buffer，并每秒计算 30 秒窗口特征。
- 图表刷新从约 50Hz 降到约 5Hz，减少页面卡顿风险；原始采样仍按串口帧进入 buffer。
- HR/SpO2 增加有效值门控，0 或异常值不会再被当成可用生理信号。
- GSR 增加质量判断、基线状态、窗口中位数、斜率和 arousal z-score。
- 加速度/陀螺仪转为运动质量分，高运动时会降低手环融合可信度。
- 注意力请求会携带窗口化手环特征；没有眼动且手环质量不足时，前端保持等待状态。
- 后端规则分析只在 GSR/HR 质量合格且运动不高时使用手环加分。
- 网页手环状态会显示 `GSR有效/质量不足`、`HR有效/无效`、`SpO2有效/无效`、`运动干扰` 和 `基线建立中`。

当前 COM6 直读结果：

- 有效帧率约 50Hz。
- checksum 坏包为 0。
- 当前 HR/SpO2 全为 0，GSR 中位数约 1，属于手环在线但生理信号质量不足状态。

## 后端直连与网页验证更新

- 新增 `code/app_with_analysis/wristband_signal.py`：后端复用同一套 19 字节帧解析、checksum 丢包、60 秒样本 buffer 和 30 秒窗口特征。
- `app.py` 现在会在网页连接后自动启动 COM6 后端读取，并通过 Socket.IO 低频推送 `wristband_data`；默认推送间隔为 0.2 秒，避免把浏览器端打满。
- `index.html` 已支持后端直连数据，不再依赖浏览器 WebSerial 权限；若浏览器串口已连接，则仍优先使用浏览器串口。
- 新增只读诊断接口 `GET /api/wristband/status`，可直接查看 `running`、`packets`、`wrist_packet_rate_hz`、`wrist_signal_quality_score` 和最新原始样本。
- 新增 `code/app_with_analysis/test_wristband_signal.py`，覆盖断包重组、坏 checksum 丢弃和稳定生理样本质量门控。
- 增加 `wrist_packet_rate_hz` 与 `wrist_signal_quality_score`，用于区分串口吞吐、接触质量和运动伪迹；前端在低分时显示 `接触不足`。
- 基线建立改为按窗口时长判断：至少约 20 秒稳定窗口后才允许建立基线；并拆分为 `gsr_baseline_ready` 与 `hr_baseline_ready`，避免 HR 有效时误把无效 GSR 噪声记录成 GSR 基线。
- 前端融合门收紧：没有眼动数据时，HR/SpO2 不再单独触发注意力分析；只有 GSR 有效、GSR 基线就绪且质量分足够时，手环才可单独触发分析。
- 手环连接交互改为默认关闭：打开页面时不再自动占用 COM6，点击 `连接手环` 才启动后端直连，再点击 `断开手环` 会停止读取、释放端口并清空读数。
- SpO2 有效范围从 70-100 收紧为 90-100；当前这块传感读数偏低时不再显示为有效，也不增加质量分。
- 本次验证结果：
  - 后端日志显示 `[WRIST] backend serial connected on COM6 at 115200 baud`。
  - 页面状态显示 `后端直连 · 接触不足 · GSR质量不足 · HR无效 · SpO2无效 · 基线建立中`。
  - `/api/wristband/status` 显示约 50.9Hz、坏包 0、窗口约 29.6 秒；当前 HR/SpO2 可阶段性有效，但 `gsr_quality_good=0`、`gsr_baseline_ready=0`。
  - 当前真机读数仍为 GSR 约 0-1，说明手环在线、PPG 有时可读，但 GSR 接触/传感质量不足。
  - 验证 HR/SpO2 有效但 GSR 无效时，页面保持 `待检测 / 手环信号质量不足`，不会再靠 HR 单独输出高注意力。
  - 佩戴后采样文件：`data/wristband/runs/wristband_worn_20260629_171422.json`。
  - 佩戴 30 秒直读结果：1508/1508 有效帧，约 50.0Hz，坏包 0，sync dropped bytes 7。
  - 佩戴后 GSR 明显正常：min 2464、p50 2516、mean 2516.3、max 2552；HR 为 57-73，p50 63。
  - 同一段 SpO2 为 33-89，p50 79，仍不可靠；收紧门槛后页面显示 `SpO2无效`。
  - 5 秒网页探针约 58 FPS，最大帧间隔 22ms，控制台无应用错误；当前限频策略没有明显卡顿。

## 参考资料

- COMFOCUS EDA protocol: `https://comfocus.eu/wp-content/uploads/2024/02/COMFOCUS-protocol-EDA.pdf`
- Greco et al. cvxEDA: `https://repository.essex.ac.uk/14731/1/Greco2015cvxEDA.pdf`
- NeuroKit2 EDA docs: `https://neuropsychology.github.io/NeuroKit/functions/eda.html`
- Gashi et al. ambulatory EDA artifacts: `https://pc.inf.usi.ch/wp-content/cache/mendeley-file-cache/eb9f5551-d7a7-3069-8140-fa49744b99bc.pdf`
- PPG HR motion-artifact review: `https://link.springer.com/article/10.1186/s13634-020-00714-2`
- Wrist PPG signal-quality assessment: `https://www.mdpi.com/1424-8220/22/15/5831`
- Pulse oximetry low-perfusion and motion considerations: `https://respiratory-therapy.com/public-health/healthcare-policy/home-care/pulse-oximetry-and-low-perfusion/`
