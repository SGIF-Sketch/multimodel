# deploy｜本层交接说明

服务器运行、预检与反向代理配置和脚本。

<!-- HANDOFF_DIRECTORY_INDEX_20260911 -->

## 本层目录与文件

位置：`Multimodel/deploy`。返回 [上层说明](../README.md)；`交接总览`（本地：`../../README.md`）。

下表列出本层所有直接文件和子目录；进入子目录 README 继续查看下一层。工具内部目录保持原状。

| 子目录 | 用途 |
| --- | --- |
| [nginx/](nginx/README.md) | HTTP/HTTPS 与 WebSocket 反向代理示例；使用前核对域名、证书和端口。 |

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本层交接入口：目录职责、全部直接文件/子目录用途、必要的运行或数据约定。 |
| [run_remote_preflight.ps1](run_remote_preflight.ps1) | 通过配置的远端连接执行多模态部署预检并取回结果；需要实际服务器参数。 |
