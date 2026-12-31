# pvz-ps5-agent

Mac（Apple Silicon）后台远控 PS5 全自动白金《植物大战僵尸：重植版》（*Plants vs. Zombies: Replanted*）工程项目。

- **零 `computer-use` / 零纯视觉大模型逐帧操作**：所有毫秒级画面感知与 DualSense 手柄闭环控制由本地 `Python + OpenCV + RapidOCR` 引擎以 0 Token 执行。
- **零焦点抢占后台运行**：基于 `chiaki-ng` 轻量级 IPC Hook（`pvz-bridge`）直读 `1280×720` SDR BGR 共享内存帧并通过本地 TCP Socket 注入 `ChiakiControllerState`，不劫持 Mac 键盘鼠标、无需屏幕录制/辅助功能权限。
- **三层解耦架构**：
  - **Layer 0 (`bridge/`)**：`chiaki-ng` 源码补丁与构建脚本 + 共享内存帧读取器 + DualSense 控制协议客户端（含本地 Mock Bridge 便于无 PS5 单元测试）。
  - **Layer 1 (`src/pvz_agent/vision/`, `control/`, `engine/`, `solvers/`)**：`20~30 Hz` 实时画面感知、网格/卡槽闭环伺服、五地形通用塔防引擎、异构小游戏与三大无尽求解器、`50ms` 小推车/防线熔断看门狗。
  - **Layer 2 (`src/pvz_agent/cli.py`, `mcp_server.py`, `planner/`)**：面向 Agent 的 `pvz-ctl` CLI 与 `pvz-mcp` MCP Server，基于 38 奖杯依赖图与结构化 JSON 进行选卡、策略切换与全局白金调度。

## 文档索引

- [实机控制变化、录制回放与可选 Rust 性能对照](docs/REPLAY.md)
- 完整技术架构与 38 奖杯难度分级排序（`T0` → `T5`）：[docs/PLAN.md](docs/PLAN.md)
- `chiaki-ng` `pvz-bridge` IPC 通信与共享内存二进制协议：[docs/IPC_PROTOCOL.md](docs/IPC_PROTOCOL.md)

## 当前实现与验收边界

仓库提供可独立测试的桥接服务、可标定的单局/多局执行器、战术与解谜算法、奖杯调度器，以及 CLI / MCP 两个入口。**不是下载后即可无人值守拿白金的成品。** 仓库没有 PS5 会话、实机画面模板或完整的逐关路线。默认只读；只有显式选择执行才会发手柄输入。请先用非重要进度标定，不能把强退宏当作存档保险。

- [编译、验证与还原 chiaki-ng Hook](bridge/README.md)
- [运行、标定与路线配置](docs/RUNBOOK.md)
- 本地快速检查（Python 3.11+，需要项目依赖、pytest、clang++，测试使用本机临时端口，不连接 PS5）：

```sh
PYTHONPATH=src python3 -m pytest -q -p no:cacheprovider
PYTHONPATH=src python3 -m pvz_agent.cli next --limit 3
PYTHONPATH=src python3 -m pvz_agent.cli cards --preset grounded
```
