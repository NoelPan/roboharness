# 使用指南、运行机制与测试

本文档涵盖命令行参数、运行模式、工具编排、本地 Skill、MuJoCo 内置场景及测试方法。配置字段明细见 [configuration.md](configuration.md)，架构设计见 [architecture.md](architecture.md)。

---

## 运行方式

```bash
# 本地 MuJoCo 离线演示（持续交互 / 单次）
python run.py --demo
python run.py --demo --once

# 按 config.json 与 sim/config.json 启动在线任务
python run.py

# 检查主模型与后端连通性（show / locate）
python run.py --check-api
python run.py --demo --check-api

# 跨进程 HTTP 模式：终端 1 启动独立 MuJoCo HTTP 后端（含自有仿真线程），终端 2 直连
python -m sim.server --scene pen --robot piper --viewer --port 8765
python run.py --backend-url http://127.0.0.1:8765
```

> 切换到 HTTP 后端只需在 `config.json` 中将 `bridge` 改为 `{"type": "http", "base_url": "..."}`，或在启动时传 `--backend-url http://...`。

---

## `run.py` 参数

Harness 命令行不包含任何特定后端（如 MuJoCo 场景/渲染）参数，所有参数均为通用主控参数：

| 参数 | 用法 | 说明 |
|---|---|---|
| `--config PATH` | `--config ./config.json` | Harness + Bridge 配置文件路径，默认 `config.json`。 |
| `--backend-url URL` | `--backend-url http://127.0.0.1:8765` | 快捷切换到 HTTP 模式并连接指定后端 URL（不读取 `sim/config.json`）。 |
| `--task TEXT` | `--task "把红色方块放进青绿色盒子"` | 启动后先执行的任务；持续模式完成后继续等待终端输入。 |
| `--once` | `--once --task "..."` | 单次执行后退出；未提供 `--task` 时默认执行“查看桌面”。 |
| `--demo` | `--demo` | 使用进程内主模型替身离线演示（连接内置 MuJoCo 时同步启用 `DemoLocator`）。 |
| `--check-api` | `--check-api` | 检查主模型工具往返与后端 `show`（及可选 `locate`）连通性，可与 `--demo` 组合。 |
| `--plain` | `--plain` | 持续会话使用普通终端输入与详细日志。 |
| `--debug` | `--debug` | 开启调试模式：在控制台输出每次工具调用的完整参数与回执，并在调用 `measure` 时于 MuJoCo 3D 视图及 `artifacts/debug_measure/` 中可视化模型所选点位。 |
| `--context-mode {full,dynamic}` | `--context-mode dynamic` | 默认 `full`（追加前缀稳定）；`dynamic` 启用历史裁剪。 |
| `--action-mode {tool_calling,json}` | `--action-mode json` | 覆盖 `runtime.action_mode`：`tool_calling`（默认，原生工具调用 + Python 代码执行）或 `json`（结构化 JSON 批次）。 |
| `--stop-file PATH` | `--stop-file /tmp/robot-stop` | 指定停止标记文件，运行中创建该文件会触发急停与受控退出。 |

---

## 可选计划、工具调用与 `get_info`

1. **启动与静态注入**：Harness 初始化时默认调用后端的 `get_info(scope="all")`（若后端支持），将静态环境信息（坐标系定义、机械臂自由度/工作空间/夹爪几何、相机列表与外参、附加说明）注入 `system prompt` 并动态生成工具参数中的 `arm`/`camera` 枚举。
2. **单循环决策与可选 `update_plan`**：
   - 首轮由 Harness 自动调用一次 `show`（默认相机）和 `get_info(scope="state")`，后续常规轮次**不再每轮自动重复注入全量 `state`**，主模型通过工具回执（`actual`、`measured_opening_m`、`contact`）跟踪状态，并在需要最新底层位姿时按需主动调用 `get_info(scope="state")`。
   - `update_plan` 为 Harness 本地可选工具：简单任务可直接调用操作工具并结束（CLI 底部仅显示 `Current task`），复杂任务由模型按需调用 `update_plan` 维护进度清单。
   - 若某后端未实现 `get_info`，Harness 会自动从工具目录隐藏该工具，以通用可选参数正常运行。
3. **批次时间线（`steps`）与扁平 ID**（`json` 动作模式）：
   - 主模型每轮可输出 `{"tools":[...]}` 或结束结论 `{"status":"completed"}` / `{"status":"failed","message":"..."}`；每次工具调用只保留任务内自增 `call_id`、请求批次 `batch_id` 与批次内 `step`，不强绑定子任务。
   - `steps` 从 0 连续递增；同一 `steps` 内的多个动作通过 `bridge.execute_actions` 下发（双臂场景可并发规划与防碰，不支持并发的 HTTP 后端自动降级为顺序执行）。
   - 同一步的 `show` 与 `locate` 由后端内部自动共享帧快照（模型调用 `locate` 仅传 `query` 与可选 `camera`，不传递快照 ID）；若任一步返回错误或工具回执中附带特殊警告（如 `warnings` 含 `object_dropped` / `grasp_slipped`），Harness 立即中止剩余步骤并将回执交回主模型重决策。

```json
{
  "tools": [
    {"name": "move", "arguments": {"arm": "left", "position_m": [-0.20, 0.35, 0.845], "euler_deg": [180, 0, -90]}, "steps": 0},
    {"name": "move", "arguments": {"arm": "right", "position_m": [0.20, 0.35, 0.845], "euler_deg": [180, 0, -90]}, "steps": 0},
    {"name": "show", "arguments": {"camera": "cam_head"}, "steps": 1}
  ]
}
```

---

## 本地 Skill（仅 Harness 端）

每次新建任务时，Harness 读取 `harness/skills/` 下的 UTF-8 Markdown，并将内容作为 `skills` 提供给主模型。执行阶段主模型可调用 `edit_skill`（`operation: "write" | "delete"`）维护跨环境通用的操作经验；该工具完全在 Harness 本地执行，不会下发给任何机器人后端，改动在下一轮通过 `skills_patch` 增量同步生效。

---

## MuJoCo 内置场景与物理说明

- **空桌面与桌面物体场景**（在 `sim/config.json` 的 `scene` 中配置，或通过 `sim/server.py --scene` 指定；完整列表与参数见 [sim/README.md](../sim/README.md)）：
  - `template`（`sim/scenes/template.xml`）：空桌面基础场景（默认双 ARX X5，设 `"robot": "piper"` 切换双 Piper）。
  - `pen`（`sim/scenes/pen/pen.xml`）：棕色开口笔筒与三支圆柱笔。
  - `key`（`sim/scenes/key/key.xml`）：银色钥匙与凹入锁孔铜锁。
  - `libero`（`sim/scenes/libero/libero.xml`）：精选 LIBERO 物体示例（26 个模型详见 [LIBERO 模型明细](../sim/scenes/models/libero/README.md#剩余模型明细) 与 [物理核查说明](../sim/scenes/models/libero/README.md#原尺寸与物理功能核查)）。
  - 同名 `*.prompt.json` 中的 `additional_info` 会由 `MuJoCoBackend.get_info("static")` 注入主模型提示词末尾。
- **相机预览与物理核查脚本**：
  ```bash
  python scripts/render_piper.py --scene pen
  python scripts/view_libero_gallery.py --physics
  python scripts/audit_libero_physics.py --render --robot-tests x5 piper
  python scripts/check_robot_payload.py --hold-seconds 10 --render
  ```
- **Viewer 只读保护**：MuJoCo viewer 使用独立显示副本 `viewer_data`，鼠标扰动不会改写控制线程的实时物理状态。
- **安全停止与急停**：交互终端按 `Ctrl+C`、关闭 viewer、输入 `exit` 或创建 `--stop-file` 均可中止会话；发生 `BridgeControlFault` 或用户中断时会立即通过 `emergency_stop` 停机并暂停会话。在线运行中输入文本并回车会排队为 `user_guidance`，在当前原子 `step` 完成后软打断剩余步骤。

---

## 主要目录

| 路径 | 内容 |
|---|---|
| `run.py` | 命令行入口 |
| `config.json` / `config.example.json` | 主控侧配置（`provider` + `runtime` + `tools` + `bridge`） |
| `harness/` | 环境无关的主控端（全部工具注册与本地执行 `tools.py`、主模型提示词组装 `prompt.py`、主模型网关 `gateway.py`、上下文存储、任务循环、终端 UI 与 CLI） |
| `bridge/` | 极薄桥接适配层（`RobotBridge` 抽象与协议、`MuJoCoBridge` 转发壳、`HttpBridge` 客户端、`BridgeHTTPServer` 参考服务端、动态工厂） |
| `sim/` | 独立的内置 MuJoCo 后端整体（`backend.py`、`config.py`、`config.json`、`server.py`、物理仿真、感知点云、`locator.py`、运动规划与评估） |
| `sim/scenes/` | 场景 XML、提示词和可复用机器人/物体模型 |
| `docs/` | 技术文档（[配置说明](configuration.md)、[系统架构设计](architecture.md)、[后端接入协议规范](backend-protocol.md)、[上下文机制报告](context-mechanism.md)） |
| `tests/` | 解耦边界、工具编排、上下文网关、HTTP 桥接、MuJoCo 集成、终端 UI 与物理回归测试 |

---

## 测试

运行核心解耦、工具编排、上下文、HTTP 桥接、MuJoCo 集成与终端 UI 测试：

```bash
python -m unittest -v \
  tests/test_architecture_decoupling.py \
  tests/test_harness_tools_and_loop.py \
  tests/test_gateway_and_context.py \
  tests/test_http_bridge_e2e.py \
  tests/test_mujoco_bridge.py \
  tests/test_terminal_ui.py
```

如需一并运行长耗时物理回归测试（负载与 LIBERO 接触）：

```bash
python -m unittest discover -s tests -v
```
