# 系统架构设计（Architecture）

本文档从整体边界、模块职责、控制流/数据流、线程与安全模型、以及配置与扩展方式五个维度说明本项目的整体架构。后端字段与 HTTP 协议细则见 [backend-protocol.md](backend-protocol.md)，主模型上下文与缓存机制见 [context-mechanism.md](context-mechanism.md)。

---

## 1. 整体边界与依赖方向

系统划分为**两大独立整体**——主控侧（`harness/` + `bridge/`）与后端侧（内置 `sim/` 或任意外部仿真器/真机项目），主控侧严格单向依赖 `bridge` 抽象，零 `sim`/`mujoco` 代码与配置泄漏：

```text
+=============================================================================+
|  整体 A：主控侧（harness/ + bridge/），统一由主目录 config.json 配置           |
|                                                                             |
|  +-----------------------------------------------------------------------+  |
|  | harness/（环境无关，零 sim / mujoco 导入）                              |  |
|  | - CLI / Session / TerminalUI（run.py, cli.py, session.py）             |  |
|  | - 单循环主决策流（episode.py, loop.py）                                    |  |
|  | - 主模型提示词组装（prompt.py）                                          |  |
|  | - 主模型网关与上下文账本（gateway.py, context.py, events.py）           |  |
|  | - 统一工具注册、本地执行与时间线调度（tools.py）                         |  |
|  |   强制核心工具：show / locate / move / grip                             |  |
|  |   可选开关工具：measure / wait / get_info / update_plan / edit_skill    |  |
|  +-----------------------------------+-----------------------------------+  |
|                                      | RobotBridge 抽象契约（JSON-First）    |
|                                      v                                      |
|  +-----------------------------------------------------------------------+  |
|  | bridge/（极薄桥接适配层，不含仿真/机器人业务逻辑）                       |  |
|  | - base.py / protocol.py / factory.py                                  |  |
|  | - MuJoCoBridge（薄转发壳 -> sim.backend.MuJoCoBackend）                |  |
|  | - HttpBridge（跨进程 HTTP/JSON 客户端） + BridgeHTTPServer（参考包装）  |  |
|  | - 自定义 Python 插件（bridge.type = "pkg.mod:MyBridge"）               |  |
|  +------------------+------------------------------------+---------------+  |
+=====================|====================================|==================+
                      | 进程内默认直连                      | HTTP/JSON 协议
                      v                                    v
+=========================================+  +================================+
| 整体 B1：内置 MuJoCo 后端（sim/）        |  | 整体 B2：外部仿真器 / 真实机械臂 |
| - 独立配置：sim/config.json              |  | - 独立项目与独立配置            |
| - MuJoCoBackend（sim/backend.py）        |  | - ROS2 / MoveIt2 / C++ SDK     |
| - 独立 HTTP 服务（sim/server.py，        |  | - Isaac Sim / Gazebo / 工控机  |
|   内置单仿真拥有线程持续步进物理）        |  | - 各自内部实现相机/定位/伺服/急停|
| - Simulation / Observer / LocatorClient  |  |                                |
|   / Motion / Evaluation                  |  |                                |
+=========================================+  +================================+
```

### 硬性依赖不变式（由 AST 自动化测试守护）

[tests/test_architecture_decoupling.py](../tests/test_architecture_decoupling.py) 通过静态 AST 扫描强制校验：

1. `harness/*.py` **禁止**导入 `sim` 或 `mujoco`；
2. `bridge/protocol.py`、`bridge/base.py`、`bridge/http_client.py`、`bridge/http_server.py` **禁止**导入 `sim` 或 `mujoco`；
3. 主目录 `config.json` 仅包含 `provider`、`runtime`、`tools`、`bridge` 四节，拒绝任何后端专属字段（如 `scene`、`perception`、`control`、`locator_provider`）。

---

## 2. 核心组件职责

### 2.1 `harness/`（主控层）

| 模块 | 核心职责 |
|---|---|
| `cli.py` / `run.py` | 解析通用命令行参数（含 `--config`、`--backend-url`），加载主目录 `config.json`，不包含任何 MuJoCo 参数。 |
| `config.py` | 校验 `provider`、`runtime`、`tools`（`get_info` / `measure` / `wait` / `update_plan` / `edit_skill` 可选工具开关）与 `bridge` 连接配置（`mujoco` / `http` / 自定义插件）。 |
| `session.py` | 维护持续会话循环：等待终端指令、派发任务、处理用户中断与控制故障暂停态。 |
| `episode.py` (`Harness`) | 启动时调用 `bridge.get_info("all")` 拉取静态环境信息并构建 `HarnessToolSuite`；管理任务生命周期、急停、可选物理评估与 `check_api()` 自检。 |
| `loop.py` (`AgentLoop`) | 驱动单循环决策（`tools` 或 `status` 二选一）；首轮自动注入主相机画面与 `get_info("state")`，后续轮次不重复自动拉全量 `state`；收集在线 `user_guidance`。 |
| `tools.py` | 平级定义并注册 4 个强制核心工具（`show`/`locate`/`move`/`grip`）与 5 个可选工具（`measure`/`wait`/`get_info`/`update_plan`/`edit_skill`），承载 `show` 坐标网格叠加、本地 plan 更新与 `harness/skills/*.md` 读写、时间线验证、同一步快照共享、扁平 ID 与全任务幂等缓存、错误/工具内 `warnings` 短路与回执精简。 |
| `prompt.py` | 主模型 System Prompt 单一组装入口：拼接角色与优先级、环境与设备参数（过滤后端 `capabilities`）、运行时约定、动态 `## 工具目录`（仅含已启用工具）、工具调用与恢复规则、输出契约、JSON 纠错提示与场景额外信息。 |
| `gateway.py` & `context.py` | 纯主模型 HTTP 网关（`chat_completions` / `responses` / `anthropic` / `gemini`、连接池复用、`InvalidModelJSON` 隔离重试、推理态重放与 thinking 提取）与事务性上下文账本（`ContextStore` / `ImageStore`）。 |

### 2.2 `bridge/`（极薄桥接层）

| 模块 | 核心职责 |
|---|---|
| `base.py` & `protocol.py` | 定义 `RobotBridge` 抽象基类、`ActionCommand`、`ToolResult`、统一异常族（`BridgeToolError`/`BridgeControlFault`/`BridgeUserStop`/`BridgeTaskTimeout`）、单位感知量化与回执精简。 |
| `mujoco.py` (`MuJoCoBridge`) | 极薄转发壳，仅负责把 `RobotBridge` 调用转发给 `sim.backend.MuJoCoBackend`，本身不含物理/感知/规划逻辑。 |
| `http_client.py` (`HttpBridge`) | 跨进程 HTTP/JSON 客户端：1:1 映射工具与可选生命周期端点；`/tools/actions` 返回 404 时自动降级为逐个 `/tools/move` + `/tools/grip`；不主动轮询 `GET /warnings`，直接消费工具回执中的 `warnings`；独立 `httpx.Client` 发送 `/emergency_stop`。 |
| `http_server.py` (`BridgeHTTPServer`) | 通用参考 HTTP 服务端包装器（`/emergency_stop` 绕过执行互斥锁即时响应）。 |
| `factory.py` | 根据 `config.json` 的 `bridge.type` 动态创建 `MuJoCoBridge`、`HttpBridge` 或自定义插件实例。 |

### 2.3 `sim/`（内置 MuJoCo 后端整体）

| 模块 | 核心职责 |
|---|---|
| `config.py` / `config.json` | MuJoCo 后端独立配置（`scene`/`robot`/`viewer`/`realtime`/`renderer`/`locator_provider`/`perception`/`control`），`sim/config.json` 已加入 `.gitignore`。 |
| `backend.py` (`MuJoCoBackend`) | 完整的 MuJoCo 后端业务层：快照缓存、目标漂移校验（`stale_observation`）、开度向内取整、定位调度、双臂联合轨迹执行、滑移/滑落告警与物理真值评估。 |
| `server.py` (`OwnedThreadMuJoCoProxy`) | 独立 HTTP 服务入口（`python -m sim.server`），内部使用单条专属仿真拥有线程（空闲时持续步进 `idle_tick`，请求入队执行，`/emergency_stop` 立即置位中止标志），使 MuJoCo HTTP 服务行为与真实机械臂一致。 |
| `simulation.py` / `perception.py` / `localization.py` / `locator.py` / `motion.py` / `evaluation.py` | MuJoCo 物理、PD 伺服、点云 OBB 估计、独立定位 VLM 客户端（`LocatorClient`/`DemoLocator`）、IK 与双臂防碰规划及真值评估。 |

---

## 3. 核心数据流与任务生命周期

```text
Session 启动
  ├─ 加载主目录 config.json（provider + runtime + bridge）
  ├─ create_bridge(config["bridge"]) -> MuJoCoBridge(读 sim/config.json) 或 HttpBridge(连 base_url)
  ├─ Harness.__init__(): bridge.get_info("all") -> static 注入 system prompt + 动态生成工具 Schema
  └─ bridge.warmup()

单任务执行（Harness.run_task）
  ├─ bridge.begin_task(task_id, task, deadline_s)
  ├─ 首轮自动 show(default_camera) + get_info("state") 注入初始观测与状态
  ├─ 单循环决策（不强绑定子任务、不自动拦截 completed）：
  │    ├─ 模型返回 tools 批次（每项附自增 call_id、请求 batch_id、批次内 step）：
  │    │    - show / locate / move / grip / get_info(按需) -> 经 Bridge 发往后端
  │    │    - update_plan(可选) / edit_skill -> 仅 Harness 本地执行，不走 Bridge
  │    │    同 step 的 show+locate 共享快照；同 step 多动作走 execute_actions；
  │    │    工具回执报错或带 warnings / 收到 user_guidance -> 立即短路剩余 steps
  │    └─ 模型返回 {"status":"completed"} 或 {"status":"failed","message":"..."} -> 结束循环
  └─ bridge.end_task(task_id)（可选返回最终物理评估与指标）
```

---

## 4. 线程模型、保活与安全急停

1. **进程内 MuJoCo 模式**：主线程持有 `Simulation`（`MjData`），主模型与定位模型 HTTP 请求均在后台守护线程执行；等待期间主线程调用 `bridge.idle_tick(0.02)` 保持物理步进与 viewer 刷新。
2. **真机 / 独立 HTTP 后端模式**：真实机械臂控制器（或 `sim/server.py` 的单仿真拥有线程）独立维持高频伺服与物理运行，**完全不需要 Harness 调 `idle_tick()`**；`HttpBridge` 在等待模型时仅本地短暂休眠。
3. **两级中断机制**：
   - **软打断（`user_guidance`）**：在 `steps` 边界等待当前原子动作返回后跳过后续步骤，交回主模型重决策；
   - **硬急停（`emergency_stop`）**：`Ctrl+C`、`--stop-file`、超时或不可恢复 `BridgeControlFault`（HTTP 409/5xx）发生时，通过独立的 `/emergency_stop` 通道立即停机并暂停会话。

---

## 5. 分层测试架构

- **架构边界层**：[tests/test_architecture_decoupling.py](../tests/test_architecture_decoupling.py)（AST 零依赖审计、主目录 `config.json` 与 `sim/config.json` 各自校验、插件动态加载）。
- **Harness 单元层**：[tests/test_harness_tools_and_loop.py](../tests/test_harness_tools_and_loop.py)、[tests/test_gateway_and_context.py](../tests/test_gateway_and_context.py)、[tests/test_terminal_ui.py](../tests/test_terminal_ui.py)（基于 `FakeRobotBridge` 验证本地工具、按需 `get_info`、本地 `edit_skill`、上下文缓存与 UI）。
- **跨进程协议层**：[tests/test_http_bridge_e2e.py](../tests/test_http_bridge_e2e.py)（真实本机 HTTP 闭环、最小 4 工具后端降级、阻塞 `move` 下的独立急停穿透与鉴权/故障映射）。
- **仿真集成与物理层**：[tests/test_mujoco_bridge.py](../tests/test_mujoco_bridge.py)、[tests/test_robot_payload.py](../tests/test_robot_payload.py)、[tests/test_libero_physics.py](../tests/test_libero_physics.py)（进程内 `MuJoCoBridge`、独立 `OwnedThreadMuJoCoProxy` HTTP 服务、X5/Piper 端到端闭环及物理回归）。
