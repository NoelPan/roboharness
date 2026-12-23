# Harness 上下文机制技术报告

本文档阐述当前解耦架构下 `harness/` 与 `bridge/` 协同实现的上下文管理机制，涵盖分层存储架构、前缀缓存优化、`get_info` 启动注入与按需查询、信息密度压缩、事务性提交与容错策略，以及 MuJoCo 后端内置定位模型上下文。

---

## 1. 概述与设计目标

在环境无关的机械臂多轮多模态决策闭环中，主模型需结合静态设备能力、任务阶段状态、工具执行回执、相机图像与用户实时引导进行规划、执行与验收。上下文机制围绕四个核心工程目标设计：

1. **最大化服务端前缀缓存命中率（KV-Cache Reuse）**：单任务内保持严格追加（Append-Only），同会话跨任务与跨阶段保持静态前缀字节级恒定，降低 prefill 计算开销与首字延迟（TTFT）。
2. **高信息密度与按需拉取（Token Efficiency）**：启动时将 `get_info(scope="all")` 的静态段注入 `system prompt`，执行阶段取消每轮自动拉取全量 `state`（由工具回执 + 按需 `get_info` 替代），并结合单位感知量化与无损回执精简压低单轮增量体积。
3. **高效存储与事务一致性**：解耦领域状态、结构化执行台账与线协议视图，对图像做内容去重与懒 Base64 编码，确保请求失败、超时或格式纠错不污染持久历史。
4. **多线协议兼容与后端无关**：同时支持 OpenAI（`chat_completions`、`responses`）、Anthropic（`anthropic`）与 Google Gemini（`gemini`）四种线协议，完整保留推理模型的思维链/签名/加密推理态重放；上下文层零 `sim`/`mujoco` 依赖。

---

## 2. 整体架构与模块职责

上下文机制采用四层分层结构，将“不可变静态前缀”“任务结构化状态”“当前线协议缓冲”与“网络传输投影”清晰分离：

```text
+-----------------------------------------------------------------------+
| Layer 1 · Static Prefix（Session 级稳定，跨任务与跨阶段字节恒定）        |
|   - 系统规则、阶段契约、JSON 输出约束、场景额外说明                       |
|   - 启动 get_info("all") 返回的静态设备/坐标系/相机元数据（static_device）|
|   - Harness 本地工具目录与紧凑签名（format_tool_signature）              |
+-----------------------------------------------------------------------+
| Layer 2 · Task Context & Structured Ledger（任务级真相源）              |
|   - AgentLoop.context：task/plan/state/guidance/skills                |
|   - ContextStore.ledger：已提交的 LedgerTurn 列表（仅持 image_id 引用）  |
|   - ImageStore：按 SHA-1 去重存储 JPEG，懒计算并缓存 Base64 Data URL     |
+-----------------------------------------------------------------------+
| Layer 3 · Wire Transcript & Delta Cursors（ContextStore，仅成功时提交）  |
|   - messages：严格 append-only 的主模型消息历史                          |
|   - sent_state / sent_skills / sent_guidance 游标                      |
|   - PendingCommit：只读构建请求体，poll() 成功消费合法回复后原子 commit   |
+-----------------------------------------------------------------------+
| Layer 4 · Wire Projection & Transport（ModelGateway）                  |
|   - 适配 chat_completions / responses / anthropic / gemini，保留推理态与缓存|
|   - 复用长生命周期 httpx.Client 连接池，Harness.close() 统一释放          |
+-----------------------------------------------------------------------+
```

### 核心文件映射

| 模块路径 | 核心符号 | 职责 |
|---|---|---|
| `harness/context.py` | `ContextStore`, `ImageStore`, `PendingCommit`, `LedgerTurn`, `state_changed` | 管理 append-only 消息历史、结构化台账、图像去重/懒编码、增量同步游标与事务提交 |
| `harness/gateway.py` | `ModelGateway`, `PendingRequest`, `main_history`, `extract_thinking` | 构建主模型运行时消息体、单轮消息合并、连接池管理、隔离重试、推理态重放与响应解析（仅主模型，无定位角色） |
| `harness/prompt.py` | `build_system_prompt`, `environment_section`, `tool_catalog_section`, `format_tool_signature` | 统一组装主模型 System Prompt：环境摘要、过滤 `capabilities` 后的设备参数、动态工具目录与调用/恢复规则 |
| `harness/loop.py` | `AgentLoop`, `task_context`, `await_reply` | 驱动单循环决策（`tools` 或 `status`），通过 `bridge.idle_tick()` 保持后端运行，处理引导与告警 |
| `harness/episode.py` | `Harness` | 启动调用 `bridge.get_info("all")` 注入静态上下文，管理单任务生命周期、可选评估与资源清理 |
| `harness/tools.py` | `HarnessToolSuite`, `ToolDispatcher`, `build_tool_specs`, `load_skills` | 平级定义 4 个强制工具（`show`/`locate`/`move`/`grip`）与 3 个可选工具（`get_info`/`update_plan`/`edit_skill`），承载本地 skill 读写、`steps` 时间线、扁平 ID 分配与全任务幂等缓存 |
| `harness/config.py` | `PROVIDER_DEFAULTS`, `RUNTIME_DEFAULTS`, `TOOLS_DEFAULTS`, `validate_bridge_config`, `validate_provider` | 校验主目录 `config.json`（主模型、运行限制、可选工具开关与 Bridge 连接目标） |
| `harness/events.py` | `EventLog`, `input_token_usage` | 提取服务端返回的 `input_tokens` 与 `cached_tokens`，按日志/终端模式展示 |
| `bridge/protocol.py` | `quantize_telemetry`, `compact_state`, `compact_pad_feedback`, `static_device`, `compact_tool_feedback`, `agent_feedback` | 后端无关的全类型物理遥测量化、状态瘦身、静态设备投影与无损精简回执 |
| `sim/locator.py` | `LocatorClient`, `LOCATOR_PROMPT`, `DemoLocator` | MuJoCo 后端内置的定位视觉模型客户端与提示词（从 Harness 解耦下沉） |

---

## 3. 主模型上下文机制

主模型支持两种上下文模式（通过 `--context-mode` 选择，默认 `full`）：

### 3.1 `full` 模式（默认）：前缀稳定的追加与增量同步

#### 消息结构与严格角色交替

```text
[system]    静态系统提示词 + 初始 get_info 静态环境与设备参数 + 紧凑工具目录 + 规则 + 额外信息
[user #1]   {"task":"...", "state":{...}, "remaining_decisions":127, "camera":"cam_head", "skills":{...}}
            + [默认相机首帧图像（via bridge.show）]
[assistant] 原始模型输出（含 reasoning_content / Responses encrypted_content 原样重放）
[user #2]   {"batch_id":1, "result":{"status":"ok","feedback":[{"call_id":1,"step":0,...}]},
             "errors":[...], "remaining_decisions":126, "skills_patch":{...}}
            + [本轮工具附带图像]
[assistant] ...
```

- **单轮单条 `user` 消息合并**：`ModelGateway._merge_user_payload()` 将同一轮产生的工具批次回执（`batch_id`、`result`）、警告/协议错误（`errors`）以及运行时增量状态合并进**同一条 `user` 消息**，始终保持严格的 `user ↔ assistant` 交替结构。
- **扁平 ID 体系**：不再使用多层路径拼接 ID，每轮工具调用只保留任务内自增 `call_id`、请求批次 `batch_id` 和批次内 `step`；`update_plan` 作为可选本地工具按需由模型调用。

#### 服务端前缀缓存优化策略

1. **全程前缀恒定**：取消多阶段切换后，整个任务与会话共享完全一致的 `system` 文本与统一输出 JSON Schema（`tools` 或 `status` 二选一），避免阶段切换导致 KV-Cache 失效。
2. **跨任务静态前缀复用**：启动时从 `bridge.get_info("all")` 读取的 `static` 段经 `static_device()` 裁剪（剥离易变字段与非决策标定字段、折叠对称双臂参数）后放入 `system` 的「环境与设备参数」段，不再出现在首条 `user` 消息中。同一会话连续执行多条任务时，整个 `system` 保持字节级一致。
3. **推理态原样重放**：
   - `responses` 协议固定 `store: false` 并开启 `include: ["reasoning.encrypted_content"]`，原样重放服务端返回的完整 `output` 列表；
   - `chat_completions` 协议原样重放 `content` 及受支持的推理字段（`reasoning_content`、`reasoning`、`reasoning_details`、`thinking`）；
   - `anthropic` 协议原样重放助手 `content` 块列表（完整保留 `thinking` 及其 `signature` 与 `redacted_thinking` 块），并在 `full` 模式下通过 `system` 与最新用户块上的 `cache_control: {"type": "ephemeral"}` 实现滑动前缀缓存；
   - `gemini` 协议原样重放 `role: "model"` 的 `parts` 列表（保留 `thought` 与 `thoughtSignature`），提取答案 JSON 时自动跳过 `thought: true` 思考段。
4. **可选 `prompt_cache_key` 粘性路由**：
   - `provider.prompt_cache_key` 默认为 `null`；
   - 设为 `"auto"` 时自动生成稳定分片键 `main:<backend>:<scene>:<robot>`；
   - 也支持自定义 1–128 字符的非空字符串。
5. **HTTP/TLS 连接池复用**：`ModelGateway._client()` 懒创建并复用长生命周期 `httpx.Client`，会话结束时经由 `Harness.close() → gateway.close()` 统一关闭。

#### 状态拉取与增量同步机制

| 数据项 | 同步策略 | 省略/清空语义 |
|---|---|---|
| **机械臂实测状态**（`state`） | 仅在首轮入口或收到异步告警时由 Harness 经 `get_info("state")` 拉取并经 `state_changed()` 门控；**常规轮次不自动拉取**，模型靠动作回执跟踪并按需主动调用 `get_info` | 常规轮省略 `state`，大幅降低重复状态 Token |
| **本地 Skills**（`skills` / `skills_patch`） | 首轮非空时发完整 `skills`；任务中调用本地 `edit_skill` 后，后续轮次仅发 `skills_patch: {"upsert": {...}, "delete": [...]}` | 未变动条目永不重发，未提及条目沿用先前正文 |
| **在线用户引导**（`user_guidance`） | 仅发送 `user_guidance[sent_guidance:]` 新增段，提交成功后推进游标 | 已送达引导不重复发送；中止时准确提示未送达引导 |
| **可选任务清单**（`update_plan`） | 作为 Harness 本地可选工具由模型按需全量覆写，历史保留在模型自身对话中，无需额外状态游标重发 | 简单任务可不调用；传空数组 `[]` 清空清单 |

**状态变更门控阈值（`state_changed()`）**：
- 任意离散状态变化（`contact`、`drive_target_opening_m`）立即触发发送；
- 夹爪开度变化 `> 0.5 mm` 或 TCP 任一轴位移 `> 0.5 mm` 触发发送；
- TCP 欧拉角变化 `> 0.1°` 触发发送，采用周期角差 `min(|a - b| % 360, 360 - (|a - b| % 360))`，防止 `±180°` 折返抖动误触发重发。

### 3.2 `dynamic` 模式（兼容裁剪模式）

通过 `--context-mode dynamic` 启用，每轮基于 `context["turns"]` 从零重建消息列表：
- `system` 提示词按当前 `phase` 裁剪，仅注入当前阶段说明与所需工具目录；
- `main_history()` 对历史 `show` 去重，每个相机仅保留最近一次成功调用及对应图像；
- `locate` 回执经 `agent_feedback()` 仅保留 `position_m`、`euler_deg`、`size_local_m` 三个量化几何字段；
- `feed: false` 生效，省略对应工具的成功回执。

---

## 4. 信息密度与数据压缩策略

### 4.1 全类型遥测量化（`bridge/protocol.py`）

`quantize_telemetry()`（`round_positions()` 委托至此）按字段后缀对嵌套数据结构进行单位感知量化，并将 `-0.0` 及低于精度阈值的极小浮点归零为整数 `0`：

| 字段后缀 | 物理量纲 | 保留小数位 | 对应物理分辨率 |
|---|---|---:|---|
| `*_m` | 位置、尺寸、开度、位移误差 | 4 位 | 0.1 mm |
| `*_deg` | 欧拉角、角度误差、视场角 | 2 位 | 0.01° |
| `*_rad` | 关节角（仅诊断） | 3 位 | 0.001 rad |
| `*_n` | 接触力（如 `forces_n`） | 2 位 | 0.01 N |
| `*_kg` | 质量/负载 | 3 位 | 1 g |
| `*_s` | 时间 | 2 位 | 0.01 s |
| `*_tcp` / `*_dir` / `*_axis` / `normal_world` / `direction_world` | 单位方向向量 / 表面法向量 | 4 位 | 1e-4 |

后端内部控制器与物理仿真保持原生 `float64` 精度，量化仅作用于发往模型和日志的结构化遥测。此外 `sim/backend.py` 返回 `opening_range_m` 时采用**向内取整**（下限向上取整、上限向下取整至 4 位小数），避免模型传入标称端点值触发微米级越界。

### 4.2 机械臂精简状态投影（`compact_state()`）

- 移除高频关节角 `joint_angles_rad`；
- 无接触时将 `pad_feedback` 折叠为单字符串 `"contact":"no_contact"`，仅出现接触时展开 `status` 与量化 `forces_n`；
- 仅当 `|drive_target_opening_m - opening_m| > 2 mm`（夹爪受阻）时附带 `drive_target_opening_m`。

### 4.3 统一无损精简工具回执（`compact_tool_feedback()`）

`harness/tools.py` 统一对后端返回的 `ToolResult.payload` 调用 `bridge/protocol.py` 中的 `compact_tool_feedback()`：

- **`move`**：正常到位（`status == "ok"` 且 `reached` 且非 `approximate`，含空夹爪 180° 对称翻转）仅保留 `status`、`actual`、`path`（有翻转说明时附 `note`，有接触时附精简 `contact`）；近似/未到位/失败时保留决策相关诊断字段（`code`、`message`、`executed`、`target`、`actual`、`alternatives`、`approximate`、`note`，仅实际运动后附 `path`、与 `target` 不同的 `planned` 与量化误差），过滤与 `message` 重复的 `ik_error`/`blocked` 以及无决策意义的 `steps_used`/`recoverable`；同一步因并发动作故障被连带中止时返回 `status: "aborted"`、`executed`、`actual`（及非空 `contact`），不重复广播故障文案。
- **`grip`**：保留 `status`、`measured_opening_m`、精简 `contact`，受阻偏差 `> 2 mm` 时附 `drive_target_opening_m`，有 `note` 时透传；并发步被连带中止时返回 `status: "aborted"`、`executed` 与最新实测夹爪状态。
- **`locate`**：保留 `status`、`camera`，非空时附 `objects`（仅含 `position_m`、`euler_deg`、`size_local_m`）、`unresolved`、`note`；`not_found` 时省略空 `objects`。
- **`measure`**：按请求保留 `points`（有 `label` 时省略 `index`，省略输入 `xy` 回显，仅非 `ok` 项带 `status`，保留 `position_m`/`depth_m`/`normal_world`）和/或 `vectors`（同理省略 `point1`/`point2` 与正常项 `status`，保留有效端点坐标与三维位移/长度/方向/旋转角），附 `camera` 与可选 `note`。
- **`warnings`**：单步内由后端或工具返回的告警统一去重折叠（同物体掉落覆盖先前滑移）并仅输出在批次回执顶层 `warnings`，不再于单条 `feedback` 内重复。
- **`get_info`**：保留 `status`，对 `static` 应用 `static_device()`、对 `state` 应用 `compact_state()`。

---

## 5. 存储结构、事务一致性与容错机制

### 5.1 图像内容去重与懒编码（`ImageStore`）

`ImageStore` 按 JPEG 字节的 SHA-1 前 16 位十六进制摘要去重，并在首次投影为线协议消息时懒计算并缓存 `data:image/jpeg;base64,...` 字符串；`ContextStore.ledger` 仅持有 `image_ids` 引用。

### 5.2 事务性提交与失败回滚

`ModelGateway.build_main()` 完全只读。仅当 `await_reply()` 收到合法响应后，才在 `PendingRequest.poll()` 中原子执行 `store.commit(context, pending_commit, replay)`，同步更新消息历史、游标与台账并精准消费 `turns`/`errors`/`images`。任何超时、网络异常、HTTP 错误或协议错误均不改写 `ContextStore`，实现零脏态回滚。

### 5.3 `InvalidModelJSON` 隔离重试

当主模型返回无法解析为严格 JSON 的输出时，`ModelGateway._send()` 允许 1 次内部纠错重试，通过独立 `attempt_replay` 临时携带错误回复与纠错提示；重试成功后仅将合法回复写入最终历史，避免畸形输出污染后续轮次。

---

## 6. 定位模型上下文（下沉至 MuJoCo 后端 `sim/locator.py`）

解耦后，`locate` 整体归属后端实现，Harness 主模型网关不再包含 `locator` 角色。在内置 MuJoCo 后端中：

- `sim/locator.py` 的 `LocatorClient` 独立维护 `httpx.Client` 连接池与 `sim/config.json` 中的 `locator_provider` 配置；
- 请求消息保持前缀缓存友好顺序：先发送 `{"camera": camera, "visible_ids": view.visible}` 与两张图（RGB 原图 + 实例编号引线图），最后发送 `{"query": ..., "snapshot_id": ...}`，同一快照换词查询可复用全部图像前缀；
- 在后台线程发起 HTTP 请求并在轮询期间持续回调 `idle_tick(0.02)`，确保等待定位模型期间 MuJoCo 物理仿真与 viewer 保持响应。

---

## 7. 自动化测试覆盖

重构后的上下文、解耦边界与桥接契约由 6 组核心测试套件守护：

- [tests/test_architecture_decoupling.py](../tests/test_architecture_decoupling.py)：AST 静态审计验证 `harness/` 与 HTTP 桥接核心零 `sim`/`mujoco` 依赖、配置拆分校验与自定义插件加载。
- [tests/test_harness_tools_and_loop.py](../tests/test_harness_tools_and_loop.py)：`get_info` 启动注入与执行期按需查询、无 `get_info`/单臂后端优雅降级、`edit_skill` 本地隔离、同一步快照共享、双臂并发、告警中止、急停故障与物理评估拦截。
- [tests/test_gateway_and_context.py](../tests/test_gateway_and_context.py)：`full` 模式跨阶段字节恒定前缀、双线协议（`chat_completions`/`responses`）、推理态重放、`skills_patch` 增量同步、`ImageStore` 去重、`±180°` 折返门控与密钥脱敏。
- [tests/test_http_bridge_e2e.py](../tests/test_http_bridge_e2e.py)：本机 HTTP/JSON 端到端闭环、最小 4 工具后端自动降级、阻塞 `move` 下的独立 `/emergency_stop` 穿透、鉴权与 409 控制故障。
- [tests/test_mujoco_bridge.py](../tests/test_mujoco_bridge.py)：`MuJoCoBridge` 端到端集成（X5 抓放、Piper 双臂并行、漂移失效、定位保活、HTTP 代理 MuJoCo、`run.py` CLI）。
- [tests/test_terminal_ui.py](../tests/test_terminal_ui.py)：全屏终端界面布局、任务清单与引导输入回归。
