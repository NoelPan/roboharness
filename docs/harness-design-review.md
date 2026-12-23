# 机械臂 Harness 设计评审

2026-12-14 · 主模型上下文、工具调用和提示词 · 本地代码与离线实验

**现有 Harness 能支撑短任务的多轮交互。连续操作和故障恢复还缺少可靠的状态依据。** 即使模型严格遵守输出格式，下一轮仍可能读到被改写的测量值、已经过期的图像或缺少执行结论的动作。建议先修正这些会直接影响动作选择的问题，再优化上下文长度和提示词措辞。

| 研究问题 | 当前判断 | 复现结果 |
|---|---|---|
| Context 是否足够完善 | 消息提交、增量同步、前缀复用已有基础。状态更新、证据有效期和容量控制仍有缺口 | 首轮后只做动作，`dynamic` 第二次请求里首帧和整份初始状态同时消失。`full` 在告警时可能省略纠正旧回执所需的状态 |
| `tool_calling` 缺什么 | 适合几何计算和条件分支。实测值与计算值、跨轮变量与实物状态需要清晰边界 | 在 Python 中把目标高度加 5 cm，下一轮 `measure` 历史中的原始高度也增加了 5 cm |
| `json` 缺什么 | 适合提前确定的动作序列。批内缺少依赖判断，同一步的时间顺序容易误读 | 同一步写 `move, show`，图像实际在移动前拍摄，回执仍按 `move, show` 排列 |
| 两套 prompt 缺什么 | 应说明设备参数的实际访问路径、返回值语义、观测时机和任务验收条件 | X5 使用几何函数默认轴时，示例姿态的实际开合方向偏转 90°。两种模式下，未配置真值评估的任务均可在零动作时被判成功 |

## 评审基线

工具调用和历史构造由两个独立开关控制。`runtime.action_mode` 或 `--action-mode` 选择 `tool_calling`、`json`。`--context-mode` 选择 `full`、`dynamic`。`provider.response_mode` 只影响 JSON 路径的输出格式约束，其中 `tools` 映射为 `json_object`。原生模式直接声明两个工具 `run_python` 和 `finish`，其余机器人操作从 Python 的 `robo` 对象进入。[配置默认值](../harness/config.py#L32) · [命令行](../harness/cli.py#L29) · [网关](../harness/gateway.py#L766) · [原生工具定义](../harness/protocol.py#L46)

本机配置在无命令行覆盖时走 `tool_calling + full`，主协议为 Chat Completions。单任务上限 128 轮、1,800 秒。场景为 `dishrack`，双臂 X5。模型可用 `measure`、`wait`，`get_info` 的主动调用入口已关闭。Harness 仍能在首轮和异步告警时内部查询状态。交互模式开启 `update_plan`、`edit_skill`，`--once`、自检和非交互运行会关闭这两个工具，已有 skill 仍会加载。[会话入口](../harness/session.py#L84) · [能力与开关](../harness/tools.py#L606)

现有上下文文档主要描述 JSON 路径。当前 `dynamic` 使用同一个 `build_system_prompt()`，没有按 `phase` 选择目录的分支。`full` 的原生工具结果按供应商协议组织，例如 Chat Completions 会产生 `assistant → tool → user`。这两点影响对缓存和多轮历史的判断。[原文档](context-mechanism.md#L113) · [提示词组装](../harness/prompt.py#L258) · [结果投影](../harness/gateway.py#L517)

## 一、Context 的可靠性与容量

### 1.1 模型回复和动作结果分别在何时写入历史

| 时刻 | Harness 做什么 | 数据留在哪里 |
|---|---|---|
| 发请求前 | 会话启动读取设备信息。每个任务首轮额外采集主相机与状态，加入任务、技能、引导和剩余轮数 | `AgentLoop.context` 和请求体 |
| 成功解析模型响应 | `full` 的 `poll()` 提交本次输入、模型回复、上次的工具结果及增量游标。随后检查等待期间发生的引导或告警 | `ContextStore.messages`、`ledger` 和发送游标 |
| 执行本次决策后 | 记录 `Turn`，原生模式另有持久 Python 变量。下一次成功的模型请求才会把上次执行结果纳入 `full` 的账本 | `context['turns']`、工具缓存和 Python 命名空间 |

静态设备前缀、技能补丁、引导游标、周期角差、图像编码复用、隔离纠错都值得保留。尤其是请求失败时保留待发送回执，便于下一次请求继续处理同一次动作。模型回复已进入历史时，动作可能尚未执行。刚执行的动作也可能因同轮 `robo.finish()`、轮数耗尽或下一请求失败而未进入 `ledger`。[循环](../harness/loop.py#L112) · [提交回调](../harness/gateway.py#L341) · [账本](../harness/context.py#L151)

本机所用的 Chat Completions 协议下，首轮仅移动左臂后，第二次请求的尾部有以下差异。提示词需要分别解释代码单元摘要和逐项工具回执，并明确引导和状态可能出现在另一条消息中。[完整历史构造](../harness/gateway.py#L855)

| 模式 | 移动后新增的消息 | 实测 TCP 所在字段 |
|---|---|---|
| `tool_calling + full` | `tool` 给出批次与结果，随后 `user` 给出预算、状态增量及可用图像 | `result.moved_arms.left.tcp` |
| `json + full` | 单条 `user` 合并批次、反馈、预算等 | `result.feedback[0].actual` |

`LedgerTurn` 只存批号、工具、结果和图像 ID。原生调用 ID、代码、完整调用 ID 对照、当时的引导与错误缺少独立记录。`dynamic` 直接使用 `turns`，整条路径不提交这本账。另一个边界是 `build_main()` 会填充已有 `ImageStore` 的编码缓存。单独构建带图请求后，实测图像缓存有 1 项，消息和账本均为 0。事务保证主要覆盖消息和游标。[账本结构](../harness/context.py#L77) · [构建请求](../harness/gateway.py#L761)

**建议将执行记录与发送记录独立提交。** 每次动作返回时先写入实际执行结果和观测引用，附带来源批次、调用 ID、执行程度、异常和实际参数。模型请求成功时仅确认已发送到哪个事件。两种上下文策略都从相同事件序列生成，任务中断后也能判断最后执行到了哪一步。

### 1.2 `full` 的差量基准会落后于模型看到的状态

`sent_state` 仅随显式顶层 `state` 更新。动作返回的 `actual`、`measured_opening_m`、`moved_arms` 以及 `wait`、主动 `get_info` 携带的状态均未推进这个基准。实测状态只在首轮和异步告警时自动抓取。`state_changed()` 还会过滤 0.5 mm 和 0.1° 以内的变化。[状态比较](../harness/context.py#L16) · [状态投影](../harness/gateway.py#L780) · [游标更新](../harness/context.py#L153)

两种动作模式下，用 FakeRobotBridge 复现了同一条时间线。

| 时间 | 设备与消息 | 下一轮可以读到什么 |
|---|---|---|
| 首轮 | 左臂 TCP 的 X 为 0 m | 顶层 `state` 记录 0 m |
| 动作返回 | X 移到 0.1 m | 回执给出 0.1 m，`sent_state` 仍是 0 m |
| 下次请求等待期间 | 模拟异步告警，设备 X 已回到 0 m | Harness 查询到 0 m，与旧基准相同，省略纠正状态。提示中最新一次显式动作读数仍为 0.1 m |

另有三条信息丢失路径。

- 工具回执自带 `warnings` 时，批次或代码会停止，告警随 `result.warnings` 返回。只有 `note_warnings()` 从 `poll_warnings()` 收到告警才会额外查询状态。HTTP 实现的轮询恒为空。模拟动作附带掉落告警后，状态查询仍只有启动 `all` 和首轮 `state`。[告警处理](../harness/loop.py#L187) · [HTTP 行为](../bridge/http_client.py#L348)
- 自动首帧和内部状态查询只提取图像与状态，直接丢弃 `ToolResult.warnings`。首次取状态返回错误时，任务可能沿用会话初始化时的 `initial_state`。模拟开度从 0.08 m 变成 0.01 m 后，让首轮查询失败，模型收到的仍是 0.08 m。[首次观测](../harness/tools.py#L673) · [初始化](../harness/episode.py#L51) · [任务入口](../harness/episode.py#L86)
- 模型等待期间收到告警时，原生调用会收到 `discarded` 配对回执。`json + full` 会保留已经提交的助手动作，下一条只有告警及可选状态，缺少明确的未执行标志。该分支与新引导触发的 `discarded_decision` 行为不同。[决策丢弃](../harness/loop.py#L128)

**建议先让告警触发强制刷新。** 所有入口统一收集告警和失败，标记被丢弃、部分执行和尚未开始的调用。出现滑落、执行不确定或状态冲突时，强制发布可用的最新实测值，查询失败则标明未知。常规轮维护分臂的最新已知值和各字段采集时刻，继续只发增量。

### 1.3 `dynamic` 会改变证据顺序和有效性

- **首轮观测会消失。** 自动首帧和初始状态没有对应 `Turn`。成功收到第一份决策后，循环移除 `images` 和 `state`，重建仅依赖剩余字段和工具历史。两种动作模式首轮仅做一次 `move` 后，第二次请求均为 0 张图且没有整份 `state`，未移动的另一臂也失去基线。当前配置又隐藏了主动 `get_info`。[清理位置](../harness/loop.py#L124) · [动态重建](../harness/gateway.py#L962)
- **新引导被放在旧决策之前。** 任务、最新状态、全部引导、技能和当前预算重新拼进第一条用户消息。旧动作会出现在新要求之后，模型难以判断哪些执行发生在改口之前。`json + dynamic` 的异步告警还可能以单独的 `{"warnings":[...]}` 消息出现，与系统说明的 `errors` 格式有差异。[运行时字段](../harness/gateway.py#L783) · [JSON 版本的历史](../harness/gateway.py#L1007)
- **失败的 `show` 会挤掉上次成功帧。** `main_history()` 逆序遍历时先按调用登记相机，再判断是否有成功图像。自动首帧、一次成功 `show`、同相机一次失败 `show` 后，连续三次请求的图片数为 `1 → 1 → 0`。新调用设置 `feed:false` 也可使旧帧失去位置。历史裁剪还可能将 `show(step=0), locate(step=1)` 重放成只有 `steps=1` 的 JSON 示例。[裁剪逻辑](../harness/gateway.py#L45)
- **附件依赖顺序推断。** `Turn.images` 是扁平列表，`measure` 的 `annotated` 在压缩时被省略，重建会根据请求参数推测附件数量。模拟后端对 `annotate=true` 只返回数值，紧接着拍腕部图。后续裁剪旧腕部 `show` 时，这张旧图仍出现在 `measure` 下面。两种模式都能复现。[测量精简](../bridge/protocol.py#L431) · [附件匹配](../harness/gateway.py#L77)
- **重建会舍弃供应商返回的元数据。** `full` 尽量保存原始模型响应，`dynamic` 用工具名和参数合成助手消息。四种线协议的本地回放均观察到这一差异。Gemini 案例中，`dynamic` 合成的 `functionCall` 缺少原 `thoughtSignature` 与原生 ID，构造 `functionResponse` 时也只带名字和结果。线上兼容性需按实际模型验证。[助手消息重建](../harness/gateway.py#L479) · [响应解析](../harness/gateway.py#L1213)

建议保留一个带采集时刻的任务起点，把新引导、告警、当前状态和预算放在时间线尾部。按实际返回的附件记录 `call_id`、相机、图像类型、采集步和有效性。最后一次成功帧可以供参考，动作或等待后应标为历史帧。压缩时成组保留近期原生调用与配对结果，旧事件可生成明确标记的摘要。

### 1.4 图像去重节省了编码工作，请求体仍会增长

用本机 `dishrack / X5` 的 640 × 480 主相机帧和中心点标注图，分别为 51,552 和 52,151 字节。固定使用这两份 JPEG，带交互模式工具目录和当前 skill，按 Chat Completions 格式构造请求。第 1 次请求含自动首帧，此后每轮固定 `show()`，或 `show()` 后做一次默认标图的 `measure`。表中体积为 HTTPX 序列化后的单个 JSON 请求体，单位为 MiB。

| 动作模式 | 上下文 | 仅 `show` 第 128 次 | `show + measure` 第 8 次 | 第 32 次 | 第 128 次 | 第 128 次图像块数，含标图 |
|---|---|---:|---:|---:|---:|---:|
| `tool_calling` | `full` | 8.466 | 1.008 | 4.192 | 16.925 | 255 |
| `tool_calling` | `dynamic` | 0.112 | 0.548 | 2.155 | 8.580 | 128 |
| `json` | `full` | 8.450 | 1.005 | 4.187 | 16.915 | 255 |
| `json` | `dynamic` | 0.077 | 0.545 | 2.148 | 8.562 | 128 |

`full` 的 `ImageStore` 只有两份内容，最后一次请求仍序列化了首帧和 127 对图片。`dynamic` 保留一张 `show` 和 127 张标注图，原生模式还保留旧代码调用。单次请求随轮数近似线性增长时，累计发送量按轮数的平方增长。实际视觉 token、缓存命中、费用和延迟需要供应商返回的用量与计时数据。[图像缓存](../harness/context.py#L40) · [Chat 图片编码](../harness/gateway.py#L458) · [请求发送](../harness/gateway.py#L1040)

当前 `max_decisions`、输出 token、响应大小与超时分别限制轮数、输出和时间。输入 token、请求字节、图片数量缺少发送前预算。`EventLog` 在收到回复后统计用量，格式纠错重试只返回最终一次的用量。建议分别设定输入窗口预留和传输体积预算，按实际请求计量。逼近预算时先移除失效的标注图和重复帧，再将旧历史压缩为已完成子目标、最近有效观测、未解决错误及最新计划，固定保留最近的调用与结果配对。[网关限制](../harness/gateway.py#L1054) · [用量记录](../harness/events.py#L355)

### 1.5 任务进度、技能和剩余预算

`update_plan` 修改 `context['plan']`，回执只含总数和已完成数。模型通常从自己的旧调用恢复计划。若 Python 通过变量或循环生成条目，旧代码中可能缺少具体值。`load_skills()` 每个任务读取目录中全部合规 Markdown，`full` 后续发送补丁，`dynamic` 全量重发。建议将最新计划和阻塞事项放进可恢复的任务摘要，并按任务相关性和容量选择技能。技能应注明适用设备、条件和失败情形。[计划回执](../harness/tools.py#L842) · [技能加载](../harness/tools.py#L329) · [运行时消息](../harness/gateway.py#L799)

模型只能看到 `remaining_decisions`，计数已经扣除了当前轮。用 `max_decisions=1` 实测，两个模式都能在看到 0 时执行一次移动，随后任务因轮数耗尽失败。时间限制和定位剩余次数也会影响能否完成复核。建议明确最后一轮的终结约定，提前为视觉复核与最终判断保留机会，并在可获得时提供剩余时间和定位配额。[轮数计算](../harness/loop.py#L122) · [循环结束条件](../harness/episode.py#L99) · [定位配额](../sim/backend.py#L672)

## 二、两种工具调用模式的不足

### 2.1 `tool_calling` 的优势与失效方式

模型每轮选择一个原生工具。`run_python` 可以在一次往返中根据数值回执做几何运算、条件判断和连续动作。`finish` 直接结束，代码内还有 `robo.finish()`。适合依赖数值计算和反馈的任务，前提是能分清测量、计算、已执行动作和待验收结果。[原生调用解析](../harness/protocol.py#L139) · [执行入口](../harness/loop.py#L152)

**实测值可以被同一单元的普通计算改写。** 在当前 MuJoCo 场景，自动首帧之后运行以下代码即可复现。

```python
p = robo.measure(points=[[0.5, 0.5]], annotate=False)["points"][0]["position_m"]
print(p)
p[2] += 0.05
```

`stdout` 为 `[0.0011, 0.3524, 0.765]`，下一次模型请求的 `feedback` 却给出 `[0.0011, 0.3524, 0.815]`。`report` 展开 `details`，SDK 又用 `dict(details)` 返回浅拷贝，两者共享嵌套列表。模拟 `locate` 返回可变列表时，`full`、`dynamic` 都复现了同样的问题。应在执行器记录回执时冻结或深拷贝数据，给 SDK 返回独立副本。计算目标时也可显式复制坐标。[单调用记录](../harness/code_runner.py#L530) · [并发返回](../harness/code_runner.py#L642)

**代码单元结束、工具成功、任务达成有不同判据。** 实测 `move` 成功后出现 Python 计算错误，已执行动作和先前赋值仍然有效。`check=False` 忽略一次 `ik_failed` 时，单元顶层返回 `ok`，失败留在 `feedback` 中。`check=True` 只对 `status="error"` 抛出 `ToolExecutionError`。`not_found`、`partial`、`ambiguous` 和 `reached=false` 都需要单独判断。建议回执明确给出最后成功调用、失败或中断位置以及待复核项，恢复时从实测状态继续，避免整段重复执行。[检查条件](../harness/code_runner.py#L547) · [异常与结果](../harness/code_runner.py#L969)

**持久变量的寿命长于测量的有效期。** 字典、数组和函数跨轮保留，动作、等待、滑落或目标变更不会让旧坐标自动失效。`moved_arms` 按字段合并本单元内的运动回执，`move` 更新 TCP，`grip` 更新开度，字段可能来自不同步骤。常规动作的中间接触变化可能只剩最终值。建议为观测保存来源与版本，摘要保留接触状态转变、实际偏差和最后写入步。[命名空间](../harness/code_runner.py#L890) · [动作合并](../harness/code_runner.py#L388)

**同轮结束会跳过新的视觉证据和部分用户引导。** `robo.show()` 向 Python 返回状态和相机名，图像在代码执行完后交给模型。同一单元先 `show()` 再 `robo.finish()` 时，模型没有看到刚拍的图片。模拟最后一次移动期间收到“先停下确认”，紧接 `robo.finish()` 时任务直接完成，引导还在队列中。若下一句是普通 SDK 工具，引导会触发中断。建议让结束请求经过同一套引导、告警和验收检查。[工具前检查](../harness/code_runner.py#L437) · [结束方法](../harness/code_runner.py#L857) · [立即返回](../harness/loop.py#L161)

**代码预算和自检作用域。** 单元有 32 次工具、16 次动作、20,000 行执行事件、4,096 字符标准输出等限制。计算与主循环同进程，行计数无法约束所有耗时计算，执行期间的墙钟和内存缺少独立上限。更直接的问题出现在 `--check-api`。它要求模型只做 `show`，实际先运行完整代码再检查调用列表，第二轮的兜底代码也可执行。用 FakeRobotBridge 返回一次 `move`，自检最终失败，Bridge 已收到动作。应在自检执行器上只开放指定观测能力，并将第二轮限定为结束确认。[限制](../harness/code_runner.py#L38) · [执行过程](../harness/code_runner.py#L949) · [自检](../harness/episode.py#L190)

### 2.2 `json` 的优势与失效方式

`{"tools":[...]}` 提供可整体检查的计划，适合目标参数已知、执行顺序明确的短批次。`dispatch_batch()` 会预检工具注册、参数结构、步号连续性和重复动作，并按 `batch_id` 缓存结果。重复提交相同批次可以复用回执。模型重新生成相同动作时会得到新的批号，因此仍需通过执行记录处理部分成功后的恢复。[批次调度](../harness/tools.py#L941)

**同一步的列表顺序与真实执行顺序不同。** 调度器先按列表分配 ID，随后执行所有非 `move/grip` 项，最后统一下发动作。回执按原始列表排列。在模拟 Bridge 中让照片记录拍摄时的左臂 X，得到下表。[调度顺序](../harness/tools.py#L1012) · [结果排序](../harness/tools.py#L1088)

| 请求 | 实际顺序 | 返回的照片 |
|---|---|---|
| JSON 中 `move` 和 `show` 都为 `steps=0` | `show → move` | 移动前，X 为 0 m |
| JSON 中 `move` 为 0，`show` 为 1 | `move → show` | 动作成功后采集 |
| Python 中连续调用 `robo.move()`、`robo.show()` | `move → show` | 移动后，X 为 0.1 m |

同样的问题影响 `wait`、`get_info`、`update_plan` 和 `edit_skill`。比如同一步把清单标成完成并发出动作，计划可能先写入，动作随后失败。MuJoCo 下将 `show → wait → show` 放在同一步，实测只捕获 1 个快照，两张图相同，下一步 `measure` 返回 `stale_observation`。建议把等待作为明确的时间边界，限制会混淆执行时刻的组合，同时给回执标明采集时机和跳过的调用。[共享快照](../sim/backend.py#L398) · [等待改变观测版本](../sim/backend.py#L628)

**步号只提供顺序。** JSON 不能用同批 `locate` 返回的新坐标填后续参数，也不能表达“仅在唯一匹配且夹持稳定时继续”。当前失败短路依赖 `status=error`、告警或引导。在模拟 Bridge 中，`locate=not_found` 后的预写 `move` 仍执行。`move` 返回 `status=ok, reached=false, approximate=true` 后，下一步 `grip` 也执行，两次批次顶层都为 `ok`。原生模式若省略显式分支也有同样行为。独立动作可以继续合批，依赖新证据的动作应跨轮决策，或由运行时提供明确的前置条件。[动作放行](../harness/tools.py#L1034) · [批次状态](../harness/tools.py#L1093) · [近似位姿](../sim/backend.py#L90)

**三层约束存在差距。**

| 层次 | 本地验证 | 建议 |
|---|---|---|
| 发给模型的 `MAIN_WIRE_SCHEMA` | 即使显式选用 `json_schema`，该 schema 也接受 `{}`、缺少原因的失败结论、混合 `tools` 与 `status`、未知工具名。OpenAI 路径使用 `strict=false` | 按供应商支持的子集从已启用的 `ToolSpec` 生成约束，保留本地最终校验 |
| `_parse()` 和时间线 | 本地会拒绝混合输出和缺失失败原因。合法 JSON 违反结构时走外层重决策，缺少失败原因只反馈“根对象，anyOf”。未知工具名在批次预检时拒绝 | 给出具体项、字段、期望值和执行范围，例如“第 2 项缺 arm，整批未执行” |
| 动作参数 | `validate_timeline()` 接受空目标 `move`、绝对位置和相对平移并存、超出已知开度范围的 `grip`。单臂省略 `arm` 与显式写唯一臂名也能让同一步的两个 `move` 同时通过 | 先归一化唯一臂名，校验互斥项、至少一个有效目标及已知静态边界。运行时的工作空间与运动学检查仍由后端负责 |

部分参数错误要等到后端收到动作才暴露。在当前 MuJoCo 场景先提交有效的 `grip`，下一步提交只含臂名的 `move`。两种模式都先执行了夹爪动作，随后才报告 `invalid_arguments`。回执里的 `executed=none` 只对应失败的 `move`，整轮实际执行了 1 个动作。[参数结构](../harness/tools.py#L449) · [预检](../harness/tools.py#L976) · [后端校验](../sim/backend.py#L814)

Python 与 JSON 的数值处理也有差异。向测试 Bridge 提交相同的 `0.123456 m`，Python 实际下发 `0.1235`，JSON 实际下发 `0.123456`，但 `json + dynamic` 却重放为 `0.1235`。建议记录实际下发值，显式区分展示精度和执行精度。[线协议结构](../harness/protocol.py#L31) · [解析](../harness/gateway.py#L1274) · [动作量化](../harness/code_runner.py#L488) · [JSON 历史量化](../harness/loop.py#L181)

**`feed:false` 会隐藏决策所需的反馈。** 在 `json + dynamic` 中，保留条件是开启反馈，或结果为 `error/aborted`。`not_found`、`ambiguous`、`partial`、近似到达、无接触等都可能消失。实测一次未找到碗的定位只返回 `{"status":"ok","feedback":[]}`。`full` 会保留回执。允许省略冗余图片时，仍应保留调用 ID、结果状态和影响下步的异常字段。[回执筛选](../harness/tools.py#L1094)

### 2.3 两条路径的共同边界

**控制故障处理存在路径差异。** 用相同的 FakeRobotBridge，让 `execute_actions()` 抛出 `BridgeControlFault`，后端本身只抛异常。三条路径均显示任务失败且需要重启，Harness 实际调用 `emergency_stop` 的次数如下。

| 路径 | 停止调用次数 | 原因 |
|---|---:|---|
| `tool_calling` 单独 `robo.move()` | 1 | 异常传到任务层，任务层调用停止接口 |
| `tool_calling` 的 `robo.parallel()` | 0 | 并发分支提前将 `emergency_stopped` 置为真 |
| JSON 批次中的单个 `move` | 0 | 时间线分支也提前置位，任务层跳过停止接口 |

部分后端会自行进入保持状态。本实验测量 Harness 发出的接口调用次数。建议统一由任务层处理停止请求，记录后端是否已确认、调用是否成功，避免仅凭捕获异常推断停止已完成。现有同名测试只断言失败和重启标志。[JSON 异常路径](../harness/tools.py#L1056) · [Python 并发异常路径](../harness/code_runner.py#L609) · [任务层检查](../harness/episode.py#L105) · [现有测试](../tests/test_harness_tools_and_loop.py#L827)

**同步能力取决于后端。** 默认 `RobotBridge.execute_actions()` 顺序执行，HTTP 的组合端点不可用时也会走这一路径。用顺序执行的 Bridge 测试，第一项 `move` 已返回错误，同组第二项 `grip` 仍被调用，两种模式都能复现。建议区分“可以顺序完成”和“必须同步”的请求，降级时公开实际执行方式。顺序执行遇到错误或告警时，将后续命令标为未执行，保持回执与请求逐项对应。[默认执行](../bridge/base.py#L118) · [HTTP 降级](../bridge/http_client.py#L279)

**日志也会影响控制流。** 模拟后端返回 `approximate=true` 且省略可选的 `target` 时，普通终端日志直接索引 `result['target']`，JSON 路径抛出 `KeyError`，Python 路径将其报告为模型代码错误。应让诊断展示能容忍可选字段缺失，保留已经发生的动作及真实回执。[可选诊断字段](backend-protocol.md#L465) · [日志实现](../harness/events.py#L542)

**成功判定缺少证据等级。** `Harness` 在 `end_task()` 收到明确的 `truth_success=false` 时会把完成改为失败。内置 `expected_placements()` 只对一个精确匹配的红色方块入盒任务建立验收条件，还要求场景中存在对应物体。以当前 `dishrack` 场景运行“把碗放入沥水架”，用模型替身在第一轮直接返回完成。两种模式都得到 `actions_executed=0`、`truth_success=None`、`success=True`。真实模型提前报告完成的概率仍需在线评测。[终评逻辑](../harness/episode.py#L127) · [真值任务映射](../sim/evaluation.py#L11) · [评估输出](../sim/evaluation.py#L62)

建议结果里分别保留模型结论、验证来源、证据时刻和物理结论。纯观察任务、目标本来已满足的任务可以零动作完成。需要改变实物状态的任务，在近期有动作、滑落或未解决错误时，应要求能够证明当前目标关系的后续观测。有后端评估能力时，可在结束前用于决定是否还有恢复机会。未知真值单独统计，避免把模型自报完成率直接用于比较两个模式。

## 三、两套 prompt 的具体问题

### 3.1 共享部分应说明哪些证据可以支撑下一步

`build_system_prompt()` 先拼角色、设备和状态约定，再按模式加入 API 或 JSON 目录与规则，最后附加场景说明。主任务、技能、状态、预算和图片另放在用户消息中。本机交互配置下 `full` 的 Python 系统提示词为 7,290 字符，JSON 为 6,375 字符。非交互时分别为 6,831 和 5,823 字符。这些数字只统计系统文本，不含工具声明、图片、技能和历史。优先腾出篇幅写清决策依据，比继续枚举参数更能覆盖已复现的问题。[构造入口](../harness/prompt.py#L258) · [工具说明](../harness/tools.py#L430)

| 现有约定 | 模型容易误解的地方 | 建议改写或配套调整 |
|---|---|---|
| 首轮及告警时附 `state` | 实际依赖后端能力、告警来源、查询结果和差量门控 | 明示 `state` 的可选性、采集时刻和有效范围。缺字段表示未知或未更新时分别标记，查询指引按启用工具生成 |
| `bilateral_contact` 为“双侧有效夹持” | MuJoCo 判断的是两指在当下接触同一已知实例。持续持有、目标身份、搬运后稳定性还需其他证据 | 告知模型先确认对象和双侧接触，移动后再检查接触与目标相对位置。`one_sided_contact`、`unknown`、`no_contact` 分别处理 |
| `drive_target_opening_m` 表示闭合受阻 | 压缩器采用目标和实测的绝对差大于 2 mm，两个方向都可出现。成功 `move` 的显式 `no_contact` 还会被省略 | 给出实测与目标的大小关系，区分无接触和无传感信息，保留从有接触到无接触的变化 |
| `measure` 读取最近一次 `show` | 初始图也能测量，`wait` 会使 MuJoCo 旧帧过期。`locate` 获得新定位不等于更新了可测量的 `show` 帧 | 标记相机和有效帧。等待或动作后重新取图。使用新图选点时让模型先收到图，再提交点位 |
| 观测确认后结束 | “恢复原位”“放入”“持续夹住”“查看”需要不同证据。统一强调稳定落位容易误导持续夹持任务 | 从用户目标与最新引导提取可观察条件。声明完成时说明最后一次有效观测如何覆盖这些条件 |
| `task`、`user_guidance`、`skills` 和场景说明同时出现 | `additional_info` 放在系统消息末尾，可能包含默认目标分配。技能和历史决策也可能与新引导冲突 | 区分设备硬约束、任务目标、场景默认值和经验。新引导更新任务要求，冲突的旧计划和依赖它的目标需重新确认 |

例如“把碗放入沥水架”的验收需要确认碗已受架子支撑、松爪后位置稳定、夹爪已脱离。只有夹爪 `no_contact` 时，碗也可能已经掉到架外。可将这种任务相关的判断放进当前任务消息，把通用的返回值含义留在稳定系统前缀中。[接触判定](../sim/simulation.py#L201) · [持有更新](../sim/simulation.py#L229) · [状态压缩](../bridge/protocol.py#L222) · [动作回执](../bridge/protocol.py#L375) · [柜子场景说明](../sim/scenes/pantry/pantry.prompt.json)

**相机与定位还涉及后端契约。** 系统文案把默认相机固定描述为头部前视，而默认选择可以是 `table_edge`、`overview` 或其他相机。工具构造接受相机名称列表，提示词却在读取方向时调用 `.values()`，用 `cameras=["top","bottom"]` 会触发 `AttributeError`。后端声明 `locate=false` 时目录仍然暴露定位工具。若它属于强制核心工具，可在启动时明确报告能力缺失。若允许降级，则应同步调整目录、执行器和恢复文案。[相机选择](../sim/simulation.py#L306) · [设备文案](../harness/prompt.py#L97) · [工具生成](../harness/tools.py#L391)

`locate` 文案列出状态和几何量，却没有给出 `objects` 数组的访问示例。零候选时该键会被省略，多候选时每个对象只剩位置、朝向和尺寸。原始的描述、采集时间和标识在精简后丢失。同类物体换视角时，数组下标缺少稳定的对应关系。建议给出 `objs = r.get("objects", [])` 这类示例，要求核对 `status`、候选数、目标方位及可见区域。需要跨轮跟踪时，可用任务内引用关联候选与观测，保留来源相机和采集时刻。[原始定位结果](../sim/localization.py#L175) · [精简字段](../bridge/protocol.py#L388) · [工具文案](../harness/tools.py#L439)

在方块测试场景中，同一单元 `show → locate` 与 `locate → show` 均仅采集一个快照，均定位成功。前者在后端还跟踪 1 个目标，后者剩 0 个，因为 `show` 清空了已有定位记录。这会影响目标漂移检查。应按同一快照保留相关定位，明确哪些帧和坐标已经失效。内部仿真实例编号可继续留在后端。[清空定位](../sim/backend.py#L442) · [登记定位](../sim/backend.py#L702) · [漂移检查](../sim/backend.py#L747)

### 3.2 `tool_calling` 提示词与实际 Python API

**最直接的矛盾在 X5 设备参数。** 系统设备段用 `static_device()` 把共用参数提到 `arm_spec`，左右臂下仅保留差异。`robo.static_info` 返回每臂完整字典。文案称它“与系统提示词一致”。在实际场景中，读取 `robo.static_info["arm_spec"]` 触发 `KeyError`，`robo.static_info["arms"]["left"]["opening_range_m"]` 正常返回 `[0.0009, 0.0888]`。[设备折叠](../bridge/protocol.py#L249) · [API 文案](../harness/prompt.py#L201) · [实际初始化](../harness/code_runner.py#L878)

`align_tcp_rot()` 的默认接近轴和开合轴是 TCP 的 `+Z`、`+Y`。实测这台 X5 的参数为 `[0,-0.0096,1]`、`[-1,0,0]`。指定世界接近方向 `-Z`、开合方向 `+X`，将计算出的旋转矩阵乘以设备真实开合轴，省略轴参数时得到世界 `-Y`，与目标夹角 90°。显式带入设备两轴得到 `+X`。这是矩阵计算验证，运动学可达性另由后端判断。[函数默认值](../harness/code_runner.py#L193) · [设备轴来源](../sim/simulation.py#L129)

建议在已知臂 ID 和参数结构时生成可运行的示例。对当前 X5，可用下面这段核对方向。

```python
arm = "left"
spec = robo.static_info["arms"][arm]
R = align_tcp_rot(
    [0, 0, -1], [1, 0, 0],
    approach_axis_tcp=spec["approach_axis_tcp"],
    closing_axis_tcp=spec["closing_axis_tcp"],
)
print("世界系开合方向", (R @ spec["closing_axis_tcp"]).round(4).tolist())
```

手写 API 文案与通用工具说明还存在以下差异。

- `robo.move` 的位姿参数只能按关键字传入，文案缺少 `*`。多臂签名固定写 `left/right`，与自定义臂名可能冲突。`robo.parallel()` 返回列表，`move_cmd/grip_cmd` 返回命令对象，`finish` 用控制信号结束，与“均返回精简量化字典”的概括冲突。[方法定义](../harness/code_runner.py#L724) · [并发方法](../harness/code_runner.py#L812)
- `robo.show()` 字典在 MuJoCo 中只有 `status` 和 `camera`，图像随外层回执返回。`robo.measure(points=[0.5,0.5])` 实测报错，`points=[[0.5,0.5]]` 成功，提示应展示完整容器层级。关闭 `measure` 后，代码规则仍推荐 `robo.measure`。说明文字中的布尔值也应按 Python 使用 `True/False`。[测量归一化](../harness/code_runner.py#L246) · [固定规则](../harness/prompt.py#L240)
- `grip` 在当前后端可能返回 `reached_opening`、`contact_limited`。实测开度到位同时出现在 `moved_arms` 和 `feedback` 中，原因是常规夹爪结果过滤只识别 `ok`。检查夹持必须结合 `contact` 与实测开度。`move` 正常到位时，精简回执通常省略 `reached`。写示例时应按实际键是否存在处理。[夹爪结果](../sim/motion.py#L352) · [过滤逻辑](../harness/code_runner.py#L424)

**建议替换“同轮闭环”的核心说明**

> 同一单元可以根据数值回执计算下一步。先检查定位候选、测量子项和动作实际结果。计算派生目标时复制原坐标。若判断依赖新图，调用 `robo.show()` 后结束本单元，下一轮查看图像。`check=True` 只自动处理工具错误。未找到、候选不唯一、未到位、夹持不稳时，先获取能消除疑点的观测。中断前的动作和变量可能仍然有效，重新确认受影响的位姿再继续。需要使用新图验收时，在下一轮调用原生 `finish`。

### 3.3 `json` 提示词与实际批次协议

当前目录由 `ToolSpec.schema` 生成紧凑签名，设备枚举与可选工具能随配置变化。输出约束也给了单步和多步示例。对模型最重要的缺项是何时必须交回控制权，以及如何解读刚收到的结果。[目录与批次规则](../harness/prompt.py#L159)

- **写清步号和模型轮次的区别。** 同批所有参数在发出时已经确定。模型只有等整批返回以后才能看到任意一步的图片和定位结果。同一步的 `show` 是动作前观测。需要验收动作时，必须在后一步拍摄，再由下一轮判断。需要同步的动作只在后端明确支持时才可依赖同步语义。
- **提供真实的回执外形。** 文案写“批次回执含 `batch_id`、`status` 和 `feedback`”，实际需要读 `result.status` 和 `result.feedback[]`。预检失败可缺 `feedback`。`errors`、`result.warnings`、`result.code` 与单项 `status` 分属不同层次。`stopped_at_step` 仅指发生中断的位置，同步骤中可能有已执行项和跳过项。[用户消息封装](../harness/gateway.py#L843) · [中断回执](../harness/tools.py#L1111)
- **使用有判断价值的示例。** 当前多步示例在场景未变时重复 `show`。`dynamic` 版本还示范了 `feed:false`，却缺少隐藏负面结果的说明。更有帮助的例子是先取得图像与定位，收到 `not_found` 后换视角，收到多个候选后先消歧。例子中相机名应取自当前设备。[输出示例](../harness/prompt.py#L181)
- **说明纠错后哪些动作可以重试。** JSON 语法错误有一次隔离重试，提示只重复 JSON 格式要求。结构错误可能另耗一轮，工具执行错误则可能已有动作完成。建议在错误中写明失败阶段、具体字段和已执行范围，优先修复当前错误。[纠错文案](../harness/prompt.py#L30) · [重试逻辑](../harness/gateway.py#L1070)

**建议加入 JSON 路径的规则**

> 每次只提交参数已经确定的步骤。如果下一动作需要用本次定位、测量、接触或图像做判断，请在获取该证据后结束批次。同一步先执行观测和其他非动作工具，再执行机械臂动作。动作后的核对图放在更晚的步骤。收到结果后先看 `result.status`、`result.warnings` 和 `errors`，再逐项核对 `result.feedback`。目标缺失、候选不唯一、未到位或接触异常时，先更新观测。仅凭批次 `ok` 无法确认物理目标已达成。

以本机相机为例，可以给模型一组行动与回执配对的短示例。这里的回执为演示数据。

```json
{"tools":[{"name":"show","arguments":{"camera":"cam_head"},"steps":0},{"name":"locate","arguments":{"query":"红色碗","camera":"cam_head"},"steps":0}]}
```

```json
{"batch_id":4,"result":{"status":"ok","feedback":[{"call_id":8,"step":0,"name":"show","status":"ok","camera":"cam_head"},{"call_id":9,"step":0,"name":"locate","status":"not_found","camera":"cam_head"}]},"remaining_decisions":123}
```

此时只确认了批次已执行。碗的位置仍然未知。下一轮可以依据已收到的主视图选择能看到目标的相机，或在目标可见且 `measure` 已启用时测量对应区域。

## 四、同一物理任务下的对照实验

选用项目有明确物理验收条件的“把红色方块放进青绿色盒子”。采用 `piper_blocks.xml` 测试场景、X5、DemoLocator 和关闭 `update_plan`、`edit_skill` 的单次任务配置。模型侧由本地脚本生成 Chat Completions 响应，经过真实 `ModelGateway` 组装、解析和上下文投影，再由 Harness 执行。每套策略下四种组合各运行一次，共 8 次。表里的 KiB 是该次任务所有模型请求体的累计字节数除以 1,024。[场景](../tests/fixtures/piper_blocks.xml) · [验收条件](../sim/evaluation.py#L29)

| 组合 | 项目演示策略的轮数 | 累计 KiB | 统一决策时机后的轮数 | 累计 KiB | 两次物理评估 |
|---|---:|---:|---:|---:|---|
| `tool_calling + full` | 3 | 423.7 | 4 | 565.2 | 均通过 |
| `tool_calling + dynamic` | 3 | 235.5 | 4 | 314.0 | 均通过 |
| `json + full` | 14 | 1,950.7 | 4 | 555.1 | 均通过 |
| `json + dynamic` | 14 | 1,069.4 | 4 | 304.0 | 均通过 |

每次均执行 13 次工具调用，其中 9 次机械臂动作。第一组沿用 `DemoPrimary`，脚本从单独保留的执行历史选择下一条回复。Python 在一个单元内定位并抓放，JSON 分轮发出每个动作。第二组按同样的四个决策时机编排两条路径。

1. 采集图像，同时定位方块和目标盒。要求两次定位分别只有一个候选。
2. 用已知位置生成接近和抓取动作。
3. 检查夹爪双侧接触，再执行搬运、释放、撤回和拍照。
4. 确认收到最终图片，脚本发出完成结论，后端按物理真值评分。

这组任务中，通过分批就能将 JSON 的决策轮数从 14 降到 4。数值判断可在代码里完成时，Python 能进一步减少往返。遇到需要模型查看新图的判断，两条路径都要留出下一轮。选模式时可优先看下一步所需的信息何时可用。[Python 演示](../harness/demo_policy.py#L165) · [JSON 演示](../harness/demo_policy.py#L244)

脚本直接使用结构化执行结果，最终评分由仿真器完成。实验验证了工具调度和请求投影，实际视觉理解、提示词对成功率的影响、在线缓存效果和真实设备行为仍待单独测量。直接运行 `--demo` 会走 `DemoGateway`，它跳过 `ModelGateway` 的提示词组装和协议重放，无法单独验证本报告中的上下文差异。[Demo 入口](../harness/session.py#L122) · [脚本网关](../harness/demo_policy.py#L313)

## 五、建议优先级和验收方式

建议保留两种模型接口，统一它们下方的执行和观测记录。当前 JSON 的 `run_timeline()`、Python 单调用的 `run_single()` 和并发的 `run_parallel_actions()` 各自负责一部分中断、计数、告警和回执处理。将“记录实际调用 → 接收实测结果 → 更新分臂状态与观测有效性 → 判定能否继续”集中到共享执行路径，模型接口只负责产生调用和选择下一步。这样每一种调用方式都能获得同样的执行事实。[JSON 调度](../harness/tools.py#L1001) · [Python 单调用](../harness/code_runner.py#L477) · [并发调用](../harness/code_runner.py#L554)

生成下一次请求时，保留稳定的设备、通用规则和启用工具前缀。任务摘要保存当前目标、阶段、最近可靠的观测与冲突。最近几轮按供应商协议保留原始调用和配对回执。消息尾部放最新引导、告警和预算。对于 `full`，只在超过预算时重新建立前缀。对于 `dynamic`，每轮按相同规则挑选证据。两条路径都要能回答“本次引导到来后，哪条动作实际执行了，什么观测能证明结果”。

| 优先级 | 改动方向 | 最小回归条件 |
|---|---|---|
| P0 | 统一控制故障处理，收紧 `--check-api` 可执行范围 | 在 JSON、Python 单调用和并发路径模拟同一故障，检查实际停止调用与回执。自检给出动作请求时，Bridge 收到的动作数为 0 |
| P0 | 冻结原始观测，修正 X5 几何函数和参数文案 | 原地修改 SDK 返回的坐标后，历史测量值保持原始读数。以设备真实轴验证 `R @ closing_axis_tcp` 与目标方向一致 |
| P1 | 统一执行记录与最新状态，标记丢弃、跳过和部分完成 | 覆盖状态 A → B → A、首帧告警、工具内告警、异步告警以及最后一个动作中的用户引导。能从下一条请求判断最新证据和实际执行范围 |
| P1 | 按观测来源裁剪图像，保留有效起点与协议配对 | 覆盖首轮只移动、最新拍照失败、标注图缺失、等待后测量、同相机多图。对四种线协议检查调用与回执关联 |
| P1 | 补足批次前置条件、未到位处理和完成依据 | 单独验证 `not_found`、`partial`、`reached=false`、`no_contact` 和滑落恢复。任务可区分物理验证、自报完成、验证失败 |
| P2 | 增加输入预算及历史压缩，按能力生成 prompt | 连续 128 轮观测时，按配置限制请求体、图片和输入预算。压缩后仍保留最新目标、计划、告警及关键证据。禁用的能力从示例和说明一并移除 |

### 验证范围

- 现有 10 个测试模块分组运行，共 96 个测试方法，95 个通过。与 Harness 直接相关的 88 个测试全部通过，包括上下文、两种调用模式、代码执行、HTTP、MuJoCo、终端和解耦测试。
- 额外的物理回归中，`test_supported_robots_lift_two_kg_through_contact_and_hold_it` 的 X5 与 Piper 两个子用例均报 `KeyError: 'control'`。负载脚本仍从 `harness.config.DEFAULTS` 取 `control`，当前控制参数位于 `sim.config`。错误发生在建立该项测试的仿真环境时。[脚本](../scripts/check_robot_payload.py#L38) · [出错行](../scripts/check_robot_payload.py#L48) · [测试](../tests/test_robot_payload.py#L100)
- 额外复现使用本机虚拟环境、无窗口 MuJoCo、项目测试用 Bridge 和 HTTPX MockTransport。请求体积实验固定重复相同图片以隔离编码与裁剪效果。报告中的提示词和实现改动均为评审建议。
