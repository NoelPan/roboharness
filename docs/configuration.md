# 配置说明（`config.json`）

本项目配置严格按**主控侧**与**后端侧**各自独立存放：

1. **主控侧配置（根目录 `config.json`，模板见 [config.example.json](../config.example.json)）**：仅包含 `provider`、`runtime`、`tools`、`bridge` 四个顶层配置节，禁止混入后端专属参数。
2. **自带 MuJoCo 后端配置（`sim/config.json`，模板见 [sim/config.example.json](../sim/config.example.json)）**：`sim/config.json` 已加入 `.gitignore`，独立管理场景、机器人型号、渲染器、定位视觉模型、感知与运动控制参数，详见 [sim/README.md](../sim/README.md)。
3. **其他仿真器或真机后端**：配置保存在各自独立项目中，不由主目录管理。

根目录 `config.json` 由 `harness/config.py` 严格校验（拒绝未知字段、重复键与 `NaN`/`Infinity`）。省略任意字段时使用下表默认值。

---

## 1. `provider`（主模型 API 与传输配置）

Harness 主模型网关原生支持四种线协议：`chat_completions`（OpenAI Chat Completions）、`responses`（OpenAI Responses）、`anthropic`（Anthropic Messages）与 `gemini`（Google Gemini `generateContent`）。

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `base_url` | `string` | `"https://api.openai.com/v1"` | 服务根地址（无凭据、无查询参数/锚点；远程必须 HTTPS，仅 `localhost`/`127.0.0.1`/`::1` 允许 HTTP）。各 `wire_api` 拼接规则：<br>- `chat_completions`：`{base_url}/chat/completions`<br>- `responses`：`{base_url}/responses`<br>- `anthropic`：`{base_url}/messages`（若 `base_url` 不以 `/v1` 或 `/v1beta` 结尾则自动补 `/v1/messages`，故 `https://api.anthropic.com` 与 `https://api.anthropic.com/v1` 均可）<br>- `gemini`：`{base_url}/models/{model}:generateContent`（若 `base_url` 无路径段则自动补 `/v1beta`，如 `https://generativelanguage.googleapis.com/v1beta`） |
| `api_key` | `string` | `""` | API 密钥（在线模式必填，仅 ASCII 且不可含空白字符；`--demo` 离线模式不校验）。按 `wire_api` 自动发送：`Authorization: Bearer`（OpenAI）、`x-api-key`（Anthropic）、`x-goog-api-key`（Gemini），终端与日志自动脱敏。 |
| `model` | `string` | `""` | 主模型 ID（在线模式必填，如 `gpt-5`、`claude-opus-5-5`、`gemini-2.5-pro`；`gemini` 模式若传入 `models/...` 前缀会自动归一化）。 |
| `wire_api` | `string` | `"chat_completions"` | 线协议类型，可选：`chat_completions` \| `responses` \| `anthropic` \| `gemini`。 |
| `response_mode` | `string` | `"json_object"` | 结构化 JSON 输出约束模式，可选：`json_object` \| `json_schema` \| `plain_json` \| `tools`（主模型网关内映射为 `json_object`）：<br>- `chat_completions` / `responses`：`json_object` 或 `json_schema` 对应 `response_format` / `text.format`；`plain_json` 不发送格式约束。<br>- `anthropic`：`json_schema` 通过 `output_config.format` 传递 Schema；`json_object` / `plain_json` 依靠系统提示词与 Harness 侧严格 JSON 校验/纠错重试（推荐使用 `json_object` 或 `plain_json`）。<br>- `gemini`：`json_object` 设置 `generationConfig.responseMimeType = "application/json"`；`json_schema` 额外设置 `generationConfig.responseJsonSchema`；`plain_json` 不设置 MIME/Schema 约束。 |
| `output_token_parameter` | `string` | `"max_tokens"` | 仅在 `wire_api = "chat_completions"` 时生效的输出上限字段名，可选：`max_tokens` \| `max_completion_tokens`。其他协议自动使用各自标准字段（`responses` 用 `max_output_tokens`，`anthropic` 用 `max_tokens`，`gemini` 用 `generationConfig.maxOutputTokens`）。 |
| `reasoning_effort` | `string \| null` | `null` | 推理强度，可选：`null` \| `"low"` \| `"medium"` \| `"high"` \| `"xhigh"` \| `"max"`；`null` 表示不发送推理参数。各协议映射：<br>- `chat_completions`：`reasoning_effort`<br>- `responses`：`reasoning.effort`<br>- `anthropic`：`thinking: {"type": "adaptive", "display": "summarized"}` + `output_config.effort`<br>- `gemini`：`generationConfig.thinkingConfig`（开启 `includeThoughts: true`；Gemini 2.5/2.0 映射为 `thinkingBudget`，Gemini 3+ 映射为 `thinkingLevel`） |
| `output_tokens` | `int` | `1024` | 单次模型响应允许的最大输出 Token 数（正整数）。使用推理/思考模型时建议调大（如 `8192`–`16384`），避免因思考 Token 耗尽导致 JSON 被截断。 |
| `temperature` | `number \| null` | `null` | 采样温度；`null` 表示省略该参数。OpenAI / Gemini 允许范围 `0–2`，Anthropic 允许范围 `0–1`（Claude 4.7+/5.x 或开启思考/推理的模型请保持 `null`）。 |
| `connect_timeout_s` | `number` | `2.0` | HTTP 建连超时时间（秒，正数）。 |
| `request_deadline_s` | `number` | `20.0` | 单次模型决策请求的总墙钟超时（秒，正数，包含传输读取与内部重试）。推理模型单轮耗时较长，建议调大（如 `120.0`–`200.0`）。 |
| `max_transport_retries` | `int` | `1` | 网络异常、超时或可重试 HTTP 状态码（`408`/`429`/`500`/`502`/`503`/`504`/`529`）的最大传输重试次数（`0–5` 的整数，遵守 `Retry-After` 响应头）。 |
| `prompt_cache_key` | `string \| null` | `null` | 前缀缓存配置（`null` 或 1–128 字符的非空字符串）：<br>- OpenAI（`chat_completions` / `responses`）：设为 `"auto"` 时自动生成 `main:<backend>:<scene>:<robot>`，或填自定义粘性路由键。<br>- Anthropic（`anthropic`）：`full` 上下文模式下自动在 `system` 与最新用户消息末尾注入 `cache_control: {"type": "ephemeral"}`；`dynamic` 模式下若此字段非空也会缓存 `system`。<br>- Gemini（`gemini`）：使用服务端隐式前缀缓存，不发送该字段。 |
| `max_inflight_per_episode` | `int` | `1` | 单任务允许的最大并发在途模型请求数，当前实现固定必须为 `1`。 |

### Anthropic / Gemini `provider` 配置示例

```json
// Anthropic Messages API 示例
"provider": {
  "base_url": "https://api.anthropic.com/v1",
  "api_key": "sk-ant-...",
  "model": "claude-opus-5-5",
  "wire_api": "anthropic",
  "response_mode": "json_object",
  "reasoning_effort": "high",
  "output_tokens": 16384,
  "temperature": null,
  "connect_timeout_s": 5.0,
  "request_deadline_s": 180.0,
  "max_transport_retries": 2
}
```

```json
// Google Gemini API 示例
"provider": {
  "base_url": "https://generativelanguage.googleapis.com/v1beta",
  "api_key": "AIza...",
  "model": "gemini-2.5-pro",
  "wire_api": "gemini",
  "response_mode": "json_object",
  "reasoning_effort": "high",
  "output_tokens": 16384,
  "temperature": null,
  "connect_timeout_s": 5.0,
  "request_deadline_s": 180.0,
  "max_transport_retries": 2
}
```

---

## 2. `runtime`（单任务运行预算与动作模式）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `max_decisions` | `int` | `128` | 单条任务允许的最大主模型决策轮数（正整数）；达到上限仍未返回 `status` 时任务以失败结束。 |
| `task_deadline_s` | `number` | `300.0` | 单条任务的总墙钟超时（秒，正数）；超时触发受控中止与后端急停。 |
| `action_mode` | `string` | `"tool_calling"` | 主模型动作模式，可选：`"tool_calling"`（默认，原生工具调用 + Python 代码执行）或 `"json"`（结构化 JSON 批次）。 |

---

## 3. `tools`（Harness 可选工具开关）

`show`、`locate`、`move`、`grip` 四个核心工具强制开启，不可在此处配置或关闭（写入核心工具名或未知工具名会触发配置校验错误）。

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `get_info` | `bool` | `true` | 是否向主模型暴露按需 `get_info(scope="state")` 工具（后端支持时生效；启动阶段仍会自动注入静态设备信息与首轮状态）。 |
| `measure` | `bool` | `true` | 是否启用图像三维测量工具 `measure`（仅当后端声明支持 `measure` 能力时注册；并列支持单点三维坐标/深度/表面法向量 `points` 与两点距离/方向向量/旋转角 `vectors`，默认 `annotate=false`，非必要不启用，按需设为 `true` 回传标点/箭头核对图）。 |
| `wait` | `bool` | `true` | 是否启用物理等待稳定工具 `wait(seconds)`（0.05–10.0 s，用于等待倾倒液体流出或晃动物体静止）。 |
| `update_plan` | `bool` | `false` | 是否启用 Harness 本地任务进度清单工具 `update_plan`（交互式 TUI 可按需开启；`--once`/非交互评测模式自动关闭）。 |
| `edit_skill` | `bool` | `false` | 是否允许主模型在线调用 Harness 本地 `edit_skill` 读写 `harness/skills/*.md`（`--once`/非交互评测模式自动关闭，已有 skill 仍以只读方式注入上下文）。 |

---

## 4. `bridge`（机器人 / 仿真后端桥接配置）

通过 `bridge.type` 选择后端连接方式，可选 `"mujoco"`、`"http"` 或 `"module.path:ClassName"`（自定义进程内 Python 插件，字段透传给插件构造函数）。

### `bridge.type = "mujoco"`（默认，进程内直连自带 MuJoCo 后端）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `type` | `string` | `"mujoco"` | 固定为 `"mujoco"`。 |
| `config` | `string \| null` | `null` | 可选 MuJoCo 后端配置文件路径；为 `null` 时读取默认 `sim/config.json`。 |

### `bridge.type = "http"`（连接外部 HTTP / 真机 / 独立 `sim.server` 后端）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `type` | `string` | `"http"` | 固定为 `"http"`。 |
| `base_url` | `string` | `"http://127.0.0.1:8765"` | 后端 HTTP(S) 服务根地址（无凭据、无查询参数/锚点）。 |
| `api_key` | `string` | `""` | 可选后端鉴权密钥，非空时作为 Bearer Token 发送并自动脱敏。 |
| `connect_timeout_s` | `number` | `3.0` | 连接后端的 HTTP 建连超时（秒，正数）。 |
| `request_timeout_s` | `number` | `60.0` | 单次工具调用请求超时（秒，正数）。 |
| `stop_timeout_s` | `number` | `3.0` | 独立 `/emergency_stop` 急停请求超时（秒，正数）。 |
| `headers` | `object` | `{}` | 附加 HTTP 请求头（字符串键值对字典）。 |
