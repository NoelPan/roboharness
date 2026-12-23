# MuJoCo 仿真后端（`sim/`）配置与使用说明

`sim/` 是内置的独立 MuJoCo 机械臂仿真后端，包含物理仿真、离屏/窗口渲染、点云定位、`LocatorClient` 视觉定位模型、双臂运动规划、物理真值评估以及独立 HTTP 服务端（`sim/server.py`）。

## 启动方式

1. **进程内直连（默认）**：主目录 `config.json` 中 `"bridge": {"type": "mujoco"}` 时，由 `MuJoCoBridge` 自动读取本目录下的 `sim/config.json`（也可在 `bridge.config` 指定其他 JSON 路径）。
2. **独立 HTTP 服务**：作为独立进程启动（内部使用单条专属仿真拥有线程持续步进物理与 viewer），供 Harness 通过 `--backend-url` 或 `bridge.type = "http"` 远程连接：
   ```bash
   python -m sim.server --config sim/config.json --host 127.0.0.1 --port 8765
   ```

---

## 配置文件说明（`sim/config.json`）

- 模板文件：[config.example.json](config.example.json)；实际运行配置为 `sim/config.json`（已加入根目录 `.gitignore`，避免提交定位模型 API Key）。
- 遵循**严格 JSON** 校验：禁止重复键、禁止 `NaN`/`Infinity`、禁止未定义的未知字段；只需填写要覆盖的项，未写字段自动采用 `sim/config.py` 中的默认值。

---

### 1. 顶层场景与运行参数

| 字段 | 类型 | 默认值 | 可选项 / 范围 | 说明 |
|---|---|---|---|---|
| `scene` | `string` | `"template"` | 内置名或自定义 XML 路径（见下） | 要加载的 MuJoCo 场景。 |
| `robot` | `string \| null` | `null` | `null`、`"x5"`、`"piper"` | 桌面机械臂型号。`null` 默认使用双 ARX X5；`"piper"` 切换为双 AgileX Piper（仅适用于引用 `tabletop.xml` 的桌面场景）。 |
| `viewer` | `bool` | `false` | `true` / `false` | 是否打开 MuJoCo 桌面观察窗口（只读显示副本，鼠标扰动不会影响在线物理状态）。无图形界面的服务器/CI 请保持 `false`。 |
| `realtime` | `bool` | `false` | `true` / `false` | 是否按真实时间流速步进仿真。`viewer: true` 时默认已启用实时节拍；无窗口想按实时播放时设为 `true`。 |
| `renderer` | `string \| null` | `null` | `null`、`"osmesa"`、`"glfw"`、`"egl"` | MuJoCo OpenGL 渲染后端（写入 `MUJOCO_GL`）。`null` 时自动选择：`viewer=true` 用 `"glfw"`，`viewer=false` 用 `"osmesa"`；有 GPU 无桌面环境可用 `"egl"`。 |

**`scene` 内置场景一览**（定义于 [robots.py](robots.py)）：

| 场景名 | 对应 XML | 内容简介 |
|---|---|---|
| `"template"` | `sim/scenes/template.xml` | 空桌面基础场景 |
| `"pen"` | `sim/scenes/pen/pen.xml` | 棕色开口笔筒与黄/紫/青三支圆柱笔 |
| `"key"` | `sim/scenes/key/key.xml` | 银色钥匙与带凹入锁孔的铜锁 |
| `"libero"` | `sim/scenes/libero/libero.xml` | 精选 LIBERO 物体示例（红杯、盘子、黄书） |
| `"pantry"` | `sim/scenes/pantry/pantry.xml` | 储物柜/橱柜操作场景 |
| `"dishrack"` | `sim/scenes/dishrack/dishrack.xml` | 沥水碗架与红碗场景 |
| `"pour"` | `sim/scenes/pour/pour.xml` | 倾倒操作场景 |
| *自定义路径* | 如 `"/abs/path/my.xml"` | 任意合法 MuJoCo XML 文件路径（支持 `~` 展开） |

> **场景附加提示词**：在场景 XML 同目录放置同名 `*.prompt.json`（含 `{"additional_info": "..."}`），会在 `get_info("static")` 时自动附带进主模型提示词。

---

### 2. `locator_provider`（定位视觉模型配置）

`locate` 工具在 MuJoCo 后端内执行：后端渲染原图 + 带实例 ID 标注图后调用该视觉模型选出可见实例 ID，再用同帧深度点云反投影计算 3D OBB。

- 设为 **`null`** 时表示**禁用定位模型**（`supports_locate = false`，调用 `locate` 将返回 `unsupported_tool` 错误）。
- 使用 `--demo` 离线演示时会自动改用内置规则 `DemoLocator`，不校验 `api_key` 与 `model`。

| 字段 | 类型 | 默认值 | 可选项 / 范围 | 说明 |
|---|---|---|---|---|
| `base_url` | `string` | `"https://api.openai.com/v1"` | HTTP(S) 根地址（无凭据/查询串；远程须 HTTPS，HTTP 仅限 `localhost`/`127.0.0.1`/`::1`） | OpenAI 兼容视觉模型服务根地址。 |
| `api_key` | `string` | `""` | 非空可见 ASCII 字符串（无空格/换行） | Bearer 鉴权密钥（在线模式必填）。 |
| `model` | `string` | `""` | 非空模型 ID | 视觉定位模型名称（在线模式必填）。 |
| `wire_api` | `string` | `"chat_completions"` | `"chat_completions"` / `"responses"` | 线协议格式。 |
| `response_mode` | `string` | `"json_schema"` | `"json_schema"` / `"tools"` / `"json_object"` / `"plain_json"` | 结构化输出约束模式（`"tools"` 会映射为 `"json_schema"`）。 |
| `output_token_parameter` | `string` | `"max_tokens"` | `"max_tokens"` / `"max_completion_tokens"` | Chat Completions 下的最大输出 token 参数名。 |
| `reasoning_effort` | `string \| null` | `null` | `null` / `"low"` / `"medium"` / `"high"` / `"xhigh"` / `"max"` | 推理强度，`null` 表示使用服务端默认。 |
| `output_tokens` | `int` | `1024` | `> 0` 的整数 | 单次定位请求最大输出 token 数。 |
| `temperature` | `float \| null` | `null` | `null` 或 `0.0 ~ 2.0` | 采样温度，`null` 使用服务端默认。 |
| `connect_timeout_s` | `float` | `2.0` | `> 0` | TCP/TLS 建连超时（秒）。 |
| `request_deadline_s` | `float` | `20.0` | `> 0` | 单次定位请求总截止时间（秒，含重试）。 |
| `max_transport_retries` | `int` | `1` | `0 ~ 5` 的整数 | 遇到超时/网络错误/408/429/5xx 时的传输重试次数。 |
| `prompt_cache_key` | `string \| null` | `null` | `null`、`"auto"` 或 1–128 字符非空字符串 | 可选前缀缓存路由键；`"auto"` 自动生成 `locator:<model>`。 |

---

### 3. `perception`（渲染、点云定位与漂移校验参数）

| 字段 | 类型 | 默认值 | 可选项 / 范围 | 说明 |
|---|---|---|---|---|
| `width` | `int` | `640` | `160 ~ 960`（整数） | 相机渲染图像宽度（像素）。 |
| `height` | `int` | `480` | `120 ~ 720`（整数） | 相机渲染图像高度（像素）。 |
| `check_target_drift` | `bool` | `false` | `true` / `false` | 是否在绝对 `move` 前检查已定位物体相对快照的漂移；默认关闭，防止动态场景误触发 `stale_observation`（TCP 漂移检查不受此开关影响）。 |
| `max_target_drift_m` | `float` | `0.008` | `> 0`（米） | 动作前观测新鲜度校验阈值：TCP 漂移或（开启 `check_target_drift` 时）已定位物体相对快照位移超过此值（或转角超 `5°`）时返回 `stale_observation` 要求重新观测/定位。 |
| `locate_noise_m` | `float` | `0.0` | `>= 0`（米） | 注入到 `locate` 输出坐标和尺寸各轴的均匀随机噪声幅度（例如 `0.001` 为 ±1 mm，`0.0` 关闭噪声）；同快照/相机/实例复用同一误差。 |
| `snapshot_cache_size` | `int` | `16` | `> 0`（整数） | 单任务内缓存的最近快照数量上限，超限按 LRU 淘汰最旧快照。 |
| `max_locator_requests` | `int` | `12` | `> 0`（整数） | 单个任务允许调用 `locate` 的最大次数，超限返回 `locator_budget` 错误。 |
| `cube_size_m` | `float` | `0.05` | `> 0`（米） | 基准方块参考尺寸（兼容感知默认参数）。 |
| `box_wall_thickness_m` | `float` | `0.012` | `> 0`（米） | 基准容器壁厚参考值。 |
| `min_component_pixels` | `int` | `25` | `> 0`（整数） | 可见点云/像素判定最小像素数参考值。 |
| `table_top_z_m` | `float` | `0.765` | `> 0`（米） | 默认桌面高度参考值（实际运行中由场景 `table_top` geom 实测）。 |
| `verification_drift_m` | `float` | `0.002` | `> 0`（米） | 校验阶段位移容差参考值。 |

---

### 4. `control`（工作空间、运动规划与 PD 伺服参数）

| 字段 | 类型 | 默认值 | 可选项 / 范围 | 说明 |
|---|---|---|---|---|
| `workspace_min_m` | `[float×3]` | `[-0.55, -0.03, 0.77]` | 3 个有限数值，逐轴 `< workspace_max_m` | TCP 允许工作空间下限 `[x, y, z]`（米）。保持默认值时，Piper 机器人会自动将 `z` 下限调至 `0.78`。 |
| `workspace_max_m` | `[float×3]` | `[0.55, 0.67, 1.25]` | 3 个有限数值，逐轴 `> workspace_min_m` | TCP 允许工作空间上限 `[x, y, z]`（米）。 |
| `max_joint_speed_rad_s` | `float` | `1.95` | `> 0`（rad/s） | 关节轨迹规划最大角速度。 |
| `max_joint_accel_rad_s2` | `float` | `6.75` | `> 0`（rad/s²） | 关节轨迹规划最大角加速度。 |
| `max_tcp_speed_m_s` | `float` | `0.45` | `> 0`（m/s） | 笛卡尔直线路径最大末端线速度。 |
| `path_sample_joint_rad` | `float` | `0.012` | `> 0`（rad） | 关节路径防碰与插值采样步长。 |
| `cartesian_waypoint_m` | `float` | `0.012` | `> 0`（米） | 笛卡尔直线路径位置插值步长。 |
| `angular_waypoint_deg` | `float` | `6.0` | `> 0`（度） | 笛卡尔直线路径姿态插值步长。 |
| `tracking_tolerance_m` | `float` | `0.002` | `> 0`（米） | 末端到位位置稳定判定容差。 |
| `tracking_tolerance_deg` | `float` | `1.0` | `> 0`（度） | 末端到位姿态稳定判定容差。 |
| `max_opening_speed_m_s` | `float` | `0.14` | `> 0`（m/s） | 夹爪开合最大线速度。 |
| `max_payload_kg` | `float` | `2.0` | `> 0`（kg） | 每臂额定负载元数据（向模型展示，实际承载受物理执行器力矩与接触摩擦约束）。 |
| `payload_gravity_compensation` | `bool` | `true` | `true` / `false` | 是否开启持物重力补偿（通过机械臂关节执行器而非外力作弊补偿，仍受力矩限幅约束）。 |
| `max_joint_tracking_error_rad` | `float` | `0.18` | `> 0`（rad） | 实时关节跟踪误差安全上限；超过将触发 `JointTrackingError` 控制故障并急停。 |
| `settle_timeout_s` | `float` | `4.0` | `> 0`（秒） | 轨迹终点等待伺服稳定的最长时间。 |
| `collision_penetration_m` | `float` | `0.0008` | `> 0`（米） | 双臂间禁止碰撞的穿透深度阈值（默认 0.8 mm），超过触发 `ControlFault` 急停。 |
| `carry_clearance_m` | `float` | `0.115` | `> 0`（米） | 持物搬运安全余量参考值。 |

---

## 独立 HTTP 服务端参数（`python -m sim.server`）

将 MuJoCo 后端作为独立 HTTP 服务运行时，支持通过命令行临时覆盖 `sim/config.json` 中的常用项：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config PATH` | `sim/config.json` | 指定 MuJoCo 配置文件路径 |
| `--scene NAME_OR_XML` | *(读配置)* | 覆盖 `scene` |
| `--robot {x5,piper}` | *(读配置)* | 覆盖 `robot` |
| `--viewer` | *(读配置)* | 强制开启观察窗口 |
| `--realtime` | *(读配置)* | 强制开启实时播放 |
| `--renderer {osmesa,glfw,egl}` | *(读配置)* | 覆盖渲染后端 |
| `--host HOST` | `127.0.0.1` | HTTP 监听地址 |
| `--port PORT` | `8765` | HTTP 监听端口 |
| `--api-key TOKEN` | `""` | 可选 Bearer 鉴权密钥（非空时客户端需在 `config.json` 的 `bridge.api_key` 填写相同值） |
| `--demo` | `false` | 使用离线 `DemoLocator`，无需配置 `locator_provider` 密钥 |

示例：

```bash
python -m sim.server --scene pour --robot x5 --viewer --port 8765
```
