# 机器人后端接入与桥接协议规范

本文档定义 Harness 与底层机器人/仿真后端之间的标准接口契约，涵盖**进程内 Python Bridge** 与**跨进程 HTTP/JSON 协议**两种接入方式。只要按本文档实现后端或桥接组件，即可在不修改 `harness/` 任何代码的前提下，将 Harness 接入其他仿真器（Isaac Sim、Gazebo、PyBullet 等）或真实机械臂（ROS2、C++ SDK、工控机服务等）。

---

## 1. 架构与职责边界

```text
+-------------------------------------------------------------------+
| harness/ （完全与环境无关）                      |
|   - 主模型对话与单循环决策（tools | status）                        |
|   - 本地工具目录与 Schema：show / locate / move / grip /            |
|     get_info（可选）/ update_plan（本地可选）/ edit_skill（本地）    |
|   - 多步时间线（steps）编排、扁平 ID 与全任务幂等缓存、引导软打断    |
+-------------------------------+-----------------------------------+
                                | RobotBridge 抽象接口（JSON-First）
                                v
+-------------------------------------------------------------------+
| bridge/ （桥接适配层）                                              |
|   - MuJoCoBridge ：进程内直连本地 sim/，含定位模型与仿真保活         |
|   - HttpBridge   ：跨进程 HTTP/JSON 客户端（面向真机/外部仿真器）    |
|   - 自定义插件   ：backend.json 中 type="pkg.mod:MyBridge" 动态加载 |
+-------------------------------+-----------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
| 底层后端（MuJoCo sim / 其他仿真器 / 真实机械臂控制系统）              |
|   - 相机采集、3D 物体定位（locate）、运动规划与伺服、夹爪控制、急停   |
+-------------------------------------------------------------------+
```

### 工具归属一览

| 工具名 | 定义与校验位置 | 执行位置 | 是否必须 | 说明 |
|---|---|---|---|---|
| `show` | `harness/tools.py` | 后端（网格叠加由 Harness 完成） | **必须** | 拍摄 RGB 图像并返回 `status`、`camera` 与图像；支持可选 `grid=true` 叠加 0..1 坐标网格与刻度 |
| `locate` | `harness/tools.py` | 后端 | **必须** | 仅传 `query` 与可选 `camera`，由后端取帧定位并返回 3D OBB |
| `move` | `harness/tools.py` | 后端 | **必须** | 控制机械臂 TCP 移动到目标位姿（支持 `position_m`/`relative_translation`、`euler_deg`/`relative_rotation` 与 `speed_scale`） |
| `grip` | `harness/tools.py` | 后端 | **必须** | 保持 TCP 不动，驱动夹爪开度 |
| `measure` | `harness/tools.py` | 后端 | 可选（默认开启，按后端能力自动显隐） | 对最近一次 `show` 画面中的归一化二维点位 `[x, y]` 做单点 3D 坐标/深度/法向量测量（`points`）及两点 `point1 -> point2` 距离、方向向量与旋转角测量（`vectors`），两者并列可选（Harness 默认 `annotate=false`，非必要不启用） |
| `wait` | `harness/tools.py` | 后端（默认降级为本地等待） | 可选（默认开启） | 保持机械臂静止并等待指定秒数（0.05–10.0 s），用于等待液体流出或物理稳定 |
| `get_info` | `harness/tools.py` | 后端 | 可选（默认开启，运行时仅暴露 `scope="state"`） | 启动阶段提供静态坐标系/设备参数，运行期按需查询各臂实时位姿与接触态 |
| `update_plan` | `harness/tools.py` | **仅 Harness 本地** | 可选开关（默认关闭，非交互/评测自动关闭） | 维护任务进度清单并同步至 CLI 底部，**不会发送给后端** |
| `edit_skill` | `harness/tools.py` | **仅 Harness 本地** | 可选开关（默认关闭，非交互/评测自动关闭） | 读写 `harness/skills/*.md`，**不会发送给后端**；关闭时已有 skill 仍只读提供给模型 |

> **关键约定**：`locate` 完全由后端实现（MuJoCo 后端内置了 VLM + 深度点云管线；真机或其他仿真器可自由替换为 Grounded-SAM + RGB-D、视觉检测模型或仿真真值接口），Harness 只负责下发 `query` 并消费标准 3D 几何回执。

---

## 2. 坐标系、单位与数值约定

除非 `get_info` 的 `static.coordinate_frame` 另有明确声明，全部接口默认采用以下物理约定：

- **长度 / 位置 / 尺寸 / 夹爪开度**：米（`m`），字段后缀 `_m`
- **角度**：度（`deg`），字段后缀 `_deg`；弧度字段后缀 `_rad`
- **力**：牛顿（`N`），字段后缀 `_n`；质量：千克（`kg`），字段后缀 `_kg`
- **坐标系与欧拉角**：右手世界坐标系；绝对朝向 `euler_deg = [roll, pitch, yaw]` 按右手定则绕固定 X / Y / Z 轴依次旋转，旋转矩阵为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`（将局部坐标变换到世界坐标）。`relative_rotation` 顺序相同，由 `frame` 指定相对当前 TCP（`"tcp"`）或世界坐标系（`"world"`）。
- **JSON 严格约束**：禁止 `NaN`、`Infinity`、重复键；图像在 HTTP 协议中采用标准 Base64 编码的 JPEG 字节。

---

## 3. 两种接入方式

### 方式 A：跨进程 HTTP/JSON 服务（推荐用于真实机械臂 / ROS2 / 跨语言后端）

后端启动一个独立的 HTTP 服务（后端自己的配置保存在其自身项目中，与 Harness 和 Bridge 无关）。在主目录 `config.json` 的 `bridge` 段配置连接地址：

```json
{
  "provider": { "...": "主模型配置" },
  "runtime": { "max_decisions": 128, "task_deadline_s": 300.0 },
  "bridge": {
    "type": "http",
    "base_url": "http://127.0.0.1:8765",
    "api_key": "",
    "connect_timeout_s": 3.0,
    "request_timeout_s": 60.0,
    "stop_timeout_s": 3.0,
    "headers": {}
  }
}
```

运行命令：

```bash
python run.py --config config.json
# 或不改 config.json，直接用 --backend-url 临时切换到 HTTP 节点
python run.py --backend-url http://127.0.0.1:8765
```

如需把本仓库自带的 MuJoCo 仿真后端作为独立 HTTP 服务运行（内部带专属仿真拥有线程）：

```bash
python -m sim.server --config sim/config.json --host 127.0.0.1 --port 8765
```

**鉴权**：当 `bridge.api_key` 非空时，`HttpBridge` 在所有请求中携带请求头 `Authorization: Bearer <api_key>`。

### 方式 B：进程内 Python Bridge（适合本地 Python 仿真器或同进程 SDK）

继承 [bridge/base.py](../bridge/base.py) 中的 `RobotBridge`，实现 `show`、`locate`、`move`、`grip` 及可选钩子，然后在主目录 `config.json` 的 `bridge` 段声明类路径即可（后端自身详细配置仍由该插件在其项目中独立读取）：

```json
{
  "bridge": {
    "type": "my_robot_pkg.my_bridge:MyRobotBridge"
  }
}
```

构造签名为：

```python
class MyRobotBridge(RobotBridge):
    def __init__(self, bridge_config: dict, *, events=None, demo=False,
                 stop_file=None, stop_requested=None):
        ...
```

---

## 4. 工具接口与数据格式详述

下述每个工具均同时列出 **Python `RobotBridge` 方法** 与 **HTTP/JSON 端点**，两者的请求字段和回执字段 1:1 对应。

---

### 4.1 `get_info`（可选，强烈推荐实现）

Harness 启动时会默认调用一次 `get_info(scope="all")`：
- `static` 段会被注入主模型的 `system prompt`（跨任务恒定，最大化服务端 KV-Cache 命中），并用于动态生成工具参数中的 `arm` / `camera` 枚举；
- `state` 段用于首轮入口与异常告警刷新；
- **常规执行轮 Harness 不会每轮自动拉取全量 `state`**，模型会依据工具回执跟踪状态，并在需要时主动调用 `get_info(scope="state"|"static"|"all")`。

如果后端不提供此接口（Python 设置 `supports_get_info = False`，或 HTTP 返回 `404` / `501`）：Harness 会自动从工具目录移除 `get_info`，并以通用可选参数运行（不报错）。

- **Python**: `bridge.get_info(scope="all", *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult`
- **HTTP**: `POST /tools/get_info`

**请求体**：
```json
{
  "scope": "all",
  "call_id": 3,
  "batch_id": 2,
  "step": 0,
  "task_id": "task-1"
}
```
- `scope`：`"all"`（默认用于启动）| `"static"` | `"state"`（模型执行期调用时的默认值）

**成功响应（HTTP 200）**：
```json
{
  "status": "ok",
  "static": {
    "backend": "real_x5",
    "robot": "x5",
    "scene": "workbench",
    "coordinate_frame": {
      "name": "world",
      "units": "m",
      "euler_order": "XYZ_fixed",
      "description": "右手基座坐标系，单位米；euler_deg=[roll,pitch,yaw] 按 Rz@Ry@Rx 旋转"
    },
    "arms": {
      "left": {
        "dofs": 6,
        "base_position_m": [-0.3, 0.0, 0.765],
        "workspace_min_m": [-0.55, -0.03, 0.77],
        "workspace_max_m": [0.55, 0.67, 1.25],
        "opening_range_m": [0.0, 0.088],
        "approach_axis_tcp": [0.0, 0.0, 1.0],
        "closing_axis_tcp": [0.0, 1.0, 0.0],
        "pad_centers_in_tcp_m": [[0.0, -0.02, 0.0], [0.0, 0.02, 0.0]],
        "fingertip_offset_along_approach_m": 0.0076,
        "pad_length_m": 0.0152,
        "pad_width_m": 0.0185,
        "pad_thickness_m": 0.003,
        "finger_outer_thickness_m": 0.0295,
        "max_payload_kg": 2.0
      }
    },
    "cameras": {
      "head": {
        "role": "main",
        "vertical_fov_deg": 45.0,
        "pose_world": {
          "position_m": [0.0, -0.35, 1.28],
          "euler_deg": [-45.0, 0.0, 0.0]
        },
        "image_right_dir": [1.0, 0.0, 0.0],
        "image_down_dir": [0.0, -0.866, -0.5],
        "view_forward_dir": [0.0, 0.5, -0.866]
      },
      "left_wrist": {
        "role": "wrist",
        "arm": "left",
        "parent_body": "left_link6",
        "vertical_fov_deg": 60.0,
        "image_right_tcp": [-1.0, 0.0, 0.0],
        "image_down_tcp": [0.0, -0.7071, -0.7071],
        "view_forward_tcp": [0.0, -0.7071, 0.7071]
      }
    },
    "default_camera": "head",
    "table_top_z_m": 0.765,
    "additional_info": "可选：给模型的补充工作台或安全说明",
    "capabilities": {
      "get_info": true,
      "locate": true,
      "measure": true,
      "wait": true,
      "parallel_step_actions": false,
      "evaluation": false
    }
  },
  "state": {
    "arms": {
      "left": {
        "tcp": {
          "position_m": [-0.18, 0.24, 0.92],
          "euler_deg": [180.0, 0.0, -90.0]
        },
        "opening_m": 0.08,
        "contact": "no_contact",
        "drive_target_opening_m": 0.08
      }
    }
  }
}
```
> **单臂 vs 双臂规则**：
> - `static.arms` 含 2 个及以上键（如 `left`/`right`）时，Harness 自动将 `move`/`grip` 的 `arm` 设为**必填枚举**；
> - 仅含 1 个键（如 `main`）时，`arm` 为可选参数，单臂后端 `state` 既可嵌套在 `state.arms.main`，也可直接顶层给出 `{"tcp": ..., "opening_m": ..., "contact": ...}`。
> - `static` 中除你想告知模型的字段外，其余字段均为**可选**。

---

### 4.2 `show`（必须）

采集指定相机（省略时使用默认相机）的 RGB 画面。

- **Python**: `bridge.show(camera=None, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult`
- **HTTP**: `POST /tools/show`

**请求体**：
```json
{
  "camera": "head",
  "call_id": 1,
  "batch_id": 1,
  "step": 0,
  "task_id": "task-1"
}
```
- `camera`：可选字符串；省略时由后端使用默认相机。

**成功响应（HTTP 200）**：
```json
{
  "status": "ok",
  "camera": "head",
  "snapshot_id": "task-1/obs-1",
  "images_b64": ["<Base64 编码的 JPEG 图像>"],
  "note": "可选补充说明",
  "warnings": []
}
```
- `images_b64`：Base64 字符串数组（HTTP 协议也兼容单图字段 `image_b64`）；Python `ToolResult.images` 直接返回 `tuple[bytes, ...]`。
- `snapshot_id`：可选但推荐返回，用于同帧或后续 `locate` 复用快照。

---

### 4.3 `locate`（可选，默认开启）

在指定相机画面中按开放词表类别短语（如 `"红色方块"`、`"杯子"`）定位可见物体，返回世界坐标系下的 3D 包围盒估计。

- **Python**: `bridge.locate(query, camera=None, snapshot_id=None, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult`
- **HTTP**: `POST /tools/locate`

**请求体**：
```json
{
  "query": "红色方块",
  "camera": "head",
  "snapshot_id": "task-1/obs-1",
  "call_id": 2,
  "batch_id": 1,
  "step": 0,
  "task_id": "task-1"
}
```
- `query`：必填字符串（单一类别名词短语）。
- `camera`：可选字符串，省略使用默认相机。
- `snapshot_id`：可选字符串或 `null`；传入时后端尽量复用对应快照，省略时实时采集。

**成功响应（HTTP 200）**：
```json
{
  "status": "found",
  "camera": "head",
  "snapshot_id": "task-1/obs-1",
  "objects": [
    {
      "position_m": [0.12345, 0.34567, 0.79000],
      "euler_deg": [0.0, 0.0, 15.2],
      "size_local_m": [0.05, 0.05, 0.05]
    }
  ],
  "unresolved": [],
  "note": "可选补充说明",
  "warnings": []
}
```
- `status` 枚举：
  - `"found"`：找到全部匹配项（`objects` 可为多项，`unresolved` 为空）
  - `"partial"`：部分确定、部分未确认（`objects` 填确定项，`unresolved` 填未确认描述）
  - `"ambiguous"`：存在多个候选无法区分
  - `"not_found"`：未找到匹配物体（`objects` 为 `[]`）
  - `"error"`：查询或执行失败（见第 5 节错误格式）
- `objects[i]` 字段：
  - `position_m`：`[x, y, z]`（必填，米）
  - `euler_deg`：`[roll, pitch, yaw]`（推荐，度）
  - `size_local_m`：`[sx, sy, sz]`（推荐，物体局部坐标系下三轴尺寸，米）

---

### 4.4 `measure`（可选，默认开启）

基于所选相机最近一次 `show` 画面中的归一化二维图像坐标（`[x, y]`，`0..1`，左上 `[0, 0]`、右下 `[1, 1]`，`x` 水平向右、`y` 垂直向下），并列提供两类三维测量能力（单次调用可只传 `points`、只传 `vectors` 或两者同时传入，至少提供其一；不支持直接传 3D 坐标）：
- **`points`（单点测深与法向）**：将 1–16 个二维点反投影为世界坐标系三维位置 `position_m`、深度 `depth_m` 与指向相机的表面法向量 `normal_world`。
- **`vectors`（两点距离与方向向量）**：对 1–16 组 `{point1, point2, label?}` 分别反投影得到世界坐标 `point1_position_m`、`point2_position_m`，并计算 `point1 -> point2` 的位移 `delta_m`、欧氏长度 `length_m`、单位方向向量 `direction_world` 以及旋转角度：
  - `yaw_deg`：`atan2(dy, dx)`（`-180°..180°`），向量在世界 XY 水平面内相对 `+X` 轴逆时针（绕 `+Z`）的方位角，与 `move` 的 `Rz(yaw)` 旋转方向一致；
  - `elevation_deg`：`atan2(dz, hypot(dx, dy))`（`-90°..90°`），向量相对水平面的仰角（朝世界 `+Z` 向上为正，朝 `-Z` 向下为负）。

若该相机尚未 `show` 或在 `show` 后发生过机械臂动作，后端应返回 `code: "stale_observation"` 提示模型重新 `show`。

如果后端不提供此接口（Python `supports_measure = False`、`static.capabilities.measure = false` 或 HTTP 返回 `404`/`501`），Harness 会自动从工具目录隐藏 `measure`。

- **Python**: `bridge.measure(points=None, camera=None, *, vectors=None, annotate=False, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult`
- **HTTP**: `POST /tools/measure`

**请求体**：
```json
{
  "camera": "head",
  "points": [
    {"xy": [0.425, 0.612], "label": "cup_rim"},
    {"xy": [0.510, 0.580]}
  ],
  "vectors": [
    {"point1": [0.300, 0.500], "point2": [0.620, 0.500], "label": "pen_axis"}
  ],
  "annotate": true,
  "call_id": 3,
  "batch_id": 2,
  "step": 0,
  "task_id": "task-1"
}
```
- `points` 与 `vectors` 均为可选数组（传入时须含 1–16 项），二者至少提供一项。

**成功响应（HTTP 200）**：
```json
{
  "status": "ok",
  "camera": "head",
  "points": [
    {
      "index": 0,
      "label": "cup_rim",
      "xy": [0.425, 0.612],
      "status": "ok",
      "position_m": [0.1235, 0.3457, 0.8123],
      "depth_m": 0.6842,
      "normal_world": [0.0, 0.0, 1.0]
    },
    {
      "index": 1,
      "xy": [0.51, 0.58],
      "status": "invalid_depth",
      "position_m": null
    }
  ],
  "vectors": [
    {
      "index": 0,
      "label": "pen_axis",
      "point1": [0.3, 0.5],
      "point2": [0.62, 0.5],
      "status": "ok",
      "point1_position_m": [-0.08, 0.3, 0.785],
      "point2_position_m": [0.08, 0.3, 0.785],
      "delta_m": [0.16, 0.0, 0.0],
      "length_m": 0.16,
      "direction_world": [1.0, 0.0, 0.0],
      "yaw_deg": 0.0,
      "elevation_deg": 0.0
    }
  ],
  "annotated": true,
  "images_b64": ["<仅 annotate=true 时返回的标点/箭头核对图 JPEG>"]
}
```
- `points` 与 `vectors` 仅在请求对应传入时返回。
- 单项 `status`：有效时为 `"ok"`；深度无效时为 `"invalid_depth"`（`vectors` 若仅单端有效仍返回该端坐标，无效端为 `null`）；`vectors` 两端点三维重合（`length_m <= 1e-6`）时为 `"degenerate"`（返回 `length_m: 0` 与 `delta_m: [0, 0, 0]`，省略方向向量与旋转角）。
- 顶层 `status`：全部请求项均为 `"ok"` 时为 `"ok"`，存在任一 `"invalid_depth"` 或 `"degenerate"` 项时为 `"partial"`；帧失效或参数非法时返回 `"error"`。

---

### 4.5 `move`（必须）

控制机械臂末端 TCP 移动到指定目标位姿。

- **Python**: `bridge.move(arguments, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult`
- **HTTP**: `POST /tools/move`

**请求体**：
```json
{
  "arguments": {
    "arm": "left",
    "position_m": [0.12, 0.34, 0.88],
    "relative_translation": null,
    "euler_deg": [180.0, 0.0, -90.0],
    "relative_rotation": null,
    "path": "line",
    "speed_scale": 1.0
  },
  "call_id": 3,
  "batch_id": 2,
  "step": 0,
  "task_id": "task-1"
}
```
- `arguments` 字段（与现有 Harness 完全一致）：
  - `arm`：字符串（多臂必填，单臂可选）
  - `position_m`：`[x, y, z]` 或 `null`（省略时保持当前实测位置，与 `relative_translation` 互斥）
  - `relative_translation`：`{"frame": "tcp"|"world", "delta_m": [dx, dy, dz]}` 或 `null`（相对当前 TCP 或世界坐标系的增量平移，与 `position_m` 互斥）
  - `euler_deg`：`[roll, pitch, yaw]` 或 `null`（绝对朝向，与 `relative_rotation` 互斥）
  - `relative_rotation`：`{"frame": "tcp"|"world", "euler_deg": [dr, dp, dy]}` 或 `null`（相对当前朝向增量旋转）
  - `path`：`"auto"` | `"line"` | `"joint"`（可选；若真机后端不支持某模式，可在后端做映射或返回 `invalid_arguments`）
  - `speed_scale`：`0.1`–`1.0`（可选，默认 `1.0`；按比例放慢轨迹速度与加速度，适用于慢速倾倒或精细插孔）
  - 至少提供 `position_m`、`relative_translation`、`euler_deg`、`relative_rotation` 之一。

**成功响应（HTTP 200）**：
```json
{
  "status": "ok",
  "actual": {
    "position_m": [0.12002, 0.33998, 0.88001],
    "euler_deg": [180.0, 0.0, -90.0]
  },
  "path": "line",
  "reached": true,
  "contact": "no_contact",
  "executed": "full"
}
```

**`move` 可选诊断字段（特殊情况按需填入）**：
- `target` / `planned`：`{"position_m": [...], "euler_deg": [...]}`（采用近似终点、误差超限或失败时供模型对照）
- `approximate`：`bool`（后端自动采用允许容差内的近似终点时设为 `true`）
- `note`：`str`（如近似位姿说明、空夹爪 180° 对称翻转说明等）
- `position_error_m` / `rotation_error_deg` / `orientation_error_deg`：`float`
- `ik_error`：`str`（IK 无解或路径碰撞原因）
- `alternatives`：`list[dict]`（IK 无解时后端推荐的可达候选位姿列表）
- `blocked`：`str`（运动中途受阻/超差/触碰工作空间边界的原因）
- `executed`：`"full"` | `"partial"` | `"none"` | `"unknown"`
- `recoverable`：`bool`（是否可由模型重新规划恢复）
- `contact`：`"no_contact"` 或 `{"status": "bilateral_contact"|"one_sided_contact"|"unknown", "forces_n": {"left": 1.2, "right": 1.1}}`
- `warnings`：`list[dict]`（如移动中发生物体滑移/滑落，见第 5 节）

---

### 4.6 `grip`（必须）

保持 TCP 不动，驱动夹爪到达指定开度。

- **Python**: `bridge.grip(arguments, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult`
- **HTTP**: `POST /tools/grip`

**请求体**：
```json
{
  "arguments": {
    "arm": "left",
    "opening_m": 0.0
  },
  "call_id": 4,
  "batch_id": 2,
  "step": 1,
  "task_id": "task-1"
}
```

**成功响应（HTTP 200）**：
```json
{
  "status": "ok",
  "measured_opening_m": 0.0498,
  "drive_target_opening_m": 0.0,
  "contact": {
    "status": "bilateral_contact",
    "forces_n": {"left": 4.2, "right": 4.1}
  },
  "executed": "full",
  "note": "可选说明",
  "warnings": []
}
```
> 若真实夹爪没有力传感器，`contact` 可省略，或由电流/开度阻滞推断后填入 `"bilateral_contact"` / `"no_contact"` / `"unknown"`。

---

### 4.7 `wait`（可选，默认开启）

保持当前机械臂静止并等待指定秒数（`0.05`–`10.0` s），供倾倒液体流出或物理稳定。若 HTTP 后端未实现 `/tools/wait`（返回 `404`/`501`），`HttpBridge` 会自动降级为本地等待并检查中断。

- **Python**: `bridge.wait(seconds, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult`
- **HTTP**: `POST /tools/wait`

**请求体**：
```json
{
  "seconds": 1.5,
  "call_id": 5,
  "batch_id": 2,
  "step": 2,
  "task_id": "task-1"
}
```

**成功响应（HTTP 200）**：
```json
{
  "status": "ok",
  "waited_s": 1.5,
  "state": {"arms": {"left": {"tcp": {"position_m": [0.12, 0.34, 0.88], "euler_deg": [180.0, 0.0, -90.0]}, "opening_m": 0.05, "contact": "no_contact"}}},
  "warnings": []
}
```

---

### 4.8 同步步动作组 `/tools/actions`（可选，多臂并发专用）

当主模型在同一个 `steps` 中同时下发多个动作（例如左臂 `move` + 右臂 `move`，或左臂 `move` + 右臂 `grip`），Harness 会调用 `bridge.execute_actions(actions)`：
- **HTTP**: `POST /tools/actions`

**请求体**：
```json
{
  "task_id": "task-1",
  "batch_id": 3,
  "step": 0,
  "actions": [
    {"call_id": 5, "batch_id": 3, "step": 0, "tool": "move", "arguments": {"arm": "left", "position_m": [-0.1, 0.3, 0.9]}},
    {"call_id": 6, "batch_id": 3, "step": 0, "tool": "move", "arguments": {"arm": "right", "position_m": [0.1, 0.3, 0.9]}}
  ]
}
```

**响应（HTTP 200）**：
```json
{
  "results": [
    {"status": "ok", "actual": {...}, "path": "auto", "reached": true},
    {"status": "ok", "actual": {...}, "path": "auto", "reached": true}
  ]
}
```
> **优雅降级**：若后端未实现 `/tools/actions`（返回 `404` / `501`），`HttpBridge` 会自动逐个调用 `/tools/move` 和 `/tools/grip`，无需额外配置。

---

## 5. 错误回执、特殊情况警告与安全急停

### 5.1 可恢复工具错误（HTTP 200 或 400）

只要机器人仍处于可控安全状态，工具失败应返回标准错误 JSON（Harness 会中止当前批次剩余 `steps`，将错误回执交还主模型重新决策）：

```json
{
  "status": "error",
  "code": "ik_unreachable",
  "message": "目标位姿超出运动学可达范围",
  "executed": "none",
  "recoverable": true,
  "actual": {"position_m": [...], "euler_deg": [...]},
  "alternatives": [...]
}
```

推荐标准 `code`：
- `invalid_arguments` / `invalid_query`：参数不合法
- `out_of_workspace`：目标超出安全工作空间
- `ik_unreachable` / `path_collision`：IK 无解或路径碰撞
- `orientation_not_reached` / `tracking_error`：末端未达标或跟踪超差
- `stale_observation`：观测已失效（例如目标物体已位移，引导模型重新 `show` + `locate`）
- `snapshot_expired`：快照已过期
- `unsupported_tool` / `model_error`：能力未启用或内部感知服务异常

### 5.2 工具回执中的特殊警告（`warnings`）

当发生**持物滑移、物体掉落、力矩逼近阈值**等特殊事件时，后端直接将其附带在对应工具回执的可选字段 `"warnings": [...]` 中即可，Harness **不会**向 HTTP 后端额外轮询 `/warnings`：

单条警告建议格式：
```json
{
  "code": "object_dropped",
  "arm": "left",
  "message": "物体滑落，请重新观察、定位并尝试抓取"
}
```
Harness 在工具回执中收到 `warnings` 后会统一去重并汇总到批次回执顶层 `warnings`（不会在单条 `feedback` 中重复），并立即中止当前批次未执行的剩余 `steps`，交回主模型重决策。

### 5.3 不可恢复控制故障（`control_fault`）

发生碰撞保护、驱动器报错、通信断链或未知执行态等**不可自动重试**的物理故障时：
- **Python Bridge**：抛出 `BridgeControlFault("具体原因")`；
- **HTTP 后端**：返回 **HTTP 409**（或在响应体带 `"fault": "control_fault"`）或 **HTTP 5xx**：
  ```json
  {
    "fault": "control_fault",
    "message": "检测到安全碰撞保护触发，已急停"
  }
  ```
  Harness 捕获后会立即触发 `emergency_stop`，暂停会话，不再执行后续动作。

### 5.4 安全急停与软打断（面向真实机械臂）

| 触发场景 | Harness 行为 | 后端要求 |
|---|---|---|
| 用户在运行中输入新引导（`user_guidance`） | 等待当前原子 `step` 完成后，跳过批次中尚未执行的后续 `steps` | 正常完成当前动作并返回 |
| 用户按 Ctrl-C / 触发 `--stop-file` / 任务超时 / 控制故障 | 立即调用 `bridge.emergency_stop(reason)` | **必须**支持独立急停通道，能立即中止正在执行的轨迹 |

**HTTP 急停端点**：
- **HTTP**: `POST /emergency_stop`
- **请求体**: `{"reason": "用户中断"}`
- **响应（HTTP 200）**: `{"status": "ok"}`

> **真机实现强约束**：`HttpBridge` 使用**独立的 `httpx.Client` 与短超时（`stop_timeout_s`）**调用 `/emergency_stop`。你的 HTTP 后端**切勿将 `/emergency_stop` 与阻塞的 `/tools/move` 放在同一把互斥锁后面**，应让 `/emergency_stop` 能够直接向底层伺服控制器发送急停信号并打断正在阻塞的运动线程。

---

## 6. 可选生命周期与仿真保活钩子

以下端点/方法全部为**可选**（HTTP 后端返回 `404` 时 `HttpBridge` 自动静默忽略）：

| Python 方法 | HTTP 端点 | 用途 |
|---|---|---|
| `idle_tick(dt, paused=False)` | *(仅进程内)* | 等待模型或终端输入期间调用；MuJoCo 在此持续步进物理与刷新 viewer，真机/HTTP 仅 sleep |
| `begin_task(task_id, task, deadline_s)` | `POST /lifecycle/begin_task` | 任务开始通知（可用于录制日志、记录评估初态） |
| `end_task(task_id)` | `POST /lifecycle/end_task` | 任务结束通知；可返回 `{"evaluation": {...}, "metrics": {...}, "state": {...}}` |
| `begin_step(batch_id, step, shared_snapshot)` | `POST /lifecycle/begin_step` | 单步开始通知（提示同步 `show`+`locate` 可复用快照） |
| `end_step()` | `POST /lifecycle/end_step` | 单步结束通知 |
| `evaluate_task(task_id)` | `GET /evaluation?task_id=...` | 可选仿真真值评估查询，返回 `{"evaluation": {"truth_success": true|false|null, ...}}` |
| *(健康检查)* | `GET /health` | 返回 `{"status": "ok"}` |

> **真机说明**：真实机械臂控制器在独立进程中自主维持实时伺服控制，无需实现 `idle_tick()`；工具运行中的特殊告警直接随工具回执的 `"warnings"` 字段返回即可。

---

## 7. 配置文件归属规范

主控侧（Harness + Bridge）与后端侧的配置彻底分离：

1. **主目录 `config.json`（模板见 [config.example.json](../config.example.json)）**：
   - 仅包含 `provider`（主模型配置）、`runtime`（`max_decisions`、`task_deadline_s`）与 `bridge`（连接目标：`{"type": "mujoco"}`、HTTP `{"type": "http", "base_url": "..."}` 或自定义插件类名）。
2. **各后端独立配置（与主目录无关）**：
   - 自带 MuJoCo 后端：位于 [sim/config.json](../sim/config.json)（模板见 [sim/config.example.json](../sim/config.example.json)），包含 `scene`、`robot`、`viewer`、`realtime`、`renderer`、`locator_provider`、`perception`、`control`；
   - 其他仿真器或真实机械臂后端：配置保留在各自项目中，Harness 与 Bridge 均不读取。

---

## 8. 最小可运行 HTTP 后端参考骨架

```python
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

class MyRobotHTTPHandler(BaseHTTPRequestHandler):
    def _reply(self, code, data):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(length) or b"{}")

        if self.path == "/emergency_stop":
            # 立即向机械臂控制器发急停信号（不要等待运动锁！）
            return self._reply(200, {"status": "ok"})

        if self.path == "/tools/get_info":
            return self._reply(200, {
                "status": "ok",
                "static": {
                    "backend": "my_real_arm",
                    "robot": "ur5",
                    "coordinate_frame": {"name": "base_link", "units": "m", "euler_order": "XYZ_fixed"},
                    "arms": {"main": {"dofs": 6, "opening_range_m": [0.0, 0.085]}},
                    "cameras": {"wrist": {"role": "main"}},
                    "default_camera": "wrist",
                    "capabilities": {"get_info": True, "locate": True}
                },
                "state": {
                    "tcp": {"position_m": [0.3, 0.0, 0.4], "euler_deg": [180.0, 0.0, 0.0]},
                    "opening_m": 0.085,
                    "contact": "no_contact"
                }
            })

        if self.path == "/tools/show":
            jpeg_bytes = b"..."  # 从真实相机采集 JPEG
            return self._reply(200, {
                "status": "ok",
                "camera": req.get("camera") or "wrist",
                "snapshot_id": "snap-1",
                "images_b64": [base64.b64encode(jpeg_bytes).decode("ascii")],
            })

        if self.path == "/tools/locate":
            return self._reply(200, {
                "status": "found",
                "camera": req.get("camera") or "wrist",
                "snapshot_id": req.get("snapshot_id") or "snap-1",
                "objects": [{"position_m": [0.35, 0.05, 0.12], "euler_deg": [0, 0, 0], "size_local_m": [0.05, 0.05, 0.05]}],
                "unresolved": [],
            })

        if self.path == "/tools/move":
            args = req["arguments"]
            # 执行真实机械臂轨迹并返回实测位姿
            return self._reply(200, {
                "status": "ok",
                "actual": {"position_m": args.get("position_m", [0.3, 0.0, 0.4]), "euler_deg": args.get("euler_deg", [180, 0, 0])},
                "path": args.get("path", "line"),
                "reached": True,
                "executed": "full",
            })

        if self.path == "/tools/grip":
            opening = req["arguments"]["opening_m"]
            return self._reply(200, {
                "status": "ok",
                "measured_opening_m": opening,
                "contact": "no_contact",
                "executed": "full",
            })

        return self._reply(404, {"status": "error", "code": "not_found", "message": self.path})

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), MyRobotHTTPHandler).serve_forever()
```
