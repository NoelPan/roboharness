"""Backend-agnostic scripted primary model substitute for offline CLI demonstrations."""

from dataclasses import dataclass
import time

from bridge.protocol import ToolBatch

from .config import DEFAULT_ACTION_MODE, SUPPORTED_ACTION_MODES
from .gateway import GatewayError, ModelReply
from .protocol import Decision, NativeToolCall


RED_BOX_TASK = "把红色方块放进青绿色盒子"
DEMO_DESTINATION_QUERIES = {RED_BOX_TASK: "青绿色盒子"}
PIPER_TASK = "双臂同时抬起红色和蓝色方块，再放回桌面"
PLACEMENT_CHECK_GOAL = "复查方块的摆放结果"


@dataclass
class Reply:
    value: object
    task_id: str
    batch_id: int
    role: str
    model: str
    deadline: float

    def poll(self):
        return ModelReply(self.value, 0, 1, {}, None)


def piper_demo(turns, submit, finish):
    if not turns:
        return submit(
            [
                {"steps": 0, "name": "locate", "arguments": {"query": query}, "feed": True}
                for query in ("红色方块", "蓝色方块")
            ]
        )
    located = turns[0].result["feedback"]
    if len(located) != 2 or any(len(item.get("objects", ())) != 1 for item in located):
        return finish("failed", "未定位到红色和蓝色方块")
    targets = {arm: item["objects"][0] for arm, item in zip(("left", "right"), located)}
    calls = []
    attitude = [180, 0, -90]

    def move(step, lift, *, contact=False, feed=False):
        for arm, target in targets.items():
            x, y, z = target["position_m"]
            args = {"arm": arm, "position_m": [x, y, z + lift]}
            if contact:
                args["path"] = "line"
            if step == 0 and len(turns) == 1:
                args["euler_deg"] = attitude
            calls.append({"steps": step, "name": "move", "arguments": args, "feed": feed})

    def grip(step, opening):
        for arm in targets:
            args = {"arm": arm, "opening_m": opening}
            calls.append({"steps": step, "name": "grip", "arguments": args, "feed": False})

    def grasping_arms(turn):
        return {
            item["arm"]: isinstance(item.get("contact"), dict) and item["contact"].get("status") == "bilateral_contact"
            for item in turn.result["feedback"]
            if item["name"] == "move"
        }

    if len(turns) == 1:
        move(0, 0.060)
        move(1, 0.003, contact=True)
        grip(2, 0.0)
        move(3, 0.060, feed=True)
        calls.append({"steps": 4, "name": "show", "arguments": {}, "feed": True})
    elif len(turns) == 2:
        if grasping_arms(turns[1]) != dict.fromkeys(targets, True):
            return finish("failed", "未同时夹起红色和蓝色方块")
        move(0, 0.022)
        grip(1, 0.065)
        move(2, 0.060, feed=True)
        calls.append({"steps": 3, "name": "show", "arguments": {}, "feed": True})
    else:
        if grasping_arms(turns[2]) != dict.fromkeys(targets, False):
            return finish("failed", "方块未释放")
        return finish("completed")
    return submit(calls)


class DemoPrimary:
    def __init__(self, *, action_mode: str = DEFAULT_ACTION_MODE):
        if action_mode not in SUPPORTED_ACTION_MODES:
            raise ValueError(f"action_mode 只支持 {' / '.join(SUPPORTED_ACTION_MODES)}")
        self.action_mode = action_mode

    def _decide_tool_calling(self, context, batch_id, *, tool_names=None):
        task, turns = context["task"], context["turns"]
        info = context.get("static_info") or {}
        default_camera = info.get("default_camera")
        cam_kw = f'camera="{default_camera}"' if default_camera else ""

        def run_code(code: str) -> Decision:
            return Decision(
                code=code,
                tool_call=NativeToolCall(f"demo-call-{batch_id}", "run_python", {"code": code}),
            )

        def finish_task(status: str, message: str | None = None) -> Decision:
            verdict = {"status": status}
            if message is not None:
                verdict["message"] = message
            return Decision(
                finish=verdict,
                tool_call=NativeToolCall(f"demo-call-{batch_id}", "finish", verdict),
            )

        if not turns:
            return run_code(f"# 初始观测桌面\nrobo.show({cam_kw})\n")
        if context["task_id"] == "api-check":
            return finish_task("completed")
        if turns[-1].result and turns[-1].result.get("status") == "error":
            code_str = turns[-1].result.get("code", "error")
            return finish_task("failed", f"离线演示遇到 {code_str}")

        if info.get("robot") == "piper" and task == PIPER_TASK:
            if len(turns) == 1:
                return run_code(
                    "# 定位红蓝方块并双臂同步抓起\n"
                    'red = robo.locate("红色方块")["objects"][0]\n'
                    'blue = robo.locate("蓝色方块")["objects"][0]\n'
                    "rx, ry, rz = red['position_m']\n"
                    "bx, by, bz = blue['position_m']\n"
                    "att = [180, 0, -90]\n"
                    "robo.parallel(\n"
                    '    robo.move_cmd(arm="left", position_m=[rx, ry, rz + 0.060], euler_deg=att),\n'
                    '    robo.move_cmd(arm="right", position_m=[bx, by, bz + 0.060], euler_deg=att),\n'
                    ")\n"
                    "robo.parallel(\n"
                    '    robo.move_cmd(arm="left", position_m=[rx, ry, rz + 0.003], path="line"),\n'
                    '    robo.move_cmd(arm="right", position_m=[bx, by, bz + 0.003], path="line"),\n'
                    ")\n"
                    'robo.parallel(robo.grip_cmd(arm="left", opening_m=0.0), robo.grip_cmd(arm="right", opening_m=0.0))\n'
                    "lift = robo.parallel(\n"
                    '    robo.move_cmd(arm="left", position_m=[rx, ry, rz + 0.060]),\n'
                    '    robo.move_cmd(arm="right", position_m=[bx, by, bz + 0.060]),\n'
                    ")\n"
                    "print('lifted:', lift)\n"
                    f"robo.show({cam_kw})\n"
                )
            if len(turns) == 2:
                return run_code(
                    "# 复用持久化坐标，双臂同步放回桌面并释放\n"
                    "robo.parallel(\n"
                    '    robo.move_cmd(arm="left", position_m=[rx, ry, rz + 0.022], path="line"),\n'
                    '    robo.move_cmd(arm="right", position_m=[bx, by, bz + 0.022], path="line"),\n'
                    ")\n"
                    'robo.parallel(robo.grip_cmd(arm="left", opening_m=0.065), robo.grip_cmd(arm="right", opening_m=0.065))\n'
                    "robo.parallel(\n"
                    '    robo.move_cmd(arm="left", position_m=[rx, ry, rz + 0.060]),\n'
                    '    robo.move_cmd(arm="right", position_m=[bx, by, bz + 0.060]),\n'
                    ")\n"
                    f"robo.show({cam_kw})\n"
                )
            return finish_task("completed")

        if task not in DEMO_DESTINATION_QUERIES:
            return finish_task("completed")

        if len(turns) == 1:
            arms = info.get("arms") or {}
            arm_name = "left" if "left" in arms else next(iter(arms), None)
            arm_spec = arms.get(arm_name, {}) if arm_name else {}
            opening_range = arm_spec.get("opening_range_m", [0.0, 0.08])
            ws_min = arm_spec.get("workspace_min_m", [-0.55, -0.03, 0.77])
            ws_max = arm_spec.get("workspace_max_m", [0.55, 0.67, 1.25])
            arm_kw = f'arm="{arm_name}", ' if arm_name and len(arms) > 1 else ""
            dest = DEMO_DESTINATION_QUERIES[task]
            return run_code(
                "# 定位方块与目标盒并执行抓放\n"
                'cube = robo.locate("红色方块")["objects"][0]\n'
                f'container = robo.locate("{dest}")["objects"][0]\n'
                "x, y, z = cube['position_m']\n"
                "dx, dy, dz = container['position_m']\n"
                f"opening = {opening_range[1]}\n"
                f"grasp_z = max(z + 0.003, {ws_min[2]})\n"
                f"travel_z = min({ws_max[2]} - 0.005, max(dz + 0.09, 0.865))\n"
                f"release_z = max({ws_min[2]}, 0.807)\n"
                f"robo.grip({arm_kw}opening_m=opening)\n"
                f"robo.move({arm_kw}position_m=[x, y, travel_z], euler_deg=[180, 0, -90])\n"
                f'robo.move({arm_kw}position_m=[x, y, grasp_z], path="line")\n'
                f"g = robo.grip({arm_kw}opening_m={opening_range[0]})\n"
                "print('grasp:', g)\n"
                f"robo.move({arm_kw}position_m=[x, y, travel_z])\n"
                f"robo.move({arm_kw}position_m=[dx, dy, travel_z])\n"
                f'robo.move({arm_kw}position_m=[dx, dy, release_z], path="line")\n'
                f"robo.grip({arm_kw}opening_m=opening)\n"
                f"robo.move({arm_kw}position_m=[dx, dy, travel_z])\n"
                f"robo.show({cam_kw})\n"
            )
        return finish_task("completed")

    def decide(self, context, batch_id, *, tool_names=None):
        if self.action_mode == "tool_calling":
            return self._decide_tool_calling(context, batch_id, tool_names=tool_names)
        task, turns = context["task"], context["turns"]
        info = context.get("static_info") or {}
        can_plan = tool_names is None or "update_plan" in tool_names

        def submit(calls):
            return Decision(batch=ToolBatch(batch_id, calls))

        def call(name, **args):
            return submit([{"name": name, "arguments": args, "steps": 0}])

        def finish(status, message=None):
            outcome = {"status": status}
            if message is not None:
                outcome["message"] = message
            return Decision(finish=outcome)

        default_camera = info.get("default_camera")
        show_args = {"camera": default_camera} if default_camera else {}
        if not turns:
            if task in DEMO_DESTINATION_QUERIES and can_plan:
                return submit(
                    [
                        {
                            "steps": 0,
                            "name": "update_plan",
                            "arguments": {
                                "items": [
                                    {"goal": task, "status": "in_progress"},
                                    {"goal": PLACEMENT_CHECK_GOAL, "status": "pending"},
                                ]
                            },
                        },
                        {"steps": 0, "name": "show", "arguments": show_args},
                    ]
                )
            return call("show", **show_args)
        if context["task_id"] == "api-check":
            return finish("completed")
        if turns[-1].result["status"] == "error":
            return finish("failed", f"离线演示遇到 {turns[-1].result['code']}")
        _observation, *turns = turns
        if info.get("robot") == "piper" and task == PIPER_TASK:
            return piper_demo(turns, submit, finish)
        if task not in DEMO_DESTINATION_QUERIES:
            return finish("completed")
        if not turns:
            return call("locate", query="红色方块")
        if len(turns) == 1:
            return call("locate", query=DEMO_DESTINATION_QUERIES[task])
        cubes = turns[0].result["feedback"][0]["objects"]
        containers = turns[1].result["feedback"][0]["objects"]
        if not cubes or len(containers) != 1:
            return finish("failed", "演示实例不全")
        cube, container = cubes[0], containers[0]
        x, y, z = cube["position_m"]
        dx, dy, dz = container["position_m"]
        arms = info.get("arms") or {}
        arm_name = "left" if "left" in arms else next(iter(arms), None)
        arm_spec = arms.get(arm_name, {}) if arm_name else {}
        opening_range = arm_spec.get("opening_range_m", [0.0, 0.08])
        ws_min = arm_spec.get("workspace_min_m", [-0.55, -0.03, 0.77])
        ws_max = arm_spec.get("workspace_max_m", [0.55, 0.67, 1.25])
        attitude = [180, 0, -90]
        opening = opening_range[1]
        grasp_z = max(z + 0.003, ws_min[2])
        travel_z = min(ws_max[2] - 0.005, max(dz + 0.09, 0.865))
        release_z = max(ws_min[2], 0.807)
        arm_kw = {"arm": arm_name} if arm_name and len(arms) > 1 else {}
        script = [
            ("grip", {**arm_kw, "opening_m": opening}),
            ("move", {**arm_kw, "position_m": [x, y, travel_z], "euler_deg": attitude}),
            ("move", {**arm_kw, "position_m": [x, y, grasp_z], "path": "line"}),
            ("grip", {**arm_kw, "opening_m": opening_range[0]}),
            ("move", {**arm_kw, "position_m": [x, y, travel_z]}),
            ("move", {**arm_kw, "position_m": [dx, dy, travel_z]}),
            ("move", {**arm_kw, "position_m": [dx, dy, release_z], "path": "line"}),
            ("grip", {**arm_kw, "opening_m": opening}),
            ("move", {**arm_kw, "position_m": [dx, dy, travel_z]}),
        ]
        contact = turns[5].result["feedback"][0].get("contact") if len(turns) >= 6 else None
        if len(turns) >= 6 and not (isinstance(contact, dict) and contact.get("status") == "bilateral_contact"):
            if len(turns) == 6:
                return call("grip", **arm_kw, opening_m=opening)
            return finish("failed", "未形成双侧夹持")
        index = len(turns) - 2
        if index == len(script):
            if can_plan:
                return submit(
                    [
                        {
                            "steps": 0,
                            "name": "update_plan",
                            "arguments": {
                                "items": [
                                    {"goal": task, "status": "completed"},
                                    {"goal": PLACEMENT_CHECK_GOAL, "status": "completed"},
                                ]
                            },
                        },
                        {"steps": 0, "name": "show", "arguments": show_args},
                    ]
                )
            return call("show", **show_args)
        if index > len(script):
            return finish("completed")
        name, args = script[index]
        return call(name, **args)


class DemoGateway:
    def __init__(self, *, action_mode: str = DEFAULT_ACTION_MODE):
        self.action_mode = action_mode
        self.primary = DemoPrimary(action_mode=action_mode)
        self.pending = None
        self.number = 0

    def _start(self, context, compute):
        if self.pending is not None:
            raise GatewayError("已有模型请求在途")
        self.number += 1
        task = context["task_id"]
        batch_id = self.number
        self.pending = Reply(compute(batch_id), task, batch_id, "main", "demo-main", time.monotonic() + 5)
        return self.pending

    def decide(self, context, tool_specs):
        tool_names = tuple(tool_specs) if tool_specs is not None else None
        return self._start(context, lambda batch_id: self.primary.decide(context, batch_id, tool_names=tool_names))

    def release(self):
        self.pending = None
