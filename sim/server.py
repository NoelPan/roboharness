"""Standalone HTTP/JSON server hosting MuJoCoBackend on its own dedicated physics owner thread."""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import threading

from bridge.base import RobotBridge
from bridge.http_server import BridgeHTTPServer
from bridge.protocol import ActionCommand, ToolResult

from .backend import MuJoCoBackend
from .config import SIM_CONFIG_PATH, load_sim_config


class OwnedThreadMuJoCoProxy(RobotBridge):
    """Run MuJoCoBackend exclusively on one dedicated owner thread while stepping physics when idle."""

    supports_get_info = True
    supports_locate = True
    supports_measure = True
    supports_wait = True
    supports_evaluation = True

    def __init__(
        self,
        sim_config: dict | str | Path | None = None,
        *,
        demo: bool = False,
        locator=None,
        debug: bool = False,
    ):
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._abort_flag = threading.Event()
        self._ready = threading.Event()
        self._init_error: Exception | None = None
        self._backend: MuJoCoBackend | None = None
        self._paused = False

        def owner_loop():
            try:
                self._backend = MuJoCoBackend(
                    sim_config,
                    demo=demo,
                    locator=locator,
                    stop_requested=self._abort_flag.is_set,
                    debug=debug,
                )
                self.supports_locate = self._backend.supports_locate
                self.supports_measure = self._backend.supports_measure
                self.supports_wait = self._backend.supports_wait
                self._backend.warmup()
            except Exception as exc:
                self._init_error = exc
                self._ready.set()
                return
            self._ready.set()
            try:
                while not self._stop_event.is_set():
                    try:
                        fn, reply_q = self._queue.get(timeout=0.02)
                    except queue.Empty:
                        if not self._abort_flag.is_set():
                            try:
                                self._backend.idle_tick(0.02, paused=self._paused)
                            except Exception:
                                self._paused = True
                        continue
                    try:
                        value = fn(self._backend)
                    except Exception as exc:
                        reply_q.put((False, exc))
                    else:
                        reply_q.put((True, value))
            finally:
                if self._backend is not None:
                    self._backend.close()

        self._thread = threading.Thread(target=owner_loop, name="mujoco-sim-owner", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def _call(self, fn):
        reply_q: queue.Queue = queue.Queue(maxsize=1)
        self._queue.put((fn, reply_q))
        ok, payload = reply_q.get()
        if not ok:
            raise payload
        return payload

    def get_info(self, scope="all", *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult:
        return self._call(
            lambda b: b.get_info(scope, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        )

    def show(self, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult:
        return self._call(
            lambda b: b.show(camera, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        )

    def locate(
        self, query, camera=None, *, call_id=None, batch_id=None, step=None, task_id=None
    ) -> ToolResult:
        return self._call(
            lambda b: b.locate(
                query,
                camera=camera,
                call_id=call_id,
                batch_id=batch_id,
                step=step,
                task_id=task_id,
            )
        )

    def measure(
        self,
        points=None,
        camera=None,
        *,
        vectors=None,
        annotate=False,
        call_id=None,
        batch_id=None,
        step=None,
        task_id=None,
    ) -> ToolResult:
        return self._call(
            lambda b: b.measure(
                points,
                camera=camera,
                vectors=vectors,
                annotate=annotate,
                call_id=call_id,
                batch_id=batch_id,
                step=step,
                task_id=task_id,
            )
        )

    def wait(self, seconds, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult:
        return self._call(
            lambda b: b.wait(seconds, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        )

    def move(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult:
        return self._call(
            lambda b: b.move(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        )

    def grip(self, arguments, *, call_id=None, batch_id=None, step=None, task_id=None) -> ToolResult:
        return self._call(
            lambda b: b.grip(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)
        )

    def execute_actions(
        self, actions: list[ActionCommand], *, batch_id=None, step=None, task_id=None
    ) -> list[ToolResult]:
        return self._call(lambda b: b.execute_actions(actions, batch_id=batch_id, step=step, task_id=task_id))

    def begin_task(self, task_id, task, *, deadline_s=None):
        self._abort_flag.clear()
        self._paused = False
        return self._call(lambda b: b.begin_task(task_id, task, deadline_s=deadline_s))

    def end_task(self, task_id):
        return self._call(lambda b: b.end_task(task_id))

    def begin_step(self, batch_id=None, step=0, *, shared_snapshot=False):
        return self._call(lambda b: b.begin_step(batch_id, step, shared_snapshot=shared_snapshot))

    def end_step(self):
        return self._call(lambda b: b.end_step())

    def evaluate_task(self, task_id):
        return self._call(lambda b: b.evaluate_task(task_id))

    def emergency_stop(self, reason=""):
        # Signal abort immediately so an in-flight motion interrupts without waiting on the owner queue.
        self._abort_flag.set()
        self._paused = True
        return {"status": "ok", "reason": reason}

    def close(self):
        self._abort_flag.set()
        self._stop_event.set()
        self._thread.join(timeout=3.0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the MuJoCo backend as an independent HTTP/JSON service")
    parser.add_argument("--config", type=Path, default=SIM_CONFIG_PATH, help="MuJoCo 后端配置文件（默认 sim/config.json）")
    parser.add_argument("--scene", help="覆盖 sim/config.json 中的 scene")
    parser.add_argument("--robot", help="覆盖 sim/config.json 中的 robot（x5 / piper）")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 桌面观察窗口")
    parser.add_argument("--realtime", action="store_true", help="按仿真时间播放")
    parser.add_argument("--renderer", choices=("osmesa", "glfw", "egl"), help="指定渲染后端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--demo", action="store_true", help="使用离线 DemoLocator")
    parser.add_argument("--debug", action="store_true", help="开启调试模式（在 MuJoCo 观察窗口中可视化 measure 所选三维点位）")
    args = parser.parse_args(argv)

    overrides = {}
    if args.scene is not None:
        overrides["scene"] = args.scene
    if args.robot is not None:
        overrides["robot"] = args.robot
    if args.viewer:
        overrides["viewer"] = True
    if args.realtime:
        overrides["realtime"] = True
    if args.renderer is not None:
        overrides["renderer"] = args.renderer

    sim_config = load_sim_config(args.config, overrides=overrides, require_locator_auth=not args.demo)
    proxy = OwnedThreadMuJoCoProxy(sim_config, demo=args.demo, debug=args.debug)
    server = BridgeHTTPServer(proxy, host=args.host, port=args.port, api_key=args.api_key)
    print(f"MuJoCo HTTP backend listening on {server.url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        proxy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
