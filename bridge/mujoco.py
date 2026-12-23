"""Thin in-process adapter forwarding RobotBridge calls to `sim.backend.MuJoCoBackend`."""

from __future__ import annotations

from pathlib import Path

from .base import RobotBridge
from .protocol import ActionCommand, ToolResult


class MuJoCoBridge(RobotBridge):
    """Thin bridge shell delegating all MuJoCo simulation logic to `sim/backend.py`."""

    def __init__(
        self,
        sim_config: dict | str | Path | None = None,
        *,
        events=None,
        demo: bool = False,
        stop_file=None,
        stop_requested=None,
        locator=None,
        simulation=None,
        debug: bool = False,
    ):
        from sim.backend import MuJoCoBackend

        self.backend = MuJoCoBackend(
            sim_config,
            events=events,
            demo=demo,
            stop_file=stop_file,
            stop_requested=stop_requested,
            locator=locator,
            simulation=simulation,
            debug=debug,
        )
        self.supports_get_info = self.backend.supports_get_info
        self.supports_locate = self.backend.supports_locate
        self.supports_measure = self.backend.supports_measure
        self.supports_wait = self.backend.supports_wait
        self.supports_evaluation = self.backend.supports_evaluation

    @property
    def sim(self):
        return self.backend.sim

    @property
    def secrets(self) -> tuple[str, ...]:
        return self.backend.secrets

    def get_info(
        self,
        scope: str = "all",
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.backend.get_info(scope, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)

    def show(
        self,
        camera: str | None = None,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.backend.show(camera, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)

    def locate(
        self,
        query: str,
        camera: str | None = None,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.backend.locate(
            query,
            camera=camera,
            call_id=call_id,
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )

    def measure(
        self,
        points: list[dict] | None = None,
        camera: str | None = None,
        *,
        vectors: list[dict] | None = None,
        annotate: bool = False,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.backend.measure(
            points,
            camera=camera,
            vectors=vectors,
            annotate=annotate,
            call_id=call_id,
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )

    def wait(
        self,
        seconds: float,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.backend.wait(
            seconds,
            call_id=call_id,
            batch_id=batch_id,
            step=step,
            task_id=task_id,
        )

    def move(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.backend.move(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)

    def grip(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        return self.backend.grip(arguments, call_id=call_id, batch_id=batch_id, step=step, task_id=task_id)

    def execute_actions(
        self,
        actions: list[ActionCommand],
        *,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> list[ToolResult]:
        return self.backend.execute_actions(actions, batch_id=batch_id, step=step, task_id=task_id)

    def warmup(self) -> None:
        self.backend.warmup()

    def begin_task(self, task_id: str, task: str, *, deadline_s: float | None = None) -> dict:
        return self.backend.begin_task(task_id, task, deadline_s=deadline_s)

    def end_task(self, task_id: str) -> dict:
        return self.backend.end_task(task_id)

    def begin_step(self, batch_id: int | None = None, step: int = 0, *, shared_snapshot: bool = False) -> None:
        self.backend.begin_step(batch_id, step, shared_snapshot=shared_snapshot)

    def end_step(self) -> None:
        self.backend.end_step()

    def evaluate_task(self, task_id: str) -> dict | None:
        return self.backend.evaluate_task(task_id)

    def idle_tick(self, dt: float = 0.02, *, paused: bool = False) -> None:
        self.backend.idle_tick(dt, paused=paused)

    def check_abort(self) -> None:
        self.backend.check_abort()

    def poll_warnings(self) -> list[dict]:
        return self.backend.poll_warnings()

    def emergency_stop(self, reason: str = "") -> dict:
        return self.backend.emergency_stop(reason)

    def summary_label(self) -> str:
        return self.backend.summary_label()

    def close(self) -> None:
        self.backend.close()
