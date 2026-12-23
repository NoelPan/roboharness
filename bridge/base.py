"""Abstract RobotBridge interface decoupling harness from simulation or real-world backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import time

from .protocol import ActionCommand, ToolResult, error_payload


class RobotBridge(ABC):
    """Contract between the backend-agnostic harness and any robot/simulator backend."""

    supports_get_info: bool = True
    supports_locate: bool = True
    supports_measure: bool = False
    supports_wait: bool = True
    supports_evaluation: bool = False

    # --- Core robot tools ---

    @abstractmethod
    def show(
        self,
        camera: str | None = None,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        """Capture an RGB frame from the selected (or default) camera."""

    @abstractmethod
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
        """Locate visible objects matching `query` and return 3D geometry estimates."""

    @abstractmethod
    def move(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        """Execute a single TCP pose move command."""

    @abstractmethod
    def grip(
        self,
        arguments: dict,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        """Drive the gripper opening while holding TCP."""

    def get_info(
        self,
        scope: str = "all",
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        """Optional tool returning static environment/device metadata and/or live robot state."""
        return ToolResult(error_payload("unsupported_tool", "Current backend does not support get_info"))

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
        """Optional tool mapping normalized 2D image points/vectors ([x, y] in [0, 1]) to 3D world geometry."""
        return ToolResult(error_payload("unsupported_tool", "Current backend does not support measure"))

    def wait(
        self,
        seconds: float,
        *,
        call_id: int | str | None = None,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> ToolResult:
        """Wait for `seconds` while keeping physics/controller alive and checking abort."""
        remaining = float(seconds)
        deadline = time.monotonic() + remaining
        while True:
            self.check_abort()
            left = deadline - time.monotonic()
            if left <= 0:
                break
            self.idle_tick(min(0.02, left))
        return ToolResult({"status": "ok", "waited_s": remaining}, warnings=tuple(self.poll_warnings()))

    def execute_actions(
        self,
        actions: list[ActionCommand],
        *,
        batch_id: int | None = None,
        step: int | None = None,
        task_id: str | None = None,
    ) -> list[ToolResult]:
        """Execute one step's action group (default: sequential move/grip dispatch).

        Dual-arm or synchronized backends override this to plan and run concurrent
        same-step actions together (e.g. dual-arm collision-free trajectories).
        """
        results: list[ToolResult] = []
        for idx, command in enumerate(actions):
            cmd_batch = command.batch_id if command.batch_id is not None else batch_id
            cmd_step = command.step if command.step is not None else step
            if command.tool == "move":
                res = self.move(
                    command.arguments,
                    call_id=command.call_id,
                    batch_id=cmd_batch,
                    step=cmd_step,
                    task_id=task_id,
                )
            elif command.tool == "grip":
                res = self.grip(
                    command.arguments,
                    call_id=command.call_id,
                    batch_id=cmd_batch,
                    step=cmd_step,
                    task_id=task_id,
                )
            else:
                res = ToolResult(error_payload("unknown_tool", f"Unknown action tool: {command.tool}"))
            results.append(res)
            payload_warnings = res.payload.get("warnings") if isinstance(res.payload, dict) else None
            if (
                (isinstance(res.payload, dict) and res.payload.get("status") == "error")
                or res.warnings
                or (isinstance(payload_warnings, list) and payload_warnings)
            ):
                for _ in actions[idx + 1 :]:
                    results.append(
                        ToolResult(
                            {
                                "status": "aborted",
                                "executed": "none",
                                "message": "Skipped because a preceding action in the same step failed or triggered warnings",
                            }
                        )
                    )
                break
        return results

    # --- Lifecycle, keep-alive, safety, and optional evaluation hooks ---

    def warmup(self) -> None:
        """Optional startup settling before accepting tasks."""

    def begin_task(self, task_id: str, task: str, *, deadline_s: float | None = None) -> dict:
        """Called at the start of a user task. Returns optional metadata."""
        return {}

    def end_task(self, task_id: str) -> dict:
        """Called at the end of a user task. May return optional `evaluation` and `metrics`."""
        return {}

    def begin_step(self, batch_id: int | None = None, step: int = 0, *, shared_snapshot: bool = False) -> None:
        """Called before a single timeline step executes."""

    def end_step(self) -> None:
        """Called after a single timeline step finishes."""

    def evaluate_task(self, task_id: str) -> dict | None:
        """Optional ground-truth physical evaluation (used in verify phase when supported)."""
        return None

    def idle_tick(self, dt: float = 0.02, *, paused: bool = False) -> None:
        """Called repeatedly while harness waits for LLM replies or terminal input.

        Simulation bridges step physics and refresh the viewer; real-robot/HTTP
        bridges simply sleep briefly.
        """
        time.sleep(dt)

    def check_abort(self) -> None:
        """Raise BridgeUserStop / BridgeTaskTimeout / BridgeControlFault if aborted."""

    def poll_warnings(self) -> list[dict]:
        """Drain asynchronous backend warnings (e.g. grasp slip/drop detected during idle)."""
        return []

    def emergency_stop(self, reason: str = "") -> dict:
        """Independent safety channel to immediately halt robot motion."""
        return {"status": "ok"}

    def summary_label(self) -> str:
        """Short human-readable label printed in session startup logs."""
        return type(self).__name__

    def close(self) -> None:
        """Release resources owned by the bridge."""
