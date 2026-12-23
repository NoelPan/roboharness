"""Bridge layer connecting the backend-agnostic harness to simulation or real-world robots."""

from .base import RobotBridge
from .factory import create_bridge
from .protocol import (
    ActionCommand,
    BridgeControlFault,
    BridgeError,
    BridgeTaskTimeout,
    BridgeToolError,
    BridgeUnknownExecution,
    BridgeUserStop,
    ProtocolError,
    ToolBatch,
    ToolCall,
    ToolResult,
)

__all__ = [
    "ActionCommand",
    "BridgeControlFault",
    "BridgeError",
    "BridgeTaskTimeout",
    "BridgeToolError",
    "BridgeUnknownExecution",
    "BridgeUserStop",
    "ProtocolError",
    "RobotBridge",
    "ToolBatch",
    "ToolCall",
    "ToolResult",
    "create_bridge",
]
