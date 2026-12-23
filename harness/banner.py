"""CLI startup symbol-art banner for RoboHarness."""

from __future__ import annotations

from . import __version__

BANNER_TITLE = "RoboHarness"
BANNER_VERSION = f"v{__version__}"

BANNER_ROWS: tuple[tuple[str, str], ...] = (
    ("█▀▀▀▄ ▄▀▀▀▄ █▀▀▀▄ ▄▀▀▀▄", " █   █ ▄▀▀▀▄ █▀▀▀▄ █▄  █ █▀▀▀▀ ▄▀▀▀▀ ▄▀▀▀▀"),
    ("█▀▀█  █   █ █▀▀▀▄ █   █", " █▀▀▀█ █▄▄▄█ █▀▀█  █ ▀▄█ █▀▀▀   ▀▀▀▄  ▀▀▀▄"),
    ("█   █ ▀▄▄▄▀ █▄▄▄▀ ▀▄▄▄▀", " █   █ █   █ █   █ █   █ █▄▄▄▄ ▄▄▄▄▀ ▄▄▄▄▀"),
)

BANNER_WIDTH = max(len(left) + len(right) for left, right in BANNER_ROWS) + 2 + len(BANNER_VERSION)


def format_plain_banner(*, indent: str = "  ") -> str:
    """Return the plain-text RoboHarness startup banner."""
    lines = [f"{indent}{left}{right}" for left, right in BANNER_ROWS]
    lines[-1] = f"{lines[-1]}  {BANNER_VERSION}"
    return "\n".join(lines)
