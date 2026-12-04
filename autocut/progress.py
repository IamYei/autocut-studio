"""Progress events for CLI and desktop clients."""

from collections.abc import Callable


Progress = Callable[[dict], None]


def emit(progress: Progress | None, phase: str, status: str, **details: object) -> None:
    if progress is not None:
        progress({"schema": "autocut.progress.v1", "phase": phase, "status": status, **details})
