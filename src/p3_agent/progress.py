"""Optional stage notifications. Only the caller thread invokes the observer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ProgressEvent:
    stage: str
    completed: int = 0
    total: int = 0


ProgressCallback = Callable[[ProgressEvent], None]


def notify(progress: ProgressCallback | None, event: ProgressEvent) -> None:
    if progress is not None:
        try:
            progress(event)
        except Exception:
            pass  # Display failures must never interrupt or retry a search.


def child_progress(progress: ProgressCallback | None) -> ProgressCallback | None:
    """The outer operation owns the completion event."""
    if progress is None:
        return None

    def forward(event: ProgressEvent) -> None:
        if event.stage != "complete":
            notify(progress, event)

    return forward


def run_graph(graph, state, progress: ProgressCallback | None, config=None):
    if progress is None:
        return graph.invoke(state, config=config)
    # LangGraph delivers custom events as nodes run, including inside the verifier loop.
    # Consume them here so UI calls never execute on a graph worker.
    final = state
    for mode, value in graph.stream(state, config=config, stream_mode=["custom", "values"]):
        if mode == "values":
            final = value
        elif isinstance(value, ProgressEvent):
            notify(progress, value)
    return final
