"""Show a single transient status while the search is running."""
from contextlib import ExitStack, contextmanager

import streamlit as st

from src.p3_agent.progress import ProgressEvent


STAGE_LABELS = {
    "planning": "Planning the search…",
    "assessing": "Assessing job matches…",
    "extracting": "Extracting skills…",
    "normalizing": "Normalizing skills…",
    "retrieving": "Retrieving jobs…",
    "comparing": "Comparing skills…",
    "ranking": "Ranking jobs…",
    "preparing": "Preparing results…",
    "complete": "Search complete",
}


@contextmanager
def search_progress(enabled):
    with ExitStack() as waiting:
        waiting.enter_context(st.spinner("Finding matching jobs…"))
        if not enabled:
            yield None
            return

        status = None

        def update(event: ProgressEvent):
            nonlocal status
            if event.stage in ("verifying", "verified"):
                label = f"Verifying jobs · {event.completed}/{event.total} verified"
            else:
                label = STAGE_LABELS[event.stage]
            state = "complete" if event.stage == "complete" else "running"
            if status is None:
                waiting.close()
                status = st.status(label, state=state)
            else:
                status.update(label=label, state=state)

        try:
            yield update
        finally:
            if status is not None:
                status.empty()
