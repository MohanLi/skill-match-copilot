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

        placeholder = None
        status = None

        def update(event: ProgressEvent):
            nonlocal placeholder, status
            if event.stage in ("verifying", "verified"):
                label = f"Verifying jobs · {event.completed}/{event.total} verified"
            else:
                label = STAGE_LABELS.get(event.stage, "Working…")
            state = "complete" if event.stage == "complete" else "running"
            if status is None:
                waiting.close()
                placeholder = st.empty()
                status = placeholder.status(label, state=state)
            else:
                status.update(label=label, state=state)

        try:
            yield update
        finally:
            if placeholder is not None:
                placeholder.empty()
