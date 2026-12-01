"""Word-level BIO decoders. Scores may include rows forced to O by legacy truncation."""
from __future__ import annotations

import numpy as np


def _repair_bio(labels: list[str]) -> list[str]:
    """I-X without a preceding B-X/I-X becomes B-X (seqeval-compatible)."""
    out = []
    prev = "O"
    for l in labels:
        if l.startswith("I-") and not (prev.endswith(l[2:]) and prev != "O"):
            l = "B-" + l[2:]
        out.append(l)
        prev = l
    return out


def illegal_positions(tags: list[str]) -> list[int]:
    """Indices of I-X at sentence start or following anything except B-X/I-X."""
    return [i for i, tag in enumerate(tags) if tag.startswith("I-") and
            (i == 0 or tags[i - 1] not in ("B-" + tag[2:], tag))]


def decode_logits(scores: np.ndarray, labels: list[str], decoder: str) -> list[str]:
    if decoder not in ("argmax_repair", "viterbi"):
        raise ValueError(f"Unknown decoder: {decoder}")
    raw = [labels[i] for i in scores.argmax(axis=1)]
    if decoder == "argmax_repair":
        return _repair_bio(raw)
    # A legal pointwise maximum is globally optimal, including emission ties.
    if not illegal_positions(raw):
        return raw

    x = scores.astype(np.float64, copy=False)
    emissions = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    transitions = np.zeros((len(labels), len(labels)))
    best = emissions[0].copy()
    for j, tag in enumerate(labels):
        if tag.startswith("I-"):
            best[j] = -np.inf
            for i, prev in enumerate(labels):
                if prev not in ("B-" + tag[2:], tag):
                    transitions[i, j] = -np.inf

    parents = np.empty(scores.shape, dtype=np.intp)
    for t in range(1, len(scores)):
        candidates = best[:, None] + transitions
        parents[t] = candidates.argmax(axis=0)
        best = candidates[parents[t], np.arange(len(labels))] + emissions[t]
    path = [int(best.argmax())]
    for t in range(len(scores) - 1, 0, -1):
        path.append(int(parents[t, path[-1]]))
    return [labels[i] for i in reversed(path)]
