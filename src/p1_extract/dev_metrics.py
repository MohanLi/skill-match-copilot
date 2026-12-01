"""Input checks and exact typed span metrics shared by the dev-only tools."""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, stdev

from seqeval.metrics.sequence_labeling import get_entities


def dev_path(path: Path, suffix: str) -> Path:
    for candidate in (path, path.resolve()):
        name = candidate.name.lower()
        if "_test" in name or not name.endswith(suffix):
            raise ValueError(f"Expected a dev file ending in {suffix}: {candidate}")
    return path


def run_id(path: Path) -> tuple[str, str, int]:
    match = re.fullmatch(r"(.+)_(skill|knowledge|merged)_seed(\d+)_dev\.jsonl", path.name)
    if not match:
        raise ValueError(f"Expected TAG_COLUMN_seedN_dev.jsonl: {path}")
    return match[1], match[2], int(match[3])


def read_predictions(path: Path) -> list[dict]:
    dev_path(path, "_dev.jsonl")
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split", "dev") != "dev" or str(row["sid"]).lower().startswith("test-"):
                raise ValueError(f"Non-dev record at {path}: {row['sid']}")
            if row["sid"] in seen or len(row["tokens"]) != len(row["gold"]) or len(row["gold"]) != len(row["pred"]):
                raise ValueError(f"{path}: duplicate sid or unaligned tags at {row['sid']}")
            seen.add(row["sid"])
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty dev predictions: {path}")
    return rows


def check_aligned(left, right):
    if len(left) != len(right) or any(
        any(a.get(key) != b.get(key) for key in ("sid", "source", "tokens", "gold"))
        for a, b in zip(left, right)
    ):
        raise ValueError("Dev sentences, source or gold labels differ")


def metrics(tp, predicted, gold):
    return {"P": tp / predicted if predicted else 0.0,
            "R": tp / gold if gold else 0.0,
            "F1": 2 * tp / (predicted + gold) if predicted + gold else 0.0}


def score_tags(rows, predictions):
    hits = predicted = gold = 0
    for row, tags in zip(rows, predictions, strict=True):
        if len(tags) != len(row["gold"]):
            raise ValueError(f"Tag length differs at {row['sid']}")
        actual = set(get_entities(row["gold"]))
        proposed = set(get_entities(tags))
        hits += len(actual & proposed)
        predicted += len(proposed)
        gold += len(actual)
    return metrics(hits, predicted, gold)


def summary(values):
    values = list(values)
    return {"mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None}
