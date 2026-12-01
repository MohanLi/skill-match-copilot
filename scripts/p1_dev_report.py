"""Read TAG_COLUMN_seedN_dev.jsonl files and print a JSON span-error report to stdout."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seqeval.metrics.sequence_labeling import get_entities
from src.p1_extract.dev_metrics import check_aligned, dev_path, metrics, read_predictions, run_id, summary


def describe(rows):
    """Count unmatched predictions and unmatched gold separately, using inclusive token offsets."""
    buckets = {key: Counter() for key in ("1", "2-3", "4-7", "8+")}
    totals = Counter()
    for row in rows:
        gold = set(get_entities(row["gold"]))
        pred = set(get_entities(row["pred"]))
        totals.update(tp=len(gold & pred), predicted=len(pred), gold=len(gold))
        for spans, others, boundary, disjoint in (
            (pred, gold, "boundary_fp", "spurious_fp"), (gold, pred, "boundary_fn", "missed_fn")
        ):
            for typ, first, last in spans - others:
                overlap = any(t == typ and left <= last and first <= right for t, left, right in others)
                category = boundary if overlap else disjoint
                length = last - first + 1
                key = "1" if length == 1 else "2-3" if length <= 3 else "4-7" if length <= 7 else "8+"
                buckets[key][category] += 1
                totals[category] += 1
    errors = {k: totals[k] for k in ("boundary_fp", "spurious_fp", "boundary_fn", "missed_fn")}
    return {**metrics(totals["tp"], totals["predicted"], totals["gold"]), "errors": errors,
            "errors_by_span_length": {b: {k: counts[k] for k in errors} for b, counts in buckets.items()}}


def report(paths):
    groups = defaultdict(list)
    for p in paths:
        dev_path(p, "_dev.jsonl")
        tag, col, seed = run_id(p)
        groups[tag, col].append((seed, p))

    output = {}
    for (tag, col), files in groups.items():
        runs = {}
        reference = None
        for seed, p in sorted(files):
            if seed in runs:
                raise ValueError(f"Duplicate run: {tag}/{col}/{seed}")
            rows = read_predictions(p)
            if reference is not None:
                check_aligned(rows, reference)
            reference = rows
            sources = {row.get("source") for row in rows}
            item = describe(rows)
            if sources <= {"house", "tech"}:
                item["by_source"] = {s: describe([r for r in rows if r["source"] == s]) for s in sorted(sources)}
            else:
                item["source_note"] = "Source absent or unrecognized; no source was inferred."
            runs[seed] = item
        group = {"runs": runs, "metrics": {k: summary(r[k] for r in runs.values()) for k in ("P", "R", "F1")}}
        if "by_source" in item:
            group["by_source"] = {
                s: {k: summary(r["by_source"][s][k] for r in runs.values()) for k in ("P", "R", "F1")}
                for s in item["by_source"]
            }
        output[f"{tag}|{col}"] = group
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.files), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
