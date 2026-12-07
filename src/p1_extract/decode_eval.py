"""Compare word-level decoding on dev and print JSON.

Example: python -m src.p1_extract.decode_eval --logits <run>_dev_logits.npz
         --decoder argmax_repair viterbi --compare-to <baseline>_dev.jsonl
Without --compare-to, checkpoints use their own legacy argmax on the committed
dev annotations as the reference. For logits the
default reference is the prediction file named by the sidecar in results/p1/preds.
Use --regression-only for a separate, fail-closed legacy replay before experiments.
The standalone --final-test command runs the frozen system and saves new files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from seqeval.metrics.sequence_labeling import get_entities

from ..utils.config import ROOT
from .data import LABEL_SPACES
from .decoding import decode_logits, illegal_positions
from .dev_metrics import check_aligned, dev_path, read_predictions, run_id, score_tags, summary


def load_export(path, reference=None):
    dev_path(path, "_dev_logits.npz")
    sidecar = dev_path(path.with_suffix(".json"), "_dev_logits.json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    tag, col, seed = meta["tag"], meta["column"], meta["seed"]
    stem = f"{tag}_{col}_seed{seed}_dev"
    if (meta["split"] != "dev" or path.name != stem + "_logits.npz" or
            meta["file"] != path.name or meta["compared_to"] != stem + ".jsonl"):
        raise ValueError(f"Inconsistent run metadata: {sidecar}")
    labels = meta["id2label"]
    if len(labels) != len(LABEL_SPACES[col]) or set(labels) != set(LABEL_SPACES[col]):
        raise ValueError(f"Invalid label map: {labels}")
    default = ROOT / "results/p1/preds" / meta["compared_to"]
    rows = read_predictions(reference if reference is not None else default)
    if reference is not None:
        if run_id(reference)[1:] != (col, seed):
            raise ValueError("Comparison column/seed differs from the logits")
        if reference.resolve() != default.resolve():
            check_aligned(rows, read_predictions(default))
    with np.load(path, allow_pickle=False) as data:
        scores, offsets, covered = (data[k] for k in ("logits", "sent_offsets", "covered"))
    lengths = [len(r["tokens"]) for r in rows]
    n = sum(lengths)
    if not (meta["sids"] == [r["sid"] for r in rows] and meta["n_sentences"] == len(rows)
            and meta["n_words"] == n and scores.shape == (n, len(labels)) and scores.dtype == np.float32
            and offsets.dtype == np.int64 and np.array_equal(offsets, np.cumsum([0, *lengths]))
            and covered.dtype == np.bool_ and covered.shape == (n,)
            and meta["uncovered_words"] == int((~covered).sum()) and np.isfinite(scores[covered]).all()):
        raise ValueError(f"Misaligned or invalid arrays: {path}")
    scores[~covered] = -np.inf
    scores[~covered, labels.index("O")] = 0
    slices = [slice(a, b) for a, b in zip(offsets[:-1], offsets[1:])]
    return rows, labels, [scores[s] for s in slices], [covered[s] for s in slices], (tag, col, seed)


def diagnostics(rows, scores, covered, labels, greedy):
    illegal = affected = missing = positive = spans = 0
    oracle = []
    for row, logits, mask, repaired in zip(rows, scores, covered, greedy, strict=True):
        raw = [labels[i] for i in logits.argmax(axis=1)]
        bad = illegal_positions(raw)
        illegal += len(bad)
        affected += bool(bad)
        # Optimistic ceiling: replace the whole affected sentence with gold.
        oracle.append(row["gold"] if bad else repaired)
        missing += int((~mask).sum())
        positive += sum(not seen and tag != "O" for seen, tag in zip(mask.tolist(), row["gold"]))
        spans += sum(not mask[a:b+1].all() for _, a, b in get_entities(row["gold"]))
    return {"sentences": len(rows), "words": sum(map(len, scores)), "illegal_transitions": illegal,
            "illegal_sentences": affected, "uncovered_words": missing, "uncovered_gold_words": positive,
            "gold_spans_touching_uncovered": spans, "illegal_sentence_oracle_f1": score_tags(rows, oracle)["F1"]}


def compare(rows, scores, covered, labels, decoders):
    baseline = [r["pred"] for r in rows]
    baseline_metrics = score_tags(rows, baseline)
    greedy = [decode_logits(s, labels, "argmax_repair") for s in scores]
    result = {"baseline": baseline_metrics, **diagnostics(rows, scores, covered, labels, greedy), "decoders": {}}
    for decoder in decoders:
        tags = greedy if decoder == "argmax_repair" else [decode_logits(s, labels, decoder) for s in scores]
        metrics = score_tags(rows, tags)
        result["decoders"][decoder] = {
            "metrics": metrics, "delta": {k: v - baseline_metrics[k] for k, v in metrics.items()},
            "changed_from_reference": sum(a != b for a, b in zip(tags, baseline)),
            "changed_from_argmax_repair": sum(a != b for a, b in zip(tags, greedy)),
        }
    return result


def checkpoint_reference(path, ref, max_length):
    from .predict import Tagger

    tagger = Tagger(str(path))
    labels = [tagger.id2label[i] for i in range(len(tagger.id2label))]
    col = next((c for c, tags in LABEL_SPACES.items() if set(tags) == set(labels)), None)
    if col is None:
        raise ValueError(f"Unknown checkpoint label space: {labels}")
    legacy_scores = None
    summary_file = path / "train_summary.json"
    match = re.search(r"(?:^|_)seed(\d+)$", path.name)
    seed = int(match[1]) if match else None
    if summary_file.exists():
        info = json.loads(summary_file.read_text(encoding="utf-8"))
        if info["column"] != col or (seed is not None and seed != info["seed"]):
            raise ValueError(f"Inconsistent checkpoint metadata: {path}")
        seed = info["seed"]
    if ref is not None:
        _, ref_col, ref_seed = run_id(ref)
        if ref_col != col or (seed is not None and seed != ref_seed):
            raise ValueError(f"Checkpoint column/seed differs from reference: {ref}")
        seed = ref_seed
        rows = read_predictions(ref)
        reference_name = ref.name
    else:
        rows = read_predictions(ROOT / f"results/p1/preds/tagger_{col}_seed42_dev.jsonl")
        legacy_scores = tagger.word_logits([r["tokens"] for r in rows], max_length)
        for row, s in zip(rows, legacy_scores, strict=True):
            row["pred"] = decode_logits(s, labels, "argmax_repair")
        reference_name = f"{path.name}:legacy/argmax_repair"
    group = path.name.removesuffix(f"{col}_seed{seed}").rstrip("_") or path.parent.name
    identity = (group, col, seed)
    return tagger, rows, labels, identity, reference_name, legacy_scores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--logits", nargs="+", type=Path)
    source.add_argument("--checkpoint", nargs="+", type=Path)
    source.add_argument("--final-test", action="store_true", help="run the frozen ten-run protocol once")
    p.add_argument("--compare-to", nargs="+", type=Path, help="one aligned baseline file per input, in order")
    p.add_argument("--windowing", nargs="+", choices=("legacy", "subtoken"), default=["legacy"])
    p.add_argument("--decoder", nargs="+", choices=("argmax_repair", "viterbi"), default=["argmax_repair"])
    p.add_argument("--max-length", type=int, default=128, help="checkpoint inference only")
    p.add_argument("--regression-only", action="store_true", help="check legacy argmax predictions and exit")
    args = p.parse_args()
    if args.final_test:
        if sys.argv[1:] != ["--final-test"]:
            p.error("--final-test takes no other options")
        from .final_test import run_final
        run_final()
        return 0
    inputs = args.logits or args.checkpoint
    refs = args.compare_to or [None] * len(inputs)
    if len(refs) != len(inputs):
        p.error("supply one --compare-to path per input")
    if args.logits and args.windowing != ["legacy"]:
        p.error("exported legacy logits contain no alternate window emissions; use a checkpoint for subtoken")
    if args.regression_only and (not args.logits or args.decoder != ["argmax_repair"]):
        p.error("--regression-only requires exported logits and argmax_repair")
    for ref in refs:
        if ref is not None:
            dev_path(ref, "_dev.jsonl")
    for path in args.logits or []:
        dev_path(path, "_dev_logits.npz")

    runs, groups, mismatches = [], {}, {}
    seen = set()
    for path, ref in zip(inputs, refs):
        legacy_scores = None
        if args.logits:
            rows, labels, scores, covered, identity = load_export(path, ref)
            reference_name = ref.name if ref else f"{identity[0]}_{identity[1]}_seed{identity[2]}_dev.jsonl"
        else:
            tagger, rows, labels, identity, reference_name, legacy_scores = checkpoint_reference(path, ref, args.max_length)
        if identity in seen:
            p.error(f"Duplicate run: {identity}")
        seen.add(identity)
        tag, col, seed = identity
        if args.regression_only:
            mismatches[path.name] = sum(decode_logits(s, labels, "argmax_repair") != row["pred"]
                                        for row, s in zip(rows, scores, strict=True))
            continue
        for window in args.windowing:
            if args.checkpoint:
                scores = legacy_scores if window == "legacy" and legacy_scores is not None else tagger.word_logits(
                    [r["tokens"] for r in rows], args.max_length, windowing=window)
                covered = [np.isfinite(s).all(axis=1) for s in scores]
            result = compare(rows, scores, covered, labels, args.decoder)
            runs.append({"input": path.name, "reference": reference_name,
                         "column": col, "seed": seed, "windowing": window, **result})
            for decoder, item in result["decoders"].items():
                series = groups.setdefault((tag, col, window, decoder), {})
                if seed in series:
                    p.error("Multiple candidate runs for the same seed and comparison group")
                series[seed] = item
    if args.regression_only:
        print(json.dumps(mismatches, indent=2))
        return int(any(mismatches.values()))
    aggregates = {}
    for key, series in groups.items():
        aggregates["|".join(key)] = {
            field: {k: summary(item[field][k] for item in series.values()) for k in ("P", "R", "F1")}
            for field in ("metrics", "delta")
        }
    print(json.dumps({"runs": runs, "groups": aggregates}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
