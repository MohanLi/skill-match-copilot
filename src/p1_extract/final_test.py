"""One-shot evaluation of the frozen P1 system. Invoked by decode_eval --final-test."""
from __future__ import annotations

import hashlib
import json
from io import BytesIO
from math import isclose, sqrt
from statistics import mean, stdev

import numpy as np
from scipy.stats import binomtest, t, ttest_rel
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.metrics.sequence_labeling import get_entities

from scripts.p1_score_preds import score_file
from ..utils.config import ROOT
from .decoding import decode_logits
from .dev_metrics import score_tags, summary

COLUMNS = ("skill", "knowledge")
SEEDS = range(42, 47)
METRICS = ("P", "R", "F1")


def paired_stats(final, baseline):
    delta = [a - b for a, b in zip(final, baseline, strict=True)]
    n = len(delta)
    effect, sd = mean(delta), stdev(delta)
    margin = float(t.ppf(0.975, n - 1)) * sd / sqrt(n)
    pos, neg = sum(x > 0 for x in delta), sum(x < 0 for x in delta)
    statistic, pvalue = ttest_rel(final, baseline) if sd else (None, None)
    return {"mean": effect, "sample_std": sd, "positive": pos, "negative": neg, "ties": n - pos - neg,
            "ci95": [effect - margin, effect + margin], "df": n - 1, "t": statistic, "paired_t_p": pvalue,
            "exact_sign_p": binomtest(pos, pos + neg).pvalue if pos + neg else 1.0}


def verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"File differs from the verified replay: {path}")
    return data


def inputs_for_run(base, stem, audit):
    """Use the exact arrays, label map and sentence annotations that passed byte replay."""
    npz = base / "test_logits" / (stem + "_logits.npz")
    emissions = verified_bytes(npz, audit["logits_sha256"])
    meta = json.loads(verified_bytes(npz.with_suffix(".json"), audit["sidecar_sha256"]))
    raw = verified_bytes(base / "preds" / (stem + ".jsonl"), audit["reference_sha256"])
    if audit["reference_sha256"] != meta["compared_to_sha256"] or audit["replay_sha256"] != audit["reference_sha256"]:
        raise ValueError(f"Missing matching replay for {stem}")
    rows = [json.loads(line) for line in raw.splitlines()]
    with np.load(BytesIO(emissions), allow_pickle=False) as arrays:
        scores, offsets, covered = (arrays[k] for k in ("logits", "sent_offsets", "covered"))
    labels = meta["id2label"]
    scores[~covered] = -np.inf
    scores[~covered, labels.index("O")] = 0
    return rows, scores, offsets, covered, labels


def save_run(inputs, path):
    rows, scores, offsets, covered, labels = inputs
    missing = gold_words = gold_spans = 0
    sources = {"house": [], "tech": []}
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row, lo, hi in zip(rows, offsets[:-1], offsets[1:], strict=True):
            row["pred"] = decode_logits(scores[lo:hi], labels, "viterbi")
            out.write(json.dumps(row) + "\n")
            sources[row["source"]].append(row)
            unseen = ~covered[lo:hi]
            missing += int(unseen.sum())
            if unseen.any():
                gold_words += sum(row["gold"][i] != "O" for i in np.flatnonzero(unseen))
                gold_spans += sum(unseen[a:b + 1].any().item() for _, a, b in get_entities(row["gold"]))
    metrics = score_tags(rows, (r["pred"] for r in rows))
    checked = score_file(path)
    if checked["sentences"] != len(rows) or not all(
        isclose(metrics[k], checked[k], rel_tol=0, abs_tol=1e-12) for k in METRICS
    ):
        raise ValueError(f"Independent seqeval check failed for {path}")
    by_source = {}
    for src, group in sources.items():
        gold, pred = [r["gold"] for r in group], [r["pred"] for r in group]
        metrics_src = score_tags(group, pred)
        for key, scorer in zip(METRICS, (precision_score, recall_score, f1_score), strict=True):
            if not isclose(metrics_src[key], scorer(gold, pred), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Independent seqeval check failed for {path} ({src}, {key})")
        by_source[src] = {"sentences": len(group), **metrics_src}
    return {"metrics": metrics, "seqeval": checked, "by_source": by_source, "uncovered_words": missing,
            "uncovered_gold_words": gold_words, "gold_spans_touching_uncovered": gold_spans}


def split_results(column, split, final_by_seed, published):
    runs = {}
    for seed in SEEDS:
        systems = {"e10vit": final_by_seed[seed]}
        for tag in ("e10", "repro_e4"):
            hist = published[f"{column}|{split}|{tag}|{seed}"]
            systems[tag] = {k: hist[k.lower()] for k in METRICS}
        runs[seed] = {"systems": systems, "delta": {
            tag: {k: systems["e10vit"][k] - systems[tag][k] for k in METRICS}
            for tag in ("e10", "repro_e4")
        }}
    def values(tag, k):
        return [r["systems"][tag][k] for r in runs.values()]

    averages = {tag: {k: summary(values(tag, k)) for k in METRICS} for tag in ("e10vit", "e10", "repro_e4")}
    comparisons = {f"{a}-{b}": {k: paired_stats(values(a, k), values(b, k)) for k in METRICS}
                   for a, b in (("e10vit", "e10"), ("e10vit", "repro_e4"), ("e10", "repro_e4"))}
    return {"runs": runs, "means": averages, "paired": comparisons}


def run_final():
    base = ROOT / "results/p1"
    final = base / "final"
    score_path = final / "final_test_scores.json"
    paths = {(c, s): base / "preds" / f"e10vit_{c}_seed{s}_test.jsonl" for c in COLUMNS for s in SEEDS}
    for path in [score_path, *paths.values()]:
        if path.exists():
            raise FileExistsError(f"Frozen output already exists: {path}")
    replay = json.loads((final / "test_replay.json").read_bytes())
    published = json.loads((base / "train_study/final_scores_5seeds.json").read_bytes())
    dev = json.loads((base / "train_study/decoding_dev_study.json").read_bytes())
    inputs = {}
    for col, seed in paths:
        stem = f"e10_{col}_seed{seed}_test"
        inputs[col, seed] = inputs_for_run(base, stem, replay["runs"][stem])
    results = {"protocol": "FROZEN.md", "test_regression": "test_replay.json",
               "dev_scores": "../train_study/decoding_dev_study.json",
               "published_baselines": "../train_study/final_scores_5seeds.json",
               "unit": "strict typed span micro P/R/F1 per seed; equal weight across seeds",
               "paired_tests": "two-sided, seed-paired, 95% Student t interval, exact sign test excluding ties",
               "columns": {}}
    # Acquire exclusivity before the first decode. Existing predictions also block a partial rerun.
    lock = final / ".final-test-running"
    with lock.open("x") as marker:
        marker.write("Frozen P1 evaluation in progress\n")
    try:
        for col in COLUMNS:
            checked = {s: save_run(inputs[(col, s)], paths[(col, s)]) for s in SEEDS}
            dev_metrics = {r["seed"]: r["decoders"]["viterbi"]["metrics"] for r in dev["runs"]
                           if r["column"] == col and r["input"].startswith("e10_")}
            source_means = {src: {k: summary(r["by_source"][src][k] for r in checked.values()) for k in METRICS}
                            for src in ("house", "tech")}
            results["columns"][col] = {
                "dev": split_results(col, "dev", dev_metrics, published),
                "test": split_results(col, "test", {s: r["metrics"] for s, r in checked.items()}, published),
                "test_verification_and_diagnostics": checked, "test_by_source": source_means,
            }
        with score_path.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(results, out, indent=2, allow_nan=False)
            out.write("\n")
    finally:
        lock.unlink()
    print(score_path)
