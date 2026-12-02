"""Protocol 254741a. Analyze the completed, ID-only rankings and committed relevance grades."""

import json
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from scripts.p3_ext_calibrate import PRIVATE, ROOT, save
from scripts.p3_ext_labels import OUT
from scripts.p3_ext_runs import ARMS, cohort, public_path
from src.p3_agent.evaluate import mrr, ndcg_at_k, precision_at_k


def describe_paired(a, b):
    if not a.index.is_unique or not b.index.is_unique or set(a.index) != set(b.index):
        raise ValueError("Missing or duplicated paired observations")
    b = b.reindex(a.index)
    if not a.isna().equals(b.isna()):
        raise ValueError("Different zero-IDCG exclusions")
    x = (b - a).dropna().to_numpy(dtype=float)
    if not len(x):
        raise ValueError("No eligible nDCG observations")
    draws = np.random.default_rng(42).choice(x, size=(20000, len(x)), replace=True).mean(axis=1)
    nonzero = x[x != 0]
    p = (
        float(wilcoxon(nonzero, method="approx", correction=False, alternative="two-sided").pvalue)
        if len(nonzero)
        else 1.0
    )
    return {
        "n": len(x),
        "zero_idcg": int(a.isna().sum()),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "mean_abs": float(abs(x).mean()),
        "ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "signs": [int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())],
        "wilcoxon_p": p,
    }


def arm_rows(ns, approach, labels):
    rows = [json.loads(line) for line in public_path(ns, approach).read_bytes().splitlines()]
    expected = [cv["cv_id"] for cv in cohort(ns)]
    if [r["cv_id"] for r in rows] != expected:
        raise ValueError("Incomplete arm")
    for r in rows:
        gold = labels.loc[r["cv_id"]]
        if set(r["pool"]) != set(gold.index) or sorted(r["scored_ranking"]) != sorted(gold.index):
            raise ValueError("Mismatched scored pool")
        rl = gold.loc[r["scored_ranking"]].astype(int).tolist()
        r["ndcg"] = ndcg_at_k(rl, rl)
        for level in (1, 2):
            r[f"p3_{level}"] = precision_at_k(rl, rel=level)
            r[f"mrr_{level}"] = mrr(rl, rel=level)
    return pd.DataFrame(rows).set_index("cv_id")


def secondary(df):
    means = [
        "ndcg",
        "p3_1",
        "p3_2",
        "mrr_1",
        "mrr_2",
        "pre_coverage",
        "post_coverage",
        "logical_usd",
        "actual_usd",
        "physical_seconds",
        "model_ms",
        "wall_ms",
        "pre_claims",
        "post_claims",
    ]
    d = {col: (float(df[col].mean()) if df[col].notna().any() else None) for col in means}
    for col in ["ndcg", "mrr_1", "mrr_2"]:
        d[col + "_n"] = int(df[col].notna().sum())
    d.update(cvs=len(df), incomplete=int((df.post_coverage < 1).sum()), ranking_errors=int(df.error.notna().sum()))
    for stage in ("pre", "post"):
        claims = int(df[stage + "_claims"].sum())
        unsupported = int(df[stage + "_unsupported"].sum())
        d.update(
            {
                stage + "_claim_count": claims,
                stage + "_unsupported": unsupported,
                stage + "_unsupported_rate": unsupported / claims if claims else None,
            }
        )
    return d


def paired_scores(old, new, repeat):
    """Align the 30 repeat scores to the locked 100-CV index before exporting identifiers."""
    pairs = old[["cohort", "ndcg"]].rename(columns={"ndcg": "old_ndcg"})
    pairs["new_ndcg"] = new.ndcg
    pairs["new_minus_old"] = pairs.new_ndcg - pairs.old_ndcg
    pairs["repeat_old_ndcg"] = repeat.ndcg
    pairs["repeat_minus_old"] = pairs.repeat_old_ndcg - pairs.old_ndcg
    return pairs


def main():
    old = pd.read_csv(ROOT / "data/labels/final.csv")
    new = pd.read_csv(ROOT / "data/labels_ext/final_new.csv")
    labels = pd.concat([old, new]).set_index(["cv_id", "job_id"]).label
    assert len(labels) == 1000 and labels.index.is_unique
    if not all(public_path(*arm).is_file() for arm in ARMS):
        raise ValueError("All planned arms must finish before the end-of-run analysis")
    arms = {arm: arm_rows(*arm, labels) for arm in ARMS}
    summaries = {}
    for arm, df in arms.items():
        key = "/".join(arm)
        summaries[key] = {"overall": secondary(df)}
        for which, group in df.groupby("cohort"):
            summaries[key][which] = secondary(group)
    a, b, repeat = (arms[k] for k in ARMS[:3])
    primary = describe_paired(a.ndcg, b.ndcg)
    lo, hi = primary["ci"]
    primary.update(
        decision="improvement" if lo > 0 else ("deterioration" if hi < 0 else "no difference detected"),
        passes_lower_bound=lo > -0.02,
        passes_faithfulness=bool(b.post_unsupported.sum() == 0 and b.post_claims.sum() > 0),
    )
    primary["default_eligible"] = bool(primary["passes_lower_bound"] and primary["passes_faithfulness"])
    tied = a.index[a.cohort == "original"]
    noise = describe_paired(a.ndcg.loc[tied], repeat.ndcg)
    same30 = describe_paired(a.ndcg.loc[tied], b.ndcg.loc[tied])
    paired_scores(a, b, repeat).to_csv(OUT / "paired_ndcg.csv", index_label="cv_id", lineterminator="\n")
    with sqlite3.connect(PRIVATE / "billing.sqlite") as db:
        calls = pd.read_sql_query("SELECT * FROM calls ORDER BY id", db)
    calls.to_csv(OUT / "billed_calls.csv", index=False, lineterminator="\n")

    def category(task):
        bits = task.split("/")
        if bits[0] in {"OLD", "NEW", "OLD-repeat"}:
            return bits[0] + "/" + (bits[1] if len(bits) == 3 else "single_verified")
        return bits[0]

    calls["category"] = calls.task.map(category)
    charges = {}
    for cat, g in calls.groupby("category"):
        charges[cat] = {
            "requests": len(g),
            "billed_usd": g.actual.sum() / 1e6,
            "held_usd": g.loc[g.actual.isna(), "reserved"].sum() / 1e6,
            "seconds": g.seconds.sum(),
        }
    timings = [json.loads(p.read_bytes()) for p in sorted((PRIVATE / "timings").glob("*.json"))]
    save(
        OUT / "analysis.json",
        {
            "primary": primary,
            "noise": noise,
            "new_minus_old_original": same30,
            "secondary": summaries,
            "charges": charges,
            "timings": timings,
            "request_status": calls.status.value_counts().to_dict(),
        },
    )


if __name__ == "__main__":
    main()
