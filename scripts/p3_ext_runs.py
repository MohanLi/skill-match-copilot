"""Run a frozen arm in priority order. Persist private traces and publish text-free per-CV rows."""

import argparse
import json
import re

import pandas as pd
import torch
from filelock import FileLock

from scripts.p3_ext_calibrate import PRIVATE, ROOT, save, variant_tools
from scripts.p3_ext_labels import OUT, reconcile, timed
from scripts.p3_ext_offline import features
from src.p3_agent.common import faithfulness_of_ranking
from src.p3_agent.ext_budget import CalibrationStop, ExperimentClient, Ledger
from src.p3_agent.multi_agent import MultiAgent
from src.p3_agent.tools import ToolBox
from src.p3_agent.verified import VerifiedSingleAgent

ARMS = [
    ("OLD", "single_verified"),
    ("NEW", "single_verified"),
    ("OLD-repeat", "single_verified"),
    ("OLD", "multi"),
    ("NEW", "multi"),
]


def cohort(namespace):
    cvs = json.loads((ROOT / "data/labels_ext/pairs_meta.json").read_bytes())["cvs"]
    return [cv for cv in cvs if namespace != "OLD-repeat" or cv["cohort"] == "original"]


def public_path(ns, approach):
    return OUT / "per_cv" / f"{ns}_{approach}.jsonl"


def format_record(run, ns, approach, cv, text, tb):
    variant = ns.split("-")[0]
    pool = cv["pool"]
    assert len(pool) == len(set(pool)) == 10
    jobs = {r["job_id"]: r for r in tb.index.get_many(pool)}
    if set(jobs) != set(pool):
        raise ValueError("Incomplete job metadata")
    esco = json.loads(features(variant, cv["cv_id"]).read_bytes())["esco"]
    if run["ranking"] and "preverify_ranking" not in run:
        raise ValueError("Missing pre-verifier snapshot")
    record = {
        "cv_id": cv["cv_id"],
        "cohort": cv["cohort"],
        "category": cv["category"],
        "variant": variant,
        "namespace": ns,
        "approach": approach,
        "pool": pool,
    }
    for stage, key in [("pre", "preverify_ranking"), ("post", "ranking")]:
        ranking = run.get(key, [])
        ids = [r["job_id"] for r in ranking if r["job_id"] in pool]
        returned = [r["job_id"] for r in ranking if re.fullmatch(r"djinni-job-[0-9]+", r["job_id"])]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate returned pool job")
        faith = faithfulness_of_ranking(ranking, text, jobs, esco)
        record.update(
            {
                f"{stage}_ranking": ids,
                f"{stage}_returned_job_ids": returned,
                f"{stage}_invalid_id_count": len(ranking) - len(returned),
                f"{stage}_coverage": len(ids) / len(pool),
                f"{stage}_claims": faith["n_claims"],
                f"{stage}_unsupported": faith["n_claims"] - faith["n_supported"],
            }
        )
    ids = record["post_ranking"]
    missing = [j for j in pool if j not in ids]
    fallback = (
        [h["job_id"] for h in tb.search_jobs(text[:4000], k=len(pool)) if h["job_id"] in missing] if missing else []
    )
    record["scored_ranking"] = ids + fallback + [j for j in missing if j not in fallback]
    if sorted(record["scored_ranking"]) != sorted(pool):
        raise ValueError("Fallback is not a permutation of the pool")
    db = Ledger(PRIVATE / "billing.sqlite").db
    try:
        tasks = [f"{ns}/{approach}/{cv['cv_id']}"]
        if (ns, approach) == ARMS[0]:
            tasks.append(f"OLD/{cv['cv_id']}")
        qmarks = ",".join("?" * len(tasks))
        actual, held, sec, calls = db.execute(
            f"""SELECT COALESCE(SUM(actual),0),
            COALESCE(SUM(CASE WHEN actual IS NULL THEN reserved ELSE 0 END),0),
            COALESCE(SUM(seconds),0),COUNT(*) FROM calls WHERE task IN ({qmarks})""",
            tasks,
        ).fetchone()
    finally:
        db.close()
    record.update(
        actual_usd=actual / 1e6,
        unresolved_usd=held / 1e6,
        logical_usd=run["cost_usd"],
        model_ms=run["latency_ms"],
        physical_seconds=sec,
        wall_ms=run["wall_ms"],
        physical_calls=calls,
        logical_calls=run["llm_calls"],
        tool_calls=run["tool_calls"],
        error=("unparseable model ranking" if run.get("error") else None),
    )
    return record


def run_arm(number):
    ns, approach = ARMS[number]
    if len(pd.read_csv(ROOT / "data/labels_ext/final_new.csv")) != 700:
        raise ValueError("Complete the labels first")
    for earlier in ARMS[:number]:
        p = public_path(*earlier)
        if not p.exists() or len(p.read_bytes().splitlines()) != len(cohort(earlier[0])):
            raise ValueError("An earlier arm is incomplete")
    reconcile()
    extractor, normalizer, index = variant_tools(ns.split("-")[0])
    torch.set_num_threads(4)
    if index.count() != 925:
        raise ValueError("Incomplete variant index")
    records = []
    cvs = pd.read_parquet(PRIVATE / "cvs.parquet")
    for i, cv in enumerate(cohort(ns), 1):
        cid = cv["cv_id"]
        text = cvs.at[cid, "text"][:6000]
        tb = ToolBox(pool_ids=cv["pool"], extractor=extractor, normalizer=normalizer, index=index)
        path = PRIVATE / "runs" / ns / approach / f"{cid}.json"
        if not path.exists():
            client = ExperimentClient(ns, f"{ns}/{approach}/{cid}", phase=2)
            try:
                cls = VerifiedSingleAgent if approach == "single_verified" else MultiAgent
                result = cls(tb, client=client, capture_preverify=True).run(text).to_dict()
            finally:
                client.close()
            # The frozen evaluation retains the embedding fallback for a model output that
            # cannot be parsed. Engineering errors must be fixed before writing a result.
            error = result.get("error") or ""
            if error and not (
                error.startswith("no parseable ranking:")
                or (
                    error.startswith("matcher:")
                    and any(s in error for s in ("JSON", "Expecting", "empty response"))
                )
            ):
                raise CalibrationStop(f"Agent execution error for {ns}/{approach}/{cid}; inspect privately")
            save(path, result)
        public_cache = PRIVATE / "per_cv" / ns / approach / f"{cid}.json"
        if not public_cache.exists():
            save(public_cache, format_record(json.loads(path.read_bytes()), ns, approach, cv, text, tb))
        records.append(json.loads(public_cache.read_bytes()))
        print(f"{ns} {approach} completed {i}/{len(cvs) if ns != 'OLD-repeat' else 30}", flush=True)
    dest = public_path(ns, approach)
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    if dest.exists() and dest.read_bytes().replace(b"\r\n", b"\n") != blob:
        raise ValueError("Existing per-CV results differ")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(blob)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", type=int, choices=range(1, 6))
    number = p.parse_args().arm - 1
    with FileLock(str(PRIVATE / "phase2.lock"), timeout=0), timed("agent-" + "-".join(ARMS[number])):
        run_arm(number)
