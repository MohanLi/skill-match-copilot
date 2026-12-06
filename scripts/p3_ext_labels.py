"""Rate the frozen additional pairs. Commit offline results first. Run 'hundred' before 'remaining'."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd
from filelock import FileLock
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from scripts.p3_ext_calibrate import LABELS, PRIVATE, ROOT, calibration_paths, save
from scripts.p3_local_files import add_local_files_argument
from src.p3_agent.ext_budget import (
    HALTED,
    TOTAL,
    CalibrationStop,
    ExperimentClient,
    Ledger,
)
from src.p3_agent.label_pairs import adjudicate_pair, rate
from src.utils.llm import load_prompt

OUT = ROOT / "results/p3_ext"
ROLES = ("label_primary", "label_second", "adjudicate")


@contextmanager
def timed(stage):
    start = datetime.now(timezone.utc)
    t0 = time.monotonic()
    path = PRIVATE / "timings" / f"{stage}-{time.time_ns()}.json"
    d = {"stage": stage, "start_utc": start.isoformat(), "status": "running"}
    save(path, d)
    try:
        yield
    except BaseException:
        d["status"] = "interrupted"
        raise
    else:
        d["status"] = "completed"
    finally:
        d.update(end_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - t0)
        save(path, d)


def reconcile():
    """Run under the experiment-wide lock before starting workers, including after a lost session."""
    db = Ledger(PRIVATE / "billing.sqlite").db
    try:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise CalibrationStop("Invalid billing database")
        original = pd.read_csv(OUT / "calibration_calls.csv")
        first = pd.read_sql_query("SELECT * FROM calls WHERE phase=1 ORDER BY id", db)
        pd.testing.assert_frame_equal(original, first, check_dtype=False)
        orphan = db.execute(
            "SELECT COUNT(*) FROM calls WHERE phase=2 AND status='ok' AND id NOT IN (SELECT call FROM receipts)"
        ).fetchone()[0]
        if orphan:
            raise CalibrationStop("Paid response missing from durable cache")
        if db.execute("SELECT COUNT(*) FROM calls WHERE status='pending'").fetchone()[0]:
            # Exclusive process lock proves the owner has stopped. Keep the full liability,
            # exactly as for a lost HTTP response, before allowing a same-settings retry.
            with db:
                db.execute(
                    "UPDATE calls SET status='interrupted; billing unknown' WHERE phase=2 AND status='pending'"
                )
                db.execute(
                    "DELETE FROM dispatches WHERE call IN (SELECT id FROM calls WHERE status='interrupted; billing unknown')"
                )
        for k, raw, inp, out in db.execute(
            "SELECT receipts.key,response,input,output FROM receipts JOIN calls ON calls.id=receipts.call"
        ):
            msg = json.loads(raw)
            if (msg["usage"]["input_tokens"], msg["usage"]["output_tokens"]) != (inp, out):
                raise CalibrationStop("Physical usage/cache mismatch")
        log_path = PRIVATE / "logical_calls.jsonl"
        log_bytes = log_path.read_bytes()
        if not log_bytes.endswith(b"\n"):
            complete, sep, tail = log_bytes.rpartition(b"\n")
            try:
                json.loads(tail)
            except ValueError:
                # A power failure can interrupt this append after the transaction was
                # settled. Preserve the tail and regenerate the entry on receipt replay.
                (PRIVATE / f"log-tail-{time.time_ns()}.bin").write_bytes(tail)
                log_bytes = complete + sep
            else:
                log_bytes += b"\n"
            tmp = log_path.with_suffix(".reconciled")
            tmp.write_bytes(log_bytes)
            os.replace(tmp, log_path)
        for line in log_bytes.splitlines():
            event = json.loads(line)
            task = event["task"]
            ns = "labels" if task.split("/")[0] in ROLES else task.split("/")[0]
            path = PRIVATE / "llm" / ns / (event["cache_key"] + ".json")
            try:
                res = json.loads(path.read_bytes())
            except (FileNotFoundError, ValueError):
                if task in set(original.task):
                    raise CalibrationStop("Missing calibration cache entry")
                # A settled physical response can regenerate an interrupted logical write.
                if path.exists():
                    path.rename(path.with_suffix(".incomplete-" + str(time.time_ns())))
                continue
            if (res["model"], res["input_tokens"], res["output_tokens"]) != (
                event["model"],
                event["input_tokens"],
                event["output_tokens"],
            ):
                raise CalibrationStop("Logical cache mismatch")
        total, hold = db.execute(
            "SELECT SUM(COALESCE(actual,reserved)),COALESCE(SUM(CASE WHEN actual IS NULL THEN reserved ELSE 0 END),0) FROM calls"
        ).fetchone()
        print(f"Ledger reconciliation: USD {total / 1e6:.6f} including {hold / 1e6:.6f} reserved", flush=True)
    finally:
        db.close()


def path_for(pid, calibration):
    return calibration.get(pid, PRIVATE / "label_work" / f"{pid}.json")


def rate_one(row, cvs, jobs, prompt, adj, calibration):
    if HALTED.is_set():
        raise CalibrationStop("Label dispatch halted")
    path = path_for(row.pair_id, calibration)
    record = json.loads(path.read_bytes()) if path.exists() else {"pair_id": row.pair_id}
    if "final" in record:
        return
    cv, job = cvs.at[row.cv_id, "text"][:6000], jobs.at[row.job_id, "text"][:6000]
    data = {"pair_id": row.pair_id, "cv_text": cv, "job_text": job}
    for role in ROLES[:2]:
        if role not in record:
            client = ExperimentClient("labels", f"{role}/{row.pair_id}", phase=2)
            try:
                result = rate(client, prompt, role, data)
            finally:
                client.close()
            if result["label"] not in (0, 1, 2):
                HALTED.set()
                raise CalibrationStop(f"Invalid initial rating for {row.pair_id}/{role}")
            record[role] = result
            save(path, record)
    a, b = (record[role] for role in ROLES[:2])
    if a["label"] == b["label"]:
        final = {"label": a["label"], "source": "agreed", "rationale": a["rationale"]}
    else:
        client = ExperimentClient("labels", f"adjudicate/{row.pair_id}", phase=2)
        try:
            final = adjudicate_pair(client, adj, row.pair_id, cv, job, a, b)
        finally:
            client.close()
        if final["label"] not in (0, 1, 2):
            HALTED.set()
            raise CalibrationStop(f"Invalid adjudication for {row.pair_id}")
        final["source"] = "adjudicated"
    record["final"] = final
    save(path, record)


def projection():
    db = Ledger(PRIVATE / "billing.sqlite").db
    totals = {}
    for task, actual, reserved in db.execute("SELECT task,actual,reserved FROM calls"):
        kind = task.split("/")[0]
        totals[kind] = totals.get(kind, 0) + (reserved if actual is None else actual)
    db.close()
    label = sum(totals.get(role, 0) for role in ROLES) / 1e6
    verified = totals["OLD"] / 1e6 / 2
    multi = json.loads((OUT / "calibration.json").read_bytes())["historical_multi_usd"]
    forecast = label * 7 + 230 * verified + 200 * multi
    return {
        "completed_new_pairs": 100,
        "label_usd_per_pair": label / 100,
        "labels_usd": label,
        "verified_usd_per_cv": verified,
        "historical_multi_usd_per_cv": multi,
        "forecast_total_usd": round(forecast, 6),
        "exposure_usd": sum(totals.values()) / 1e6,
        "pass_budget": forecast <= TOTAL / 1e6,
    }


def stats(group):
    a, b = group.label_a, group.label_b
    assert group[["label", "label_a", "label_b"]].isin([0, 1, 2]).all().all()
    counts = group.label.value_counts().reindex([0, 1, 2], fill_value=0)
    return {
        "n": len(group),
        "agreements": int((a == b).sum()),
        "agreement": float((a == b).mean()),
        "confusion_rows_primary": confusion_matrix(a, b, labels=[0, 1, 2]).tolist(),
        "kappa": {
            (w or "unweighted"): cohen_kappa_score(a, b, labels=[0, 1, 2], weights=w)
            for w in [None, "linear", "quadratic"]
        },
        "adjudications": int((a != b).sum()),
        "fallback_ids": group.loc[
            group.rationale.str.startswith("adjudication failed", na=False), "pair_id"
        ].tolist(),
        "final_counts": counts.tolist(),
        "final_percent": (100 * counts / len(group)).tolist(),
    }


def export(pairs, calibration):
    original = pd.read_csv(ROOT / "data/labels/final.csv")
    records, raters = [], []
    for row in pairs.itertuples(index=False):
        d = json.loads(path_for(row.pair_id, calibration).read_bytes())
        assert d["pair_id"] == row.pair_id
        a, b = (d[role]["label"] for role in ROLES[:2])
        final = d["final"]
        assert final["source"] == ("agreed" if a == b else "adjudicated")
        if a == b:
            assert final["label"] == a
        records.append(
            dict(
                **row._asdict(),
                label=final["label"],
                source=final["source"],
                rationale=final["rationale"],
                label_a=a,
                label_b=b,
            )
        )
        for role in ROLES[:2]:
            raters.append(dict(role=role, **d[role]))
    new = pd.DataFrame(records)
    whole = pd.concat([original, new], ignore_index=True)
    assert len(whole) == whole.pair_id.nunique() == 1000
    new.to_csv(LABELS / "final_new.csv", index=False, lineterminator="\n")
    pd.DataFrame(raters).to_csv(LABELS / "ratings_new.csv", index=False, lineterminator="\n")
    save(
        OUT / "label_statistics.json",
        {k: stats(g) for k, g in [("original", original), ("new", new), ("combined", whole)]},
    )


def main(stage, calibration):
    reconcile()
    if not (OUT / "offline.json").is_file():
        raise CalibrationStop("Missing completed offline comparison")
    whole = pd.read_csv(LABELS / "pairs_to_label.csv")
    old = pd.read_csv(ROOT / "data/labels/final.csv")
    pairs = whole.loc[~whole.pair_id.isin(old.pair_id)]
    assert len(pairs) == 700 and len(old) == 300
    checkpoint = OUT / "hundred_pair_forecast.json"
    if stage == "remaining" and (not checkpoint.exists() or not json.loads(checkpoint.read_bytes())["pass_budget"]):
        raise CalibrationStop("Budget checkpoint has not passed")
    sample = pairs.iloc[:100] if stage == "hundred" else pairs.iloc[100:]
    cvs, jobs = (pd.read_parquet(PRIVATE / (x + ".parquet")) for x in ("cvs", "jobs"))
    prompt, adj = load_prompt("label_fit_v1"), load_prompt("label_adjudicate_v1")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, _ in enumerate(pool.map(lambda row: rate_one(row, cvs, jobs, prompt, adj, calibration), sample.itertuples()), 1):
            if n % 10 == 0:
                print(f"Completed {n}/{len(sample)}", flush=True)
    if stage == "hundred":
        if not checkpoint.exists():
            save(checkpoint, projection())
        forecast = json.loads(checkpoint.read_bytes())
        print(json.dumps(forecast), flush=True)
        if not forecast["pass_budget"]:
            raise CalibrationStop("100-pair forecast exceeds USD 30; stop")
    else:
        export(pairs, calibration)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["hundred", "remaining"])
    add_local_files_argument(p)
    args = p.parse_args()
    calibration = calibration_paths(args.local_files, pd.read_csv(LABELS / "pairs_to_label.csv"))
    with FileLock(str(PRIVATE / "phase2.lock"), timeout=0):
        with timed("labels-" + args.stage):
            main(args.stage, calibration)
