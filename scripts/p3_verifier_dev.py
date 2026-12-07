"""Run semantic judgments only on the precommitted development allowlist. No agent or test entry point."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from src.p3_agent.ext_budget import ExperimentClient, safe_error
from src.p3_agent.semantic_verifier import Judgment, PROMPT, judge
from src.utils.config import ROOT

PRIVATE = ROOT / ".cache/p3_verifier"
OUT = ROOT / "results/p3_verifier"


def allowed_data():
    frame = json.loads((OUT / "sampling.json").read_bytes())["frame"]
    blob = (PRIVATE / "development.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != frame["dev_sha256"]:
        raise ValueError("Development data differ from the freeze")
    return frame, json.loads(blob)


def groups(data, pilot):
    keys = sorted(data)
    if pilot:
        keys = [k for k in keys if data[k]["reference"]][:18]
    g = defaultdict(list)
    for k in keys:
        r = data[k]
        g[("population" if r["population"] else "auxiliary", r["approach"], r["cid"])].append(k)
    return sorted(g.items())


def choose(results):
    # References are provisional CV-side judgments; no job-side human target exists on development.
    out = {}
    for rule in ("strict", "lenient"):
        counts = defaultdict(int)
        for r, j in results:
            keep = j.kept(rule)
            counts["population_kept" if r["population"] else "auxiliary_kept"] += keep
            if r["reference"]:
                # The frozen development data stores the original Chinese answer for yes.
                pos = r["reference"] == "\u662f"
                counts["proxy_n"] += 1
                counts["proxy_positive"] += pos
                counts["proxy_kept"] += keep
                counts["proxy_positive_kept"] += pos and keep
        counts["proxy_precision"] = counts["proxy_positive_kept"] / max(1,counts["proxy_kept"])
        counts["proxy_retention"] = counts["proxy_positive_kept"] / max(1,counts["proxy_positive"])
        out[rule] = dict(counts)
    def order(rule):
        p, r = out[rule]["proxy_precision"], out[rule]["proxy_retention"]
        return (r >= .9, p if r >= .9 else r, r if r >= .9 else p, rule == "strict")
    return out, max(out, key=order)


def execute(stage, workers):
    frame, data = allowed_data()
    work = groups(data, stage=="pilot")
    folder = PRIVATE / stage / PROMPT.tag
    folder.mkdir(parents=True,exist_ok=True)
    fingerprint = hashlib.sha256((PROMPT.system + "\n" + PROMPT.user_template).encode()).hexdigest()
    if stage == "pilot" and fingerprint != "7453392dca0c86c705e4a378654bb7bef972f9f06ea71470f95ae58f3dbadbde":
        raise ValueError("The recorded pilot used v1; the frozen prompt is for the final replay")
    def run(item):
        group, keys = item
        task = "/".join((stage,*group))
        path = folder / ("_".join(group)+".json")
        if path.exists():
            record = json.loads(path.read_bytes())
            if record["keys"] != keys or record["prompt_sha256"] != fingerprint:
                raise ValueError("Existing private run differs from current inputs")
            return record
        namespace = f"dev-{stage}-{PROMPT.tag}"
        def new_client(name):
            return ExperimentClient(name,task,phase=1,directory=PRIVATE,
                                    phase_one=1_500_000,total=5_000_000,durable=True)
        client = new_client(namespace)
        try:
            t = time.monotonic()
            claims = [data[k]["claim"] for k in keys]
            try:
                judgments, response = judge(claims, client)
            except ValueError as exc:
                if str(exc) not in ("Invalid or incomplete semantic judgment", "Truncated semantic judgment"):
                    raise
                # Preserve and charge the invalid full response. Retry once without changing the payload.
                client.close()
                client = new_client(namespace + "-format-retry")
                judgments, response = judge(claims, client)
            seconds = time.monotonic()-t
            cost, calls = client.ledger.db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,reserved)),0), COUNT(*) FROM calls WHERE task=?", (task,)
            ).fetchone()
            record = dict(keys=keys,group=group,prompt_sha256=fingerprint,answers=[asdict(j) for j in judgments],
                          model=response.model,wall_seconds=seconds,usd=cost/1e6,physical_calls=calls)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record,ensure_ascii=False),encoding="utf8")
            tmp.replace(path)
            return record
        except Exception as exc:
            raise RuntimeError("Semantic batch failure: "+(str(exc) if isinstance(exc,ValueError)
                               and str(exc) in ("Invalid or incomplete semantic judgment","Truncated semantic judgment")
                               else safe_error(exc))) from None
        finally:
            client.close()

    # Submit only a small wave at a time. No later wave starts after a failure.
    records=[]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i in range(0,len(work),workers):
            records.extend(executor.map(run, work[i:i+workers]))
            print(f"{stage}: {len(records)}/{len(work)} ranking batches",flush=True)
    results=[(data[k],Judgment(**j)) for r in records for k,j in zip(r["keys"],r["answers"],strict=True)]
    # Charge end-to-end uncached client latency, including an invalid attempt resumed from disk.
    elapsed = defaultdict(float)
    for line in (PRIVATE / "logical_calls.jsonl").read_text(encoding="utf8").splitlines():
        event = json.loads(line)
        if event["task"].startswith(stage + "/"):
            elapsed[event["task"]] += event["latency_ms"] / 1000
    choices,rule=choose(results)
    originals=set(frame["original_cv_ids"])
    timing={}
    for label, subset, denominator in [
        ("all_batches", records, len(records)),
        ("all_distinct_dev_cvs", records, len({r["group"][2] for r in records})),
        *[(f"original_{app}",[r for r in records if r["group"][0]=="population" and r["group"][1]==app
                              and r["group"][2] in originals],len(originals)) for app in ("single_verified","multi")]
    ]:
        cost=sum(r["usd"] for r in subset)
        sec=sum(elapsed["/".join((stage,*r["group"]))] for r in subset)
        timing[label]=dict(batches=len(subset),denominator=denominator,usd=round(cost,6),
                           mean_usd=round(cost/denominator,7),mean_seconds=round(sec/denominator,3))
    summary=dict(stage=stage,model=sorted({r["model"] for r in records}),prompt_tag=PROMPT.tag,
                 prompt_sha256=fingerprint,batches=len(records),claims=len(results),timing=timing,
                 choices=choices,selection=rule)
    (PRIVATE/(stage+"_summary.json")).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(summary,ensure_ascii=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","final"])
    p.add_argument("--workers",type=int,choices=[1,2,3,4],default=1)
    a=p.parse_args()
    execute(a.stage,a.workers)
