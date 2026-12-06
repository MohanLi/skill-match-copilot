"""Score locked, already-generated test judgments. This module never dispatches model calls."""
import argparse
import csv
import json
import os
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from scripts.p3_local_files import CLAUDE, CODEX, add_local_files_argument, local_file
from scripts.p3_verifier_sample import CACHE, OUT, PRIVATE, read
from scripts.p3_verifier_test_replay import RUN, prepare
from src.p3_agent.semantic_verifier import Judgment, RULE

LEVELS = ["yes","partial","no"]
# Map the original answers in the checksum-pinned Chinese annotation files.
ANSWERS = {
    **{level: level for level in LEVELS},
    "\u662f": "yes",
    "\u90e8\u5206": "partial",
    "\u5426": "no",
}
METHODS = ["current","rule1","rule2","semantic"]


def annotation_rows(local_root):
    claude = {r["id"]:(ANSWERS[r["q1"]],ANSWERS[r["q2"]]) for r in read(local_file(local_root, CLAUDE))}
    book = load_workbook(local_file(local_root, CODEX),read_only=True)
    try:
        codex = {r[0]:(ANSWERS[r[4]],ANSWERS[r[5]]) for r in list(book.active.values)[1:]}
    finally:
        book.close()
    return {"Codex":codex,"Claude":claude}


def agreement(x,y,w):
    matrix = np.zeros((3,3))
    np.add.at(matrix,([LEVELS.index(v) for v in x],[LEVELS.index(v) for v in y]),w)
    n=matrix.sum()
    po=matrix.trace()/n
    pe=matrix.sum(0) @ matrix.sum(1)/n**2
    return dict(matrix=matrix.tolist(),n=len(x),weighted_n=float(n),agreement=float(po),
                kappa=None if np.isclose(pe,1) else float((po-pe)/(1-pe)))


def ci(samples):
    valid=samples[np.isfinite(samples)]
    return {"ci95":np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None,
            "undefined":int(len(samples)-len(valid))}


def ratios(x,y):
    x=np.asarray(x,dtype=float)
    return np.divide(x,y,out=np.full_like(x,np.nan),where=np.asarray(y)!=0)


def estimate(keep,positive,weights,cv_index,cluster_draws):
    """One row per sampled claim, paired CV multiplicities shared across all methods."""
    def totals(values):
        clusters=np.bincount(cv_index,weights=weights*values,minlength=cluster_draws.shape[1])
        return clusters.sum(), cluster_draws @ clusters
    truth,truth_b=totals(positive)
    ref,ref_b=totals(keep["current"]*positive)
    nref,nref_b=totals(keep["current"])
    ref_precision=ratios(ref_b,nref_b)
    out={}
    for method,k in keep.items():
        den,den_b=totals(k)
        num,num_b=totals(k*positive)
        precision=ratios(num_b,den_b)
        out[method]=dict(kept_estimate=float(den), supported_kept_estimate=float(num),
                         precision=float(num/den),precision_interval=ci(precision),
                         diff=float(num/den-ref/nref),diff_interval=ci(precision-ref_precision),
                         retention=float(num/ref),retention_interval=ci(ratios(num_b,ref_b)),
                         absolute_recall=float(num/truth),absolute_recall_interval=ci(ratios(num_b,truth_b)))
    return out


def reconcile(batches):
    db=sqlite3.connect((PRIVATE/"billing.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        assert db.execute("SELECT COUNT(*) FROM dispatches").fetchone()[0]==0
        totals=db.execute("SELECT phase, COUNT(*), SUM(actual), SUM(CASE WHEN actual IS NULL THEN reserved ELSE 0 END) FROM calls GROUP BY phase").fetchall()
        assert all(r[3]==0 for r in totals)
        tasks={task:(n,amt,sec,inp,out) for task,n,amt,sec,inp,out in db.execute(
            "SELECT task,COUNT(*),SUM(actual),SUM(seconds),SUM(input),SUM(output) FROM calls WHERE phase=2 GROUP BY task")}
        assert set(tasks)==set(batches)
        assert db.execute("SELECT COUNT(*) FROM receipts JOIN calls ON receipts.call=calls.id WHERE phase=2").fetchone()[0]==sum(v[0] for v in tasks.values())
    finally:
        db.close()
    events=[json.loads(line) for line in (PRIVATE/"logical_calls.jsonl").read_text("utf8").splitlines()]
    events=[e for e in events if e["task"] in tasks]
    assert Counter(e["task"] for e in events)==Counter({k:v[0] for k,v in tasks.items()})
    latency=Counter()
    for e in events:
        latency[e["task"]]+=e["latency_ms"]/1000
    total_micro=sum(v[2] for v in totals)
    assert total_micro<=5_000_000
    return tasks,latency,dict(experiment_usd=total_micro/1e6,test_usd=sum(v[1] for v in tasks.values())/1e6,
        development_usd=next(r[2] for r in totals if r[0]==1)/1e6,reserved_usd=0,
        physical_calls=sum(v[0] for v in tasks.values()),batches=len(batches),
        input_tokens=sum(v[3] for v in tasks.values()),output_tokens=sum(v[4] for v in tasks.values()),
        extra_dispatches=sum(v[0]-1 for v in tasks.values()),client_seconds=sum(latency.values()),
        provider_seconds=sum(v[2] for v in tasks.values()))


def main(local_root):
    data,cvs=prepare(local_root)
    completion=read(RUN/"complete.json")
    controls=read(Path(os.environ["TEMP"])/"smc-verifier-gap/frozen-test-controls.json")
    assert set(controls)==set(data)
    judgments={}; batches={}
    for path in sorted(RUN.glob("djinni-cv-*.json")):
        group=read(path)
        task=f"test/{group['cid']}/{group['approach']}"
        assert task not in batches
        batches[task]=group["cid"]
        for key,j in zip(group["keys"],group["judgments"],strict=True):
            assert key not in judgments and data[key]["cid"]==group["cid"] and data[key]["sources"][0][0]==group["approach"]
            judgments[key]=Judgment(**j)
    assert set(judgments)=={k for k,r in data.items() if r["stratum"]!="rejected"}
    assert completion==dict(cvs=70,batches=len(batches),eligible=len(judgments))
    flags={k:dict(zip(METHODS,[*ctrl,k in judgments and judgments[k].kept(RULE)],strict=True)) for k,ctrl in controls.items()}
    tasks,latency,spending=reconcile(batches)
    records=read(OUT/"sampling.json")["rows"]
    ann=annotation_rows(local_root)
    first=[r for r in records if not r["reliability_repeat"]]
    reps=[r for r in records if r["reliability_repeat"]]
    assert len(first)==len({r["claim_id"] for r in first})==150 and len(reps)==15
    first_id={r["claim_id"]:r["number"] for r in first}
    nh=Counter(r["stratum"] for r in first)
    w=np.array([r["population"]/nh[r["stratum"]] for r in first])
    assert np.isclose(w.sum(),len(data))
    idx=np.array([cvs.index(r["cv_id"]) for r in first])
    draws=np.random.default_rng(20261204).integers(len(cvs),size=(10000,len(cvs)))
    mult=np.zeros((len(draws),len(cvs)))
    np.add.at(mult,(np.arange(len(draws))[:,None],draws),1)
    keep={m:np.array([flags[r["claim_id"]][m] for r in first]) for m in METHODS}
    eligible=keep["current"]
    results={}
    for name,answers in ann.items():
        qa=np.array([answers[r["number"]] for r in first])
        val={}
        for target,y in [("primary",(qa[:,0]=="yes")&(qa[:,1]!="no")),("broad",(qa[:,0]!="no")&(qa[:,1]!="no"))]:
            val[target]=estimate(keep,y,w,idx,mult)
        e=val["primary"]["semantic"]
        val["primary_gate"]=bool(e["diff"]>=.05 and e["diff_interval"]["ci95"][0]>0)
        val["retention_gate"]=bool(e["retention"]>=.90)
        val["pass"]=val["primary_gate"] and val["retention_gate"]
        val["semantic_agreement"]={}
        val["repeat"]={}
        for side,col in enumerate(["cv","job"]):
            predicted=[getattr(judgments[r["claim_id"]],col) for r in first if r["claim_id"] in judgments]
            val["semantic_agreement"][col]=agreement(qa[eligible,side],predicted,w[eligible])
            val["repeat"][col]=agreement([answers[first_id[r["claim_id"]]][side] for r in reps],
                                         [answers[r["number"]][side] for r in reps],np.ones(len(reps)))
        results[name]=val
    inter={}
    for side,col in enumerate(["cv","job"]):
        x=[ann["Codex"][r["number"]][side] for r in first]
        y=[ann["Claude"][r["number"]][side] for r in first]
        inter[col]={"sample":agreement(x,y,np.ones(len(first))),"population":agreement(x,y,w)}
    claims=[]
    for k,r in sorted(data.items()):
        j=judgments.get(k)
        claims.append(dict(claim_id=k,cv_id=r["cid"],job_id=r["jid"],approach=r["sources"][0][0],stratum=r["stratum"],
                           **flags[k],cv_rating=j.cv if j else "",job_rating=j.job if j else ""))
    per=[]
    for cid in cvs:
        pool=set(read(CACHE/"per_cv/NEW/single_verified"/(cid+".json"))["pool"])
        assert len(pool)==10
        rr=[r for r in claims if r["cv_id"]==cid]
        assert set(r["job_id"] for r in rr)<=pool
        t=[k for k,v in batches.items() if v==cid]
        line=dict(cv_id=cid,pool_size=10,batches=len(t),inference_calls=sum(tasks[k][0] for k in t),
                  usd=sum(tasks[k][1] for k in t)/1e6,incremental_seconds=round(sum(latency[k] for k in t),6))
        for m in METHODS:
            line[m+"_matched"]=sum(r[m] for r in rr)
            line[m+"_jobs"]=len({r["job_id"] for r in rr if r[m]})
            line[m+"_job_coverage"]=line[m+"_jobs"]/len(pool)
        per.append(line)
    def write_csv(name,rows):
        with (OUT/name).open("w",encoding="utf8",newline="") as f:
            out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
            out.writeheader(); out.writerows(rows)
    write_csv("per_cv.csv",per)
    write_csv("test_claims.csv",claims)
    coverage={m:dict(kept=sum(r[m+"_matched"] for r in per),jobs=sum(r[m+"_jobs"] for r in per),
                     cv_with_match=sum(r[m+"_matched"]>0 for r in per)) for m in METHODS}
    report=dict(provenance="model-annotated, no human review",passed=all(r["pass"] for r in results.values()),
                n_cvs=len(cvs),population=len(data),unique_sample=len(first),sample_cvs=len(set(idx)),eligible=len(judgments),
                strata={s:dict(population=sum(x["stratum"]==s for x in data.values()),sample=n) for s,n in nh.items()},
                weights="N_h/n_h; fixed across paired CV bootstrap replicates",agreement_order=LEVELS,
                results=results,inter_rater=inter,coverage=coverage,spending=spending)
    (OUT/"test_scores.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Checked complete test replay and both annotation analyses.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_local_files_argument(parser)
    main(parser.parse_args().local_files)
