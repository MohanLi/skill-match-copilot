"""Replay the frozen semantic verifier, once per eligible NEW test ranking, without running agents."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from unittest.mock import patch

from filelock import FileLock

from scripts.p3_local_files import CLAUDE, CODEX, GAP, add_local_files_argument, local_file

from scripts.p3_verifier_sample import OUT, PRIVATE, ROOT, build_frame, dump, read, sample
from src.p3_agent.ext_budget import ExperimentClient
from src.p3_agent.semantic_verifier import PROMPT, RULE, judge

RUN = PRIVATE / "test_frozen_v2"
CLAUDE_HASH = "23275d83379716c3caa02acd04c4de154823c811f7cbb3be36f76fec038be42a"
CODEX_HASH = "d2c5a9ea51b3531147d81afdacf39dc115343b0e867ac170d0b9da0311c04188"


def prepare(local_root):
    manifest = read(OUT / "sampling.json")
    for relative, sha in ((CLAUDE, CLAUDE_HASH), (CODEX, CODEX_HASH)):
        if hashlib.sha256(local_file(local_root, relative).read_bytes()).hexdigest() != sha:
            raise ValueError("Annotation checksum mismatch")
    dev, data, meta = build_frame(local_root)
    rows, strata = sample(data)
    if rows != manifest["rows"] or strata != manifest["frame"]["strata"] or hashlib.sha256(dump(dev)).hexdigest() != manifest["frame"]["dev_sha256"]:
        raise ValueError("Frozen sample or split mismatch")
    if RULE != "lenient" or hashlib.sha256((PROMPT.system+"\n"+PROMPT.user_template).encode()).hexdigest() != read(OUT/"development.json")["final_development"]["prompt_sha256"]:
        raise ValueError("Freeze mismatch")
    cv_ids = sorted(p.stem for p in (ROOT/".cache/p3_ext/runs/NEW/single_verified").glob("*.json") if p.stem not in meta["original_cv_ids"])
    assert len(cv_ids)==70 and all(r["cid"] in cv_ids for r in data.values())
    return data, cv_ids


def run(allow_client_env, local_root):
    for relative in (GAP, CLAUDE, CODEX):
        local_file(local_root, relative)
    if not allow_client_env and "ANTHROPIC_API_KEY" not in set(iter(os.environ)):
        raise SystemExit("No injected provider credential; no requests dispatched")
    RUN.mkdir(parents=True,exist_ok=True)
    with FileLock(str(RUN/"run.lock"),timeout=0):
        if (RUN/"complete.json").exists():
            raise SystemExit("Test replay already complete")
        data, cvs = prepare(local_root)
        grouped = defaultdict(list)
        for key, rec in sorted(data.items()):
            if rec["stratum"]!="rejected":
                grouped[(rec["cid"],rec["sources"][0][0])].append(key)
        def batch(item):
            (cid, approach), keys = item
            dest = RUN/f"{cid}_{approach}.json"
            if dest.exists():
                saved=read(dest)
                if saved["keys"]!=keys or len(saved["judgments"])!=len(keys):
                    raise ValueError("Incomplete or inconsistent saved test batch")
                return
            claims = [data[k]["claim"] for k in keys]
            task = f"test/{cid}/{approach}"
            def dispatch(namespace):
                c = ExperimentClient(namespace,task,phase=2,directory=PRIVATE,phase_one=1_500_000,total=5_000_000,durable=True)
                try:
                    return judge(claims,c)
                finally:
                    c.close()
            try:
                judgments, response=dispatch("test-frozen-v2")
            except ValueError as error:
                if str(error) not in ("Invalid or incomplete semantic judgment","Truncated semantic judgment"):
                    raise
                judgments, response=dispatch("test-frozen-v2-format-retry")
            if response.model!="claude-haiku-5-5":
                raise ValueError("Unexpected resolved model")
            blob=dump(dict(cid=cid,approach=approach,keys=keys,judgments=[asdict(j) for j in judgments]))
            temp=dest.with_suffix(".tmp")
            temp.write_bytes(blob)
            temp.replace(dest)
        jobs = sorted(grouped.items())
        env_scope = nullcontext() if allow_client_env else patch("src.utils.llm.load_env",lambda:None)
        with env_scope, ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(0,len(jobs),4):
                list(pool.map(batch,jobs[i:i+4]))
                print(f"Completed {min(i+4,len(jobs))}/{len(jobs)} frozen batches",flush=True)
        (RUN/"complete.json").write_bytes(dump(dict(cvs=len(cvs),batches=len(jobs),eligible=sum(map(len,grouped.values())))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--use-study-client-env",action="store_true",help="Only when explicitly authorized to use the study client's standard credential loader.")
    add_local_files_argument(parser)
    args = parser.parse_args()
    run(args.use_study_client_env, args.local_files)
