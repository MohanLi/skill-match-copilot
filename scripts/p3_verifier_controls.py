"""Replay both deterministic controls with the original gap-audit functions, with no network."""
import argparse
import importlib.util
import json
from pathlib import Path

from scripts.p3_local_files import add_local_files_argument
from scripts.p3_verifier_test_replay import prepare
from src.utils.config import ROOT


def main(local_root):
    data, cvs = prepare(local_root)  # no model calls
    path = ROOT / "results/p3_verifier/p3_verifier_gap.py"
    if not path.exists():
        path = ROOT.parent / "p3_verifier_gap.py"
    spec = importlib.util.spec_from_file_location("gap_audit",path)
    gap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gap)
    # The archived standalone script originally lived beside the checkout. Its audit hook reads
    # these module globals dynamically and seals the repo against writes for this process.
    gap.ROOT = ROOT
    gap.P = ROOT / ".cache/p3_ext"
    links = gap.cv_links(cvs)
    texts = gap.pd.read_parquet(gap.P/"cvs.parquet",columns=["text"]).text.to_dict()
    result = {}
    for key,r in data.items():
        cid,jid,st=r["cid"],r["jid"],r["stratum"]
        c=r["claim"]; sk=c["skill"]; rq=c["resume_quote"]
        ce,raw=gap.feature("NEW",cid)
        je,_=gap.feature("NEW",jid)
        current=st!="rejected"
        both=gap._in_esco(sk,ce) and gap._in_esco(sk,je)
        jqhit=gap.skill_in_text(sk,c["job_quote"])
        rqhit=gap.skill_in_text(sk,rq)
        r1=current and ((jqhit and rqhit) or both)
        r2=current and jqhit and (rqhit or gap.nearby(sk,cid,"NEW",texts[cid][:6000],rq,raw,links))
        result[key]=[bool(current),bool(r1),bool(r2)]
    path=Path(gap.os.environ["TEMP"])/"smc-verifier-gap"/"frozen-test-controls.json"
    path.write_text(json.dumps(result),encoding="utf8")
    print("Checked frozen deterministic controls:",len(result),"claims",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_local_files_argument(parser)
    main(parser.parse_args().local_files)
