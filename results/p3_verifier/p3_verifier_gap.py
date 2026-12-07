"""Read-only offline replay on the five P3 arms; no ranking labels or network."""
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE / "skill-match-copilot"
P = ROOT / ".cache/p3_ext"
TMP = Path(os.environ["TEMP"]) / "smc-verifier-gap"
TMP.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
for key in ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"]:
    os.environ[key] = "1"

def guard(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise PermissionError("Offline only")
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.path.abspath(os.fsdecode(args[0])))
    if path.name.lower() == ".env":
        raise PermissionError("Credential file sealed")
    if path.is_relative_to(ROOT):
        rel = path.relative_to(ROOT).as_posix().lower()
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
            raise PermissionError("Read-only repository")
        if rel.startswith(("data/labels", ".cache/p3_ext/label", ".cache/p3_ext/llm", "results/p3", "logs/")):
            raise PermissionError("Forbidden input group")
sys.addaudithook(guard)

import pandas as pd
from src.p3_agent.faithfulness import _in_esco, _squash, check_matched, check_missing, skill_in_text
from src.p3_agent.tools import compare_skill_lists

ARMS = [("OLD","single_verified"), ("NEW","single_verified"), ("OLD-repeat","single_verified"),
        ("OLD","multi"), ("NEW","multi")]
def read(p):
    return json.loads(p.read_bytes())

@lru_cache(None)
def feature(v, doc):
    d = read(P / "features" / v / (doc + ".json"))
    return tuple(d["esco"]), tuple(d["phrases"]["skill"] + d["phrases"]["knowledge"])

def cv_links(cids):
    import torch
    from sentence_transformers import SentenceTransformer
    c = {}
    for v in ("OLD","NEW"):
        for cid in cids:
            c[v,cid] = feature(v,cid)[1][:120]
    terms = sorted({x for phrases in c.values() for x in phrases})
    modeldir = ROOT / "models/p3_ext/assets/ConTeXT-Skill-Extraction-base"
    enc = SentenceTransformer(str(modeldir), device="cpu", local_files_only=True)
    enc.max_seq_length = 64
    torch.set_num_threads(4)
    with (ROOT / "data/raw/esco/1.1.0/en/skills_en.csv").open(encoding="utf-8-sig",newline="") as f:
        names = [r["preferredLabel"] for r in csv.DictReader(f)]
    mat = torch.load(modeldir / "esco_embeddings.pt",map_location="cpu")["emb"]
    emb = enc.encode(terms,convert_to_tensor=True,normalize_embeddings=True,batch_size=96,show_progress_bar=False)
    mp = {}
    for i in range(0,len(terms),128):
        top = (emb[i:i+128] @ mat.T).topk(10)
        for s, value, idx in zip(terms[i:i+128],top.values[:,0],top.indices[:,0]):
            mp[s] = names[int(idx)] if float(value) >= .64 else None
    result = {}
    for (v,cid), terms in c.items():
        found = {mp[t] for t in terms if mp[t] is not None}
        if found != set(feature(v,cid)[0]):
            raise ValueError(f"ESCO replay mismatch: {v}/{cid}")
        result[v,cid] = tuple((t,mp[t]) for t in terms if mp[t] is not None)
    return result

@lru_cache(100000)
def raw_matches(skill, raw):
    return tuple(x for x in raw if compare_skill_lists([x],[skill])["matched"]) if skill else ()

@lru_cache(30000)
def window(text,quote):
    t,q = _squash(text),_squash(quote)
    if len(q)<3: return ()
    out=[]; pos=t.find(q)
    while pos>=0:
        out.append(t[max(0,pos-80):pos+len(q)+80])
        pos=t.find(q,pos+1)
    return tuple(out)

def nearby(skill,cid,v,cv,quote,raw,links):
    words = set(raw_matches(skill,raw))
    words.update(t for t,label in links[v,cid] if _in_esco(skill,[label]))
    return any(_squash(w) and _squash(w) in part for part in window(cv,quote) for w in words)

ALIASES = [("kubernetes",r"\bk8s\b"),("k8s",r"\bkubernetes\b"),("amazon web services",r"\baws\b"),
           ("aws",r"\bamazon web services\b"),("postgresql",r"\bpostgres\b"),("javascript",r"\bjs\b"),
           ("ci/cd",r"continuous integration.{0,80}continuous delivery"),("machine learning",r"\bml\b"),
           ("quality assurance",r"\bqa\b"),("search engine optimization",r"\bseo\b"),
           ("oop",r"object.oriented programming"),("object-oriented programming",r"\boop\b"),
           ("react.js",r"\breact(?:js)?\b"),("vue.js",r"\bvue(?:js)?\b"),("node.js",r"\bnodejs\b"),
           ("google cloud platform",r"\bgcp\b"),("restful api",r"\brest apis?\b")]

def main():
    from src.p3_agent import faithfulness as faith
    # Cache the original pure operations: repeated claims share jobs, CVs and quotes.
    faith._squash = lru_cache(10000)(faith._squash)
    faith._tokens = lru_cache(3500)(faith._tokens)
    faith.normalize = lru_cache(15000)(faith.normalize)
    cvs = pd.read_parquet(P/"cvs.parquet",columns=["text"]).text.to_dict()
    jobs = pd.read_parquet(P/"jobs.parquet",columns=["text"]).text.to_dict()
    links = cv_links(cvs)
    print("Verified CV phrase-to-ESCO origins for both variants.",flush=True)
    summary={}; samples=defaultdict(list); examples=[]; b3_by=defaultdict(set)
    for ns,app in ARMS:
        v=ns.split("-")[0]; arm=ns+"/"+app
        files=sorted((P/"runs"/ns/app).glob("*.json"))
        assert len(files)==(30 if ns=="OLD-repeat" else 100)
        stats=defaultdict(Counter); stats["files"]=Counter(); bc=[]; quality={k:Counter() for k in ["base","r1","r2"]}
        for f in files:
            run=read(f); cid=f.stem; cv=cvs[cid]; ce,cr=feature(v,cid)
            public=read(P/"per_cv"/ns/app/f.name)
            pool=set(public["pool"]); assert len(pool)==10
            stages={s:run.get(k,[]) for s,k in [("pre","preverify_ranking"),("post","ranking")]}
            assert [r["job_id"] for r in stages["pre"]]==[r["job_id"] for r in stages["post"]]
            if "preverify_ranking" not in run:
                assert not stages["post"]
                stats["files"]["empty_no_pre"]+=1
            if not stages["post"]: stats["files"]["empty"]+=1
            local_b3=0
            armrows={k:Counter() for k in quality}
            for stage,rs in stages.items():
                bad=0; n_w_pool=0
                for e in rs:
                    jid=e["job_id"]
                    if jid not in pool:
                        stats["files"][stage+"_out_of_pool_jobs"]+=1
                        stats["files"][stage+"_out_of_pool_claims"]+=sum(len(e.get(z,[])) for z in ("matched_skills","missing_skills"))
                        if e.get("matched_skills"):
                            raise ValueError("Unresolved matched claim outside frozen pool")
                        stats["files"][stage+"_out_missing"]+=len(e.get("missing_skills") or [])
                        continue
                    jt=jobs[jid]; je,jr=feature(v,jid)
                    jt_seen=jt[:3500 if app=="multi" else 6000]
                    kept=Counter();miss=0
                    for z in e.get("missing_skills",[]):
                        chk=check_missing(z,cv[:6000],jt_seen,ce,je)
                        stats[stage]["missing"]+=1
                        if jid in pool:
                            n_w_pool+=1;bad+=not check_missing(z,cv[:6000],jt[:6000],ce,je).supported
                        miss+=chk.supported
                        if stage=="post":
                            assert chk.supported
                            for name,pat in ALIASES:
                                if name==str(z.get("skill","")).strip().casefold() and not skill_in_text(name,cv):
                                    m=re.search(pat,cv,re.I)
                                    if m and len(examples)<120:
                                        examples.append([arm,cid,jid,name,z["job_quote"],cv[max(0,m.start()-85):m.end()+85]])
                    for z in e.get("matched_skills",[]):
                        sk=z.get("skill") or ""; rq=z.get("resume_quote") or ""; jq=z.get("job_quote") or ""
                        rqhit,jqhit=skill_in_text(sk,rq),skill_in_text(sk,jq)
                        both=_in_esco(sk,ce) and _in_esco(sk,je)
                        cat="a" if rqhit and jqhit else "b" if jqhit else "c" if rqhit else "d" if both else "e"
                        chk=check_matched(z,cv[:6000],jt_seen,ce,je)
                        if jid in pool:
                            n_w_pool+=1;bad+=not check_matched(z,cv[:6000],jt[:6000],ce,je).supported
                        stats[stage][cat]+=1
                        if cat in ("b","c") and both: stats[stage][cat+"_also_esco"]+=1
                        if not chk.supported: stats[stage]["invalid"]+=1
                        if stage=="post": assert chk.supported
                        sub=cat
                        if cat in ("b","c"):
                            full,esco,raw=(cv,ce,cr) if cat=="b" else (jt,je,jr)
                            sub+=("1" if skill_in_text(sk,full) else "2" if _in_esco(sk,esco) or raw_matches(sk,raw) else "3")
                            stats[stage][sub]+=1
                        if stage=="post":
                            if sub=="b3":local_b3+=1;b3_by[cid].add(arm)
                            if sub in ("a","b1","b2","b3"):samples[sub].append([arm,cid,jid,sk,rq,jq])
                        else:
                            take={"base":chk.supported,
                                  "r1":chk.supported and (cat=="a" or both),
                                  "r2":chk.supported and jqhit and (rqhit or nearby(sk,cid,v,cv[:6000],rq,cr,links))}
                            for rule,keep in take.items():
                                if keep:kept[rule]+=1
                                if not keep:
                                    stats["removed_all_"+rule][sub]+=1
                                    if chk.supported: stats["removed_"+rule][sub]+=1
                    if stage=="pre":
                        for rule in quality:
                            armrows[rule].update(m=kept[rule],claims=kept[rule]+miss,
                                                 ranked=int(jid in pool),
                                                 jobs_m=int(jid in pool and kept[rule]>0),
                                                 jobs_any=int(jid in pool and kept[rule]+miss>0))
                assert n_w_pool==public[stage+"_claims"] and bad==public[stage+"_unsupported"],(f,stage,n_w_pool,bad)
            for rule,val in armrows.items():
                quality[rule].update(val)
                quality[rule]["cv_m"]+=val["m"]>0
                quality[rule]["cv_any"]+=val["claims"]>0
            bc.append([cid,local_b3])
        summary[arm]={"cv":len(files),"counts":dict(stats),"quality":quality,"b3":bc}
        print(arm,"checked",len(files),flush=True)
    rng=random.Random(42)
    picked={cat:rng.sample(samples[cat], min(n,len(samples[cat]))) for cat,n in [("b3",40),("a",20),("b1",15),("b2",15)]}
    data={"arms":summary,"samples":picked,"missing_examples":examples,"distinct_b3_cv":len(b3_by),
          "long_cvs":sum(len(s)>6000 for s in cvs.values()),"long_jobs":sum(len(s)>6000 for s in jobs.values())}
    (TMP/"analysis.json").write_text(json.dumps(data,ensure_ascii=False),encoding="utf8")
    print({arm: (d["counts"]["post"],d["counts"]["files"]) for arm,d in summary.items()})
    print("Independent original per-CV counts verified. Complete.")
if __name__=="__main__":
    main()
