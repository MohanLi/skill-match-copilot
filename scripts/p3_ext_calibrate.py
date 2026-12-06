"""Phase one only. Prepare 20 OLD job entries; rate 10 new pairs; run 2 locked OLD CVs."""
import argparse
import json
import os
import tempfile
import time

import pandas as pd

from scripts.p3_local_files import CALIBRATION, add_local_files_argument, local_file
from scripts.p3_ext_pairs import LABELS, PRIVATE
from src.index.embedder import TextEmbedder
from src.index.store import JobIndex
from src.p1_extract.predict import SkillExtractor
from src.p2_normalize.normalizer import Normalizer
from src.p3_agent.ext_budget import CalibrationStop, ExperimentClient
from src.p3_agent.label_pairs import adjudicate_pair, rate
from src.p3_agent.tools import ToolBox
from src.p3_agent.verified import VerifiedSingleAgent
from src.utils.config import ROOT
from src.utils.llm import load_prompt


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def calibration_paths(local_root, pairs):
    old_ids = set(pd.read_csv(ROOT/"data/labels/pairs_to_label.csv").pair_id)
    sample = pairs[~pairs.pair_id.isin(old_ids)].head(10)
    if len(sample) != 10:
        raise ValueError("Expected ten new pairs")
    return {pid: local_file(local_root, CALIBRATION / f"{pid}.json") for pid in sample.pair_id}


def labels(pairs, cvs, jobs, paths):
    sample = pairs[pairs.pair_id.isin(paths)]
    prompt, adj = load_prompt("label_fit_v1"), load_prompt("label_adjudicate_v1")
    for row in sample.itertuples():
        data = dict(pair_id=row.pair_id, cv_text=cvs.at[row.cv_id, "text"][:6000],
                    job_text=jobs.at[row.job_id, "text"][:6000])
        path = paths[row.pair_id]
        record = json.loads(path.read_bytes())
        for role in ("label_primary", "label_second"):
            if role in record:
                continue
            client = ExperimentClient("labels", role)
            rating = rate(client, prompt, role, data)
            if rating.get("label") not in (0, 1, 2):
                raise CalibrationStop("Invalid rater response; no final label written")
            record[role] = rating
            save(path, record)
        if "final" in record:
            continue
        a, b = record["label_primary"], record["label_second"]
        if a["label"] == b["label"]:
            final = dict(label=a["label"], source="agreed", rationale=a["rationale"])
        else:
            client = ExperimentClient("labels", "adjudicate")
            final = adjudicate_pair(client, adj, row.pair_id, data["cv_text"], data["job_text"], a, b)
            if final["label"] not in (0, 1, 2):
                raise CalibrationStop("Invalid adjudication")
            final["source"] = "adjudicated"
        record["final"] = final
        save(path, record)
        print("label complete", row.pair_id, flush=True)


def variant_tools(variant):
    if variant not in ("OLD", "NEW"):
        raise ValueError("Unknown variant")
    assets = ROOT/"models/p3_ext/assets"
    encoder = assets/"ConTeXT-Skill-Extraction-base"
    if not (encoder/"model.safetensors").is_file() or not (ROOT/"data/raw/esco/1.1.0/en/skills_en.csv").is_file():
        raise ValueError("Missing champion encoder or official ESCO 1.1.0")
    normalizer = Normalizer(str(encoder))
    if normalizer.threshold != 0.64 or len(normalizer.vocab) != 13891:
        raise ValueError("Unexpected ESCO configuration")
    extractor = SkillExtractor(*(str(ROOT/"models/p3_ext"/variant/c) for c in ("skill", "knowledge")),
                               windowing="legacy", decoder="argmax_repair" if variant == "OLD" else "viterbi")
    embedder = TextEmbedder(str(assets/"all-MiniLM-L6-v2"))
    index = JobIndex(f"{variant.lower()}_seed42", embed_fn=embedder.embed, directory=PRIVATE/"index")
    return extractor, normalizer, index


def old_calibration(pairs, cvs, jobs, prepare):
    ids = json.loads((ROOT/"data/labels/pairs_meta.json").read_bytes())["cv_ids"][:2]
    extractor, normalizer, index = variant_tools("OLD")
    for cv in ids:
        pool = pairs[pairs.cv_id == cv].sort_values("pool_position").job_id.tolist()
        if len(pool) != 10:
            raise ValueError("Invalid locked pool")
        if prepare:
            docs = []
            for jid in pool:
                if index.get(jid):
                    continue
                j = jobs.loc[jid]
                text = j["text"][:6000]
                ex = extractor.extract(text)
                raw = ex["skills"] + ex["knowledge"]
                esco = normalizer.normalize(raw[:80])["esco_skills"]
                docs.append(dict(job_id=jid, title=j["title"][:200], company=str(j["company"] or "")[:100],
                                 category=str(j["category"])[:80], source="djinni", url="", text=text,
                                 raw_skills="|".join(dict.fromkeys(raw))[:4000], esco_skills="|".join(esco)[:4000]))
            if docs:
                index.upsert(docs, index.embed([f"{d['title']}. {d['text'][:1500]}" for d in docs]))
            print("prepared", cv, len(pool), flush=True)
            continue
        if len(index.get_many(pool)) != len(pool):
            raise ValueError("Prepare all locked jobs first")
        path = PRIVATE/"runs/OLD/single_verified"/f"{cv}.json"
        if path.exists():
            continue
        tb = ToolBox(pool_ids=pool, extractor=extractor, normalizer=normalizer, index=index)
        client = ExperimentClient("OLD", f"OLD/{cv}")
        app = VerifiedSingleAgent(tb, client=client, capture_preverify=True)
        start = time.monotonic()
        result = app.run(cvs.at[cv, "text"][:6000])
        if result.error:
            raise CalibrationStop("Agent execution error; inspect private cache without scoring")
        save(path, result.to_dict())
        print("agent complete", cv, round(time.monotonic()-start, 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "labels", "agents"))
    add_local_files_argument(p, required=False)
    args = p.parse_args()
    if args.action == "labels" and args.local_files is None:
        p.error("labels requires --local-files DIR (see results/p3_verifier/LOCAL_FILES.md)")
    pairs = pd.read_csv(LABELS/"pairs_to_label.csv")
    if args.action == "labels":
        paths = calibration_paths(args.local_files, pairs)
    cvs = pd.read_parquet(PRIVATE/"cvs.parquet")
    jobs = pd.read_parquet(PRIVATE/"jobs.parquet")
    if args.action == "labels":
        labels(pairs, cvs, jobs, paths)
    else:
        old_calibration(pairs, cvs, jobs, args.action == "prepare")
