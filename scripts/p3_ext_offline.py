"""Prepare each frozen document, resume by document, then compare extraction only."""

import json
import time

import numpy as np
import pandas as pd
import torch

from scripts.p3_ext_calibrate import PRIVATE, ROOT, save, variant_tools
from src.index.store import JobIndex, split_skills

OUT = ROOT / "results/p3_ext"


def features(variant, doc_id):
    return PRIVATE / "features" / variant / f"{doc_id}.json"


def extract(text, extractor, normalizer, is_job):
    phrases, counts, singles = {}, {}, {}
    for col, tagger in extractor.taggers.items():
        spans = tagger.extract(text, windowing="legacy", decoder=extractor.decoder)
        counts[col] = len(spans)
        singles[col] = sum(s["end"] - s["start"] == 1 for s in spans)
        phrases[col] = list(dict.fromkeys(s["text"].strip() for s in spans if s["text"].strip()))
    raw = phrases["skill"] + phrases["knowledge"]
    mapped = normalizer.normalize(raw[: 80 if is_job else 120])
    esco = mapped["esco_skills"]
    if is_job:
        esco = split_skills("|".join(esco)[:4000])
    return {"phrases": phrases, "esco": esco, "counts": counts, "singles": singles}


def prepare(variant, jobs, cvs):
    extractor, normalizer, index = variant_tools(variant)
    torch.set_num_threads(4)
    old = index if variant == "OLD" else JobIndex("old_seed42", directory=PRIVATE / "index")
    existing = set(index.all_ids())
    for kind, frame in [("job", jobs), ("cv", cvs)]:
        for i, (doc_id, row) in enumerate(frame.iterrows(), 1):
            path = features(variant, doc_id)
            text = row["text"][:6000]
            if path.exists():
                feat = json.loads(path.read_bytes())
            else:
                feat = extract(text, extractor, normalizer, kind == "job")
                save(path, feat)
            if kind == "job":
                raw = feat["phrases"]["skill"] + feat["phrases"]["knowledge"]
                doc = {
                    "job_id": doc_id,
                    "title": row["title"][:200],
                    "company": str(row["company"] or "")[:100],
                    "category": str(row["category"])[:80],
                    "source": "djinni",
                    "url": "",
                    "text": text,
                    "raw_skills": "|".join(dict.fromkeys(raw))[:4000],
                    "esco_skills": "|".join(feat["esco"]),
                }
                if doc_id in existing:
                    if index.get(doc_id) != doc:
                        raise ValueError(f"Existing index metadata differs for {variant}/{doc_id}")
                else:
                    vec = (
                        index.embed([f"{doc['title']}. {text[:1500]}"])
                        if variant == "OLD"
                        else old.col.get(ids=[doc_id], include=["embeddings"])["embeddings"]
                    )
                    index.upsert([doc], vec)
            if i % 50 == 0 or i == len(frame):
                print(variant, kind, i, "/", len(frame), flush=True)
    return index


def main():
    jobs = pd.read_parquet(PRIVATE / "jobs.parquet")
    cvs = pd.read_parquet(PRIVATE / "cvs.parquet")
    assert len(jobs) == 925 and len(cvs) == 100
    t = time.monotonic()
    indexes = [prepare(v, jobs, cvs) for v in ("OLD", "NEW")]
    for chunk in np.array_split(jobs.index.to_numpy(), 10):
        results = [idx.col.get(ids=chunk.tolist(), include=["embeddings"]) for idx in indexes]
        if results[0]["ids"] != results[1]["ids"] or not np.array_equal(
            results[0]["embeddings"], results[1]["embeddings"]
        ):
            raise ValueError("Different pool insertion order or search embeddings")
    rows = []
    for kind, frame in [("job", jobs), ("cv", cvs)]:
        for doc_id in frame.index:
            row = {"kind": kind, "doc_id": doc_id}
            sets = []
            for variant in ["OLD", "NEW"]:
                feat = json.loads(features(variant, doc_id).read_bytes())
                sets.append(set(feat["esco"]))
                for col in ("skill", "knowledge"):
                    row[f"{variant}_{col}_spans"] = feat["counts"][col]
                    row[f"{variant}_{col}_single"] = feat["singles"][col]
            row.update(intersection=len(set.intersection(*sets)), union=len(set.union(*sets)))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "offline_by_document.csv", index=False, lineterminator="\n")
    summary = {}
    for kind, group in df.groupby("kind"):
        jaccard = group.loc[group.union > 0, "intersection"] / group.loc[group.union > 0, "union"]
        summary[kind] = {
            "n": len(group),
            "both_empty": int((group.union == 0).sum()),
            "jaccard_mean": jaccard.mean(),
            "jaccard_median": jaccard.median(),
        }
        for v in ("OLD", "NEW"):
            for c in ("skill", "knowledge"):
                n = int(group[f"{v}_{c}_spans"].sum())
                one = int(group[f"{v}_{c}_single"].sum())
                summary[kind][f"{v}_{c}"] = {"spans": n, "single_word": one, "share": one / n if n else None}
    save(OUT / "offline.json", {"groups": summary, "invocation_seconds": round(time.monotonic() - t, 1)})


if __name__ == "__main__":
    main()
