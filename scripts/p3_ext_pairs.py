"""Reconstruct the locked Djinni pools and extend them without touching the original index."""
import json

import pandas as pd

from src.data import djinni
from src.index.build_job_index import select_djinni_sample
from src.p3_agent.make_pairs import sample_cvs, sample_pool
from src.utils.config import ROOT

PRIVATE = ROOT / ".cache/p3_ext"
LABELS = ROOT / "data/labels_ext"


def pair_rows(chosen, jobs, related, seed):
    categories = jobs.set_index("job_id")["category"]
    rows = []
    for cv in chosen.itertuples():
        pool = sample_pool(jobs, related, cv.category, cv.cv_id, seed)
        for pos, (jid, relation) in enumerate(pool):
            rows.append(dict(pair_id=f"{cv.cv_id}__{jid}", cv_id=cv.cv_id, cv_category=cv.category,
                             job_id=jid, job_category=categories.at[jid], relation=relation, pool_position=pos))
    return pd.DataFrame(rows)


def main():
    meta = json.loads((ROOT / "data/labels/pairs_meta.json").read_bytes())
    locked = pd.read_csv(ROOT / "data/labels/pairs_to_label.csv")
    cats, related = meta["categories"], meta["related"]
    all_jobs, _ = djinni.load_jobs()
    jobs = select_djinni_sample(all_jobs, 6000, 42, 10)
    del all_jobs
    cvs, _ = djinni.load_cvs()
    locked_ids = meta["cv_ids"]
    natural = sample_cvs(cvs, cats, 100, 42)
    candidates = pair_rows(natural, jobs, related, 42)
    locked_view = candidates[candidates.cv_id.isin(locked_ids)].reset_index(drop=True)
    overlap = set(locked_ids) & set(natural.cv_id)
    match = locked_view.equals(locked)
    if match:
        new = candidates[~candidates.cv_id.isin(locked_ids)]
        seed = 42
    else:
        # Keep every original row, including pool order, if the 100-CV draw differs.
        seed = 43
        chosen = sample_cvs(cvs[~cvs.cv_id.isin(locked_ids)], cats, 70, seed)
        new = pair_rows(chosen, jobs, related, seed)
    result = pd.concat([locked, new], ignore_index=True)
    if (len(result) != 1000 or result.pair_id.nunique() != 1000 or
            set(result.groupby("cv_category").cv_id.nunique()) != {10}):
        raise ValueError("Invalid expanded pools")
    labels = pd.read_csv(ROOT / "data/labels/final.csv")
    if set(labels.pair_id) != set(locked.pair_id):
        raise ValueError("Original gold differs from locked pools")
    cv_by = cvs.set_index("cv_id").loc[result.cv_id.unique()]
    job_by = jobs.set_index("job_id").loc[result.job_id.unique()]
    details = []
    for cid, group in result.groupby("cv_id", sort=False):
        details.append(dict(cv_id=cid, category=cv_by.at[cid, "category"], cohort="original" if cid in locked_ids else "new",
                            cv_chars=int(cv_by.at[cid, "n_chars"]), pool=group.job_id.tolist()))
    info = dict(categories=cats, related=related, natural_seed=42, natural_original_cv_overlap=len(overlap),
                natural_original_pair_rows_matching=len(locked.merge(locked_view, on=list(locked.columns))),
                natural_keeps_locked_pools=match, new_seed=seed, min_cv_chars=300, unique_jobs=len(job_by),
                cv_chars=cv_by.n_chars.describe().to_dict(), job_text_chars=job_by.text.str.len().describe().to_dict(),
                cvs=details)
    LABELS.mkdir(exist_ok=True, parents=True)
    encoded = {LABELS/"pairs_to_label.csv": result.to_csv(index=False, lineterminator="\n").encode(),
               LABELS/"pairs_meta.json": (json.dumps(info, indent=2, ensure_ascii=False)+"\n").encode()}
    for path, data in encoded.items():
        if path.exists() and path.read_bytes().replace(b"\r\n", b"\n") != data:
            raise ValueError(f"Refusing to change frozen {path.name}")
    PRIVATE.mkdir(exist_ok=True, parents=True)
    cv_by[["text", "category"]].to_parquet(PRIVATE/"cvs.parquet")
    job_by.to_parquet(PRIVATE/"jobs.parquet")
    for path, data in encoded.items():
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    print("CVs", len(cv_by), "distinct jobs", len(job_by), "seed", seed, "natural locked rows",
          info["natural_original_pair_rows_matching"], flush=True)


if __name__ == "__main__":
    main()
