"""open-apply-jobs daily snapshot (filtered to data/AI/ML titles by scripts/download_assets.py).
Files: data/raw/live_jobs/live_jobs_<date>_ai_data.parquet, *_sample20k.parquet, *_stats.json, snapshot_date.txt"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ..utils.config import ROOT, data_cfg
from ..utils.text import strip_html

COLS = {
    "title": ["title", "job_title", "name"],
    "description_html": ["description_html", "description", "content", "body"],
    "company": ["company", "company_name", "organization", "org"],
    "locations": ["locations", "location", "city"],
    "remote": ["remote", "is_remote", "workplace_type", "remote_type"],
    "department": ["department", "team"],
    "employment_type": ["employment_type", "type"],
    "posted_at": ["posted_at", "published_at", "created_at", "date_posted", "first_seen"],
    "apply_url": ["apply_url", "url", "link", "job_url"],
    "source": ["source", "ats", "provider", "platform"],
    "board": ["source_slug", "board", "company_slug"],   # the employer's job-board name; the feed has no company column
    "salary_min": ["salary_min"],
    "salary_max": ["salary_max"],
    "salary_currency": ["salary_currency"],
    "salary_period": ["salary_period"],
}


def parse_dates(s: pd.Series) -> pd.Series:
    """The feed mixes full ISO timestamps (Ashby, Gem) with date-only stamps (Greenhouse, Lever, Workday); pandas' default
    inference keeps only the first format and silently drops the rest, so parse as ISO 8601 (falls back to 'mixed')."""
    try:
        return pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601")
    except (ValueError, TypeError):
        return pd.to_datetime(s, errors="coerce", utc=True, format="mixed")


def local_dir() -> Path:
    return ROOT / data_cfg()["datasets"]["live_jobs"]["local"]


def available() -> bool:
    return (local_dir() / "snapshot_date.txt").exists()


def snapshot_date() -> str | None:
    p = local_dir() / "snapshot_date.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def stats() -> dict:
    d = snapshot_date()
    p = local_dir() / f"live_jobs_{d}_stats.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _pick(df: pd.DataFrame, cands: list[str]) -> str | None:
    for c in cands:
        if c in df.columns:
            return c
    return None


def _norm(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    used = {k: _pick(df, v) for k, v in COLS.items()}
    out = pd.DataFrame({k: (df[c] if c else pd.Series([None] * len(df))) for k, c in used.items()})
    if "id" in df.columns:
        out["job_id"] = "live-" + df["id"].astype(str)
    else:
        out["job_id"] = [f"live-{i}" for i in range(len(out))]
    out["description"] = out["description_html"].fillna("").astype(str).map(strip_html)
    out["title"] = out["title"].fillna("").astype(str).str.strip()
    def _loc(v):
        if v is None:
            return ""
        if isinstance(v, (list, tuple)) or (hasattr(v, "tolist") and not isinstance(v, (str, float, int))):
            return ", ".join(str(x) for x in list(v))
        if isinstance(v, float):
            return ""
        return str(v)

    def _loc_list(v):
        if isinstance(v, (list, tuple)) or (hasattr(v, "tolist") and not isinstance(v, (str, float, int))):
            return [str(x).strip() for x in list(v) if str(x).strip()]
        return [v.strip()] if isinstance(v, str) and v.strip() else []

    out["location_list"] = out["locations"].map(_loc_list)   # one entry per place, for the index's job facts
    out["locations"] = out["locations"].map(_loc)
    out["text"] = (out["title"] + "\n" + out["description"]).str.strip()
    out["n_chars"] = out["description"].str.len()
    return out, used


def load_filtered() -> tuple[pd.DataFrame, dict]:
    d = snapshot_date()
    df = pd.read_parquet(local_dir() / f"live_jobs_{d}_ai_data.parquet")
    out, used = _norm(df)
    return out, {"snapshot_date": d, "source_columns": list(df.columns), "mapping": used, "rows": len(out)}


def load_rows(job_ids) -> pd.DataFrame:
    """Normalised feed rows for already-indexed job ids (src/index/job_facts.py adds their facts to the index)."""
    d = snapshot_date()
    df = pd.read_parquet(local_dir() / f"live_jobs_{d}_ai_data.parquet")
    wanted = set(job_ids)
    if "id" in df.columns:  # filter first: cleaning 2,000 descriptions is fast, cleaning the whole feed is not
        df = df[("live-" + df["id"].astype(str)).isin(wanted)].reset_index(drop=True)
    out, _ = _norm(df)
    return out[out["job_id"].isin(wanted)].drop_duplicates("job_id")


def load_sample() -> tuple[pd.DataFrame, dict]:
    d = snapshot_date()
    df = pd.read_parquet(local_dir() / f"live_jobs_{d}_sample20k.parquet")
    out, used = _norm(df)
    return out, {"snapshot_date": d, "source_columns": list(df.columns), "mapping": used, "rows": len(out)}
