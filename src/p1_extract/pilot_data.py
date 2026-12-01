"""Train-only inputs for the frozen seed-42 pilot.

python -m src.p1_extract.pilot_data recreates the committed split in a sparse checkout.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

from ..utils.config import ROOT

DATA = ROOT / "data/raw/github/SkillSpan/data/json/train.json"
MANIFEST = ROOT / "results/p1/pilot/split.json"
SHA = "5e884c3426087d14fc437d328eb72132082edbfe1e776292ae0e6e9b36c1e1f6"
# First 96 lines of the pinned JSONL. All 96 belong to the frozen fit split.
SMOKE_BYTES = 25193
SMOKE_SHA = "9d02528bb70f18f6cad15ad0bca30463724b81415800732f6206ead815d54c7e"
MANIFEST_SHA = "484a862363bf059a540ba69086bb7e2d982907ec4b3336acdbe6f71c112ee919"
REVISION = "2ccf3de5b5af7a5409b8dd814fb1315dd6e0ae1b"
COLUMNS = ("skill", "knowledge")
ROLES = ("fit", "es", "val")
_GUARDED = False


def require_allowed(path):
    for candidate in (Path(path), Path(path).resolve()):
        parts = [s.lower() for s in candidate.parts]
        name = candidate.name.lower()
        result_parts = set(parts[parts.index("results")+1:]) if "results" in parts else set()
        data_extensions = {".json", ".jsonl", ".npz", ".csv", ".conll", ".txt", ".parquet", ".arrow"}
        is_data = any(s.lower() in data_extensions for s in candidate.suffixes)
        sealed_name = is_data and (name.split(".")[0] in {"dev", "validation", "test"} or
                                   any(mark in name for mark in ("_dev", "_test")))
        if sealed_name or result_parts & {"dev_logits", "test_logits", "final", "train_study"}:
            raise ValueError(f"Official evaluation data are sealed in the pilot: {candidate}")


def install_guard():
    global _GUARDED
    if _GUARDED:
        return
    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            name = os.fsdecode(args[0])
            # Fast path for library imports and model weights.
            if any(x in name.lower() for x in ("dev", "test", "validation", "results")):
                require_allowed(name)
    sys.addaudithook(audit)
    _GUARDED = True


def load_train():
    require_allowed(DATA)
    raw = DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError(f"Expected pinned official train JSON at {DATA}")
    return [dict(json.loads(line), sid=f"train-{i}", split="train") for i, line in enumerate(raw.splitlines())]


def load_smoke_fit(manifest):
    sids = [f"train-{i}" for i in range(96)]
    if not set(sids).issubset(manifest["sids"]["fit"]):
        raise ValueError("Smoke can access fit sids only")
    require_allowed(DATA)
    with DATA.open("rb", buffering=0) as stream:
        raw = stream.read(SMOKE_BYTES)
    if hashlib.sha256(raw).hexdigest() != SMOKE_SHA:
        raise ValueError("Expected the pinned 96-row smoke prefix")
    rows = [dict(json.loads(line), sid=sid, split="train")
            for sid, line in zip(sids, raw.splitlines(), strict=True)]
    return [r for i, r in enumerate(rows) if i % 3 != 2], rows[2::3]


def make_split(rows):
    rng = random.Random(42)
    groups = {}
    for source in ("house", "tech"):
        ids = sorted({r["idx"] for r in rows if r["source"] == source})
        rng.shuffle(ids)
        a, b = len(ids) * 7 // 10, len(ids) * 8 // 10
        for role, jobs in zip(ROLES, (ids[:a], ids[a:b], ids[b:]), strict=True):
            groups.update({(source, job): role for job in jobs})
    sids, counts = {}, {}
    for role in ROLES:
        selected = [r for r in rows if groups[r["source"], r["idx"]] == role]
        sids[role] = [r["sid"] for r in selected]
        counts[role] = {}
        for source in ("house", "tech"):
            part = [r for r in selected if r["source"] == source]
            counts[role][source] = {
                "sentences": len(part), "postings": len({r["idx"] for r in part}),
                **{c: sum(t == "B" for r in part for t in r["tags_" + c]) for c in COLUMNS},
            }
    fit = {tuple(r["tokens"]) for r in rows if groups[r["source"], r["idx"]] == "fit"}
    excluded = [r["sid"] for r in rows if groups[r["source"], r["idx"]] == "val" and tuple(r["tokens"]) in fit]
    return dict(schema=1, source_revision=REVISION, train_sha256=SHA, seed=42, group_key=["source", "idx"],
                sids=sids, counts=counts, val_duplicate_fit_sids=excluded, val_duplicate_official_dev_count=None,
                secondary_full_available=False, cpu_sids=random.Random(42).sample(sids["val"], 200))


def read_manifest(path=MANIFEST):
    require_allowed(path)
    # Hash normalized newlines to support Git checkouts with core.autocrlf.
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the frozen train-sid manifest")
    return json.loads(raw)


def select_rows(rows, manifest, role):
    if role not in ROLES:
        raise ValueError(f"Only fit/es/val from official train are permitted, got {role}")
    by_id = {r["sid"]: r for r in rows}
    return [by_id[sid] for sid in manifest["sids"][role]]


def main():
    install_guard()
    data = (json.dumps(make_split(load_train()), indent=1) + "\n").encode()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA:
        raise ValueError("Reconstructed split differs from the frozen manifest")
    if MANIFEST.exists():
        read_manifest()
    else:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("xb") as stream:
            stream.write(data)
    print(MANIFEST)


if __name__ == "__main__":
    main()
