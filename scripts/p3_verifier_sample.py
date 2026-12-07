"""Freeze the verifier study frame from cached claims; no model client or fit labels."""
import argparse
import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from scripts.p3_local_files import GAP, add_local_files_argument, local_file

from src.p3_agent.faithfulness import _in_esco, check_matched, skill_in_text
from src.p3_agent.tools import compare_skill_lists
from src.utils.config import ROOT

CACHE = ROOT / ".cache/p3_ext"
PRIVATE = ROOT / ".cache/p3_verifier"
OUT = ROOT / "results/p3_verifier"
SEED = 20261203
QUOTAS = {"a": 30, "b1": 20, "b2": 20, "b3": 35, "c": 25, "d": 10, "rejected": 10}
FIELDS = ("skill", "resume_quote", "job_quote")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def claim_id(cid, jid, claim):
    values = [cid, jid, *(claim.get(k) or "" for k in FIELDS)]
    return digest(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode())


def dump(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


# Preserve the original data values used in the frozen development checksum.
ARCHIVED_ANSWERS = {
    "Yes": "\u662f",
    "No": "\u5426",
    "More context needed": "\u9700\u8981\u66f4\u591a\u4e0a\u4e0b\u6587",
}


def reviewed_claims(path):
    reviewed = {}
    n = 0
    for line in path.read_text(encoding="utf8").splitlines():
        if not re.match(r"^\| \d+ \| (OLD|NEW)", line):
            continue
        cells = [html.unescape(c.strip().replace("<br>", "\n").replace(r"\|", "|"))
                 for c in re.split(r"(?<!\\)\|", line.strip("|"))]
        _, arm, cid, jid, *rest = cells
        quotes = dict(zip(FIELDS, rest[:3]))
        ns, approach = arm.split("/")
        ranking = read(CACHE / "runs" / ns / approach / (cid + ".json"))["ranking"]
        found = [c for entry in ranking if entry["job_id"] == jid for c in entry["matched_skills"]
                 if all((c.get(k) or "").replace("\r\n", "\n").replace("\r", "\n") == quotes[k] for k in FIELDS)]
        if not found:
            raise ValueError("Reviewed row does not resolve to its original cached claim")
        key = claim_id(cid, jid, found[0])
        found_claim = {k: found[0][k] for k in FIELDS}
        reference = ARCHIVED_ANSWERS.get(rest[3], rest[3])
        if key in reviewed and reviewed[key]["reference"] != reference:
            raise ValueError("Conflicting previous reviews")
        reviewed[key] = dict(cid=cid, jid=jid, claim=found_claim, reference=reference, approach=approach, ns=ns)
        n += 1
    if n != 90:
        raise ValueError("Expected all 90 published rows")
    return reviewed


def stratum(claim, cv, jt, ce, je, raw):
    sk = claim.get("skill") or ""
    if not check_matched(claim, cv[:6000], jt, ce, je).supported:
        return "rejected"
    r = skill_in_text(sk, claim["resume_quote"])
    j = skill_in_text(sk, claim["job_quote"])
    if r and j:
        return "a"
    if r:
        return "c"
    if not j:
        return "d"
    if skill_in_text(sk, cv):
        return "b1"
    if _in_esco(sk, ce) or compare_skill_lists(raw, [sk])["matched"]:
        return "b2"
    return "b3"


def build_frame(local_root):
    gap_file = local_file(local_root, GAP)
    cvs = pd.read_parquet(CACHE / "cvs.parquet", columns=["text"]).text.to_dict()
    jobs = pd.read_parquet(CACHE / "jobs.parquet", columns=["text"]).text.to_dict()
    original = {p.stem for p in (CACHE / "runs/OLD-repeat/single_verified").glob("*.json")}
    assert len(original) == 30 and len(cvs) == 100
    reviewed = reviewed_claims(gap_file)
    features = {}
    def feat(doc):
        if doc not in features:
            features[doc] = read(CACHE / "features/NEW" / (doc + ".json"))
        return features[doc]
    frame = {}
    occurrences = conflicts = 0
    for approach in ("single_verified", "multi"):
        files = sorted((CACHE / "runs/NEW" / approach).glob("*.json"))
        assert {f.stem for f in files} == set(cvs)
        for path in files:
            cid = path.stem
            f = feat(cid)
            for row, entry in enumerate(read(path)["preverify_ranking"]):
                jid = entry["job_id"]
                for pos, claim in enumerate(entry["matched_skills"]):
                    clean = {k: claim.get(k) or "" for k in FIELDS}
                    key = claim_id(cid, jid, clean)
                    st = stratum(clean, cvs[cid], jobs[jid][:3500 if approach == "multi" else 6000],
                                 f["esco"], feat(jid)["esco"], f["phrases"]["skill"] + f["phrases"]["knowledge"])
                    locator = [approach, row, pos]
                    occurrences += 1
                    if key in frame:
                        conflicts += st != frame[key]["stratum"]
                        frame[key]["sources"].append(locator)
                    else:
                        frame[key] = dict(cid=cid, jid=jid, claim=clean, stratum=st, sources=[locator])
    dev, test = {}, {}
    for key, v in frame.items():
        if v["cid"] in original or key in reviewed:
            if v["stratum"] != "rejected":
                dev[key] = dict(cid=v["cid"], jid=v["jid"], claim=v["claim"], approach=v["sources"][0][0],
                                reference=reviewed.get(key, {}).get("reference"), population=True)
        else:
            test[key] = v
    # Previously displayed claims outside the population are eligible only as development auxiliaries.
    for key, v in reviewed.items():
        if key not in frame:
            dev[key] = dict(cid=v["cid"], jid=v["jid"], claim=v["claim"], approach=v["approach"],
                            reference=v["reference"], population=False)
    assert not (test.keys() & (dev.keys() | reviewed.keys()))
    meta = dict(seed=SEED, occurrences=occurrences, unique=len(frame), conflicting_duplicate_strata=conflicts,
                original_population=sum(v["cid"] in original for v in frame.values()),
                seen_distinct=len(reviewed), seen_in_population=len(reviewed.keys() & frame.keys()),
                seen_moved_from_new=sum(k in reviewed and v["cid"] not in original for k,v in frame.items()),
                dev_population=len(frame)-len(test), test_population=len(test),
                dev_passed=sum(v["population"] for v in dev.values()), dev_auxiliary=sum(not v["population"] for v in dev.values()),
                original_cv_ids=sorted(original), seen_claim_ids=sorted(reviewed))
    return dev, test, meta


def sample(test):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for key, v in sorted(test.items()):
        groups[v["stratum"]].append(key)
    picked = []
    for st, quota in QUOTAS.items():
        picked.extend(rng.sample(groups[st], min(len(groups[st]), quota)))
    rows = [(key, False) for key in picked] + [(key, True) for key in rng.sample(picked, 15)]
    rng.shuffle(rows)
    manifest = []
    for i, (key, repeat) in enumerate(rows, 1):
        v = test[key]
        manifest.append(dict(number=f"V{i:03}", claim_id=key, cv_id=v["cid"], job_id=v["jid"], sources=v["sources"],
                             stratum=v["stratum"], population=len(groups[v["stratum"]]), reliability_repeat=repeat))
    return manifest, {s:len(groups[s]) for s in QUOTAS}


def workbook(path, manifest, test):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter

    headers = ["ID", "Skill", "CV quote", "Job quote", "Q1 CV side", "Q2 job side", "Notes"]
    book = Workbook()
    ws = book.active
    ws.title = "Annotations"
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="285368")
    for i, row in enumerate(manifest, 2):
        claim = test[row["claim_id"]]["claim"]
        for j, value in enumerate([row["number"], *(claim[k] for k in FIELDS)], 1):
            cell = ws.cell(i,j,value)
            cell.data_type = "s"
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = max(45, min(250, 18 * (1 + max(len(claim[k]) for k in FIELDS)//42)))
    for i, width in enumerate([11,29,56,56,16,16,33],1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = "C2"
    for col in "EF":
        dv = DataValidation(type="list",formula1='"yes,partial,no"',allow_blank=True,showErrorMessage=True)
        dv.errorStyle, dv.errorTitle, dv.error = "stop", "Select an answer", "Enter yes, partial or no."
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(manifest)+1}")
    if path.exists():
        raise FileExistsError("Refusing to overwrite the annotation workbook")
    book.save(path)
    with path.open("rb") as f:
        check = load_workbook(f)
        sheet = check.active
        assert len(check.sheetnames)==1 and sheet.max_column==7 and len(sheet.data_validations.dataValidation)==2
        for values, row in zip(list(sheet.values)[1:], manifest, strict=True):
            claim=test[row["claim_id"]]["claim"]
            assert values==(row["number"], *(claim[k] or None for k in FIELDS), None, None, None)
        check.close()


def main(local_root):
    dev, test, meta = build_frame(local_root)
    manifest, meta["strata"] = sample(test)
    meta["drawn"] = dict(Counter(r["stratum"] for r in manifest if not r["reliability_repeat"]))
    meta["dev_sha256"] = digest(dump(dev))
    out = ROOT.parent / "p3_verifier_labels.xlsx"
    archive = OUT / "sampling.json"
    if archive.exists() or out.exists():
        raise FileExistsError("Sampling artifacts already exist")
    workbook(out,manifest,test)
    meta["workbook_sha256"] = digest(out.read_bytes())
    PRIVATE.mkdir(parents=True,exist_ok=True)
    (PRIVATE/"development.json").write_bytes(dump(dev))
    OUT.mkdir(parents=True,exist_ok=True)
    archive.write_bytes(dump(dict(frame=meta, rows=manifest)))
    print({k:v for k,v in meta.items() if not k.endswith("_ids")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_local_files_argument(parser)
    main(parser.parse_args().local_files)
