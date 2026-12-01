"""Verify both saved val predictions against train annotations and apply the frozen gate."""
import argparse
import json
import math
from pathlib import Path

from scripts.p1_pilot import record
from src.data.skillspan import record_labels
from src.p1_extract.data import LABEL_SPACES
from src.p1_extract.decoding import illegal_positions
from src.p1_extract.pilot_data import COLUMNS, install_guard, load_train, read_manifest, select_rows
from seqeval.metrics import f1_score, precision_score, recall_score


def compare(root):
    manifest = read_manifest()
    rows = select_rows(load_train(), manifest, "val")
    excluded = set(manifest["val_duplicate_fit_sids"])
    by_system = {}
    for system in ("A", "B"):
        folder = root / system
        report = json.loads((folder/"summary.json").read_bytes())
        if (report["system"], report["seed"]) != (system, 42):
            raise ValueError("Unexpected system or seed")
        by_system[system] = {}
        for c in COLUMNS:
            preds = [json.loads(line) for line in (folder/f"{c}_val.jsonl").read_bytes().splitlines()]
            by_system[system][c] = {}
            for row, pred in zip(rows, preds, strict=True):
                if (any(pred[k] != row[k] for k in ("sid", "source", "tokens")) or
                        pred["gold"] != record_labels(row,c) or len(pred["pred"]) != len(row["tokens"]) or
                        not set(pred["pred"]) <= set(LABEL_SPACES[c]) or illegal_positions(pred["pred"])):
                    raise ValueError(f"Invalid val prediction at {system}/{c}/{row['sid']}")
            for group in ("all","without_fit_duplicates","house","tech"):
                subset = [r for r in preds if group=="all" or r["source"]==group or
                          (group=="without_fit_duplicates" and r["sid"] not in excluded)]
                gold, tags = [r["gold"] for r in subset], [r["pred"] for r in subset]
                result = {k:float(fn(gold,tags,zero_division=0)) for k,fn in
                          (("P",precision_score),("R",recall_score),("F1",f1_score))}
                saved = report["val"][c][group]
                if len(subset)!=saved["n"] or any(not math.isclose(v,saved[k],rel_tol=0,abs_tol=1e-12)
                                                   for k,v in result.items()):
                    raise ValueError(f"Score verification failed at {system}/{c}/{group}")
                by_system[system][c][group] = {"n":len(subset),**result}
    delta = {c:by_system["B"][c]["all"]["F1"]-by_system["A"][c]["all"]["F1"] for c in COLUMNS}
    return dict(seed=42, val=by_system, full_secondary=None, delta=delta,
                worth_five_seeds=delta["knowledge"]>=0.020 and delta["skill"]>=-0.010)


def main():
    install_guard()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    args=p.parse_args()
    result=compare(args.results)
    record(args.results/"comparison.json",result)
    print(json.dumps(result["delta"]), "worth_five_seeds =",result["worth_five_seeds"])


if __name__=="__main__":
    main()
