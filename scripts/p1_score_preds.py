"""Compute default-mode seqeval span scores for each prediction JSONL, on stdout."""

import argparse
import json
from pathlib import Path

from seqeval.metrics import f1_score, precision_score, recall_score


def score_file(path: Path) -> dict:
    gold, pred = [], []
    with path.open(encoding="utf-8") as lines:
        for line_no, line in enumerate(lines, start=1):
            row = json.loads(line)
            if len(row["gold"]) != len(row["pred"]):
                raise ValueError(f"{path}:{line_no}: gold and pred lengths differ")
            gold.append(row["gold"])
            pred.append(row["pred"])
    if not gold:
        raise ValueError(f"{path}: empty prediction file")
    return {
        "sentences": len(gold),
        "P": float(precision_score(gold, pred)),
        "R": float(recall_score(gold, pred)),
        "F1": float(f1_score(gold, pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        print(json.dumps({"file": path.name, **score_file(path)}))


if __name__ == "__main__":
    main()
