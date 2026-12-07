"""Release check: replay part of the saved Problem 3 evaluation from the LLM cache and compare the rankings.

  python scripts/check_eval_replay.py              # 4 CVs x (single_verified, single, multi) = 12 replays, no API calls

Every LLM client runs cache-only (a call that is not in .cache/llm raises instead of reaching the API), so the check
costs nothing. A replay that returns a different ranking means a code change altered a prompt, a tool output or the
agent flow of the evaluated path — the numbers in REPORT.md would no longer be the numbers of this code.
Needs what the evaluation needed: models/, chroma/, data/processed/p3_pairs_texts.parquet and .cache/llm."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NEEDED = ("data/processed/p3_pairs_texts.parquet", "data/labels/final.csv", "results/p3/per_cv_agent.csv", ".cache/llm", "chroma", "models")


def cache_only(client, misses: list[str]) -> None:
    """Make a client refuse live calls and record every call that was not in the cache."""
    client.dry_run = True
    chat = client.chat

    def chat_from_cache(*args, **kwargs):
        try:
            return chat(*args, **kwargs)
        except RuntimeError as error:
            if "dry_run" in str(error):
                misses.append(str(error))
            raise

    client.chat = chat_from_cache


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cvs", type=int, default=4, help="number of evaluation CVs to replay per approach")
    ap.add_argument("--approaches", nargs="+", default=["single_verified", "single", "multi"])
    args = ap.parse_args()
    missing = [rel for rel in NEEDED if not (ROOT / rel).exists()]
    if missing:
        print("Cannot replay here — missing: " + ", ".join(missing))
        return 2

    import pandas as pd

    from src.p3_agent.evaluate import make_approach
    from src.p3_agent.tools import ToolBox

    final = pd.read_csv(ROOT / "data/labels/final.csv", encoding="utf-8")
    texts = pd.read_parquet(ROOT / "data/processed/p3_pairs_texts.parquet")
    cv_text = texts.drop_duplicates("cv_id").set_index("cv_id")["cv_text"].to_dict()
    pools = {cv: g.sort_values("pool_position") for cv, g in final.groupby("cv_id")}
    saved = pd.read_csv(ROOT / "results/p3/per_cv_agent.csv", encoding="utf-8")
    shared = ToolBox("djinni_jobs")
    _ = shared.extractor, shared.normalizer            # load the models once; every replay reuses them

    same = changed = skipped = 0
    for key in args.approaches:
        for cv in sorted(pools)[: args.cvs]:
            pool_ids = pools[cv]["job_id"].tolist()
            tb = ToolBox("djinni_jobs", pool_ids=pool_ids, extractor=shared.extractor, normalizer=shared.normalizer)
            approach = make_approach(key, tb, "agent")
            misses: list[str] = []
            for part in (approach, getattr(approach, "inner", None), getattr(approach, "host", None)):
                if part is not None and hasattr(part, "client"):
                    cache_only(part.client, misses)
            run = approach.run(cv_text[cv])
            ranked = [e["job_id"] for e in run.ranking if e["job_id"] in pool_ids]
            row = saved[(saved["approach"] == key) & (saved["cv_id"] == cv)]
            before = str(row["ranked_order"].iloc[0]).split("|")[: len(ranked)] if len(row) else None
            if misses:
                skipped += 1
                verdict = f"not replayable here ({len(misses)} LLM call(s) not in the local cache)"
            elif ranked and before == ranked and not run.error:
                same += 1
                verdict = "same ranking as the saved evaluation"
            else:
                changed += 1
                verdict = "RANKING CHANGED" + (f" ({run.error})" if run.error else "")
            print(f"{key:16s} {str(cv):16s} {verdict}", flush=True)
    total = same + changed + skipped
    print(f"\n{same} of {total} replays came entirely from the cache and reproduce the saved rankings"
          + (f"; {skipped} could not be replayed from this machine's cache" if skipped else "")
          + (f"; {changed} CHANGED" if changed else ""))
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
