"""Run A or B of the frozen seed-42 train-only pilot on a Colab T4.

python -m scripts.p1_pilot --system A --seed 42 --output /content/pilot_results --work /content/pilot_models
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.p1_extract.pilot_data import COLUMNS, MANIFEST, install_guard, load_train, read_manifest, select_rows


def record(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_a(work, split):
    from huggingface_hub import snapshot_download
    from src.p1_extract.predict import Tagger

    base = snapshot_download("jjzha/jobbert-base-cased", revision="eee1c8da6200fbaf2e2dcba53d54f6363f7a16dd",
                             allow_patterns=["config.json", "model.safetensors", "vocab.txt",
                                             "tokenizer_config.json", "special_tokens_map.json"])
    summaries = {}
    for c in COLUMNS:
        dest = work / c
        command = [sys.executable, "-u", "-m", "src.p1_extract.train_tagger", "--column", c, "--seed", "42",
                   "--base-model", base, "--epochs", "10", "--lr", "3e-5", "--batch-size", "16", "--max-length",
                   "128", "--pilot-split", str(split), "--out", str(dest), "--tag", "pilot_a", "--pred-splits", ""]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
            if proc.wait():
                raise RuntimeError(f"A/{c} training failed with exit code {proc.returncode}")
        info = json.loads((dest / "train_summary.json").read_bytes())
        summaries[c] = dict(es_history=info["dev_history"], best_epoch=info["best_epoch"],
                            train_time_s=info["train_time_s"], peak_cuda_bytes=info["peak_cuda_bytes"],
                            parameters=info["parameters"])
    taggers = {c: Tagger(str(work / c), "cuda") for c in COLUMNS}
    def predict(words):
        return {c: tagger.tag_batch(words, max_length=128, batch_size=16, windowing="legacy", decoder="viterbi")
                for c, tagger in taggers.items()}
    def cpu():
        for tagger in taggers.values():
            tagger.device = "cpu"
            tagger.model.cpu()
    return predict, cpu, dict(training=summaries, recovery_triggered=False,
                              parameters=sum(x["parameters"] for x in summaries.values()),
                              peak_cuda_training_bytes=max(x["peak_cuda_bytes"] for x in summaries.values()))


def run_b(work):
    import torch
    from src.p1_extract.pilot_deberta import Divergence, fit_model, predict
    corpus, manifest = load_train(), read_manifest()
    fit, es = [select_rows(corpus, manifest, role) for role in ("fit", "es")]
    attempts = []
    for recovery in (False, True):
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            model, tok, summary = fit_model(fit, es, work/("recovery.pt" if recovery else "initial.pt"), recovery)
        except Divergence as exc:
            if recovery:
                raise
            attempts.append(dict(reason=str(exc), seconds=time.monotonic()-started,
                                 peak_cuda_bytes=torch.cuda.max_memory_allocated()))
            print("Numerical fallback:", attempts[-1], flush=True)
        else:
            attempts.append(dict(seconds=summary["train_time_s"], peak_cuda_bytes=summary["peak_cuda_bytes"]))
            return (lambda words: predict(model, tok, words)), model.cpu, dict(
                training=summary, recovery_triggered=recovery, attempts=attempts, parameters=summary["parameters"],
                peak_cuda_training_bytes=max(a["peak_cuda_bytes"] for a in attempts))
        gc.collect()
        torch.cuda.empty_cache()


def write_val(output, rows, tags, manifest):
    from src.data.skillspan import record_labels
    from src.p1_extract.pilot_deberta import scores
    results = {}
    excluded = set(manifest["val_duplicate_fit_sids"])
    groups = {"all": rows, "without_fit_duplicates": [r for r in rows if r["sid"] not in excluded],
              **{s: [r for r in rows if r["source"] == s] for s in ("house", "tech")}}
    for c in COLUMNS:
        by_id = {}
        with (output / f"{c}_val.jsonl").open("x", encoding="utf-8", newline="\n") as out:
            for row, pred in zip(rows, tags[c], strict=True):
                gold = record_labels(row,c)
                if len(pred) != len(gold):
                    raise ValueError(f"Unaligned prediction at {row['sid']}")
                by_id[row["sid"]] = (gold,pred)
                out.write(json.dumps(dict(sid=row["sid"], source=row["source"], tokens=row["tokens"],
                                          gold=gold, pred=pred))+"\n")
        results[c] = {}
        for key, subset in groups.items():
            gold, pred = zip(*(by_id[r["sid"]] for r in subset))
            results[c][key] = {"n":len(subset), **scores(list(gold),list(pred))}
    return results


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def isatty(self):
        # The log is plain text even when the terminal is interactive.
        return False

    def __getattr__(self, name):
        return getattr(self.terminal, name)

    def write(self, text):
        self.log.write(text)
        return self.terminal.write(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


def main():
    install_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("A","B"), required=True)
    parser.add_argument("--seed", type=int, choices=(42,), required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from src.utils.config import git_commit
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        parser.error("This pilot requires a Colab T4")
    manifest = read_manifest()
    work, output = args.work.resolve()/args.system, args.output.resolve()/args.system
    if work == output or work.is_relative_to(output) or output.is_relative_to(work):
        parser.error("Keep checkpoints outside the returned results directory")
    if work.exists() or output.exists():
        parser.error("Existing pilot run directory. Refusing to overwrite or rerun")
    work.mkdir(parents=True)
    output.mkdir(parents=True)
    with (output/"run.log").open("x", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
        start=utc()
        env=dict(python=platform.python_version(), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                 cpu=platform.processor() or platform.machine(),
                 versions={p:importlib.metadata.version(p) for p in ("torch","transformers","seqeval","numpy","tokenizers")})
        print(start, env, flush=True)
        predict, move_cpu, info = run_a(work, MANIFEST) if args.system=="A" else run_b(work)
        rows=select_rows(load_train(), manifest,"val")
        metrics=write_val(output, rows, predict([r["tokens"] for r in rows]), manifest)
        move_cpu()
        torch.set_num_threads(2)
        by_id={r["sid"]:r["tokens"] for r in rows}
        sample=[by_id[sid] for sid in manifest["cpu_sids"]]
        predict(sample[:16])
        times=[]
        for _ in range(3):
            t0=time.perf_counter()
            predict(sample)
            times.append(time.perf_counter()-t0)
        info.update(system=args.system, seed=42, start_utc=start, finish_utc=utc(), git_commit=git_commit(),
                    source_commit=os.environ.get("SMC_PILOT_SOURCE_COMMIT") or git_commit(),
                    environment=env, val=metrics, full_secondary=None,
                    cpu=dict(threads=torch.get_num_threads(),batch_size=16,n=len(sample),seconds=times,
                             median_seconds=statistics.median(times)))
        record(output/"summary.json",info)
        print("Completed",args.system,info["finish_utc"],metrics,flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
