"""Check the four downstream checkpoints on CPU against seed-42 dev predictions."""
import hashlib
import json

import torch

from src.p1_extract.decode_eval import load_export
from src.p1_extract.decoding import decode_logits
from src.p1_extract.predict import Tagger
from src.utils.config import ROOT


def main():
    records = []
    for variant, tag, decoder in [("OLD", "repro_e4", "argmax_repair"), ("NEW", "e10", "viterbi")]:
        for col in ("skill", "knowledge"):
            model = ROOT / "models/p3_ext" / variant / col
            with (model / "model.safetensors").open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            name = f"{tag}_{col}_seed42_dev"
            rows, labels, logits, _, _ = load_export(ROOT / f"results/p1/dev_logits/{name}_logits.npz")
            reference = [r["pred"] for r in rows]
            if variant == "NEW":
                sidecar = ROOT / f"results/p1/test_logits/e10_{col}_seed42_test_logits.json"
                if json.loads(sidecar.read_bytes())["checkpoint_model_sha256"] != sha:
                    raise ValueError(f"Unexpected checkpoint for {col}")
                if [decode_logits(x, labels, "argmax_repair") for x in logits] != reference:
                    raise ValueError(f"Committed dev logits differ from {name}")
                reference = [decode_logits(x, labels, decoder) for x in logits]
            tagger = Tagger(str(model), device="cpu")
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            preds = tagger.tag_batch([r["tokens"] for r in rows], windowing="legacy", decoder=decoder)
            mismatches = [r["sid"] for r, actual, expected in zip(rows, preds, reference, strict=True)
                          if actual != expected]
            record = dict(variant=variant, column=col, sha256=sha, sentences=len(rows),
                          differing_sentences=len(mismatches), differing_sids=mismatches)
            records.append(record)
            print(variant, col, len(rows), len(mismatches), flush=True)
    output = ROOT / "results/p3_ext/dev_replay.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
