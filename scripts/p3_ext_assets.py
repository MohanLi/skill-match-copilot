"""Stage the three Drive downloads and the pinned public assets. Existing files are verified in place."""
import hashlib
import io
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import requests

from src.utils.config import ROOT


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(stream, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        target = hashlib.file_digest(stream, "sha256").hexdigest()
        if (expected and target != expected) or sha(path) != target:
            raise ValueError(f"Existing file differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            shutil.copyfileobj(stream, f, 1 << 20)
        if expected and sha(tmp) != expected:
            raise ValueError(f"Download checksum mismatch: {path}")
        # Link exclusively so that another preparation process cannot overwrite this file.
        os.link(tmp, path)
    finally:
        tmp.unlink()


def fetch(url, path, expected=None):
    if path.exists() and expected and sha(path) == expected:
        return
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        response.raw.decode_content = True
        stage(response.raw, path, expected)


def checkpoints():
    for prefix, variant, columns in [("e10_skill_seed42-", "NEW", ["skill"]),
                                     ("e10_knowledge_seed42-", "NEW", ["knowledge"]),
                                     ("repro_e4-", "OLD", ["skill", "knowledge"])]:
        matches = list((Path.home()/"Downloads").glob(prefix+"*.zip"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {prefix} archive, found {len(matches)}")
        with zipfile.ZipFile(matches[0]) as z:
            if z.testzip() is not None:
                raise ValueError(f"Damaged {prefix} archive")
            for col in columns:
                folder = f"e10_{col}_seed42" if variant == "NEW" else f"repro_e4/{col}_seed42"
                for n in ["model.safetensors", "config.json", "tokenizer_config.json", "tokenizer.json", "train_summary.json"]:
                    expected = None
                    if n == "model.safetensors" and variant == "NEW":
                        sidecar = ROOT/f"results/p1/test_logits/e10_{col}_seed42_test_logits.json"
                        expected = json.loads(sidecar.read_bytes())["checkpoint_model_sha256"]
                    with z.open(f"{folder}/{n}") as stream:
                        stage(stream, ROOT/"models/p3_ext"/variant/col/n, expected)


def public_assets():
    for dataset, rev, checksum in [
        ("job-descriptions", "b56a6054c10f1266a141e37c8df66c79ff2863af", "71dddaf0d9660f34ddf946953b67f54f1e7d60e22dcf9a4b8139b6378b18aab9"),
        ("candidate-profiles", "86255174c6c378a2b52cd7e81d79002c64d899a6", "a7b1378e0b231507c377659bf2c80fa4ba60c4e31e1107b13425d103879ecc3b")]:
        repo = f"lang-uk/recruitment-dataset-{dataset}-english"
        n = "data/train-00000-of-00001.parquet"
        fetch(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{n}",
              ROOT/"data/raw/hf"/repo.replace("/", "__")/n, checksum)
    for repo, rev in [("TechWolf/ConTeXT-Skill-Extraction-base", "039a63443fa9b82b1f97d138de11646ec966016f"),
                      ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")]:
        listing = requests.get(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true", timeout=60)
        listing.raise_for_status()
        for item in listing.json():
            n = item["path"]
            if n in {"1_Pooling/config.json", "config.json", "config_sentence_transformers.json", "model.safetensors",
                     "modules.json", "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
                     "tokenizer_config.json", "vocab.txt"}:
                fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{n}", ROOT/"models/p3_ext/assets"/repo.split("/")[1]/n,
                      item.get("lfs", {}).get("oid"))
    path = ROOT/"data/raw/esco/1.1.0/en/skills_en.csv"
    checksum = "236279d2941cf00521be8b3f31469ec5d1c9775b21314e54698ccb505a90bbe4"
    if not path.exists() or sha(path) != checksum:
        response = requests.get("https://ec.europa.eu/esco/download/ESCO%20dataset%20-%20v1.1.0%20-%20classification%20-%20en%20-%20csv.zip", timeout=120)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            [member] = [n for n in z.namelist() if n.split("/")[-1] == "skills_en.csv"]
            with z.open(member) as stream:
                stage(stream, path, checksum)


if __name__ == "__main__":
    checkpoints()
    public_assets()
