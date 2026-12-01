import hashlib
import io
import json
import sys
from pathlib import Path

import pytest
import torch

from scripts import p1_pilot
from src.p1_extract import pilot_data, pilot_deberta


def test_b_loads_half_checkpoint_as_fp32(tmp_path):
    from safetensors import safe_open
    from transformers import DebertaV2Config, DebertaV2Model

    config = DebertaV2Config(vocab_size=16, hidden_size=8, intermediate_size=16,
                             num_attention_heads=2, num_hidden_layers=1)
    source = DebertaV2Model(config).half()
    source.save_pretrained(tmp_path)
    with safe_open(tmp_path / "model.safetensors", framework="pt") as stored:
        assert stored.get_slice("embeddings.word_embeddings.weight").get_dtype() == "F16"
    loaded = pilot_deberta.load_fp32_tagger(tmp_path, revision=None)
    assert all(p.dtype == torch.float32 for p in loaded.parameters())
    for name, expected in source.named_parameters():
        torch.testing.assert_close(loaded.encoder.get_parameter(name), expected.float(), rtol=0, atol=0)
    path = tmp_path / "best.pt"
    torch.save(loaded.state_dict(), path)
    loaded.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    assert all(p.dtype == torch.float32 for p in loaded.parameters())


def test_b_detects_unexpected_half_parameter(monkeypatch):
    from types import SimpleNamespace

    encoder = torch.nn.Linear(2, 2).half()
    encoder.config = SimpleNamespace(hidden_size=2)
    monkeypatch.setattr(pilot_deberta.AutoModel, "from_pretrained", lambda *a, **kw: encoder)
    with pytest.raises(TypeError, match=r"encoder.weight.*float16"):
        pilot_deberta.load_fp32_tagger("fixture", None)


def test_smoke_rejects_nonfit_sid_before_opening_data(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot_data, "DATA", tmp_path / "never_open")
    with pytest.raises(ValueError, match="fit sids only"):
        pilot_data.load_smoke_fit({"sids": {"fit": [f"train-{i}" for i in range(95)]}})


def test_smoke_cli_only_reads_fit_prefix_and_exercises_both_paths(monkeypatch, tmp_path):
    rows = [dict(tokens=[str(i)], source="tech", tags_skill=["B"], tags_knowledge=["B"])
            for i in range(96)]
    prefix = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    sids = [f"train-{i}" for i in range(96)]
    # The rest of the train file stands for es/val. Even reading their raw bytes must fail.
    class PrefixStream(io.BytesIO):
        def read(self, size=-1):
            assert self.tell() == 0 and size == len(prefix)
            return super().read(size)

    data = tmp_path / "train.json"
    original_open = Path.open
    def checked_open(path, *args, **kwargs):
        if path == data:
            return PrefixStream(prefix + b"unreadable held-out sentences")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    monkeypatch.setattr(pilot_data, "DATA", data)
    monkeypatch.setattr(pilot_data, "SMOKE_BYTES", len(prefix))
    monkeypatch.setattr(pilot_data, "SMOKE_SHA", hashlib.sha256(prefix).hexdigest())
    monkeypatch.setattr(p1_pilot, "read_manifest", lambda: {"sids": {"fit": sids}})
    monkeypatch.setattr(p1_pilot, "load_train", lambda: pytest.fail("smoke opened the full corpus"))
    monkeypatch.setattr(p1_pilot, "install_guard", lambda: None)  # audit hooks are process-global
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture T4")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    attempts = []
    predictions = []

    def fit(fit_rows, check_rows, checkpoint, recovery):
        assert [r["sid"] for r in fit_rows] == [sid for i, sid in enumerate(sids) if i % 3 != 2]
        assert [r["sid"] for r in check_rows] == sids[2::3]
        attempts.append((checkpoint.name, recovery))
        return torch.nn.Identity(), None, dict(optimizer_steps=2, train_time_s=1, peak_cuda_bytes=0, parameters=0)

    def predict(model, tok, words):
        predictions.append(len(words))
        assert all(int(w[0]) in range(2, 96, 3) for w in words)
        return {c: [["O"] for w in words] for c in pilot_data.COLUMNS}

    monkeypatch.setattr(pilot_deberta, "fit_model", fit)
    monkeypatch.setattr(pilot_deberta, "predict", predict)
    out = tmp_path / "outputs"
    monkeypatch.setattr(sys, "argv", ["pilot", "--smoke", "B", "--seed", "42",
                                    "--work", str(tmp_path / "weights"), "--output", str(out)])
    assert p1_pilot.main() == 0
    assert attempts == [("smoke_initial.pt", False), ("smoke_recovery.pt", True)]
    assert predictions == [1, 32, 16, 32, 32, 32]
    assert not (out / "B").exists()
    smoke = out / "smoke_B"
    assert {p.name for p in smoke.iterdir()} == {
        "smoke_summary.json", "smoke_run.log", "smoke_skill_fit.jsonl", "smoke_knowledge_fit.jsonl"}
    summary = json.loads((smoke / "smoke_summary.json").read_bytes())
    assert summary["recovery_triggered"] and summary["mode"] == "smoke" and "val" not in summary
    for c in pilot_data.COLUMNS:
        records = [json.loads(line) for line in (smoke / f"smoke_{c}_fit.jsonl").read_bytes().splitlines()]
        assert [r["sid"] for r in records] == sids[2::3] and all(r["mode"] == "smoke_fit" for r in records)
