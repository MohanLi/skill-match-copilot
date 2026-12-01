import argparse
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from seqeval.metrics import f1_score
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from scripts.p1_dev_report import describe, report
from src.p1_extract import decode_eval, train_tagger
from src.p1_extract.decoding import decode_logits, illegal_positions
from src.p1_extract.predict import Tagger

LABELS = ["O", "B-SKILL", "I-SKILL", "B-KNOW", "I-KNOW"]


@pytest.fixture
def tagger():
    vocab = {w: i for i, w in enumerate(["[UNK]", "[CLS]", "[SEP]", "[PAD]", "x", "##x"])}
    backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    t = Tagger.__new__(Tagger)
    t.tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    t.id2label = dict(enumerate(LABELS[:3]))
    t.device = "cpu"

    def model(input_ids, **kwargs):
        scores = torch.zeros((*input_ids.shape, 3))
        scores[:, :, 2] = 1  # every genuinely scored word has a non-O maximum
        return SimpleNamespace(logits=scores)

    t.model = model
    return t


def test_original_default_prediction_bytes(tagger):
    # Frozen first-subtoken/truncation output including the old uncovered O tail.
    words = [[], ["x", "xx"], ["xx"] * 70, ["x"] * 140]
    expected = [[], ["B-SKILL", "I-SKILL"], ["B-SKILL"] + ["I-SKILL"] * 62 + ["O"] * 7,
                ["B-SKILL"] + ["I-SKILL"] * 139]

    def serialized(tags):
        return "".join(json.dumps({"tokens": w, "pred": t}) + "\n" for w, t in zip(words, tags)).encode()

    assert serialized(tagger.tag_batch(words)) == serialized(expected)


def test_subtoken_covers_truncated_oversized_and_tokenless_words(tagger):
    words = [[], ["xx"] * 70, ["x", "x" * 20, "", "x", "xx"]]
    scores = tagger.word_logits(words, max_length=6, windowing="subtoken")
    assert [len(s) for s in scores] == list(map(len, words))
    assert all(np.isfinite(s).all() for s in scores)
    for row in tagger.tag_batch(words, max_length=6, windowing="subtoken", decoder="viterbi"):
        assert "O" not in row
        assert not illegal_positions(row)


def test_default_matches_frozen_window_and_tie_behavior(tagger):
    def context_emissions(input_ids, **kwargs):
        ids = (input_ids + torch.arange(input_ids.shape[1])) % 3
        return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, 3).float())

    tagger.model = context_emissions
    sentences = [[], ["xx", "x"] * 35, ["x", "xx", "x"] * 70, ["x", "xx", "xx", "x", "xx", "x"]]
    wire = b"".join((json.dumps({"tokens": w, "pred": t}) + "\n").encode()
                    for w, t in zip(sentences, tagger.tag_batch(sentences)))
    # Collected from the unmodified Tagger at 86a75ac with the same model/tokenizer.
    assert hashlib.sha256(wire).hexdigest() == "8a86aa51aaf3498fed9e3fcf98346e9f4ac5d050421a53443f5bef7dfc12194e"


@pytest.mark.parametrize("size", [1, 2, 3, 7])
def test_viterbi_is_legal_and_preserves_legal_argmax(size):
    rng = np.random.default_rng(701 + size)
    for _ in range(80):
        scores = rng.integers(-2, 3, size=(size, len(LABELS))).astype(float)
        raw = [LABELS[i] for i in scores.argmax(axis=1)]
        result = decode_logits(scores, LABELS, "viterbi")
        assert not illegal_positions(result)
        if not illegal_positions(raw):
            assert result == raw
        if size <= 3:
            best = max(sum(scores[t, j] for t, j in enumerate(ids))
                       for ids in itertools.product(range(len(LABELS)), repeat=size)
                       if not illegal_positions([LABELS[i] for i in ids]))
            assert sum(scores[t, LABELS.index(tag)] for t, tag in enumerate(result)) == best


def test_type_change_and_locked_outside():
    assert illegal_positions(["I-KNOW", "O", "I-KNOW", "B-SKILL", "I-KNOW"]) == [0, 2, 4]
    scores = np.array([[0, 2, 1], [0, -np.inf, -np.inf], [0, -1, 3]])
    assert decode_logits(scores, LABELS[:3], "viterbi") == ["B-SKILL", "O", "O"]
    assert decode_logits(scores, LABELS[:3], "argmax_repair") == ["B-SKILL", "O", "B-SKILL"]
    assert decode_logits(np.empty((0, 3)), LABELS[:3], "viterbi") == []


def test_dev_guard_preflights_all_paths():
    with pytest.raises(ValueError, match="Expected a dev file"):
        report([Path("e10_skill_seed42_dev.jsonl"), Path("hidden_test_copy_skill_seed43_dev.jsonl")])


def test_prediction_split_loading(monkeypatch):
    reads = []
    monkeypatch.setattr(train_tagger, "records_with_labels", lambda split, col: reads.append(split) or ["other"])
    dev = ["dev"]
    assert list(train_tagger.prediction_rows(train_tagger.prediction_splits("dev"), "skill", dev, 0)) == [("dev", dev)]
    assert reads == []
    assert list(train_tagger.prediction_rows(train_tagger.prediction_splits("dev,test"), "skill", dev, 0))[-1] == ("test", ["other"])
    assert reads == ["test"]  # loader was replaced; no data files opened
    with pytest.raises(argparse.ArgumentTypeError):
        train_tagger.prediction_splits("dev,train")


def test_errors_and_source_reporting(tmp_path):
    source = [{"sid": "dev-0", "tokens": ["a", "b", "c", "d", "e"], "source": "house",
               "gold": ["B-X", "I-X", "O", "O", "B-X"], "pred": ["O", "B-X", "O", "B-X", "O"]}]
    m = describe(source)
    assert m["errors"] == {"boundary_fp": 1, "spurious_fp": 1, "boundary_fn": 1, "missed_fn": 1}
    assert m["errors_by_span_length"]["2-3"]["boundary_fn"] == 1
    assert m["F1"] == f1_score([source[0]["gold"]], [source[0]["pred"]])
    path = tmp_path / "x_skill_seed42_dev.jsonl"
    path.write_text(json.dumps(source[0]))
    group = report([path])["x|skill"]
    assert group["metrics"]["F1"]["sample_std"] is None
    assert set(group["by_source"]) == {"house"}
    del source[0]["source"]
    path.write_text(json.dumps(source[0]))
    assert "source_note" in report([path])["x|skill"]["runs"][42]


def test_checkpoint_dev_cli(tmp_path, monkeypatch, capsys, tagger):
    path = tmp_path / "e10_skill_seed42_dev.jsonl"
    path.write_text(json.dumps({"sid": "dev-0", "source": "tech", "tokens": ["x", "x"],
                                "gold": ["B-SKILL", "I-SKILL"], "pred": ["B-SKILL", "I-SKILL"]}))
    monkeypatch.setattr("src.p1_extract.predict.Tagger", lambda _: tagger)
    monkeypatch.setattr("sys.argv", ["decode_eval", "--checkpoint", str(tmp_path), "--compare-to", str(path),
                                     "--windowing", "legacy", "subtoken", "--decoder", "argmax_repair", "viterbi"])
    assert decode_eval.main() == 0
    results = json.loads(capsys.readouterr().out)["runs"]
    assert [r["windowing"] for r in results] == ["legacy", "subtoken"]
    assert all(r["decoders"]["argmax_repair"]["metrics"]["F1"] == 1 for r in results)

    preds = tmp_path / "results/p1/preds"
    preds.mkdir(parents=True)
    (preds / "tagger_skill_seed42_dev.jsonl").write_bytes(path.read_bytes())
    monkeypatch.setattr(decode_eval, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["decode_eval", "--checkpoint", str(tmp_path / "e10_skill_seed42")])
    assert decode_eval.main() == 0
    run = json.loads(capsys.readouterr().out)["runs"][0]
    assert run["seed"] == 42 and run["decoders"]["argmax_repair"]["changed_from_reference"] == 0


def test_logits_are_bound_to_the_dev_sentence_ids(tmp_path, monkeypatch):
    stem = "e10_skill_seed42_dev"
    preds = tmp_path / "results/p1/preds"
    preds.mkdir(parents=True)
    ref = preds / (stem + ".jsonl")
    ref.write_text(json.dumps({"sid": "dev-0", "tokens": ["x"], "gold": ["O"], "pred": ["O"]}))
    npz = tmp_path / (stem + "_logits.npz")
    np.savez(npz, logits=np.zeros((1, 3), np.float32), sent_offsets=np.array([0, 1], np.int64),
             covered=np.array([True]))
    meta = dict(tag="e10", column="skill", seed=42, split="dev", id2label=LABELS[:3], compared_to=ref.name,
                file=npz.name, sids=["dev-1"], n_sentences=1, n_words=1, uncovered_words=0)
    npz.with_suffix(".json").write_text(json.dumps(meta))
    monkeypatch.setattr(decode_eval, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Misaligned"):
        decode_eval.load_export(npz)
    monkeypatch.setattr("sys.argv", ["decode_eval", "--logits", str(npz), "--windowing", "subtoken"])
    with pytest.raises(SystemExit):
        decode_eval.main()
