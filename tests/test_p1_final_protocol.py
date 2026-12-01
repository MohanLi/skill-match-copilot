import sys

import numpy as np
import pytest

from src.p1_extract import decode_eval, final_test


@pytest.mark.parametrize("options", [
    ["--final-test", "--decoder", "viterbi"], ["--final-test", "--logits", "arbitrary"],
    ["--final-test", "--compare-to", "arbitrary"], ["--final-t"],
])
def test_final_mode_rejects_overrides(monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["decode_eval", *options])
    with pytest.raises(SystemExit) as err:
        decode_eval.main()
    assert err.value.code == 2


def test_existing_scores_block_before_read_or_decode(monkeypatch, tmp_path):
    monkeypatch.setattr(final_test, "ROOT", tmp_path)
    folder = tmp_path / "results/p1/final"
    folder.mkdir(parents=True)
    (folder / "final_test_scores.json").touch()
    with pytest.raises(FileExistsError):
        final_test.run_final()


def test_score_saved_predictions_and_describe_missing_words(tmp_path):
    labels = ["O", "B-SKILL", "I-SKILL"]
    rows = [{"source": src, "sid": src, "tokens": ["a", "b"], "gold": labels[1:], "pred": ["O", "O"]}
            for src in ("tech", "house")]
    scores = np.array([[0, 2, 1], [0, 1, 2], [0, 2, 1], [0, -np.inf, -np.inf]])
    inputs = rows, scores, np.array([0, 2, 4]), np.array([True, True, True, False]), labels
    output = tmp_path / "example.jsonl"
    result = final_test.save_run(inputs, output)
    assert result["metrics"] == {"P": 0.5, "R": 0.5, "F1": 0.5}
    assert result["seqeval"] == {"sentences": 2, **result["metrics"]}
    assert result["by_source"]["tech"]["F1"] == 1
    assert result["by_source"]["house"]["F1"] == 0
    assert result["uncovered_words"] == result["uncovered_gold_words"] == result["gold_spans_touching_uncovered"] == 1
    with pytest.raises(FileExistsError):
        final_test.save_run(inputs, output)


def test_paired_statistics_ignore_ties_only_for_sign():
    stats = final_test.paired_stats([0.2, 0.1, 0.4, 0.5, 0.3], [0.1] * 5)
    assert (stats["positive"], stats["negative"], stats["ties"], stats["df"]) == (4, 0, 1, 4)
    assert stats["exact_sign_p"] == 0.125
    assert stats["paired_t_p"] == pytest.approx(0.047420656)
    assert stats["ci95"] == pytest.approx([0.00367568, 0.39632432], abs=1e-8)
