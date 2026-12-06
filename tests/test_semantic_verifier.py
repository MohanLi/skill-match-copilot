import json
from types import SimpleNamespace

import pytest

from scripts.p3_verifier_dev import choose
from src.p3_agent.ext_budget import CalibrationStop, Ledger
from src.p3_agent.semantic_verifier import Judgment, filter_ranking, judge


def claim(skill):
    return {"skill": skill, "resume_quote": "CV " + skill, "job_quote": "JD " + skill}


class Fake:
    def __init__(self, rows, stop="end_turn"):
        self.rows, self.stop, self.calls = rows, stop, 0

    def complete(self, prompt, model, items, max_tokens):
        assert model == "agent"
        assert all(set(r) == {"id", "skill", "resume_quote", "job_quote"} for r in json.loads(items))
        self.calls += 1
        return SimpleNamespace(text=json.dumps({"items": self.rows}), stop_reason=self.stop)


def row(i, cv="yes", job="yes"):
    return {"id": i, "cv": cv, "job": job, "reason": "Both sides checked."}


def test_filter_one_batch_preserves_ranking_and_missing():
    ranking = [{"job_id": "j1", "matched_skills": [claim("one"), claim("two")], "missing_skills": ["unchanged"]},
               {"job_id": "j2", "matched_skills": [claim("three")], "score": 45}]
    client = Fake([row(2, job="no"), row(1, cv="no"), row(0)])
    filtered, _ = filter_ranking(ranking, client)
    assert client.calls == 1 and [e["job_id"] for e in filtered] == ["j1", "j2"]
    assert filtered[0]["matched_skills"] == [claim("one")] and not filtered[1]["matched_skills"]
    assert filtered[0]["missing_skills"] == ["unchanged"] and filtered[1]["score"] == 45
    assert len(ranking[0]["matched_skills"]) == 2
    assert judge([], client) == ([], None) and client.calls == 1


@pytest.mark.parametrize("rows", [[], [row(1)], [row(True)], [row(0, job="maybe")], [row(0), row(0)],
                                  [dict(row(0), reason=" ")]])
def test_reject_invalid_semantic_batch(rows):
    with pytest.raises(ValueError):
        judge([claim("x")], Fake(rows))


def test_truncated_and_same_length_repeated_ids_fail():
    with pytest.raises(ValueError):
        judge([claim("x")], Fake([row(0)], "max_tokens"))
    with pytest.raises(ValueError):
        judge([claim("x"),claim("y")], Fake([row(0),row(0)]))


@pytest.mark.parametrize("wrapper", ["bare", "fence"])
def test_lossless_transport_wrappers(wrapper):
    body = json.dumps([row(0)])
    if wrapper == "fence":
        body = "```json\n" + json.dumps({"items": [row(0)]}) + "\n```"
    client = SimpleNamespace(complete=lambda *a, **kw: SimpleNamespace(text=body, stop_reason="end_turn"))
    assert judge([claim("x")], client)[0] == [Judgment("yes", "yes", "Both sides checked.")]


def test_development_allowlist_rejects_modified_payload(tmp_path, monkeypatch):
    from scripts import p3_verifier_dev as dev

    monkeypatch.setattr(dev, "PRIVATE", tmp_path)
    monkeypatch.setattr(dev, "OUT", tmp_path)
    (tmp_path / "sampling.json").write_text('{"frame":{"dev_sha256":"incorrect"}}')
    (tmp_path / "development.json").write_text("{}")
    with pytest.raises(ValueError, match="differ from the freeze"):
        dev.allowed_data()


def test_rules_and_predeclared_proxy_selection():
    yes, partial = Judgment("yes","partial","ok"), Judgment("partial","yes","incomplete")
    assert yes.kept("strict") and partial.kept("lenient") and not partial.kept("strict")
    # These Chinese fixture values intentionally match the frozen development labels.
    proxy = {"reference":"是","population":True}
    other = {"reference":"否","population":False}
    assert choose([(proxy,yes),(other,partial)])[1] == "strict"
    assert choose([(proxy,partial),(proxy,yes)])[1] == "lenient"


def test_experiment_specific_caps(tmp_path):
    ledger = Ledger(tmp_path/"verifier.sqlite",phase_one=1500000,total=5000000)
    ledger.reserve("dev","model",1500000,stage=1)
    with pytest.raises(CalibrationStop):
        ledger.reserve("dev","model",1,stage=1)
    ledger.reserve("later","model",3500000,stage=2)
    with pytest.raises(CalibrationStop):
        ledger.reserve("later","model",1,stage=2)
