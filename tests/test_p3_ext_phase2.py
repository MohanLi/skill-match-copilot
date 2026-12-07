from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from src.p3_agent.ext_budget import CalibrationStop, ExperimentClient, Ledger


def test_repeat_subset_keeps_scores_attached_to_unsorted_cv_ids():
    import pandas as pd

    from scripts.p3_ext_analysis import paired_scores

    old = pd.DataFrame({"cohort": ["original", "new", "original"], "ndcg": [.1, .2, .3]}, index=["z", "a", "m"])
    new = old.iloc[::-1]
    repeat = pd.DataFrame({"ndcg": [.7, .8]}, index=["m", "z"])
    scores = paired_scores(old, new, repeat)
    assert scores.index.tolist() == ["z", "a", "m"]
    assert scores.loc["z", "repeat_old_ndcg"] == .8
    assert pd.isna(scores.loc["a", "repeat_old_ndcg"])
    assert scores.loc["m", "new_ndcg"] == .3


def test_distinguishes_billing_quota_from_temporary_rate_limits():
    from src.p3_agent.ext_budget import safe_error

    class ProviderError(Exception):
        status_code = 429

    assert safe_error(ProviderError("You have exceeded your current quota")).startswith("billing/quota")
    assert safe_error(ProviderError("Monthly spending limit reached")).startswith("billing/quota")
    assert safe_error(ProviderError("Per minute request quota exceeded")) == "ProviderError (HTTP 429)"


def test_atomic_reservations_include_other_workers_and_phase_one(tmp_path, monkeypatch):
    from src.p3_agent import ext_budget

    path = tmp_path / "db"
    monkeypatch.setattr(ext_budget, "TOTAL", 100)
    db = Ledger(path)
    db.reserve("calibration", "opus", 10)
    db.db.close()

    def reserve(i):
        worker = Ledger(path)
        try:
            worker.reserve("test", "opus", 30, 2, str(i))
            return True
        except CalibrationStop:
            return False
        finally:
            worker.db.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve, range(4))) == 3


def test_replay_after_paid_response_before_logical_cache(tmp_path, monkeypatch):
    from anthropic.types import Message

    from src.p3_agent import ext_budget
    from src.utils import llm

    monkeypatch.setattr(ext_budget, "PRIVATE", tmp_path)
    monkeypatch.setattr(llm, "load_env", lambda: None)
    seen = []

    def create(**args):
        seen.append(args)
        return Message.model_validate(
            {
                "id": "fixture",
                "type": "message",
                "role": "assistant",
                "model": args["model"],
                "content": [{"text": "ok", "type": "text"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 10},
            }
        )

    messages = SimpleNamespace(create=create, count_tokens=lambda **kw: SimpleNamespace(input_tokens=100))
    args = {"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "fixture"}], "max_tokens": 32}
    a = ExperimentClient("OLD", "first", phase=2)
    a._client = SimpleNamespace(messages=messages)
    assert a._send(args).id == "fixture"
    b = ExperimentClient("OLD", "resume", phase=2)
    assert b._send(args).id == "fixture"
    assert len(seen) == 1
    c = ExperimentClient("OLD-repeat", "repeat", phase=2)
    c._client = a._client
    c._send(args)
    assert len(seen) == 2
    assert c.ledger.db.execute("SELECT COUNT(*) FROM calls WHERE status='ok'").fetchone() == (2,)
    assert c.ledger.db.execute("SELECT COUNT(*) FROM dispatches").fetchone() == (0,)
