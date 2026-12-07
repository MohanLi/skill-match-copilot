from types import SimpleNamespace

import pytest

from src.p3_agent.ext_budget import CalibrationStop, ExperimentClient, Ledger


def test_budget_counts_pending_retries_across_connections(tmp_path):
    a = Ledger(tmp_path/"calls.sqlite")
    b = Ledger(tmp_path/"calls.sqlite")
    first = a.reserve("primary", "opus", 400_000)
    with pytest.raises(CalibrationStop):
        b.reserve("agent", "haiku", 100_001)
    a.finish(first, 120_000, 1000, 100, 1.0, "ok")
    b.reserve("retry", "opus", 380_000)
    with pytest.raises(CalibrationStop):
        a.reserve("agent", "haiku", 1)


def test_every_physical_response_is_charged_even_when_chat_retries(tmp_path, monkeypatch):
    from src.p3_agent import ext_budget
    from src.utils import llm

    monkeypatch.setattr(ext_budget, "PRIVATE", tmp_path)
    monkeypatch.setattr(llm, "load_env", lambda: None)
    calls = []
    def create(**kwargs):
        calls.append(kwargs["max_tokens"])
        text = SimpleNamespace(model_dump=lambda: {"type": "text", "text": "done"})
        return SimpleNamespace(stop_reason="max_tokens" if len(calls)==1 else "end_turn",
                               content=[] if len(calls)==1 else [text], id="fixture",
                               usage=SimpleNamespace(input_tokens=150, output_tokens=10))
    messages = SimpleNamespace(create=create, count_tokens=lambda **kw: SimpleNamespace(input_tokens=150))
    client = ExperimentClient("OLD", "fixture")
    client._client = SimpleNamespace(messages=messages)
    args = dict(messages=[{"role":"user","content":"hello"}], model="agent", max_tokens=100)
    assert client.chat(**args).text == "done"
    assert client.chat(**args).cached
    assert calls == [100, 300]
    assert client.ledger.db.execute("SELECT COUNT(*), SUM(actual) FROM calls").fetchone() == (2, 40)
    second = ExperimentClient("NEW", "fixture")
    assert second.cache_dir != client.cache_dir
    assert second.ledger.db.execute("SELECT SUM(actual) FROM calls").fetchone()[0] == 40
