"""Isolated live-call accounting for the downstream experiment, in integer microdollars."""
import math
import os
import sqlite3
import time

from ..utils.config import ROOT
from ..utils.llm import LLMClient

PRIVATE = ROOT / ".cache/p3_ext"
PHASE_ONE = 500_000
TOTAL = 30_000_000


class CalibrationStop(SystemExit):
    """Stop even when an agent would ordinarily turn an exception into a partial result."""


def safe_error(exc):
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return f"authentication/permission (HTTP {status})"
    if status == 402 or "credit balance" in str(exc).lower() or "insufficient_quota" in str(exc).lower():
        return f"billing/quota (HTTP {status})"
    return f"{type(exc).__name__} (HTTP {status})"


class Ledger:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("""CREATE TABLE IF NOT EXISTS calls
            (id INTEGER PRIMARY KEY, phase INTEGER, task TEXT, model TEXT, reserved INTEGER,
             actual INTEGER, input INTEGER, output INTEGER, seconds REAL, status TEXT)""")

    def reserve(self, task, model, amount):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            total, phase = self.db.execute("""SELECT COALESCE(SUM(COALESCE(actual,reserved)),0),
                COALESCE(SUM(CASE WHEN phase=1 THEN COALESCE(actual,reserved) ELSE 0 END),0) FROM calls""").fetchone()
            if phase + amount > PHASE_ONE or total + amount > TOTAL:
                raise CalibrationStop(f"Budget stop before dispatch: used/reserved {phase}, next {amount} micro-USD")
            return self.db.execute("INSERT INTO calls(phase,task,model,reserved,status) VALUES(1,?,?,?,'pending')",
                                   (task, model, amount)).lastrowid

    def finish(self, call, amount, inp, out, seconds, status):
        with self.db:
            self.db.execute("UPDATE calls SET actual=?,input=?,output=?,seconds=?,status=? WHERE id=?",
                            (amount, inp, out, seconds, status, call))


class ExperimentClient(LLMClient):
    def __init__(self, namespace, task):
        super().__init__(task, cache_dir=PRIVATE/"llm"/namespace, log_path=PRIVATE/"logical_calls.jsonl")
        self.ledger = Ledger(PRIVATE/"billing.sqlite")
        self.budget = TOTAL / 1e6

    @property
    def client(self):
        if self._client is None:
            import anthropic

            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise CalibrationStop("authentication: missing API credential")
            self._client = anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com",
                                               max_retries=0, timeout=120.0)
        return self._client

    def resolve_model(self, role):
        # The study freezes the configured IDs. A family fallback changes the experiment.
        model = self.cfg.get(role, role)
        if model not in self.prices:
            raise CalibrationStop("Unknown model price")
        return model

    def charge(self, model, inp, out):
        pi, po, known = self.price(model)
        if not known:
            raise CalibrationStop("Unknown model price")
        if model == "claude-haiku-5-5" and inp > 100_000:
            pi, po = 0.5, 2.5
        return math.ceil(inp*pi + out*po)

    def _send(self, kwargs):
        model = kwargs["model"]
        try:
            payload = {k: v for k, v in kwargs.items() if k != "max_tokens"}
            estimated = self.client.messages.count_tokens(**payload).input_tokens
        except Exception as exc:
            raise CalibrationStop(safe_error(exc)) from None
        reserve = self.charge(model, math.ceil(estimated*1.05)+1024, kwargs["max_tokens"])
        call = self.ledger.reserve(self.task, model, reserve)
        start = time.monotonic()
        try:
            response = self.client.messages.create(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            # Definitive rejection is unbilled. Ambiguous server/transport failures retain the reservation.
            amount = 0 if status in (400, 401, 402, 403, 404, 413, 422, 429) else None
            error = safe_error(exc)
            self.ledger.finish(call, amount, None, None, time.monotonic()-start, error)
            raise CalibrationStop(error) from None
        inp, out = response.usage.input_tokens, response.usage.output_tokens
        actual = self.charge(model, inp, out)
        self.ledger.finish(call, actual, inp, out, time.monotonic()-start, "ok")
        if actual > reserve:
            raise CalibrationStop("Provider usage exceeded the reservation; stop and reconcile")
        return response
