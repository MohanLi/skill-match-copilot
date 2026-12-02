"""Isolated live-call accounting for the downstream experiment, in integer microdollars."""

import math
import os
import sqlite3
import threading
import time

from ..utils.config import ROOT
from ..utils.llm import LLMClient

PRIVATE = ROOT / ".cache/p3_ext"
PHASE_ONE = 500_000
TOTAL = 30_000_000
HALTED = threading.Event()


class CalibrationStop(SystemExit):
    """Stop even when an agent would ordinarily turn an exception into a partial result."""


class RequestInFlight(Exception):
    """Another worker is writing the receipt for this exact request."""


def safe_error(exc):
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return f"authentication/permission (HTTP {status})"
    message = str(exc).lower()
    hard_quota = "quota" in message and not any(
        unit in message for unit in ("per minute", "per second", "per hour", "requests/min", "tokens/min")
    )
    if status == 402 or hard_quota or any(
        word in message
        for word in (
            "credit balance",
            "insufficient_quota",
            "spend limit",
            "spending limit",
            "purchase credits",
            "billing_error",
            "monthly usage",
            "monthly limit",
            "insufficient credit",
            "out of credit",
        )
    ):
        return f"billing/quota (HTTP {status})"
    return f"{type(exc).__name__} (HTTP {status})"


class Ledger:
    def __init__(self, path, *, phase_one=None, total=None):
        self.phase_one = PHASE_ONE if phase_one is None else phase_one
        self.total = TOTAL if total is None else total
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("""CREATE TABLE IF NOT EXISTS calls
            (id INTEGER PRIMARY KEY, phase INTEGER, task TEXT, model TEXT, reserved INTEGER,
             actual INTEGER, input INTEGER, output INTEGER, seconds REAL, status TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS receipts
            (key TEXT PRIMARY KEY, call INTEGER UNIQUE NOT NULL, response TEXT NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS dispatches
            (key TEXT PRIMARY KEY, call INTEGER UNIQUE NOT NULL)""")

    def reserve(self, task, model, amount, stage=1, key=None):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            total, phase = self.db.execute("""SELECT COALESCE(SUM(COALESCE(actual,reserved)),0),
                COALESCE(SUM(CASE WHEN phase=1 THEN COALESCE(actual,reserved) ELSE 0 END),0) FROM calls""").fetchone()
            if (
                key is not None
                and self.db.execute(
                    "SELECT 1 FROM receipts WHERE key=? UNION SELECT 1 FROM dispatches WHERE key=?", (key, key)
                ).fetchone()
            ):
                raise RequestInFlight
            if stage not in (1, 2) or (stage == 1 and phase + amount > self.phase_one) or total + amount > self.total:
                raise CalibrationStop(
                    f"Budget stop before dispatch: total used/reserved {total}, next {amount} micro-USD"
                )
            call = self.db.execute(
                "INSERT INTO calls(phase,task,model,reserved,status) VALUES(?,?,?,?,'pending')",
                (stage, task, model, amount),
            ).lastrowid
            if key is not None:
                self.db.execute("INSERT INTO dispatches VALUES(?,?)", (key, call))
            return call

    def finish(self, call, amount, inp, out, seconds, status, receipt=None):
        with self.db:
            if receipt is not None:
                self.db.execute("INSERT INTO receipts VALUES(?,?,?)", (receipt[0], call, receipt[1]))
            self.db.execute(
                "UPDATE calls SET actual=?,input=?,output=?,seconds=?,status=? WHERE id=?",
                (amount, inp, out, seconds, status, call),
            )
            self.db.execute("DELETE FROM dispatches WHERE call=?", (call,))


class ExperimentClient(LLMClient):
    def __init__(self, namespace, task, phase=1, *, directory=None, phase_one=None, total=None, durable=False):
        directory = PRIVATE if directory is None else directory
        super().__init__(task, cache_dir=directory / "llm" / namespace, log_path=directory / "logical_calls.jsonl")
        self.ledger = Ledger(directory / "billing.sqlite", phase_one=phase_one, total=total)
        self.budget = self.ledger.total / 1e6
        self.durable = durable
        self.phase, self.namespace = phase, namespace

    def close(self):
        if self._client is not None:
            self._client.close()
        self.ledger.db.close()

    def budget_status(self):
        (spent,) = self.ledger.db.execute("SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM calls").fetchone()
        return {"spent_usd": spent / 1e6, "budget_usd": self.budget, "remaining_usd": (self.ledger.total - spent) / 1e6}

    @property
    def client(self):
        if self._client is None:
            import anthropic

            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise CalibrationStop("authentication: missing API credential")
            self._client = anthropic.Anthropic(
                api_key=key, base_url="https://api.anthropic.com", max_retries=0, timeout=120.0
            )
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
        return math.ceil(inp * pi + out * po)

    def _key(self, payload):
        key = super()._key(payload)
        self._logical_key = key
        return key

    def _send(self, kwargs):
        key = (
            super()._key([self.namespace, getattr(self, "_logical_key", None), kwargs])
            if self.phase == 2 or self.durable else None
        )
        delay = 5
        while True:
            if self.phase == 2 and HALTED.is_set():
                raise CalibrationStop("Dispatch halted by another worker")
            if key is not None:
                found = self.ledger.db.execute("SELECT response FROM receipts WHERE key=?", (key,)).fetchone()
                if found:
                    from anthropic.types import Message

                    return Message.model_validate_json(found[0])
            try:
                return self._physical(kwargs, key)
            except RequestInFlight:
                if self.durable:
                    raise CalibrationStop("Unresolved dispatch; reconcile the isolated ledger before resuming") from None
                HALTED.wait(0.25)
            except RetryTransient as exc:
                wait = max(delay, exc.delay)
                print(f"Transient {exc}; retry after {wait} s", flush=True)
                if HALTED.wait(wait):
                    raise CalibrationStop("Dispatch halted during backoff")
                delay = min(delay * 2, 120)
            except CalibrationStop:
                if self.phase == 2:
                    HALTED.set()
                raise

    def _physical(self, kwargs, key):
        model = kwargs["model"]
        try:
            payload = {k: v for k, v in kwargs.items() if k != "max_tokens"}
            estimated = self.client.messages.count_tokens(**payload).input_tokens
        except Exception as exc:
            self._error(exc)
        reserve = self.charge(model, math.ceil(estimated * 1.05) + 1024, kwargs["max_tokens"])
        if self.phase == 2 and HALTED.is_set():
            raise CalibrationStop("Dispatch halted")
        call = self.ledger.reserve(self.task, model, reserve, self.phase, key)
        start = time.monotonic()
        try:
            response = self.client.messages.create(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            # Definitive rejection is unbilled. Ambiguous server/transport failures retain the reservation.
            amount = 0 if status in (400, 401, 402, 403, 404, 413, 422, 429) else None
            error = safe_error(exc)
            self.ledger.finish(call, amount, None, None, time.monotonic() - start, error)
            self._error(exc)
        inp, out = response.usage.input_tokens, response.usage.output_tokens
        actual = self.charge(model, inp, out)
        receipt = (key, response.model_dump_json()) if key is not None else None
        self.ledger.finish(call, actual, inp, out, time.monotonic() - start, "ok", receipt)
        if actual > reserve:
            raise CalibrationStop("Provider usage exceeded the reservation; stop and reconcile")
        return response

    def _error(self, exc):
        status, msg = getattr(exc, "status_code", None), safe_error(exc)
        if (
            self.phase == 2
            and not msg.startswith(("authentication", "billing"))
            and (
                status in (408, 409, 429, 500, 502, 503, 504, 529)
                or type(exc).__name__ in ("APIConnectionError", "APITimeoutError")
            )
        ):
            headers = getattr(getattr(exc, "response", None), "headers", {})
            delay = str(headers.get("retry-after", "0"))
            raise RetryTransient(msg, int(delay) if delay.isdecimal() else 0) from None
        raise CalibrationStop(msg) from None


class RetryTransient(Exception):
    def __init__(self, message, delay):
        super().__init__(message)
        self.delay = delay
