"""R11 (2 Dec) provider resilience, with mocked provider failures (no network, no quota).

Covers: 503 (with / without Retry-After), 429, read / connect timeouts, deadline-capped timeouts,
connection errors, invalid JSON, empty replies, 401/403, plain 400, repeated transient errors (bounded:
each model at most once per round, never re-sent blind), and the Stop button."""

import threading
import time

import pytest
import requests

from gmr_agents.ops.observability import _error_kind
from shared import config, llm_gateway as g

PROMPT = "how many meters"


class _Resp:
    def __init__(self, status, body=None, text="", headers=None):
        self.status_code, self._body, self.text, self.headers = status, body, text, headers or {}

    def json(self):
        return self._body


def _ok(content='{"sql": "SELECT 1"}'):
    return _Resp(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


@pytest.fixture
def rows(monkeypatch, tmp_path):
    out = []
    monkeypatch.setattr(g, "append_jsonl", lambda name, rec: out.append(rec))
    monkeypatch.setattr(g, "_PARKED_PATH", str(tmp_path / "llm_cooldowns.json"))
    monkeypatch.setattr(g, "_provider_enabled", lambda p: True)
    monkeypatch.setattr(config, "LLM_BUSY_WAIT_SECONDS", 0.0)
    yield out


def _models(tag, n=3):
    return [("nvidia", f"r11/{tag}-{i}") for i in range(n)]


def _cooling(model) -> float:
    return g._state(g._key(*model)).cooldown_until - time.monotonic()


def _script(monkeypatch, replies):
    """replies: model id -> response or exception (or a list, consumed per call). Returns the send log."""
    sent = []

    def send(provider, model, payload, timeout):
        sent.append((model, timeout))
        r = replies[model]
        r = r.pop(0) if isinstance(r, list) else r
        if isinstance(r, BaseException):
            raise r
        return r.status_code, r

    monkeypatch.setattr(g, "_send", send)
    return sent


def test_503_fails_over_and_cools_fixed(rows, monkeypatch):
    m = _models("503")
    _script(monkeypatch, {m[0][1]: _Resp(503, text="high demand"), m[1][1]: _ok()})
    res = g.chat_json("sql", PROMPT, system="s", models=m)
    assert res.model == m[1][1]
    assert [r["status"] for r in rows] == ["http_503", "ok"] and "retry_after" not in rows[0]
    assert abs(_cooling(m[0]) - config.LLM_FAILURE_COOLDOWN) < 1


def test_503_retry_after_honoured_and_capped(rows, monkeypatch):
    m = _models("503ra")
    _script(monkeypatch, {m[0][1]: _Resp(503, headers={"retry-after": "40"}),
                          m[1][1]: _Resp(503, headers={"retry-after": "9999"}), m[2][1]: _ok()})
    assert g.chat_json("sql", PROMPT, system="s", models=m).model == m[2][1]
    assert rows[0]["retry_after"] == 40.0 and abs(_cooling(m[0]) - max(40, config.LLM_FAILURE_COOLDOWN)) < 1
    assert _cooling(m[1]) <= config.LLM_MAX_RATE_LIMIT_COOLDOWN + 0.5          # never longer than the cap


def test_repeated_transient_errors_are_bounded(rows, monkeypatch):
    m = _models("storm")
    sent = _script(monkeypatch, {x[1]: _Resp(503) for x in m})
    assert g.chat_json("sql", PROMPT, system="s", models=m) is None
    assert [s[0] for s in sent] == [x[1] for x in m]                             # each model once, no blind resend
    sent.clear()
    assert g.chat_json("sql", PROMPT, system="s", models=m) is None              # next question: all cooling
    assert sent == []


def test_429_uses_provider_retry_after(rows, monkeypatch):
    m = _models("429")
    _script(monkeypatch, {m[0][1]: _Resp(429, headers={"retry-after": "7"}), m[1][1]: _ok()})
    assert g.chat_json("sql", PROMPT, system="s", models=m).model == m[1][1]
    assert rows[0]["status"] == "rate_limited" and 5 < _cooling(m[0]) <= 7.5


def test_full_read_timeout_cools_model(rows, monkeypatch):
    m = _models("to")
    sent = _script(monkeypatch, {m[0][1]: requests.exceptions.ReadTimeout("read timed out"), m[1][1]: _ok()})
    assert g.chat_json("sql", PROMPT, system="s", models=m).model == m[1][1]
    assert rows[0]["status"] == "timeout" and sent[0][1] == g._provider_timeout("nvidia")
    assert _cooling(m[0]) > config.LLM_TIMEOUT_COOLDOWN - 2
    assert g._state(g._key(*m[0])).consecutive_timeouts == 1


def test_deadline_capped_timeout_does_not_penalise_model(rows, monkeypatch):
    m = _models("dl")
    sent = _script(monkeypatch, {m[0][1]: requests.exceptions.ReadTimeout("read timed out"), m[1][1]: _ok()})
    with g.question_scope("t-dl", g._provider_timeout("nvidia") / 2):
        assert g.chat_json("sql", PROMPT, system="s", models=m).model == m[1][1]
    assert sent[0][1] < g._provider_timeout("nvidia")                             # the deadline cut the timeout
    assert rows[0]["status"] == "deadline_timeout"
    assert _cooling(m[0]) <= 0 and g._state(g._key(*m[0])).consecutive_timeouts == 0


def test_connect_failures_are_labelled_and_cool_as_before(rows, monkeypatch):
    m = _models("conn")
    _script(monkeypatch, {m[0][1]: requests.exceptions.ConnectTimeout("connect timed out"),
                          m[1][1]: requests.exceptions.ConnectionError("connection reset"), m[2][1]: _ok()})
    assert g.chat_json("sql", PROMPT, system="s", models=m).model == m[2][1]
    assert [r["status"] for r in rows] == ["connect_timeout", "connect_error", "ok"]
    assert _cooling(m[0]) > 0 and _cooling(m[1]) > 0


def test_invalid_and_empty_json_fail_over(rows, monkeypatch):
    m = _models("json")
    _script(monkeypatch, {m[0][1]: _ok("Sorry, I cannot help with { that"), m[1][1]: _ok(""), m[2][1]: _ok()})
    assert g.chat_json("sql", PROMPT, system="s", models=m).model == m[2][1]
    assert [r["status"] for r in rows] == ["bad_json", "empty_reply", "ok"]
    assert _cooling(m[0]) <= 0 and _cooling(m[1]) <= 0                          # content errors: no rest


def test_auth_error_not_resent_every_call(rows, monkeypatch):
    m = _models("auth", 2)
    sent = _script(monkeypatch, {m[0][1]: _Resp(401, text="invalid api key"), m[1][1]: _ok()})
    g.chat_json("sql", PROMPT, system="s", models=m)
    g.chat_json("sql", PROMPT, system="s", models=m)
    assert [s[0] for s in sent].count(m[0][1]) == 1
    assert not (g._PARKED.get(g._key(*m[0])))                                    # in memory only, not persisted


def test_plain_400_moves_on_without_cooldown(rows, monkeypatch):
    m = _models("400", 2)
    _script(monkeypatch, {m[0][1]: _Resp(400, text="invalid request"), m[1][1]: _ok()})
    assert g.chat_json("sql", PROMPT, system="s", models=m).model == m[1][1]
    assert rows[0]["status"] == "http_400" and _cooling(m[0]) <= 0


def test_stop_sends_nothing_more(rows, monkeypatch):
    m = _models("stop")
    stop = threading.Event()

    def first_fails_then_stop(provider, model, payload, timeout):
        stop.set()                                                               # user presses Stop mid-call
        r = _Resp(503)
        return r.status_code, r

    calls = []
    monkeypatch.setattr(g, "_send", lambda *a: (calls.append(a[1]), first_fails_then_stop(*a))[1])
    with g.cancel_on(stop):
        assert g.chat_json("sql", PROMPT, system="s", models=m) is None
    assert calls == [m[0][1]]                                                    # no failover after Stop


def test_stop_ends_the_busy_wait(rows, monkeypatch):
    m = _models("wait", 1)
    monkeypatch.setattr(config, "LLM_BUSY_WAIT_SECONDS", 30.0)
    g._state(g._key(*m[0])).cooldown_until = time.monotonic() + 20
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    t0 = time.monotonic()
    with g.cancel_on(stop):
        assert g.chat_json("sql", PROMPT, system="s", models=m) is None
    assert time.monotonic() - t0 < 5                                             # not the full 20 s


def test_no_cancel_scope_unchanged(rows, monkeypatch):
    m = _models("nocancel", 1)
    _script(monkeypatch, {m[0][1]: _ok()})
    assert not g.cancelled() and g.chat_json("sql", PROMPT, system="s", models=m) is not None


def test_observability_error_kinds():
    assert _error_kind("connect_timeout") == _error_kind("connect_error") == "connection"
    assert _error_kind("deadline_timeout") == "deadline"
    assert _error_kind("empty_reply") == "empty"
    assert _error_kind("timeout") == "timeout" and _error_kind("http_503") == "provider_5xx"
    assert _error_kind("bad_json") == "bad_json" and _error_kind("ok_recovered") == "ok"
