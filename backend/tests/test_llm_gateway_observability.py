"""R1 (30 Nov latency audit): llm_calls.jsonl records say which models were skipped before sending and
why, which failed attempt they fail over from, when the request went out, how long admission held it,
and (streaming) when the first text arrived -- without new rows, prompt text or behaviour changes."""

import json
import time

import pytest

from shared import config, llm_gateway as g

PROMPT = "SECRET-PROMPT-TEXT about meters"


class _Resp:
    def __init__(self, status, body=None, text=""):
        self.status_code, self._body, self.text, self.headers = status, body, text, {}

    def json(self):
        return self._body


def _ok(content='{"sql": "SELECT 1"}'):
    return _Resp(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


@pytest.fixture
def rows(monkeypatch, tmp_path):
    out = []
    monkeypatch.setattr(g, "append_jsonl", lambda name, rec: out.append((name, rec)))
    monkeypatch.setattr(g, "_PARKED_PATH", str(tmp_path / "llm_cooldowns.json"))
    monkeypatch.setattr(g, "_provider_enabled", lambda p: True)
    monkeypatch.setattr(config, "LLM_BUSY_WAIT_SECONDS", 0.0)
    yield out


def _models(tag):
    # fresh model ids per test: gateway state (cooldowns, limiter windows) is process-global
    return [("nvidia", f"obs/{tag}-a"), ("nvidia", f"obs/{tag}-b"), ("nvidia", f"obs/{tag}-c")]


def test_skip_and_failover_fields(rows, monkeypatch):
    order = _models("fo")
    g._state(g._key(*order[0])).cooldown_until = time.monotonic() + 600     # a: skipped before sending
    replies = {order[1][1]: _Resp(503, text="overloaded"), order[2][1]: _ok()}
    monkeypatch.setattr(g, "_send", lambda provider, model, payload, timeout: (replies[model].status_code, replies[model]))
    res = g.chat_json("sql", PROMPT, system="sys", models=order)
    assert res is not None and res.model == order[2][1]
    recs = [r for n, r in rows if n == "llm_calls"]
    assert [r["status"] for r in recs] == ["http_503", "ok"]          # still one row per sent attempt
    first, second = recs
    assert first["attempt"] == 1 and first["round"] == 1
    assert first["skipped"] == [{"provider": "nvidia", "model": order[0][1], "kind": "cooldown",
                                 "reason": first["skipped"][0]["reason"]}]
    assert first["skipped"][0]["reason"].startswith("cooling down")
    assert "failover_from" not in first
    assert second["attempt"] == 2 and "skipped" not in second       # each skip listed once
    assert second["failover_from"] == f"{order[1][1]}:http_503"
    for r in recs:
        assert r["queued_ms"] >= 0 and len(r["started_at"]) == 23     # YYYY-MM-DDTHH:MM:SS.mmm
        assert "ttft_ms" not in r                                     # not streamed
        assert PROMPT not in json.dumps(r) and "sys" != r.get("system")


def test_first_model_success_has_minimal_fields(rows, monkeypatch):
    order = _models("one")
    monkeypatch.setattr(g, "_send", lambda *a, **k: (200, _ok()))
    assert g.chat_json("sql", PROMPT, system="sys", models=order) is not None
    (_, rec), = rows
    assert rec["attempt"] == 1 and "skipped" not in rec and "failover_from" not in rec


def test_attempt_context_does_not_leak(rows, monkeypatch):
    order = _models("leak")
    monkeypatch.setattr(g, "_send", lambda *a, **k: (200, _ok()))
    g.chat_json("sql", PROMPT, system="sys", models=order)
    assert g._ATTEMPT.get() is None
    g._record("sql", "nvidia", "x", "ok", 1.0)                        # a record outside chat_json: no extra fields
    assert "attempt" not in rows[-1][1]


def test_all_skipped_writes_no_rows(rows, monkeypatch):
    order = _models("none")
    for p, m in order:
        g._state(g._key(p, m)).cooldown_until = time.monotonic() + 600
    assert g.chat_json("sql", PROMPT, system="sys", models=order) is None
    assert rows == []                                                 # nothing was sent: nothing counted


def test_skip_kinds_from_admit(rows, monkeypatch):
    g._state(g._key("nvidia", "obs/kind-a")).cooldown_until = time.monotonic() + 600
    with pytest.raises(g._Skip) as exc:
        g._admit("nvidia", "obs/kind-a", "", "hi", 10)
    assert exc.value.kind == "cooldown"
    with g.question_scope("t-kind", 0.5):
        with pytest.raises(g._Skip) as exc:
            g._admit("nvidia", "obs/kind-b", "", "hi", 10)
    assert exc.value.kind == "budget"
    assert g._Skip("timeout").kind is None                            # post-send failures carry no kind


class _Stream:
    def __init__(self, lines, delay):
        self.status_code, self.headers, self.encoding = 200, {}, None
        self._lines, self._delay = lines, delay

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_lines(self, **k):
        time.sleep(self._delay)
        yield from self._lines


class _Post:
    """Stands in for the provider's pooled requests.Session (g._session)."""
    def __init__(self, resp):
        self._resp = resp

    def post(self, *a, **k):
        return self._resp


def test_http_session_reused_then_rebuilt_after_idle(monkeypatch):
    g._HTTP.clear()
    clock = [1000.0]
    monkeypatch.setattr(g.time, "monotonic", lambda: clock[0])
    a = g._session("groq")
    clock[0] += g._HTTP_IDLE_SECONDS - 1
    assert g._session("groq") is a                                    # warm: same pool, no new TLS handshake
    assert g._session("nvidia") is not a                              # one pool per provider
    clock[0] += g._HTTP_IDLE_SECONDS + 1
    assert g._session("groq") is not a                                # idle past the cutoff: fresh pool
    assert a.cookies.get_policy().allowed_domains() == ()               # cookies never stored (shared across threads)
    g._HTTP.clear()


def test_stream_records_ttft(rows, monkeypatch):
    order = _models("ttft")[:1]
    chunks = ['{"summary": "Hel', 'lo 42"}']
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}" for c in chunks] + ["data: [DONE]"]
    monkeypatch.setattr(g, "_session", lambda provider: _Post(_Stream(lines, 0.05)))
    seen = []
    res = g.chat_json_stream("answer", PROMPT, system="sys", on_text=seen.append, models=order)
    assert res is not None and "".join(seen) == "Hello 42"
    (_, rec), = rows
    assert rec["status"] == "ok" and 40 <= rec["ttft_ms"] <= rec["ms"]
    assert PROMPT not in json.dumps(rec)


# --------------------------------------------------------------------------- #
# R4: which parse path an accepted reply needed (monitoring only)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text, required, fix", [
    ('{"sql": "SELECT 1"}', ("sql",), None),
    ('```json\n{"sql": "SELECT 1"}\n```', ("sql",), None),
    ('{"sql": "SELECT 1",}', ("sql",), "trailing_comma"),
    ('{sql: "SELECT 1"}', ("sql",), "repaired"),
    ('[{"kind": "data", "question": "q"}]', None, "list_unwrapped"),
    ('Here you go: {"sql": "SELECT 1"} thanks', ("sql",), "embedded"),
    ('{"sql": "SELECT 1", "reasoning": "cut of', ("sql",), "truncation_salvaged"),
])
def test_json_fix_path(text, required, fix):
    assert isinstance(g.extract_json(text, required), dict)
    assert g._JSON_FIX.get() == fix


def test_json_fix_reset_on_failure():
    g.extract_json('{sql: "x"}', ("sql",))
    assert g.extract_json("not json", ("sql",)) is None
    assert g._JSON_FIX.get() is None                                  # no stale marker from the previous reply


def test_ok_record_carries_json_fix(rows, monkeypatch):
    order = _models("fix")
    monkeypatch.setattr(g, "_send", lambda *a, **k: (200, _ok('{"sql": "SELECT 1",}')))
    res = g.chat_json("sql", PROMPT, system="sys", models=order)
    assert res.data == {"sql": "SELECT 1"}                            # same data as before the marker existed
    (_, rec), = rows
    assert rec["status"] == "ok" and rec["json_fix"] == "trailing_comma"
    monkeypatch.setattr(g, "_send", lambda *a, **k: (200, _ok()))
    g.chat_json("sql", PROMPT, system="sys", models=order)
    assert "json_fix" not in rows[-1][1]                              # strict JSON: no field


def test_stream_bad_json_records_finish_reason(rows, monkeypatch):
    order = _models("fin")[:1]
    body = [{"choices": [{"delta": {"content": '{"summary": "cut'}}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]}]
    lines = [f"data: {json.dumps(b)}" for b in body] + ["data: [DONE]"]
    monkeypatch.setattr(g, "_session", lambda provider: _Post(_Stream(lines, 0.0)))
    seen = []
    assert g.chat_json_stream("answer", PROMPT, system="sys", on_text=seen.append, models=order) is None
    rec = rows[0][1]
    assert rec["status"] == "bad_json" and rec["finish_reason"] == "length"
