"""R14 (2 Dec): the R13 keep-alive pool in shared/llm_gateway.py -- offline (no network, no quota).

Checks what R13 had no direct test for: one session per provider reused inside the idle window, rebuilt (and
the old one closed) after _HTTP_IDLE_SECONDS, safe under concurrent callers, both send paths (_send and the
streamed answer) going through it with the request unchanged, and a dead pooled socket still handled by R11's
_transport_failure (connect_error + cooldown)."""

import threading

import pytest
import requests

from shared import config, llm_gateway as g


class _FakeSession:
    made = 0

    def __init__(self):
        _FakeSession.made += 1
        self.closed = threading.Event()
        self.posts = []
        self.reply = None

    def close(self):
        self.closed.set()

    def post(self, url, **kw):
        self.posts.append((url, kw))
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def pool(monkeypatch):
    _FakeSession.made = 0
    clock = _Clock()
    monkeypatch.setattr(g, "_HTTP", {})
    monkeypatch.setattr(g, "_new_session", _FakeSession)
    monkeypatch.setattr(g.time, "monotonic", clock)
    return clock


def test_reused_within_idle_window(pool):
    a = g._session("gemini")
    pool.t += g._HTTP_IDLE_SECONDS - 1
    assert g._session("gemini") is a
    pool.t += g._HTTP_IDLE_SECONDS - 1  # each use restarts the idle clock
    assert g._session("gemini") is a
    assert _FakeSession.made == 1


def test_rebuilt_after_idle_gap_and_old_closed(pool):
    a = g._session("gemini")
    pool.t += g._HTTP_IDLE_SECONDS + 0.1
    b = g._session("gemini")
    assert b is not a
    assert a.closed.wait(2.0)  # closed in the background (idle sockets only; in-flight calls keep theirs)
    assert not b.closed.is_set()


def test_one_pool_per_provider(pool):
    assert g._session("gemini") is not g._session("groq")
    assert g._session("nvidia") is g._session("nvidia")
    assert _FakeSession.made == 3


def test_concurrent_callers_share_one_session(pool):
    got, errors = [], []

    def worker():
        try:
            for _ in range(50):
                got.append(g._session("groq"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len({id(s) for s in got}) == 1 and _FakeSession.made == 1


def test_real_session_is_stateless_and_sized():
    s = g._new_session()
    try:
        adapter = s.get_adapter("https://example.invalid")
        assert adapter._pool_maxsize == g._HTTP_POOL_SIZE
        # No domain may set a cookie: threads share sockets only, never provider state.
        assert tuple(s.cookies.get_policy().allowed_domains()) == ()
    finally:
        s.close()


def test_send_goes_through_the_pool_with_the_same_request(pool, monkeypatch):
    monkeypatch.setitem(config.PROVIDERS, "nvidia", ("https://nv.example/v1", "KEY"))

    class R:
        status_code, headers = 200, {}

    sess = g._session("nvidia")
    sess.reply = R()
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    status, resp = g._send("nvidia", "m", payload, 12.5)
    assert status == 200 and resp is sess.reply
    url, kw = sess.posts[0]
    assert url == "https://nv.example/v1/chat/completions"
    assert kw == {"headers": {"Authorization": "Bearer KEY", "Content-Type": "application/json"},
                  "json": payload, "timeout": 12.5}


def test_dead_pooled_socket_is_a_connect_error_with_cooldown(pool, monkeypatch, tmp_path):
    rows = []
    monkeypatch.setattr(g, "append_jsonl", lambda name, rec: rows.append(rec))
    monkeypatch.setattr(g, "_PARKED_PATH", str(tmp_path / "cool.json"))
    monkeypatch.setattr(g, "_provider_enabled", lambda p: True)
    monkeypatch.setattr(config, "LLM_BUSY_WAIT_SECONDS", 0.0)
    monkeypatch.setitem(config.PROVIDERS, "nvidia", ("https://nv.example/v1", "KEY"))
    g._session("nvidia").reply = requests.exceptions.ConnectionError("Connection reset by peer")
    model = ("nvidia", "r14/dead-socket")
    assert g.chat_json("sql", "q", system="s", models=[model]) is None
    assert rows and rows[0]["status"] == "connect_error"
    assert g._state(g._key(*model)).cooldown_until > pool.t  # rested exactly as a fresh-connection failure


def test_stream_path_uses_the_pool():
    import inspect
    src = inspect.getsource(g._try_model_stream)
    assert "_session(provider).post(" in src and "requests.post(" not in src
    assert "requests.post(" not in inspect.getsource(g._send)
