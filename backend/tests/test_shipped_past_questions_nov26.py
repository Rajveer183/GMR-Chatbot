"""Past-question hints ship with the code (catalog/data/past_questions.json): a fresh server
with an empty log gets them, the live log's newer answer wins, rejected answers never show."""

import json

from gmr_agents.retrieval import knowledge
from shared import config


def _line(q, sql, trace, rows=3, **extra):
    return json.dumps({"question": q, "sql": sql, "rows": rows, "trace_id": trace,
                       "resolved_question": "", **extra}) + "\n"


def _setup(tmp_path, monkeypatch, shipped, log_lines, rejected=()):
    path = tmp_path / "past_questions.json"
    path.write_text(json.dumps({"questions": shipped}), encoding="utf-8")
    monkeypatch.setattr(knowledge, "SHIPPED_PAST_QUESTIONS_PATH", str(path))
    monkeypatch.setitem(knowledge._SHIPPED, "mtime", None)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "questions.jsonl").write_text("".join(log_lines), encoding="utf-8")
    monkeypatch.setattr(config, "LOG_DIR", str(logs))
    monkeypatch.setattr(config, "PREWARM_QUESTIONS_FILE", str(tmp_path / "no_bank.yaml"))
    monkeypatch.setattr(knowledge, "rejected_trace_ids", lambda: set(rejected))


def test_fresh_server_gets_shipped_hints(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [{"question": "Meters installed in Kashi", "sql": "SELECT 1", "trace_id": "a"}], [])
    items = knowledge.question_items()
    assert items == [("meters installed in kashi", ["Meters installed in Kashi"])]
    assert knowledge._PAST_SQL["meters installed in kashi"]["sql"] == "SELECT 1"


def test_live_log_newer_answer_wins_and_adds(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [{"question": "Meters installed in Kashi", "sql": "SELECT 1", "trace_id": "a"}],
           [_line("meters installed  in KASHI", "SELECT 2", "b"), _line("Open complaints", "SELECT 3", "c")])
    knowledge.question_items()
    assert knowledge._PAST_SQL["meters installed in kashi"]["sql"] == "SELECT 2"
    assert list(knowledge._PAST_SQL) == ["meters installed in kashi", "open complaints"]


def test_rejected_and_failed_answers_left_out(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [{"question": "Bad one", "sql": "SELECT 9", "trace_id": "bad"}],
           [_line("No rows", "SELECT 4", "d", rows=0), _line("Errored", "SELECT 5", "e", error="boom"),
            _line("Refused", "SELECT 6", "f", refused=True)], rejected={"bad"})
    assert knowledge.question_items() == []


def test_export_matches_runtime_filter(tmp_path):
    lines = [_line("Q one", "SELECT 1", "a"), _line("q  ONE", "SELECT 2", "b"), _line("Q two", "SELECT 3", "c", rows=0)]
    past = knowledge.past_questions_from_log(lines, rejected=set())
    assert list(past) == ["q one"] and past["q one"]["sql"] == "SELECT 2" and past["q one"]["trace_id"] == "b"
