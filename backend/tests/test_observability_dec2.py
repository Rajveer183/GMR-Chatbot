"""ops/observability.py (R8) + /api/insights/observability + the token_regression alert.

    python -m pytest tests/test_observability_dec2.py -q      (from backend/)

No database and no LLM: everything reads synthetic log records written to a temporary LOG_DIR.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from fastapi.testclient import TestClient  # noqa: E402

from gmr_agents import main  # noqa: E402
from gmr_agents.ops import alerts, observability as O  # noqa: E402
from shared import config  # noqa: E402


def _at(minutes_ago: int = 5) -> str:
    return (O._now() - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%S")


def rec(trace, *, topics=("installation",), kind="data", steps=None, question="how many meters installed",
        sql="SELECT 1", refused=False, tokens=1000, total_ms=5000.0, term="COMPLETED", at=None, **kw):
    r = {"at": at or _at(), "trace_id": trace, "session_id": "s1", "question": question, "kind": kind,
         "topics": list(topics), "domain": kw.pop("domain", "wfm"), "sql": sql, "rows": 3, "refused": refused,
         "error": None, "summary": "ok", "total_ms": total_ms, "llm_calls": 3, "tokens": tokens,
         "steps": steps if steps is not None else [{"step": "plan", "ms": 100, "attempt": 0},
                                                   {"step": "validate", "ms": 5, "outcome": "ok"},
                                                   {"step": "execute", "ms": 50, "rows": 3, "error": None}],
         "termination": term, "execution": {"termination": term, "input_tokens": tokens - 100, "output_tokens": 100}}
    r.update(kw)
    return r


REPAIRED_STEPS = [
    {"step": "plan", "ms": 2000, "attempt": 0},
    {"step": "validate", "ms": 20, "outcome": "entity_mismatch", "problems": ["the SQL filters on the date 2026-11-01"]},
    {"step": "plan", "ms": 0, "outcome": "verified example SQL used"},     # same round, not a second repair
    {"step": "plan", "ms": 3000, "attempt": 1},
    {"step": "validate", "ms": 30, "outcome": "ok"},
    {"step": "execute", "ms": 400, "rows": 4, "error": None},
]


class CategoryTests(unittest.TestCase):
    def test_business_categories(self):
        cases = {("installation",): "Meter Installation", ("non_sat_ageing",): "Supply and SAT",
                 ("receivables",): "Revenue and Billing", ("om_open_tickets",): "O&M",
                 ("mdm_energy_loss",): "Outage and Energy", ("mdm_tamper",): "MDM technical KPIs",
                 ("dashboard_stats",): "WFM technical KPIs"}
        for topics, want in cases.items():
            self.assertEqual(O.category(rec("t", topics=topics)), want, topics)

    def test_power_factor_vs_low_pf(self):
        self.assertEqual(O.category(rec("t", topics=["mdm_power_factor"], question="average PF by feeder")), "Power Factor")
        self.assertEqual(O.category(rec("t", topics=["mdm_power_factor"], question="feeders with low PF")), "Low PF")

    def test_conversational(self):
        self.assertEqual(O.category(rec("t", topics=[], kind="chitchat")), "Follow-up and conversational")
        self.assertEqual(O.category(rec("t", topics=[], kind="reshape")), "Follow-up and conversational")

    def test_followup_flag_wins_over_proxy(self):
        self.assertEqual(O.is_followup({"followup": True}, False), (True, "flag"))
        self.assertEqual(O.is_followup({"followup": False, "resolved_question": "x"}, True), (False, "flag"))
        self.assertEqual(O.is_followup({"question": "and kashi?", "resolved_question": "installs in Kashi"}, True),
                         (True, "proxy"))
        self.assertEqual(O.is_followup({"question": "a", "resolved_question": "b"}, False), (False, "proxy"))


class RepairTests(unittest.TestCase):
    def test_round_grouping_and_reason(self):
        rounds = O._repair_rounds(rec("t", steps=REPAIRED_STEPS))
        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0]["reason"], "entity_mismatch")
        self.assertIn("date N-N-N", rounds[0]["rule"])          # numbers masked like learning.signatures

    def test_sql_error_then_unanswerable_retry(self):
        steps = [{"step": "plan", "attempt": 0}, {"step": "validate", "outcome": "ok"},
                 {"step": "execute", "error": "column x must appear in the GROUP BY"},
                 {"step": "plan", "outcome": "unanswerable -- retry with topic tables"},
                 {"step": "plan", "outcome": "no model available"}]
        self.assertEqual([r["reason"] for r in O._repair_rounds(rec("t", steps=steps))],
                         ["sql_error", "unanswerable_retry"])

    def test_repair_tokens_time_and_unlabelled_necessity(self):
        q = rec("r1", steps=REPAIRED_STEPS)
        calls = {"r1": [{"task": "sql", "prompt_tokens": 7000, "completion_tokens": 300},
                        {"task": "repair", "prompt_tokens": 8000, "completion_tokens": 400}]}
        out = O._repairs([q], calls, {}, 10)
        r = out["records"][0]
        self.assertEqual(r["repair_tokens"], 8400)
        self.assertEqual(r["repair_ms"], 3030.0)                  # later plans + later validates
        self.assertEqual(r["outcome"], "repaired_sql_ran")
        self.assertIsNone(r["necessary"])
        self.assertEqual(r["final_answer"], "unverified")


class AccuracyTests(unittest.TestCase):
    def test_execution_is_never_counted_correct(self):
        with mock.patch.object(O, "_verified_wordings", return_value={}):
            acc, verdict = O._accuracy([rec("a1"), rec("a2")], {}, set())
        self.assertEqual(acc["verdicts"], {"unverified": 2})
        self.assertEqual(acc["measured_answers"], 0)
        self.assertIsNone(acc["measured_correct_rate"])

    def test_verified_sql_vote_and_at_risk(self):
        wording = {"how many meters installed": O._norm_sql("SELECT 1")}
        kept = [{"step": "validate", "outcome": "entity_mismatch_kept", "problems": ["x"]}]
        qs = [rec("v1"), rec("v2", question="other q"), rec("v3", question="third q"), rec("v4", question="q4", steps=kept)]
        votes = {"v2": {"rating": "up"}, "v3": {"rating": "down", "reason": "wrong_period"}}
        with mock.patch.object(O, "_verified_wordings", return_value=wording):
            acc, verdict = O._accuracy(qs, votes, set())
        self.assertEqual(verdict["v1"], "verified_correct (verified SQL)")
        self.assertEqual(verdict["v2"], "user_confirmed (upvoted)")
        self.assertEqual(verdict["v3"], "verified_wrong (downvoted)")
        self.assertEqual(verdict["v4"], "at_risk (check flag unresolved)")
        self.assertEqual(acc["dimensions"]["month_date_interpretation"]["downvoted_wrong_period"], 1)


class PrivacyTests(unittest.TestCase):
    def test_masks_serials_and_emails(self):
        s = O.safe_question("status of meter 1234567890 for a.b@example.com consumer AL12345678")
        self.assertNotIn("1234567890", s)
        self.assertNotIn("example.com", s)
        self.assertNotIn("12345678", s)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.patch = mock.patch.object(config, "LOG_DIR", self.dir)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def _write(self, name, rows, junk=False):
        with open(os.path.join(self.dir, f"{name}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            if junk:
                fh.write("{not json\n\n")

    def test_full_report_from_logs_and_renderers(self):
        qs = [rec(f"q{i}", topics=["installation"] if i % 2 else ["mdm_tamper"]) for i in range(10)]
        qs.append(rec("rep1", steps=REPAIRED_STEPS, question="meter 9876543210 installs"))
        calls = [{"at": q["at"], "trace_id": q["trace_id"], "task": "sql", "provider": "gemini", "status": "ok",
                  "ms": 900, "prompt_tokens": 7000, "completion_tokens": 300} for q in qs]
        calls.append({"at": _at(), "trace_id": "rep1", "task": "repair", "provider": "gemini", "status": "timeout",
                      "ms": 12000, "prompt_tokens": 0, "completion_tokens": 0})
        self._write("questions", qs, junk=True)
        self._write("llm_calls", calls, junk=True)
        with mock.patch.object(O, "_verified_wordings", return_value={}):
            r = O.compute(24)
        self.assertEqual(r["window"]["questions"], 11)
        self.assertEqual(r["health"]["latency_ms"]["p99"], 5000.0)
        self.assertEqual({a["task"] for a in r["agents"]}, {"sql", "repair"})
        self.assertEqual(r["llm"]["timeouts"], 1)
        self.assertEqual(r["repairs"]["repaired_questions"], 1)
        self.assertNotIn("9876543210", json.dumps(r))
        cats = {c["category"] for c in r["categories"]["rows"]}
        self.assertEqual(cats, {"Meter Installation", "MDM technical KPIs"})
        self.assertFalse([k for k, v in r.items() if isinstance(v, dict) and "error" in v and len(v) == 1])
        md = O.to_markdown(r)
        self.assertIn("## 6. SQL repairs", md)
        self.assertTrue(O.to_html(r).startswith("<!doctype html>"))

    def test_monitoring_outage_missing_logs_gives_empty_report(self):
        r = O.compute(24)                                   # empty LOG_DIR
        self.assertEqual(r["window"]["questions"], 0)
        O.to_markdown(r)
        O.to_html(r)

    def test_broken_section_does_not_hide_others(self):
        self._write("questions", [rec("q1")])
        with mock.patch.object(O, "_stages", side_effect=RuntimeError("boom")):
            r = O.compute(24)
        self.assertEqual(r["stages"], {"error": "RuntimeError"})
        self.assertEqual(r["window"]["questions"], 1)
        O.to_markdown(r)

    def test_endpoint_formats_and_failure_is_503_not_raise(self):
        self._write("questions", [rec("q1")])
        c = TestClient(main.app)
        self.assertEqual(c.get("/api/insights/observability?hours=24").status_code, 200)
        self.assertIn("text/markdown", c.get("/api/insights/observability?hours=24&format=md").headers["content-type"])
        self.assertIn("text/html", c.get("/api/insights/observability?hours=24&format=html").headers["content-type"])
        with mock.patch.object(O, "compute", side_effect=RuntimeError("down")):
            res = c.get("/api/insights/observability")
        self.assertEqual(res.status_code, 503)

    def test_changes_flag_token_growth(self):
        old = [rec(f"o{i}", tokens=10000, at=_at(60 * 30)) for i in range(25)]
        new = [rec(f"n{i}", tokens=15000) for i in range(25)]
        self._write("questions", old + new)
        with mock.patch.object(O, "_verified_wordings", return_value={}):
            r = O.compute(24)
        self.assertTrue(any("tokens per question up" in f for f in r["changes"]["flags"]))


class TokenAlertTests(unittest.TestCase):
    def test_token_regression(self):
        base = [{"tokens": 10000, "llm_calls": 3} for _ in range(30)]
        self.assertEqual(alerts._token_alert([{"tokens": 12000, "llm_calls": 3}] * 30, base), [])
        got = alerts._token_alert([{"tokens": 14000, "llm_calls": 3}] * 30, base)
        self.assertEqual(got[0]["kind"], "token_regression")
        self.assertEqual(alerts._token_alert([{"tokens": 99999, "llm_calls": 3}] * 5, base), [])  # too few


if __name__ == "__main__":
    unittest.main()
