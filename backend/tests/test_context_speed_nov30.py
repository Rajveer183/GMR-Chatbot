"""30 Nov: context-building speed-ups that must not change any output.

* knowledge._tail_lines == open().readlines()[-n:]  (questions.jsonl was read whole, ~50 MB, per items refresh)
* knowledge._bank_questions re-parses the question bank only when the file changes
* knowledge.past_questions_from_log reuses parsed lines and still honours a changed rejected set
* retrieval.BM25.scores (postings) is bit-identical to the full scan
* retrieval._key memo follows a new list object
* sql_guard reuses one MappingSchema per catalog content and dialect
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter

import numpy as np

from gmr_agents.guards import sql_guard
from gmr_agents.retrieval import knowledge, retrieval


def _write(tmp_path, name, data: bytes) -> str:
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_tail_lines_matches_readlines(tmp_path):
    cases = [b"", b"a", b"a\n", b"a\nb", b"a\r\nb\r\n", b"x\ry\nz", "\u00e9\n\u0905\u0906\nq\n".encode(), b"\n\n\n",
             b"l\n" * 5000 + b"tail", (b"x" * 3000 + b"\n") * 900]
    for i, content in enumerate(cases):
        path = _write(tmp_path, f"f{i}.jsonl", content)
        for n in (0, 1, 2, 3, 7, 3000):
            with open(path, encoding="utf-8") as fh:
                assert knowledge._tail_lines(path, n) == fh.readlines()[-n:], (i, n)


def test_bank_questions_cached_until_file_changes(tmp_path):
    path = tmp_path / "bank.yaml"
    path.write_text("sections:\n  a:\n    - q: ' one '\n    - q: two\n  b:\n", encoding="utf-8")
    assert knowledge._bank_questions(str(path)) == ["one", "two"]
    path.write_text("sections:\n  a:\n    - q: three\n", encoding="utf-8")
    os.utime(path, ns=(1, 1_000_000_000))
    assert knowledge._bank_questions(str(path)) == ["three"]
    assert knowledge._bank_questions(str(tmp_path / "missing.yaml")) == []


def test_past_questions_from_log_memo_respects_rejected():
    line = json.dumps({"question": "q1", "sql": "SELECT 1", "rows": 3, "trace_id": "t1", "extra_sql": ["SELECT 2"],
                       "at": "2026-11-30"}) + "\n"
    first = knowledge.past_questions_from_log([line, "not json\n"], set())
    assert first["q1"]["sql"] == "SELECT 1" and first["q1"]["extra"] == ["SELECT 2"]
    first["q1"]["extra"].append("mutated")
    again = knowledge.past_questions_from_log([line], set())
    assert again["q1"]["extra"] == ["SELECT 2"]  # a fresh list each call
    assert knowledge.past_questions_from_log([line], {"t1"}) == {}


def _old_scores(bm, query):
    out = np.zeros(bm.n)
    q = [t for t in query if t in bm.idf]
    for i, tf in enumerate(bm.tf):
        s = 0.0
        for t in q:
            f = tf.get(t)
            if f:
                s += bm.idf[t] * f * (bm.k1 + 1) / (f + bm.norm[i])
        out[i] = s
    return out


def test_bm25_postings_bit_identical():
    rng = random.Random(7)
    vocab = [f"w{i}" for i in range(60)]
    docs = [[rng.choice(vocab) for _ in range(rng.randint(0, 25))] for _ in range(300)]
    bm = retrieval.BM25(docs, 1.2, 0.75)
    for _ in range(200):
        query = [rng.choice(vocab + ["unknown"]) for _ in range(rng.randint(0, 8))]
        assert np.array_equal(bm.scores(query), _old_scores(bm, query))


def test_key_memo_tracks_list_identity():
    a = [("x", ["hello"])]
    b = [("x", ["changed"])]
    assert retrieval._key(a) == retrieval._key(a)
    assert retrieval._key(a) != retrieval._key(b)
    assert retrieval._key([("x", ["hello"])]) == retrieval._key(a)


def test_mapping_schema_reused_per_content():
    s1 = {"t": {"a": "INT"}}
    m1 = sql_guard._mapping_schema(s1, "postgres")
    assert sql_guard._mapping_schema({"t": {"a": "INT"}}, "postgres") is m1
    assert sql_guard._mapping_schema({"t": {"a": "INT", "b": "TEXT"}}, "postgres") is not m1
    assert sql_guard._mapping_schema(s1, "presto") is not m1
    assert Counter(m1.column_names("t")) == Counter(["a"])
