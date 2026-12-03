"""P1-3 (2 Dec): deterministic example retrieval.

Equal-score examples used to follow YAML / dict insertion order (knowledge.examples_for sorted the fused dict,
retrieval.search argsorted BM25 and sorted RRF / near-exact hits by row position), so one edit in examples.yaml
could reorder unrelated examples. Ties are now broken by a content key of the example (its anchor wording + SQL,
business_rules.example_identity), at every ranking step, for the examples / sql indexes only.

Offline: no LLM, no database, no embedding model (vectors are injected or switched off), nothing written to
outputs/ (retrieval._sync_vectors is replaced; the touched index / cache entries are restored afterwards).
"""

from __future__ import annotations

import os
import random
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gmr_agents.catalog import business_rules  # noqa: E402
from gmr_agents.retrieval import knowledge, retrieval  # noqa: E402

SAT_UNQUALIFIED = ["How many meters are pending SAT?", "Agra mein SAT kitna pending hai"]
SAT_ELIGIBLE = ["How many eligible meters in Kashi are still to pass SAT?", "eligible pending SAT in a project"]


@pytest.fixture
def isolated(monkeypatch):
    """Fresh in-memory indexes; vectors from `vectors` (text -> unit vector) or none (BM25 + fuzzy only)."""
    saved_index, saved_results = dict(retrieval._INDEX), dict(retrieval._RESULTS.data)
    saved_items = dict(knowledge._ITEMS)
    saved_tie = dict(retrieval._TIE_ROWS)
    vectors: dict[str, np.ndarray] = {}
    query: dict[str, np.ndarray] = {}

    def sync(name, texts, owners):
        if not vectors:
            return None
        return np.stack([vectors[t] for t in texts]).astype(np.float32)

    monkeypatch.setattr(retrieval, "_sync_vectors", sync)
    monkeypatch.setattr(retrieval, "_query_vector", lambda q: query.get(q))
    retrieval._INDEX.clear()
    retrieval._RESULTS.data.clear()
    retrieval._TIE_ROWS.clear()
    knowledge._ITEMS.clear()
    yield vectors, query
    retrieval._INDEX.clear()
    retrieval._INDEX.update(saved_index)
    retrieval._RESULTS.data.clear()
    retrieval._RESULTS.data.update(saved_results)
    retrieval._TIE_ROWS.clear()
    retrieval._TIE_ROWS.update(saved_tie)
    knowledge._ITEMS.clear()
    knowledge._ITEMS.update(saved_items)


def _content_key(item: str) -> str:
    return item.split("@", 1)[0]  # synthetic ids 'content@position': the content part is the identity


def _search(items, query, k=10, tie=True, name="p13_test"):
    # A changed source under the same index name is rebuilt in the background while the old index serves
    # (retrieval._index): each call here builds its own index in place.
    retrieval._INDEX.pop(name, None)
    retrieval._RESULTS.data.clear()
    return retrieval.search(name, items, query, k, tie_key=_content_key if tie else None)


# --------------------------------------------------------------------------- #
# retrieval.search: ties ordered by content, not row position
# --------------------------------------------------------------------------- #

TEXTS = {"alpha": "meters pending sat in agra", "bravo": "meters pending sat in agra",
         "charlie": "meters pending sat in agra", "delta": "feeder loss by zone", "echo": "warehouse stock pace"}


def _items(order):
    return [(f"{c}@{p}", [TEXTS[c]]) for p, c in enumerate(order)]


def test_bm25_ties_follow_content_key_in_every_insertion_order(isolated):
    orders = set()
    for perm in [["alpha", "bravo", "charlie", "delta"], ["charlie", "delta", "bravo", "alpha"],
                 ["bravo", "alpha", "delta", "charlie"]]:
        hits = _search(_items(perm), "pending sat agra")
        orders.add(tuple(_content_key(i) for i, _s in hits))
    assert orders == {("alpha", "bravo", "charlie")}


def test_without_tie_key_old_behaviour_follows_position(isolated):
    # Documents the root cause: the same three equal texts come back in a position-dependent order.
    a = [_content_key(i) for i, _s in _search(_items(["alpha", "bravo", "charlie"]), "pending sat agra", tie=False)]
    b = [_content_key(i) for i, _s in _search(_items(["charlie", "bravo", "alpha"]), "pending sat agra", tie=False)]
    assert sorted(a) == sorted(b) == ["alpha", "bravo", "charlie"]
    assert a != b


def test_different_scores_keep_their_order_with_and_without_tie_key(isolated):
    items = [("x@0", ["sat pending meters agra zone"]), ("y@1", ["sat pending"]), ("z@2", ["agra zone wise sat"]),
             ("w@3", ["feeder loss"])]
    with_tie = _search(items, "sat pending agra zone wise", tie=True)
    without = _search(items, "sat pending agra zone wise", tie=False)
    assert with_tie == without
    assert len({round(s, 12) for _i, s in with_tie}) == len(with_tie)  # no ties here at all


def test_repeated_search_identical(isolated):
    items = _items(["bravo", "alpha", "charlie", "delta", "echo"])
    first = _search(items, "pending sat agra")
    for _ in range(50):
        assert _search(items, "pending sat agra") == first


def test_dense_ties_follow_content_key(isolated):
    vectors, query = isolated
    rng = np.random.default_rng(7)
    for t in set(TEXTS.values()):
        v = rng.normal(size=8)
        vectors[t] = v / np.linalg.norm(v)
    query["qqqq"] = vectors[TEXTS["alpha"]]  # identical texts -> identical cosine 1.0
    got = set()
    for perm in [["alpha", "bravo", "charlie", "echo"], ["echo", "charlie", "bravo", "alpha"]]:
        retrieval._INDEX.clear()
        hits = _search(_items(perm), "qqqq")  # BM25 finds nothing for "qqqq"; only the dense leg ranks
        got.add(tuple(_content_key(i) for i, _s in hits[:3]))
    assert got == {("alpha", "bravo", "charlie")}


def test_near_exact_ties_follow_content_key(isolated):
    got = set()
    for perm in [["bravo", "charlie", "alpha"], ["alpha", "charlie", "bravo"]]:
        hits = _search(_items(perm), "meters pending sat in agra")
        assert all(s >= 10 for _i, s in hits[:3])
        got.add(tuple(_content_key(i) for i, _s in hits[:3]))
    assert got == {("alpha", "bravo", "charlie")}


def test_empty_items_and_query(isolated):
    assert retrieval.search("p13_test", [], "anything", 5, tie_key=_content_key) == []
    assert retrieval.search("p13_test", _items(["alpha"]), "  ", 5, tie_key=_content_key) == []


# --------------------------------------------------------------------------- #
# Example identity / tie keys
# --------------------------------------------------------------------------- #

def test_identity_is_content_based_and_ignores_extra_wordings_and_note():
    a = {"q": ["How many meters?", "meters count"], "sql": "SELECT 1", "note": "x"}
    b = {"q": ["How many  METERS?", "other wording"], "sql": "select   1", "note": "changed note"}
    c = {"q": ["How many meters?"], "sql": "SELECT 2"}
    assert business_rules.example_identity(a) == business_rules.example_identity(b)
    assert business_rules.example_identity(a) != business_rules.example_identity(c)
    assert business_rules.example_identity({"q": "single", "sql": "SELECT 1"}) == \
        business_rules.example_identity({"q": ["single"], "sql": "SELECT 1"})
    assert len(business_rules.example_identity({"sql": "SELECT 1"})) == 40  # no wording: still a key


def test_identity_stable_across_processes():
    code = ("from gmr_agents.catalog import business_rules as b; "
            "print(b.example_identity({'q': ['How many meters are pending SAT?'], 'sql': 'SELECT 1'}))")
    outs = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout.strip() for seed in ("1", "2")}
    assert len(outs) == 1 and len(outs.pop()) == 40


def test_tie_keys_duplicates_missing_and_empty(monkeypatch):
    dup = {"q": ["same"], "sql": "SELECT 1"}
    exs = [dict(dup), {"q": ["other"], "sql": "SELECT 2"}, dict(dup)]
    monkeypatch.setattr(business_rules, "examples", lambda: exs)
    keys = knowledge.example_tie_keys()
    assert keys["0"][0] == keys["2"][0] and keys["0"] < keys["2"]  # duplicates: position decides, stably
    assert keys["999"] > max(keys["0"], keys["1"], keys["2"])     # an id past the end sorts last, no KeyError
    assert keys["x"] > keys["1"]
    monkeypatch.setattr(business_rules, "examples", lambda: [])
    empty = knowledge.example_tie_keys()
    assert len(empty) == 0 and empty["0"][1] == 1 << 30


# --------------------------------------------------------------------------- #
# Real examples.yaml (BM25 + fuzzy; embeddings switched off so the test is offline)
# --------------------------------------------------------------------------- #

PROBES = SAT_UNQUALIFIED + SAT_ELIGIBLE + [
    "MI pace vs stock by warehouse", "feeder loss", "meter to feeder mapping", "Which project has the most meters pending SAT?",
    "zone wise installations in Agra last month", "SAT pending meters", "non-SAT meters project wise",
    "complaints open by category", "how many meters installed today", "warehouse stock of single phase meters",
    "kashi zone wise consumer meters", "DT meter installation progress", "top 5 technicians by installs"]


def _identities(ids):
    exs = business_rules.examples()
    return [business_rules.example_identity(exs[int(i)]) for i in ids]


def test_examples_for_repeatable(isolated):
    for q in PROBES:
        first = knowledge.examples_for(q, 6)
        for _ in range(5):
            retrieval._RESULTS.data.clear()
            assert knowledge.examples_for(q, 6) == first


def test_examples_for_independent_of_yaml_order(isolated, monkeypatch):
    real = business_rules.examples()
    base = {q: _identities(knowledge.examples_for(q, 6)) for q in PROBES}
    for seed in (1, 2):
        shuffled = real[:]
        random.Random(seed).shuffle(shuffled)
        monkeypatch.setattr(business_rules, "examples", lambda s=shuffled: s)
        retrieval._INDEX.clear()
        retrieval._RESULTS.data.clear()
        knowledge._ITEMS.clear()
        for q in PROBES:
            ids = knowledge.examples_for(q, 6)
            assert [business_rules.example_identity(shuffled[int(i)]) for i in ids] == base[q], q


def _ex_index(first_q: str) -> str:
    return next(str(i) for i, e in enumerate(business_rules.examples())
                if (e["q"][0] if isinstance(e["q"], list) else e["q"]) == first_q)


E63 = "How many installed meters have not yet cleared SAT?"     # installed_not_sat = eligible pending + not yet due
E125 = "How many eligible meters in Kashi are still to pass SAT?"  # eligible pending only


@pytest.mark.parametrize("q", SAT_UNQUALIFIED)
def test_unqualified_pending_sat_leads_with_whole_plus_split(isolated, q):
    ids = knowledge.examples_for(q, 6)
    assert ids[0] == _ex_index(E63)
    e125 = _ex_index(E125)
    assert e125 not in ids or ids.index(e125) > 0
    assert business_rules.pick_examples(None, q, 3)[0]["q"][0] == E63


@pytest.mark.parametrize("q", SAT_ELIGIBLE)
def test_explicit_eligible_pending_keeps_eligible_only_example(isolated, q):
    assert knowledge.examples_for(q, 6)[0] == _ex_index(E125)


def test_e63_sql_is_whole_plus_split():
    sql = business_rules.examples()[int(_ex_index(E63))]["sql"]
    assert "installed_not_sat" in sql and "eligible_pending_sat" in sql and "not_yet_due" in sql
