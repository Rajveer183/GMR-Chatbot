"""BM25 table retrieval -- narrows the SQL planner's schema context from
the full domain catalog (64 MDM / 32 WFM tables as of this writing) down
to the top-K tables most textually relevant to a given question, before
the planner ever sees a schema at all.

Added after the table-coverage expansion made the full-catalog prompt
large enough to genuinely confuse the planner between similarly-shaped
tables -- a real, reproduced failure, not a hypothetical one:
"gold_meter_installation_pending_stage_snapshot" (no SAT column at all)
vs "gold_mi_installation_day_agg" (the real is_non_sat_pending column) are
both plausible-sounding for a "SAT pending" question purely from their
names, and the planner picked the wrong one on some runs when both (and
another 30 tables) were in front of it at once. Scoping to a shortlist
before planning even starts should make that class of mix-up much rarer.

Deliberately dependency-free (no rank_bm25/sklearn): a from-scratch Okapi
BM25 implementation over a per-table "document" built from that table's
own name, column names, real sample values, and any schema_catalog.py
column hint -- the same real vocabulary already used elsewhere in this
app (router.py's own keyword signal), just scored per-table instead of
per-domain.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter

from gmr_agents.schema_catalog import _COLUMN_HINTS, TABLE_DESCRIPTIONS, TableMeta

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Same principle as router.py's own vocabulary builder (see its module
# docstring): a geo-hierarchy or project/discom column's real VALUES
# ("VARANASI II", "agra", "dvvnl") are shared across nearly every table in
# a domain, not specific to any one of them -- including them in the
# retrieval document adds volume without adding discrimination. Verified
# live: "How many complaints are there in the VARANASI II zone?" ranked
# unified_complaints/unified_active_complaints (the only two tables that
# actually match "complaints") BELOW several completely unrelated
# installation/revenue tables, purely because "varanasi"+"ii" each
# appeared in ~20 of the other 30 tables' sampled zone values too. The
# column NAME itself is still included (a "which zone" question still
# needs to find tables that HAVE a zone column) -- only the values are
# excluded here, since picking the exact filter value is prompt_context's
# job, not retrieval's.
_GEO_HIERARCHY_COLUMNS = {
    "zone", "circle", "division", "sub_division", "discom_code", "cluster",
    "project", "trimmed_project", "discom",
}

# Kept generous on purpose: a genuinely ambiguous question still needs to
# see BOTH sides of a summary/detail table pair (e.g. low_voltage_pockets /
# low_voltage_pockets_meters), which share most of their vocabulary and so
# both tend to score similarly -- too small a K risks silently dropping
# the one the question actually needed. See prompts.py rule 14's own
# summary-vs-detail preference logic, which still needs both to be visible
# to choose between them.
DEFAULT_TOP_K = 12
_BM25_K1 = 1.5
_BM25_B = 0.75


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _table_document(table: TableMeta) -> list[str]:
    """Every real, searchable token for one table -- its own name and
    column names (whole AND split on "_", the same way router.py's
    keyword vocabulary is, since "age_120_plus" as one phrase rarely
    matches a question verbatim but "age"/"120"/"plus" inside it does),
    any real sample values (so a question using the actual STORED value
    finds the right table even when the column name alone wouldn't), any
    column hint from schema_catalog.py's _COLUMN_HINTS (e.g. "SAT (Site
    Acceptance Test)" attached to is_non_sat_pending), and this table's own
    TABLE_DESCRIPTIONS one-liner -- this is what actually lets "technician
    productivity" tell gold_om_* (complaint-handling) apart from gold_mi_*
    (installation): those two table families share almost every column
    name, and only the description spells out which KIND of productivity
    each one counts."""
    parts: list[str] = [table.table_name]
    description = TABLE_DESCRIPTIONS.get(table.table_name)
    if description:
        parts.append(description)
    for c in table.columns:
        parts.append(c.column_name)
        if c.sample_values and c.column_name not in _GEO_HIERARCHY_COLUMNS:
            parts.extend(str(v) for v in c.sample_values)
        hint = _COLUMN_HINTS.get((table.table_name, c.column_name))
        if hint:
            parts.append(hint)

    tokens: list[str] = []
    for part in parts:
        tokens.extend(_tokenize(part))
        for frag in str(part).split("_"):
            tokens.extend(_tokenize(frag))
    return tokens


def retrieve_tables(
    question: str, tables: list[TableMeta], k: int = DEFAULT_TOP_K, *, trace_id: str = "",
) -> list[TableMeta]:
    """Okapi BM25 over `tables`' own per-table documents, returns the
    top-k tables most relevant to `question`. Falls back to returning
    ALL of `tables` (retrieval effectively disabled for this one call)
    whenever there's no real signal to rank on -- either the domain
    already has k or fewer tables (nothing to narrow), the question has
    no tokens at all, or literally every table scores zero (a question
    using vocabulary that textually matches nothing real is exactly the
    shape the zero-signal router shortcut already routes to "unclear"
    before this is ever reached -- but if it IS reached, narrowing
    blindly here could only ever remove capability, never add it)."""
    if len(tables) <= k:
        return list(tables)

    query_tokens = _tokenize(question)
    if not query_tokens:
        return list(tables)

    docs = [_table_document(t) for t in tables]
    doc_freqs = [Counter(doc) for doc in docs]
    doc_lens = [len(doc) for doc in docs]
    avg_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 0.0
    n_docs = len(docs)

    df: Counter = Counter()
    for freqs in doc_freqs:
        df.update(freqs.keys())

    idf = {
        term: math.log((n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5) + 1)
        for term in set(query_tokens)
    }

    scores: list[float] = []
    for freqs, dl in zip(doc_freqs, doc_lens):
        score = 0.0
        dl = dl or 1
        for term in query_tokens:
            f = freqs.get(term, 0)
            if f == 0:
                continue
            numerator = f * (_BM25_K1 + 1)
            denominator = f + _BM25_K1 * (1 - _BM25_B + _BM25_B * dl / (avg_len or 1))
            score += idf.get(term, 0.0) * (numerator / denominator)
        scores.append(score)

    if max(scores, default=0.0) <= 0.0:
        log.info("[%s] retrieval: no table scored above zero -- falling back to the full catalog.", trace_id)
        return list(tables)

    ranked_idx = sorted(range(n_docs), key=lambda i: scores[i], reverse=True)[:k]
    retrieved = [tables[i] for i in ranked_idx]
    log.info(
        "[%s] retrieval: top-%d of %d tables -- %s", trace_id, k, n_docs,
        [tables[i].table_name for i in ranked_idx],
    )
    return retrieved
