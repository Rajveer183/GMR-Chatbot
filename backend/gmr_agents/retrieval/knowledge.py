"""Everything the chatbot knows, indexed for hybrid retrieval (schema/retrieval.py).

    examples  verified question -> SQL patterns: every phrasing + note   (examples.yaml)
    sql       the same examples by their SQL: tables, columns, functions (examples.yaml)
    topics    KPI rule areas: title, description, keywords               (business_rules.yaml)
    glossary  KPI / term definitions                                     (business_rules.yaml)
    charts    when each chart type fits                                  (charts.yaml)
    tables    every catalog table as a DATA CARD: purpose, engine, rows, real date
              range, dimensions with real values, measures   (catalog + data skeleton)
    values    every geography path + every real dimension-value combination (data skeleton)
    columns   every catalog column: table, label, meaning, type and its
              REAL sample values ("SEIPL", "Meter Burnt", "EDD CHUNAR")   (live catalog + table_metadata.yaml)
    questions the question bank + every question answered with SQL, and that SQL
                                                                         (questions.yaml + logs/questions.jsonl)

Each index is cached on disk (vectors) and in memory (BM25), keyed by a hash of
its texts, so it is rebuilt only when its source changes (a YAML edit or a
catalog refresh). Queries are expanded with business_rules.yaml
retrieval_synonyms for recall; the plain question drives reranking and fuzzy
near-exact matching.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import time

from shared import config
from gmr_agents.catalog import business_rules
from gmr_agents.retrieval import retrieval
from gmr_agents.catalog.table_metadata import SCHEMA_NAMES, SCHEMA_RE

log = logging.getLogger(__name__)

_SQL_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SQL_KEYWORDS = {
    "select", "from", "where", "and", "or", "not", "as", "on", "by", "group", "order", "desc", "asc", "limit", "case",
    "when", "then", "else", "end", "is", "null", "in", "with", "union", "all", "distinct", "having", "between",
    *SCHEMA_NAMES, "filter", "over", "partition", "true", "false", "interval", "date",
    "current_date", "join", "left", "cross", "like", "numeric", "int", "text",
}


# --------------------------------------------------------------------------- #
# Items per index: [(item id, [texts])]
# --------------------------------------------------------------------------- #

def _sql_terms(sql: str) -> str:
    """The tables, columns and functions a query uses, as plain words."""
    seen: list[str] = []
    for w in _SQL_WORD.findall(str(sql)):
        lw = w.lower()
        if lw not in _SQL_KEYWORDS and lw not in seen and not lw.isdigit():
            seen.append(lw)
    return " ".join(seen).replace("_", " ")


def sql_items() -> list[tuple[str, list[str]]]:
    items = []
    for i, ex in enumerate(business_rules.examples()):
        if business_rules._code_routed_example(ex):
            continue  # see business_rules._code_routed_example
        texts = [_sql_terms(ex["sql"])] + [_sql_terms(e.get("sql", "")) for e in ex.get("extra") or []]
        items.append((str(i), [t for t in texts if t]))
    return items


def glossary_items() -> list[tuple[str, list[str]]]:
    return [(key, [f"{key.replace('_', ' ')}: {text}"]) for key, text in business_rules.glossary().items()]


def chart_items() -> list[tuple[str, list[str]]]:
    data = business_rules._load(business_rules.CHARTS_PATH)
    return [(str(c.get("type")), [f"{c.get('type')}: {c.get('when', '')}", str(c.get("example", ""))])
            for c in data.get("charts") or [] if c.get("type")]


def _catalog_tables():
    from gmr_agents.catalog.catalog import get_catalog

    tables = []
    for domain in ("wfm", "mdm"):
        try:
            tables.extend(get_catalog(domain).list_tables())
        except Exception:
            continue
    return tables


def _cards() -> dict[str, dict]:
    from gmr_agents.retrieval import data_skeleton

    return {c["table"]: c for c in data_skeleton.load().get("tables") or []}


def table_card(name: str) -> str:
    """One line describing a table from its data skeleton: purpose, engine, rows,
    date range, key dimensions with real values, measures."""
    from gmr_agents.catalog.table_metadata import TABLE_DESCRIPTIONS

    card = _cards().get(name, {})
    bits = [f"{name} [{card.get('engine', '?')}, {card.get('rows', '?')} rows]: {TABLE_DESCRIPTIONS.get(name, '')}".strip()]
    if card.get("dates"):
        bits.append("dates " + "; ".join(f"{c} {v[0]}..{v[1]}" for c, v in card["dates"].items() if v))
    if card.get("dimensions"):
        bits.append("dims " + "; ".join(f"{c}={'/'.join(map(str, v[:6]))}" for c, v in list(card["dimensions"].items())[:8]))
    if card.get("measures"):
        bits.append("measures " + ", ".join(card["measures"][:10]))
    if card.get("keys"):
        bits.append("row = one " + " x ".join(card["keys"][:8]))
    if card.get("joins"):
        bits.append("joins " + "; ".join(card["joins"][:3]))
    return " | ".join(bits)


def table_items() -> list[tuple[str, list[str]]]:
    from gmr_agents.catalog.table_metadata import CODE_ROUTED_TABLES

    items = []
    for t in _catalog_tables():
        if t.table_name in CODE_ROUTED_TABLES:
            continue
        cols = ", ".join(c.column_name.replace("_", " ") for c in t.columns)
        from gmr_agents.catalog import schema_dictionary

        items.append((t.table_name, [table_card(t.table_name), cols[:1500],
                                     *[x for x in schema_dictionary.text_for_index(t.table_name) if x.strip()]]))
    return items


def value_items() -> list[tuple[str, list[str]]]:
    """Every geography path and every real dimension-value combination (data skeleton)."""
    from gmr_agents.retrieval import data_skeleton

    skel = data_skeleton.load()
    items = []
    for i, g in enumerate(skel.get("geography") or []):
        path = " > ".join(f"{k} {v}" for k, v in g.items() if v)
        items.append((f"geo:{i}", [path]))
    for card in skel.get("tables") or []:
        for j, combo in enumerate(card.get("combos") or []):
            text = ", ".join(f"{k}={v}" for k, v in combo.items() if v)
            if text:
                items.append((f"{card['table']}:{j}", [f"{card['table']}: {text}"]))
    return items


def column_items() -> list[tuple[str, list[str]]]:
    from gmr_agents.catalog.table_metadata import CODE_ROUTED_TABLES, COLUMN_HINTS

    items = []
    for t in _catalog_tables():
        if t.table_name in CODE_ROUTED_TABLES:
            continue
        for c in t.columns:
            hint = COLUMN_HINTS.get((t.table_name, c.column_name), "")
            texts = [f"{c.header_label} ({c.column_name.replace('_', ' ')}) in {t.table_name.replace('_', ' ')}"
                     f"{': ' + hint if hint else ''} [{c.sql_type}]"]
            if c.sample_values:
                texts.append("values: " + ", ".join(str(v) for v in c.sample_values[:25]))
            items.append((f"{t.table_name}.{c.column_name}", texts))
    return items


_PAST_SQL: dict[str, dict] = {}

# Past answered questions shipped with the code (scripts/export_past_questions.py writes it from
# a questions.jsonl), so a fresh server -- whose own log starts empty -- gets the same hints.
SHIPPED_PAST_QUESTIONS_PATH = os.path.join(os.path.dirname(business_rules.PATH), "past_questions.json")
_SHIPPED: dict = {"mtime": None, "items": []}


def _question_key(question: str) -> str:
    return re.sub(r"\s+", " ", question.lower())


def rejected_trace_ids() -> set[str]:
    """Reviewed wrong answers (catalog/data/rejected_answers.yaml): never offered as a past answer."""
    path = os.path.join(os.path.dirname(business_rules.PATH), "rejected_answers.yaml")
    if not os.path.exists(path):
        return set()
    return {str(r.get("trace_id")) for r in (business_rules._load(path).get("rejected") or [])
            if isinstance(r, dict) and r.get("trace_id")}


def past_questions_from_log(lines: list[str], rejected: set[str]) -> dict[str, dict]:
    """question key -> {question, resolved, sql, extra, trace_id, at} for every log line that
    answered with SQL and rows (refusals, errors, empty results and rejected answers left out).
    A question asked again keeps its first position and its latest answer."""
    seen: dict[str, dict] = {}
    memo: dict[str, tuple | None] = {}
    for line in lines:
        # A log line never changes once written: its parsed fields are reused from the previous call
        # (the same ~3,000 lines were json-parsed again each time the 'questions' items expired).
        rec = memo.get(line, _UNSEEN)
        if rec is _UNSEEN:
            rec = _LOG_LINE_MEMO.get(line, _UNSEEN)
            if rec is _UNSEEN:
                rec = _parse_log_line(line)
            memo[line] = rec
        if rec is None or rec[3] in rejected:
            continue
        q, resolved, sql, trace_raw, extra, trace_id, at = rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6]
        seen[_question_key(q)] = {"question": q, "resolved": resolved, "sql": sql,
                                  "extra": list(extra) if isinstance(extra, list) else extra,
                                  "trace_id": trace_id, "at": at}
    _LOG_LINE_MEMO.clear()
    _LOG_LINE_MEMO.update(memo)
    return seen


_LOG_LINE_MEMO: dict[str, tuple | None] = {}
_UNSEEN = object()


def _parse_log_line(line: str) -> tuple | None:
    """(question, resolved, sql, str(trace_id) for the rejected check, extra_sql, trace_id, at) of a log line
    that answered with SQL and rows; None for refusals, errors, empty results and unreadable lines."""
    try:
        r = json.loads(line)
    except ValueError:
        return None
    q = str(r.get("question") or "").strip()
    if not q or r.get("refused") or r.get("error") or not r.get("sql") or not r.get("rows"):
        return None
    extra = r.get("extra_sql") or []
    return (q, r.get("resolved_question") or "", r["sql"], str(r.get("trace_id")), extra,
            str(r.get("trace_id") or ""), r.get("at") or "")


def _shipped_past_questions() -> list[dict]:
    """catalog/data/past_questions.json, re-read only when the file changes."""
    try:
        mtime = os.path.getmtime(SHIPPED_PAST_QUESTIONS_PATH)
    except OSError:
        return []
    if _SHIPPED["mtime"] != mtime:
        try:
            with open(SHIPPED_PAST_QUESTIONS_PATH, encoding="utf-8") as fh:
                items = (json.load(fh) or {}).get("questions") or []
        except (OSError, ValueError):
            log.warning("knowledge: %s unreadable -- shipped past questions skipped",
                        SHIPPED_PAST_QUESTIONS_PATH, exc_info=True)
            items = []
        _SHIPPED.update(mtime=mtime, items=[i for i in items if isinstance(i, dict)])
    return _SHIPPED["items"]


def _tail_lines(path: str, n: int) -> list[str]:
    """open(path).readlines()[-n:] without reading the whole file: questions.jsonl is ~50 MB and this
    runs on the question path each time the 'questions' index items expire (RETRIEVAL_ITEMS_TTL).
    Reads 1 MB blocks from the end until n+1 line breaks are in hand, cuts just after the first one
    (a line boundary, so also a UTF-8 character boundary) and splits the rest exactly as text-mode
    readlines() would (universal newlines). The result is a suffix of the file's lines at least n long,
    so its last n lines are the same."""
    if n <= 0:
        with open(path, encoding="utf-8") as fh:
            return fh.readlines()[-n:]
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        pos = fh.tell()
        blocks: list[bytes] = []
        breaks = 0
        while pos > 0 and breaks <= n:
            step = min(1 << 20, pos)
            pos -= step
            fh.seek(pos)
            block = fh.read(step)
            breaks += block.count(b"\n")
            blocks.append(block)
    buf = b"".join(reversed(blocks))
    if pos > 0:
        buf = buf[buf.index(b"\n") + 1:]
    return io.TextIOWrapper(io.BytesIO(buf), encoding="utf-8").readlines()[-n:]


_BANK: dict = {"stamp": None, "questions": []}


def _bank_questions(path: str) -> list[str]:
    """The question bank's wordings (sections -> [{q}]), in file order; the YAML is parsed again only when
    the file changes (it was re-parsed, ~0.3 s, every time the 'questions' index items expired)."""
    import yaml

    try:
        st = os.stat(path)
    except OSError:
        return []
    stamp = (path, st.st_mtime_ns, st.st_size)
    if _BANK["stamp"] != stamp:
        try:
            sections = (yaml.safe_load(open(path, encoding="utf-8")) or {}).get("sections") or {}
        except OSError:
            sections = {}
        questions = [str(item.get("q") or "").strip() for group in sections.values() for item in group or []]
        _BANK.update(stamp=stamp, questions=questions)
    return _BANK["questions"]


def question_items() -> list[tuple[str, list[str]]]:
    """Every question the chatbot has answered with SQL: the shipped set
    (catalog/data/past_questions.json) and this server's own log (outputs/logs/questions.jsonl,
    newest PAST_QUESTIONS_MAX; refusals, errors and empty results left out; its newer answer
    wins), plus the question bank (PREWARM_QUESTIONS_FILE) -- each with its asked and resolved
    wording. The SQL that answered it is kept in _PAST_SQL for past_questions_for()."""
    seen: dict[str, dict] = {}
    rejected = rejected_trace_ids()
    for item in _shipped_past_questions():
        q = str(item.get("question") or "").strip()
        if not q or not item.get("sql") or str(item.get("trace_id")) in rejected:
            continue
        seen[_question_key(q)] = {"question": q, "resolved": item.get("resolved") or "",
                                  "sql": item["sql"], "extra": item.get("extra") or []}
    path = os.path.join(config.LOG_DIR, "questions.jsonl")
    try:
        lines = _tail_lines(path, config.PAST_QUESTIONS_MAX)
    except OSError:
        lines = []
    for key, v in past_questions_from_log(lines, rejected).items():
        seen[key] = {"question": v["question"], "resolved": v["resolved"], "sql": v["sql"], "extra": v["extra"]}
    bank = config.PREWARM_QUESTIONS_FILE
    bank = bank if os.path.isabs(bank) else os.path.join(config.PROJECT_ROOT, bank)
    for q in _bank_questions(bank):
        key = _question_key(q)
        if q and key not in seen:
            seen[key] = {"question": q, "resolved": "", "sql": None, "extra": []}
    _PAST_SQL.clear()
    _PAST_SQL.update(seen)
    return [(key, [v["question"]] + ([v["resolved"]] if v["resolved"] and v["resolved"] != v["question"] else []))
            for key, v in seen.items()]


def kpi_chunks() -> dict:
    """kpi_definitions.yaml as logical-unit chunks (schema/chunking.py), by id.
    Rebuilt when the YAML file changes."""
    import os

    from gmr_agents.retrieval import chunking

    path = os.path.join(os.path.dirname(business_rules.PATH), "kpi_definitions.yaml")
    mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
    if _KPI_CHUNKS.get("mtime") != mtime:
        data = business_rules._load(path) if mtime else {}
        chunks = chunking.chunk_document(data or {}, min_tokens=config.CHUNK_MIN_TOKENS,
                                         max_tokens=config.CHUNK_MAX_TOKENS)
        _KPI_CHUNKS.update(mtime=mtime, by_id={c.chunk_id: c for c in chunks})
    return _KPI_CHUNKS["by_id"]


_KPI_CHUNKS: dict = {}


def kpi_items() -> list[tuple[str, list[str]]]:
    return [(cid, [c.text]) for cid, c in kpi_chunks().items()]


_SOURCES = {
    "examples": business_rules._example_items,
    "sql": sql_items,
    "topics": business_rules._topic_items,
    "glossary": glossary_items,
    "charts": chart_items,
    "tables": table_items,
    "columns": column_items,
    "questions": question_items,
    "values": value_items,
    "kpis": kpi_items,
}
INDEXES = tuple(_SOURCES)
_ITEMS: dict[str, tuple[float, list]] = {}


def items(index: str) -> list[tuple[str, list[str]]]:
    """Index items, memoised for RETRIEVAL_ITEMS_TTL seconds (the YAML sources
    themselves reload only when their file changes; the catalog refreshes hourly)."""
    now = time.monotonic()
    cached = _ITEMS.get(index)
    if cached and now - cached[0] < config.RETRIEVAL_ITEMS_TTL:
        return cached[1]
    built = _SOURCES[index]()
    _ITEMS[index] = (now, built)
    return built


def search(index: str, question: str, k: int, debug: list | None = None, allow=None) -> list[tuple[str, float]]:
    tie = example_tie_keys().__getitem__ if index in _EXAMPLE_INDEXES else None
    return retrieval.search(index, items(index), business_rules.expand_query(question), k, rerank_query=question,
                            debug=debug, allow=allow, tie_key=tie)


class _TieKeys(dict):
    """example id -> (content key, position); an id that is not a current example (an index trailing a
    hot-reloaded YAML) sorts after every example, by its text. `version` (a hash of every key) is the
    retrieval cache identity of this ordering."""

    version = ""

    def __missing__(self, item: str) -> tuple[str, int]:
        return ("~" + str(item), 1 << 30)


_TIE_MEMO: dict = {"src": None, "keys": _TieKeys()}


def example_tie_keys() -> _TieKeys:
    """Equal-score order of examples (P1-3): a hash of each example's own anchor wording and SQL
    (business_rules.example_identity), so a tie no longer follows YAML position -- inserting, removing or
    rewording one example cannot reorder two OTHER examples that tie. Extra phrasings / a note can be added
    without moving an example. True duplicates (same anchor and SQL) fall back to their position, the only
    order left between identical content. Rebuilt when examples.yaml is reloaded."""
    exs = business_rules.examples()
    # The example dicts live until examples.yaml is reloaded (held below, so their ids cannot be reused).
    sig = tuple(map(id, exs))
    if _TIE_MEMO["src"] != sig:
        keys = _TieKeys((str(i), (business_rules.example_identity(ex), i)) for i, ex in enumerate(exs))
        keys.version = hashlib.sha1(json.dumps(sorted(keys.items())).encode("utf-8")).hexdigest()
        _TIE_MEMO.update(src=sig, keys=keys, held=exs)
    return _TIE_MEMO["keys"]


# Indexes whose items are examples (ids = positions in examples.yaml) -- the only ones given a content tie-break.
_EXAMPLE_INDEXES = ("examples", "sql")


def warm_all() -> dict[str, int]:
    """Build/refresh every index (startup): texts indexed per index."""
    return retrieval.warm({name: items(name) for name in INDEXES})


# --------------------------------------------------------------------------- #
# What the pipeline asks for
# --------------------------------------------------------------------------- #

def examples_for(question: str, k: int) -> list[str]:
    """Example ids: the wording match fused with the SQL-pattern match (RRF)."""
    rrf_k = config.RETRIEVAL_RRF_K
    fused: dict[str, float] = {}
    tie = example_tie_keys()
    for weight, hits in ((1.0, search("examples", question, k * 2)),
                         (config.RETRIEVAL_SQL_WEIGHT, search("sql", question, k * 2))):
        for rank, (item, score) in enumerate(hits):
            # Near-exact wording matches (score >= 10) keep their lead.
            fused[item] = fused.get(item, 0.0) + (score if score >= 10 else 0.0) + weight / (rrf_k + rank + 1)
    # Equal fused scores: the example's content key, not dict / YAML insertion order (P1-3).
    return [i for i, _s in sorted(fused.items(), key=lambda kv: (-kv[1], tie[kv[0]]))[:k]]


def schema_hints(question: str, tables: list[str] | None = None) -> str:
    """The catalog columns most relevant to the question -- with their real values --
    as short lines for the SQL prompt ('oem in gold_meter_defect_event_day_agg:
    AEW, CAP, HPL, SEIPL'). Restricted to `tables` when given -- as a pre-filter, so
    columns of other tables never crowd the chosen tables' columns out."""
    wanted = set(tables or [])
    allow = {item for item, _t in items("columns") if item.split(".", 1)[0] in wanted} if wanted else None
    lines = []
    for item, _score in search("columns", question, config.SCHEMA_HINT_COLUMNS, allow=allow):
        table, column = item.split(".", 1)
        values = next((t for t in retrieval.item_texts("columns", item) if t.startswith("values: ")), "")
        lines.append(f"- {table}.{column}{(' -> ' + _whole_values(values[8:], 192)) if values else ''}")
    values = value_hints(question, config.VALUE_HINTS)
    if values:
        # Reference spellings only: a combination row like 'oem=HPL, progress_category=FEEDER' matched on
        # 'oem' once turned 'oem wise meters installed' into a FEEDER-only query.
        lines.append("stored value spellings (reference only -- filter on a value ONLY if the question names it): "
                     + " || ".join(values))
    return "\n".join(lines)


def _whole_values(values: str, max_chars: int) -> str:
    """A ', '-joined value list cut only between values, never inside one (a cut at a
    fixed length sent partial spellings such as 'S2DLC1' that a filter could copy;
    measured: 9 of 162 value lists, 7 of 33 eval prompts)."""
    if len(values) <= max_chars:
        return values
    parts = values.split(", ")
    kept: list[str] = []
    for p in parts:
        if len(", ".join([*kept, p])) > max_chars:
            break
        kept.append(p)
    return ", ".join(kept) + f", ... (+{len(parts) - len(kept)} more)"


_TABLE_REF = re.compile(rf"\b{SCHEMA_RE}\.\"?([A-Za-z0-9_]+)")


def _norm_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", str(sql).lower()).strip()


_GUARD_OK: dict[str, bool] = {}


def _passes_guard(sql: str) -> bool:
    """A past answer is replayed as a hint only if TODAY's safety check still accepts its
    SQL -- the checks grow (verified live: a cross-joined 9-row 'mi pace vs stock category
    wise' answer kept being copied after the check that rejects it was added)."""
    key = _norm_sql(sql)
    if key not in _GUARD_OK:
        from gmr_agents.catalog.catalog import get_catalog
        from gmr_agents.guards import sql_guard

        try:
            _GUARD_OK[key] = any(sql_guard.check_sql_safety(sql, get_catalog(d))["ok"] for d in ("wfm", "mdm"))
        except Exception:
            log.warning("past question: safety re-check failed -- left out", exc_info=True)
            _GUARD_OK[key] = False
    return _GUARD_OK[key]


def past_questions_for(question: str, k: int, tables: list[str] | None = None) -> list[dict]:
    """The k most similar past ANSWERED questions with the SQL that answered them
    (episodic memory: adapt-don't-copy patterns, after the verified examples).

    Retrieved only when it can help (measured on 296 logged questions: 21% of hints
    repeated a verified example's SQL, 24% used tables outside the question's schema --
    and the retrieval score could not tell them from useful ones):
      * `tables` (the prompt's schema tables) is a metadata filter: a past SQL on other
        tables is left out -- the query writer cannot see their columns, so copying it
        invites unknown-column errors;
      * a past SQL identical to a verified example is left out -- the example (semantic
        memory, hand-verified) is already in the prompt."""
    items("questions")  # make sure _PAST_SQL is loaded
    wanted = {t.lower() for t in tables or []}
    verified = {_norm_sql(e.get("sql") or "") for e in business_rules.examples()}
    out = []
    for key, score in search("questions", question, k * 4):
        past = _PAST_SQL.get(key)
        if not past or not past.get("sql") or score < config.PAST_QUESTIONS_MIN_SCORE:
            continue
        if _norm_sql(past["sql"]) in verified:
            continue
        used = {t.lower() for t in _TABLE_REF.findall(past["sql"])}
        if wanted and not (used and used <= wanted):
            continue
        # The safety re-check (a full parse + column resolution) last: only SQL that passed the cheap filters.
        if not _passes_guard(past["sql"]):
            continue
        out.append({**past, "score": round(score, 3)})
        if len(out) >= k:
            break
    return out


def value_hints(question: str, k: int) -> list[str]:
    """Stored values (geography paths / dimension combinations) matching the question --
    exact spellings and their parents, e.g. 'project kashi > zone mirzapur > division edd chunar'."""
    return [t for item, _s in search("values", question, k) for t in retrieval.item_texts("values", item)][:k]


def compact_table_card(name: str) -> str:
    """A table card without real values: purpose, engine, date range (months), dimension and
    measure names. Enough to choose tables; the SQL step gets the real stored values through
    the column hints. A/B on 20 live paraphrased / Hinglish questions: -10% tokens per
    question (triage prompt 4.5k -> 3.9k), tables matching the verified SQL 15 -> 16, repairs 2 -> 0."""
    from gmr_agents.catalog.table_metadata import TABLE_DESCRIPTIONS

    card = _cards().get(name, {})
    bits = [f"{name} [{card.get('engine', '?')}]: {TABLE_DESCRIPTIONS.get(name, '')}".strip()]
    if card.get("dates"):
        bits.append("dates " + "; ".join(f"{c} {str(v[0])[:7]}..{str(v[1])[:7]}" for c, v in card["dates"].items() if v))
    if card.get("dimensions"):
        bits.append("dims " + ", ".join(list(card["dimensions"])[:8]))
    if card.get("measures"):
        bits.append("measures " + ", ".join(card["measures"][:6]))
    return " | ".join(bits)


def table_hints(question: str, k: int) -> str:
    """The k most relevant tables as compact one-line cards (for the understanding step)."""
    return "\n".join(f"- {compact_table_card(t)}" for t in tables_for(question, k))


_KNOWN_VALUES: dict = {}


def known_value(value: str, exact: bool = False) -> bool:
    """Is this string a real stored value (lower-case match) -- a catalog column's sample
    value, a data-skeleton dimension value or a geography name? A LIKE fragment matches
    when it is part of one. Rebuilt with the catalog / skeleton (RETRIEVAL_ITEMS_TTL)."""
    from gmr_agents.retrieval import data_skeleton

    now = time.monotonic()
    if not _KNOWN_VALUES or now - _KNOWN_VALUES["at"] >= config.RETRIEVAL_ITEMS_TTL:
        raw: set[str] = set()
        for t in _catalog_tables():
            for c in t.columns:
                raw.update(str(v).strip() for v in c.sample_values or [])
        skel = data_skeleton.load()
        for card in skel.get("tables") or []:
            for vs in (card.get("dimensions") or {}).values():
                raw.update(str(v).strip() for v in vs)
        for g in skel.get("geography") or []:
            raw.update(str(v).strip() for v in g.values() if v)
        raw.discard("")
        _KNOWN_VALUES.update(at=now, values={v.lower() for v in raw}, exact=raw)
    if exact and "%" not in str(value):
        # As stored, case included: a plain '=' / IN in Postgres is case-sensitive ('EDC Agra' never
        # matches the stored 'edc agra').
        return str(value).strip() in _KNOWN_VALUES["exact"]
    v = str(value).strip().lower()
    if "%" in v:
        frag = v.replace("%", "")
        return bool(frag) and any(frag in known for known in _KNOWN_VALUES["values"])
    return v in _KNOWN_VALUES["values"]


def tables_for(question: str, k: int) -> list[str]:
    return [t for t, _s in search("tables", question, k)]


def relevance(index: str, question: str) -> dict[str, float] | None:
    """Cosine relevance of every item of an index to the question (grounding guard)."""
    return retrieval.similarities(index, items(index), question)


def chart_order(question: str) -> list[str]:
    return [t for t, _s in search("charts", question, len(items("charts")))]
