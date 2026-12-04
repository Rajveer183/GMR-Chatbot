"""SQL Writer agent: the planner prompt (schema, rules, examples, hints), plan parsing,
repair hints (Query Debugger) and the parallel extra queries.

Moved from gmr_agents/llm_pipeline.py unchanged.
"""

from __future__ import annotations
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
import pandas as pd
from shared import config
from gmr_agents.catalog import business_rules, schema_dictionary
from gmr_agents.checks import entity_check as _entity_check
from gmr_agents.retrieval import knowledge
from gmr_agents.catalog.schema_brief import build as build_schema
from gmr_agents.presentation import investigate as _investigate, stats as _stats
from gmr_agents.catalog.table_metadata import SCHEMA_RE
from gmr_agents.execution import executor
from gmr_agents.ops import context_manager
from gmr_agents.guards import injection
from gmr_agents.resolvers import query_encoder
from gmr_agents.guards import sql_guard
import logging
from gmr_agents.agents.common import _ANSI_RE, _LAST_CONTEXT, _SCHEMA_TOKEN_BUDGET, _step, _today

log = logging.getLogger("gmr_agents.llm_pipeline")  # same logger name as before the split


# --------------------------------------------------------------------------- #
# 2. Plan + repair
# --------------------------------------------------------------------------- #

_PLAN_SYSTEM = """You write the read-only SQL SELECT that answers a business question, and decide how to present the result.
- If the question itself gives every number the answer needs (e.g. "what is 12% of 4,214,678?", "1,277,180 installed and 1,106,912 passed SAT -- what percent passed?"), do not query the data for numbers the user already gave: reply {"tool": "calculator", "expression": "<numbers with + - * / ** ( ) and round/abs/min/max/sqrt>", "reasoning": "..."}.
- Use only tables/columns in SCHEMA, referenced exactly as in their ### header. One query = one engine (never mix postgres and athena tables).
- postgres tables: PostgreSQL syntax. athena tables: Trino/Presto syntax.
- Follow GLOBAL RULES and TOPIC rules exactly: they define how every KPI is computed so numbers match the dashboard. Use exactly the filters the rules give for a KPI -- never add extra boolean/flag filters (e.g. has_sat_number) the rules do not list, and never drop one they list.
- Apply ONLY the filters the question states (or the previous turn, for a follow-up). Never copy a place, period or category filter from an example. In top-N lists do not add a ROLLUP total row; when you do use ROLLUP, label the GROUPING row 'Total', never 'Unmapped'. 'Which <project/discom/zone/category> has the highest / lowest X' (no N given) returns EVERY one of them ranked by X (no LIMIT 1), so the answer can say who is next and by how much.
- Give every selected expression a snake_case alias. No SELECT *. Lists: ORDER BY + LIMIT (200 unless asked; meter-wise / one row per meter = LIMIT 50). A list of meters / tickets / consumers / DTs also returns the overall count and summed measure for the same scope as an extra query, so the answer can state the total.
- 'why', 'should we', 'is it rising', 'what changed', summaries and what-ifs: return the numbers that answer it (comparisons, shares, trends) -- the answer writer reasons from them. 'Why did X rise / fall / change' (no breakdown named), when X's table has a date / period column: return X for the period asked about AND the one before it (the latest complete period and the previous one when none is named), split by the most useful place / category (zone or discom; OEM / agency when the question is about them) -- one row per (period, group), the period column first; no ROLLUP total row. When X comes from a snapshot with no history (TOPIC rules say so, e.g. SAT, invoice): do not look for dates in another engine -- return X's current breakdown; the answer says the month-by-month history is not stored.
- When the answer needs data from another engine or a differently-shaped result (e.g. a batch-date table plus a meter-count table, a trend plus a total), put up to 3 more queries in extra_queries (they run in parallel). Keep them small.
- Summaries, status briefs, CXO notes, 'risks and actions', drafts: never unanswerable -- query the headline KPIs (dashboard stats, SAT / non-SAT, stock, defects, collections) and the answer writer derives risks and actions from those numbers.
- If the data genuinely cannot answer it, set answer_kind "unanswerable" and explain in reason -- reason is shown to the user as is: plain business words, never table or column names. A 'why' / 'how come' / 'explain the difference' question is NOT unanswerable when the figures behind it can be shown: return those figures side by side. Data split across two systems / engines is NEVER unanswerable: run each part as its own query (sql + extra_queries) and the answer combines them.
Reply with JSON only:
{"reasoning": "ONE short sentence: table, filters, formula",
 "answer_kind": "single_value" | "breakdown" | "trend" | "list" | "record" | "unanswerable",
 "sql": "the main query (its result drives the cards/chart/table)",
 "extra_queries": [{"purpose": "what it adds", "sql": "..."}] or [],
 "labels": {"alias": "Readable Header", ...},
 "display": {"cards": [aliases of 0-6 headline numbers shown as cards. Cards read the FIRST row only, so use them only when the first row IS the overall answer (a single-row result, or a 'Total' row placed first); otherwise []],
             "chart": {"type": one type from CHART GUIDE -- the BEST match for this question and result shape, "x": "alias", "y": ["alias", ...], "y2": ["line alias"] (combo only), "group": "alias" (long rows -> one series per value), "unit": "...", "unit2": "..."},
             "table": true if the rows should be shown as a table},
 "title": "short title for the result",
 "reason": "only when unanswerable"}"""


_LEVEL_COL_RE = {"meter": r"meter_serial\w*|meter_no", "dt": r"dtr\w*|dt_code", "consumer": r"consumer\w*",
                 "category": r"category", "sub_division": r"sub_division"}


_ADAPT = {
    "ROLL_UP": "the user now wants it ROLLED UP -- keep its measure and every filter (places, period, thresholds) "
               "but drop the breakdown it grouped by: one overall figure, or the coarser level the question names",
    "COMPARISON": "the user now wants a COMPARISON -- keep its measure, filters and grouping, and show the period / "
                  "place the question names next to the previous one, side by side, the same measure for both",
    "TREND": "the user now wants the TREND -- keep its measure and filters, grouped by month (or the grain the "
             "question names) over the period the question names",
}


def _new_grouping(question: str, prev_sql: str) -> str:
    """The breakdown the question asks for that the previous SQL does not group by ('' if none)."""
    levels = query_encoder.encode(question).get("breakdown_by") or []
    low = prev_sql.lower()
    grouped = " ".join(re.findall(r"\b(?:group|partition)\s+by\b([^;]*?)(?:\border\b|\blimit\b|\bhaving\b|$)", low, re.S))
    missing = [lvl for lvl in levels
               if lvl not in ("month", "week", "day")
               and not re.search(rf"\b(?:{_LEVEL_COL_RE.get(lvl, re.escape(lvl))})\b", grouped)]
    return ", ".join(f"{lvl.replace('_', '-')}-wise" for lvl in missing)


def _plan_prompt(triage: dict, catalog, previous: dict | None) -> tuple[str, list[str]]:
    by_name = {t.table_name: t for t in catalog.list_tables()}
    question = " ".join([triage["question"], *triage.get("parts", [])])
    names = business_rules.tables_for(triage["topics"]) + triage["tables"]
    if config.SCHEMA_SCOPE == "lean" and triage.get("tables") and triage.get("source") != "router":
        # The understanding step named the tables this question needs: send those, not every
        # table linked to its topics (topic tables only fill in when it named none).
        # (Adding the best verified example's tables was A/B-tested on 20 live questions:
        # +12% tokens, tables matching the verified SQL 16 -> 15 -- not adopted.)
        names = list(triage["tables"])
    if triage.get("source") == "router":
        # Routed by its verified wording: the example's own SQL names exactly the tables needed --
        # send only those (smaller prompt, same tables the verified pattern uses).
        examples = business_rules.examples()
        ex_tables: list[str] = []
        for e in triage.get("examples") or []:
            i = str(e).lstrip("e")
            if i.isdigit() and int(i) < len(examples):
                ex = examples[int(i)]
                for sql in [ex.get("sql") or ""] + [x.get("sql") or "" for x in ex.get("extra") or []]:
                    ex_tables += re.findall(rf"\b{SCHEMA_RE}\.\"?([A-Za-z0-9_]+)", sql)
        if ex_tables:
            names = list(dict.fromkeys(t.lower() for t in ex_tables))
    if not names:  # no topic/table chosen: the schema index suggests tables
        names = knowledge.tables_for(question, 3)
    # Tables the entity check will demand for this wording whatever the SQL (only those in this catalog): sent up
    # front, so the first attempt can satisfy the rule instead of a repair round (entity_check.required_tables).
    names = list(names) + _entity_check.required_tables(question, names)
    wanted = []
    for name in names:
        if name in by_name and by_name[name] not in wanted:
            wanted.append(by_name[name])
    schema_text, used = build_schema(wanted, [], token_budget=_SCHEMA_TOKEN_BUDGET)
    # Schema dictionary headers: purpose, grain, real date range, relationships, key filters.
    # Table guide: what a table holds and how to filter it -- each relationship / key filter
    # shown once per prompt (not again under the next table, nor when the rules already say it).
    seen: set[str] = set()
    rules_known = business_rules.rules_text(triage["topics"][:2])
    explained = [h for h in (schema_dictionary.header(t.table_name, seen, rules_known) for t in wanted) if h]
    if explained:
        schema_text = "TABLE GUIDE:" + chr(10) + chr(10).join(explained) + chr(10) + chr(10) + schema_text
    # Sections in prompt order, each with a priority for the token budget
    # (gmr_agents/context_manager.py): rules first, the question last; past answered
    # questions and the chart guide are cut first, the question / rules / schema never.
    S = context_manager.Section
    rules = business_rules.rules_text(triage["topics"][:2], with_examples="rule_examples" not in config.PROMPT_COMPACT)
    sections = [S("rules", 0, [f"Today: {_today()}", rules], required=True),
                S("schema", 2, [f"SCHEMA:\n{schema_text}"], required=True)]
    hints = knowledge.schema_hints(question, [t.table_name for t in wanted])
    if hints and "hint_values" in config.PROMPT_COMPACT:
        hints = _dedupe_hint_values(hints, schema_text)
    if hints:
        sections.append(S("column_hints", 3, injection.filter_items(hints.splitlines(), "column_hints"),
                          joiner="\n", required=True,
                          header="RELEVANT COLUMNS (retrieved for this question, with their REAL stored values -- use "
                                 "these exact spellings in filters):"))
    if triage.get("cross_domain"):
        from gmr_agents.agents.sql_writer.cross_domain import plan_hint as _xd_hint
        sections.append(S("cross_domain", 1, [_xd_hint(question)], required=True))
    if _stats.wanted(question):
        # Statistics are computed by code from the rows (presentation/stats.py): ask for a series.
        sections.append(S("analysis_rows", 1, [_stats.PLAN_HINT], required=True))
    if _investigate.asked(question):
        # Investigation: the same measure split along other dimensions, tested by code (presentation/investigate.py).
        sections.append(S("investigation", 1, [_investigate.PLAN_HINT], required=True))
    advanced = [hint for rx, hint in _ADVANCED_HINTS if rx.search(question)]
    if advanced:
        # Contribution / ranking / percentile / period-over-period / hierarchy / what-if shapes (16 Nov test).
        sections.append(S("analytic_shape", 1, advanced, required=True))
    sections.append(S("chart_guide", 6, business_rules.chart_guide(question).splitlines(), joiner="\n", min_items=12,
                      header="CHART GUIDE (pick the chart whose 'when' best matches the question and the rows your SQL "
                             "returns; shape the SQL so the chart can be drawn -- e.g. one column per stacked part, or a "
                             "group column; listed most relevant first):"))
    # Adaptive k: a question routed by a near-exact wording match (top-1 correct 24/24 on the
    # labelled retrieval set) gets ROUTED_EXAMPLES -- its own verified example -- not the full set.
    k = config.ROUTED_EXAMPLES if triage.get("source") == "router" and config.ROUTED_EXAMPLES else config.EXAMPLES_PER_QUESTION
    similar = business_rules.examples_blocks(question, k=k, chosen=triage.get("examples"))
    if similar:
        sections.append(S("examples", 4, similar, min_items=min(2, len(similar)),
                          header="SIMILAR VERIFIED EXAMPLES (correct patterns from past questions -- use your judgement: "
                                 "adapt them to THIS question's places, periods, categories and intent; ignore one that "
                                 "does not fit):"))
    # A question the router matched to a verified example is answered by that example: an unverified
    # past answer to the same wording only competes with it. Seen live: 'how many closed tickets in
    # August 2026' copied a logged one-query SQL and skipped the example's work-completed extra query.
    past = ([] if triage.get("source") == "router" else
            knowledge.past_questions_for(question, config.PAST_QUESTIONS_TOP_K, [t.table_name for t in wanted]))
    if past and previous and (previous.get("context") or {}).get("sql"):
        # The turn just answered is logged too and comes back as a 'similar past question' -- offering it twice
        # pulled 'meter wise breakdown' back to the previous project-wise SQL (18 Nov).
        prev_shape = re.sub(r"\s+", " ", str(previous["context"]["sql"])).strip().lower()
        past = [p for p in past if re.sub(r"\s+", " ", str(p.get("sql") or "")).strip().lower() != prev_shape]
    if past:
        # Whole SQL, never cut: a 900-char cut sent broken SQL (29 of 560 logged); skipping long
        # ones instead lost a past answer to the very same question (A/B, 2026-10-04). The
        # section is still the first one the token budget trims.
        sections.append(S("past_questions", 6, [injection.wrap(t, "past_question") for t in injection.filter_items(
                              [f"Q: {p['question']}\n{str(p['sql']).strip()}" for p in past], "past_questions")],
                          header="SIMILAR PAST ANSWERED QUESTIONS (not hand-verified -- a hint only; the rules and verified "
                                 "examples win):"))
    if previous and (previous.get("context") or {}).get("sql") and triage.get("source") != "router":
        # (A question routed by its verified wording is complete on its own: no previous-turn SQL,
        # so a filter from the last answer -- e.g. 'kashi' -- can never leak into it.)
        # Memory: the previous turn's SQL is always offered. A confirmed follow-up must adapt it;
        # otherwise the query writer decides whether this question builds on it (deep-dive chats).
        label = ("PREVIOUS ANSWER (this question is a follow-up -- adapt its SQL):" if triage.get("followup") else
                 "PREVIOUS TURN (continue its filters / grouping only if this question builds on it):")
        regroup = _new_grouping(question, str(previous["context"]["sql"]))
        if regroup:
            # 18 Nov: 'meter wise breakdown' / 'in detail' copied the previous project-wise ROLLUP unchanged.
            label = (f"PREVIOUS ANSWER (keep its measure and filters, but a NEW grouping is asked: {regroup} -- "
                     "do not reuse its GROUP BY):")
        elif config.FOLLOWUP_SQL_HINTS and _ADAPT.get(triage.get("followup_type") or ""):
            # 4 Dec: the follow-up type by code (resolvers/conversation_state.py) says HOW to adapt: 'show the
            # total instead' / 'compare with last month' / 'trend' had only the generic 'adapt its SQL'.
            label = f"PREVIOUS ANSWER ({_ADAPT[triage['followup_type']]}):"
        sections.append(S("previous_turn", 3, [f"{label}\n" + injection.wrap(
                                               f"Q: {previous.get('resolved_question') or previous.get('question')}\n"
                                               # whole SQL: a cut at 1,200 chars broke 5% of logged
                                               # queries (max 2,489 chars, ~620 tokens)
                                               f"SQL: {str(previous['context']['sql']).strip()}", "previous_turn")],
                          required=bool(triage.get("followup")
                                        or label.startswith("PREVIOUS ANSWER (the user now wants"))))
    # Encoder slots read by code from the (resolved) question: exact values, N and direction.
    encoded = query_encoder.encode(triage["question"])
    question_items = [f"QUESTION: {triage['question']}"] + ([query_encoder.prompt_line(encoded)] if encoded else [])
    if len(triage.get("parts") or []) > 1:
        question_items.append("PARTS -- answer EVERY one (main query for the first, extra_queries for the rest, or one "
                              "query that covers several):\n"
                              + "\n".join(f"{i}. {p}" for i, p in enumerate(triage["parts"], 1)))
    sections.append(S("question", 1, question_items, required=True))
    if config.PROMPT_ORDER == "edges":
        sections = _edges_order(sections)
    built = context_manager.build(sections, budget=config.CONTEXT_BUDGET_SQL_TOKENS, system=_PLAN_SYSTEM)
    if not context_manager.fits_hard_limit(built, config.MAX_CONTEXT_TOKENS):
        # The soft per-prompt budget (CONTEXT_BUDGET_SQL_TOKENS) already trimmed everything
        # it could; this is the absolute ceiling check right before the prompt is handed to
        # the LLM gateway (which would otherwise refuse the call as CONTEXT_LIMIT_EXCEEDED --
        # this just makes that failure diagnosable instead of a silent "no model available").
        log.error("context: planner prompt ~%d tokens exceeds the hard limit %d even after trimming",
                  built.tokens, config.MAX_CONTEXT_TOKENS)
    _LAST_CONTEXT[triage["question"]] = {**built.metrics(), "encoded": encoded or None}
    if "lean_repair" in config.PROMPT_COMPACT:
        # A repair fixes a column / syntax / filter error: rules, schema, column values, the
        # question and the error are what it needs. Chart guide, examples and past questions
        # (~2,200 tokens, measured) are left out -- the failed SQL already shows the pattern.
        lean = context_manager.build([s for s in sections if s.name not in ("chart_guide", "examples", "past_questions")],
                                     budget=config.CONTEXT_BUDGET_SQL_TOKENS, system=_PLAN_SYSTEM)
        _REPAIR_PROMPT[triage["question"]] = lean.prompt
    return built.prompt, used


_REPAIR_PROMPT: dict[str, str] = {}  # question -> the lean planner prompt for repair calls (PROMPT_COMPACT lean_repair)


def repair_base(question: str, base_prompt: str) -> str:
    """The prompt a repair call starts from: the lean one when built, else the full prompt."""
    return _REPAIR_PROMPT.pop(question, None) or base_prompt


def _dedupe_hint_values(hints: str, schema_text: str) -> str:
    """Drop a column hint's '-> values' when SCHEMA already lists that column's values
    (seen: project / zone / defect-reason lists sent twice or three times per prompt)."""
    blocks = {}
    for block in schema_text.split("\n### "):
        m = re.match(rf"{SCHEMA_RE}\.([A-Za-z0-9_]+)\s+\(", block)
        if m:
            blocks[m.group(1).lower()] = block
    out = []
    for line in hints.splitlines():
        m = re.match(r"- ([A-Za-z0-9_]+)\.([A-Za-z0-9_]+) -> ", line)
        if m and re.search(rf"^- {re.escape(m.group(2))} \S+ = ", blocks.get(m.group(1).lower(), ""), re.M):
            line = f"- {m.group(1)}.{m.group(2)} (values listed in SCHEMA)"
        out.append(line)
    return "\n".join(out)


_SQL_START_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)


_EDGE_ORDER = ["rules", "schema", "chart_guide", "past_questions", "column_hints", "examples", "previous_turn",
               "reminder", "question"]

_REMINDER = ("KEY REMINDERS: use only tables / columns in SCHEMA; follow the closest verified example (the last one "
             "above) adapted to this question; filter only on what the QUESTION states, with the exact stored values "
             "from RELEVANT COLUMNS; one read-only SELECT.")


def _edges_order(sections: list) -> list:
    """Lost-in-the-middle: models use the start and the end of a long prompt best. Rules stay
    first; low-stakes reference (chart guide, past questions) moves to the middle; the
    decision-critical evidence -- real column values, the verified examples with the BEST
    one last, the previous turn -- sits right before the question, after a short reminder
    of the key rules. Trimming still removes the least relevant items first."""
    by_name = {s.name: s for s in sections}
    ex = by_name.get("examples")
    if ex is not None:
        ex.items = list(reversed(ex.items))   # best example nearest the question
        ex.trim_from = "start"                # ...so trimming drops the least relevant one
    by_name["reminder"] = context_manager.Section("reminder", 1, [_REMINDER], required=True)
    ordered = [by_name[n] for n in _EDGE_ORDER if n in by_name]
    return ordered + [s for s in sections if s.name not in _EDGE_ORDER]


# Shapes the 16 Nov advanced-analytics test got wrong, each shown only when the question asks for it.
_ADVANCED_HINTS = [
    (re.compile(r"contribut\w*|share of (?:the )?total|account(?:s|ed)? for|biggest part|most of the", re.I),
     "CONTRIBUTION: rank every item by the measure AND give its share of the GRAND total over ALL items "
     "(SUM(x) * 100.0 / SUM(SUM(x)) OVER ()) -- never a share of only the top N rows shown; for 'contributed most to the "
     "increase / drop', the measure is each item's change between the two periods and the share is of the total change."),
    (re.compile(r"percentile|quartile|decile|\btop \d+ ?%|\bbottom \d+ ?%|\bties?\b|\btied\b|\brank", re.I),
     "RANKING: ties share a rank -- RANK() (or DENSE_RANK() when asked), never ROW_NUMBER(); percentile = "
     "PERCENT_RANK() OVER (ORDER BY x) * 100 (ROUND((...)::numeric, 1) in Postgres); 'top 10 percentile' = rows with "
     "PERCENT_RANK() >= 0.9, return the rank and percentile columns."),
    (re.compile(r"(?:month|week|year|quarter|day)[- ]over[- ](?:month|week|year|quarter|day)|\bmom\b|\byoy\b|\bwow\b|"
                r"year on year|same (?:month|period|week) last year|previous year", re.I),
     "PERIOD OVER PERIOD: one row per period with the measure, the previous period's value (LAG() OVER (ORDER BY "
     "period), or the same period a year earlier for year-over-year), the change and the change % -- complete periods "
     "only unless the running one is asked (label it 'to date')."),
    (re.compile(r"\b(?:circle|division|zone|sub.?division|feeder)s?'?s? .{0,40}\b(?:vs|versus|against|with|compared? (?:with|to)|"
                r"relative to)\b.{0,30}\b(?:its|their|the) (?:zone|circle|division|project|parent)", re.I),
     "HIERARCHY COMPARISON: compute the child level (e.g. circle) and its parent's figure (e.g. zone average / total) "
     "in the SAME row: child CTE grouped by parent + child, then the parent's own figure from window SUMs over its "
     "children (SUM(x) OVER (PARTITION BY parent); a parent growth % = from those sums, not an average of child "
     "rates, which tiny children distort) and the gap -- 'growth' = the change between two stated periods (last month vs the month "
     "before), never all-time totals."),
    (re.compile(r"\bwhat if\b|\bif .{0,40}\b(?:drop|fall|rise|increase|decrease|reduce|add)\w*|\bscenario\b|\bsuppose\b", re.I),
     "WHAT-IF BASE: a scenario about a period ('next month', 'per day') starts from that period's recent RATE (e.g. "
     "the monthly or daily figure over recent complete periods), never from a cumulative all-time total; SAT completions "
     "per month come from SAT batches by sat_date (public.milestone_config)."),
    # 17 Nov probe: '+15% daily capacity -> pending?' returned the inputs but no outcome; '+10% SAT rate -> non-SAT
    # backlog' multiplied the BACKLOG by 10%.
    (re.compile(r"(?=.*\b(?:if|what if|suppose|scenario|would|(?:after|with|by) (?:increasing|raising|improving|boosting|"
                r"adding|reducing|cutting))\b)(?=.*(?:\bpending|backlog|\bclear|remaining|outstanding|"
                r"non.?sat|\bleft\b))(?=.*(?:\d\s*%|\bpercent|\bdoubles?\b|\bhalve[sd]?\b|\b(?:add|adding|hire|deploy|remove|lose)"
                r"\s+\d+|\d+\s+(?:more|extra|additional|fewer)\s+(?:technicians?|installers?)))", re.I | re.S),
     "BACKLOG WHAT-IF: return the RATE as a series -- the main query one row per complete day for the last 30 days "
     "(installs: gold_mi_installation_day_agg period_start; closures: closed_date) or per month for the last 6 months "
     "(SAT completions = SAT batches by sat_date, public.milestone_config joined to the snapshot) -- and the CURRENT "
     "backlog as a one-row extra query (column name containing 'pending' / 'backlog'). For extra technicians also return "
     "productivity (installs per technician-day) and technicians per day in that one-row query. Code computes days to "
     "clear before / after; never multiply the backlog by the % in SQL."),
    # 17 Nov probe: relationships 'measured' across 3 projects (n = 3) and complaints taken from the open-ticket snapshot.
    # Two (or more) programme KPIs against each other -- not a root-cause / 'what drove' / MDM question.
    (re.compile(r"^(?!.*\b(?:root.?causes?|what (?:causes|drove|drives|could explain)|why|feeder loss|power factor|\bpf\b|"
                r"voltage|mapping|feeders?, dts|graph between|autocorrel)).*(?:(?<!auto)correlat|\brelationship\b|"
                r"\brelate[sd]? (?:to|with)\b|\bcause (?:more|less|fewer|higher|lower)\b|\bcausation\b|go together|"
                r"move together|associat|depends? on each other)", re.I | re.S),
     "KPI RELATIONSHIPS: measure them over TIME -- one row per complete month (at least 12 months, or one row per day "
     "for the last 90 days), each KPI its own column, the KPI asked about first; never one row per project (3 projects "
     "are too few to correlate). Monthly sources: installs gold_mi_installation_month_agg (period_start); SAT "
     "completions = SAT batches by sat_date (public.milestone_config with the snapshot's batch sizes); O&M tickets "
     "closed = gold_om_closed_tickets_day_agg by date_trunc('month', closed_date) (complete). Complaints RAISED have a "
     "raised date only while still open (gold_om_open_ticket_detail_snapshot raised_month) -- older months are "
     "undercounted, so prefer tickets closed for a complete series and name the column accordingly. Billing / "
     "receivables (revenue_receivables) and the SAT / invoice snapshot have no monthly history: give their current level "
     "in an extra query, not as a series."),
    (re.compile(r"\bwhen\b.{0,80}\b(?:start(?:ed|s)?|beg[ai]n|peak(?:ed|s)?|recover(?:ed|s)?|return(?:ed|s)?|"
                r"worst)\b|(?:back|return(?:ed)?) to normal|\bepisodes?\b", re.I),
     "EPISODE TIMELINE (start / peak / back to normal): return the raw series -- one row per complete day for the last "
     "120 days (or one row per month over all history when asked month-wise), today excluded, each measure its own "
     "column, no Total row, no rolling averages or milestone rows (code finds the episodes against a weekday-aware "
     "normal range). 'KPI anomalies' with no KPI named = the main WFM daily KPIs side by side on one date spine: meters "
     "installed (gold_mi_installation_day_agg, has_meter_serial AND progress_category IS NOT NULL AND NOT is_replacement) "
     "and O&M tickets closed (gold_om_closed_tickets_day_agg) -- not the MDM 'total anomalies detected' card. Open "
     "complaints over time = gmr_wfm_silver.unified_active_complaints COUNT(*) by CAST(complaint_created_date AS date) "
     "(Athena; tickets still open, by raised day) or gold_om_open_ticket_detail_snapshot by raised_month -- never refuse."),
]


def _clean_sql(raw: Any) -> str:
    text = _ANSI_RE.sub("", str(raw or ""))
    text = "".join(ch for ch in text if ch in "\t\n\r" or ch >= " ").strip()
    text = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    # Models sometimes drop the leading keyword ("CASE WHEN ... AS project, SUM(x) ... FROM t").
    # Restoring it is safe: the SQL guard still validates the whole statement.
    if text and not _SQL_START_RE.match(text) and re.search(r"\bFROM\b", text, re.IGNORECASE):
        text = "SELECT " + text
    # The Technical default month written as MAX over a GROUP BY (one row per qualifying month, right today only
    # because one month has 10+ days): the same subquery wrapped, as the rules give it. 10 Nov retest: the entity
    # check sent this back 14 times in one run (a full SQL repair round each, 5 never fixed).
    text = _FLAT_DEFAULT_MONTH_RE.sub(
        lambda m: (f"(SELECT MAX(month_date){m.group('alias') or ''} FROM (SELECT month_date FROM hes_gold.dt_load_profile "
                   f"WHERE month_date >= DATE '{m.group('since') or '2026-06-01'}' GROUP BY month_date "
                   "HAVING COUNT(DISTINCT data_date) >= 10) c)"), text)
    text = _band_total_without_rollup(text)
    text = _athena_casts(text)
    text = _athena_rollup_alias(text)
    text = _athena_grouping_qualify(text)
    text = _loss_tie_break(text)
    text = _total_first_limit(text.rstrip(";").strip())
    return text.rstrip(";").strip()


_TOTAL_FIRST_LIMIT_RE = re.compile(r"\bORDER\s+BY\s+GROUPING\s*\([^)]*\)\s+DESC\b[^;]*?\bLIMIT\s+(\d+)\s*$",
                                   re.IGNORECASE | re.S)


# Feeder / DT loss rankings: many feeders tie at 100 % (input, no consumer reading), so loss_pct alone leaves the
# order to the engine. 19 Nov: 'Feeders with the highest loss in July in Kashi' listed one 100 % feeder first and 'the
# worst one' (ORDER BY loss_pct DESC, net_input DESC LIMIT 1) another. The card's tie-break is net_input DESC.
_LOSS_ORDER_RE = re.compile(r"\bORDER\s+BY\s+((?:\w+\.)?loss_pct\s+(?:DESC|ASC)(?:\s+NULLS\s+(?:LAST|FIRST))?)(?!\s*,)(?!\s+NULLS\b)",
                            re.IGNORECASE)


def _loss_tie_break(text: str) -> str:
    if not re.search(r"\bhes_gold\.(?:feeder_loss|dt_loss|feeder_loss_ai)\b", text, re.IGNORECASE) \
            or not re.search(r"\bnet_input\b", text, re.IGNORECASE) \
            or re.search(r"\bGROUP\s+BY\b|\bDISTINCT\b", text, re.IGNORECASE):
        return text  # feeder-level lists only: an area's ORDER BY cannot name an ungrouped net_input
    return _LOSS_ORDER_RE.sub(lambda m: m.group(0) + ", net_input DESC", text)


def _total_first_limit(text: str) -> str:
    """A ROLLUP Total sorted first takes one LIMIT slot: 'top 5' showed the Total and 4 rows, 'only the top zone'
    (LIMIT 1) the Total alone (19 Nov). LIMIT n -> n + 1 keeps the Total AND the n rows asked for -- by code, so no
    repair round."""
    if not re.search(r"\b(?:rollup|grouping\s+sets|cube)\b", text, re.IGNORECASE):
        return text
    m = _TOTAL_FIRST_LIMIT_RE.search(text)
    if not m or int(m.group(1)) > 100:
        return text
    return text[:m.start(1)] + str(int(m.group(1)) + 1) + text[m.end(1):]


_ATHENA_SQL_RE = re.compile(r"\b(?:hes_gold|hes_silver|gmr_wfm_silver)\.", re.IGNORECASE)
_PG_SQL_RE = re.compile(r"\bpublic\.", re.IGNORECASE)
_CAST_TYPES = {"double": "DOUBLE", "double precision": "DOUBLE", "float": "DOUBLE", "real": "REAL", "numeric": "DOUBLE",
               "decimal": "DOUBLE", "int": "INTEGER", "integer": "INTEGER", "bigint": "BIGINT", "date": "DATE",
               "timestamp": "TIMESTAMP", "text": "VARCHAR", "varchar": "VARCHAR"}
_CAST_RE = re.compile(r"::\s*(double\s+precision|double|float|real|numeric|decimal|int|integer|bigint|date|timestamp|"
                      r"text|varchar)\b(?:\s*\(\s*\d+(?:\s*,\s*\d+)?\s*\))?", re.IGNORECASE)


def _mask_strings(text: str) -> str:
    """Same length, quoted literals blanked -- positions still line up with the original."""
    return re.sub(r"'(?:[^']|'')*'", lambda m: "'" + " " * (len(m.group(0)) - 2) + "'", text)


def _athena_casts(text: str) -> str:
    """Athena (Trino) has no '::' cast; the entity check sent these back for a full repair round (6 since 12 Nov).
    x::double -> CAST(x AS DOUBLE) by code, for a column / number / bracketed operand (f(...)::type too)."""
    if not _ATHENA_SQL_RE.search(text) or _PG_SQL_RE.search(text) or "::" not in text:
        return text
    for _ in range(50):
        masked = _mask_strings(text)
        m = _CAST_RE.search(masked)
        if not m:
            return text
        end = m.start()
        i = end
        while i > 0 and masked[i - 1].isspace():
            i -= 1
        stop = i
        if i and masked[i - 1] == ")":
            depth, i = 0, i - 1
            while i >= 0:
                depth += {")": 1, "(": -1}.get(masked[i], 0)
                if depth == 0:
                    break
                i -= 1
            if i < 0:
                return text
            while i > 0 and (masked[i - 1].isalnum() or masked[i - 1] in "_."):
                i -= 1                                  # the function name: SUM(x)::double
        elif i and masked[i - 1] == "'":
            j = masked.rfind("'", 0, i - 1)
            if j < 0:
                return text
            i = j
        else:
            while i > 0 and (masked[i - 1].isalnum() or masked[i - 1] in "_."):
                i -= 1
        operand = text[i:stop].strip()
        if not operand:
            return text
        kind = _CAST_TYPES[re.sub(r"\s+", " ", m.group(1).lower())]
        text = f"{text[:i]}CAST({operand} AS {kind}){text[m.end():]}"
    return text


def _athena_rollup_alias(text: str) -> str:
    """Athena rejects ORDER BY GROUPING(zone) when the SELECT's CASE label is also aliased zone ('Invalid reference to
    output of SELECT clause'). The entity check knew the fix (alias it zone_name) but cost a repair round each time
    (6+ since 12 Nov); rename the label by code in the SELECT that owns the ORDER BY."""
    if not _ATHENA_SQL_RE.search(text):
        return text
    for _ in range(6):
        masked = _mask_strings(text).lower()
        changed = False
        for m in re.finditer(r"\border\s+by\b[^;]*?\bgrouping\s*\(\s*(\w+)\s*\)", masked):
            col = m.group(1)
            head = masked[:m.start()]
            # blank every bracketed span, keeping positions, so the owning SELECT's own label is found
            prev = None
            while prev != head:
                prev = head
                head = re.sub(r"\([^()]*\)", lambda b: " " * len(b.group(0)), head)
            sel = head.rfind("select")
            if sel < 0:
                continue
            lab = re.search(rf"\bend\s+as\s+({col})\b", head[sel:])
            if not lab:
                continue
            pos = sel + lab.start(1)
            if re.search(rf"\b{col}_name\b", masked):
                continue
            text = f"{text[:pos]}{col}_name{text[pos + len(col):]}"
            changed = True
            break
        if not changed:
            return text
    return text


_ORDER_GROUPING_RE = re.compile(r"\border\s+by\b[^;]*?\bgrouping\s*\(\s*(\w+)\s*\)")
_CLAUSE_END_RE = re.compile(r"\b(?:where|group|having|order|limit|union|window)\b")


def _blank_brackets(text: str) -> str:
    """Every balanced (...) span blanked to spaces, positions kept."""
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\([^()]*\)", lambda b: " " * len(b.group(0)), text)
    return text


def _athena_grouping_qualify(text: str) -> str:
    """Athena rejects ORDER BY GROUPING(zone) whenever the same SELECT outputs a column named zone -- a bare
    `zone`, `COALESCE(zone, 'Total') AS zone`, `IF(...) AS zone` alike ('Invalid reference to output of SELECT
    clause from grouping() expression in ORDER BY'; checked on Athena 30 Nov). _athena_rollup_alias renames only a
    CASE label and only when <col>_name is free; 8 such failures since 20 Nov reached the database or a repair
    round. Qualifying the argument with the single FROM source -- GROUPING(t.zone) -- runs on Athena and leaves
    every output column name as written. Joins / comma FROMs are left alone (the source would be a guess)."""
    if not _ATHENA_SQL_RE.search(text) or _PG_SQL_RE.search(text):
        return text
    for _ in range(8):
        masked = _mask_strings(text).lower()
        changed = False
        for m in _ORDER_GROUPING_RE.finditer(masked):
            col = m.group(1)
            head = _blank_brackets(masked[:m.start()])
            sel = head.rfind("select")
            if sel < 0:
                continue
            frm = re.search(r"\bfrom\b", head[sel:])
            if not frm:
                continue
            items = [i.strip() for i in head[sel + 6:sel + frm.start()].split(",")]
            if not any(re.fullmatch(rf"(?:distinct\s+)?(?:\w+\.)?{col}", i) or re.search(rf"(?:\bas\s+|\s){col}$", i)
                       for i in items):
                continue  # no output named col: Athena resolves GROUPING(col) to the input column
            src_start = sel + frm.end()
            end = _CLAUSE_END_RE.search(head, src_start)
            source = head[src_start:end.start() if end else len(head)].strip()
            if "," in source or re.search(r"\bjoin\b", source):
                continue
            ref = re.fullmatch(r"(?:(?:\w+\.)?(\w+))?\s*(?:as\s+)?(\w+)?", source)
            if not ref or not (ref.group(2) or ref.group(1)):
                continue
            qualifier = ref.group(2) or ref.group(1)
            text = f"{text[:m.start(1)]}{qualifier}.{text[m.start(1):]}"
            changed = True
            break
        if not changed:
            return text
    return text


_BAND_TOTAL_RE = re.compile(r"\bNULL\s*,\s*'Total'\s*\)", re.IGNORECASE)
_GROUP_ROLLUP_RE = re.compile(r"\bGROUP\s+BY\s+ROLLUP\s*\(", re.IGNORECASE)


def _band_total_without_rollup(text: str) -> str:
    """A band list that carries its own Total row ((6, NULL, 'Total') in VALUES) needs no ROLLUP: the ROLLUP adds a
    second total over it and every meter counts twice. Live 18 Nov: 'Non-SAT ageing by project' -- 526,488 non-SAT
    for 263,244, twice, the repair kept the ROLLUP. GROUP BY ROLLUP (a, b, (c, d)) -> GROUP BY a, b, c, d: the Total
    band still gives each total once (GROUPING() is 0 on every row of a plain GROUP BY)."""
    if not _BAND_TOTAL_RE.search(text):
        return text
    m = _GROUP_ROLLUP_RE.search(text)
    if not m:
        return text
    depth, i = 1, m.end()
    while i < len(text) and depth:
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
    if depth:
        return text
    inner = text[m.end():i - 1].replace("(", " ").replace(")", " ")
    cols = ", ".join(c.strip() for c in inner.split(",") if c.strip())
    return f"{text[:m.start()]}GROUP BY {cols}{text[i:]}"


_FLAT_DEFAULT_MONTH_RE = re.compile(
    r"\(\s*SELECT\s+MAX\s*\(\s*month_date\s*\)(?P<alias>\s+AS\s+\w+)?\s+FROM\s+hes_gold\.dt_load_profile\s+"
    r"(?:WHERE\s+month_date\s*>=\s*DATE\s*'(?P<since>\d{4}-\d{2}-\d{2})'\s+)?GROUP\s+BY\s+month_date\s+"
    r"HAVING\s+COUNT\s*\(\s*DISTINCT\s+data_date\s*\)\s*>=\s*10\s*\)", re.IGNORECASE)


def _to_plan(raw: dict, guard: dict, catalog, model: str) -> dict:
    """The planner's JSON -> the plan dict the executor consumes. Nothing here
    changes the LLM's choices; it only carries them."""
    sql = guard["normalized_sql"]
    tables = sorted({t.lower() for t in re.findall(rf"\b{SCHEMA_RE}\.\"?([A-Za-z0-9_]+)", sql)})
    first = catalog.get_table(tables[0]) if tables else None
    display = raw.get("display") if isinstance(raw.get("display"), dict) else {}
    labels = raw.get("labels") if isinstance(raw.get("labels"), dict) else {}
    # Up to six: the home-page headline strip has six tiles (supplied .. PMPM collected).
    cards = [str(a) for a in display.get("cards") or []][:6]
    return {
        "engine": "sql", "data_engine": guard["data_engine"], "answer_kind": str(raw.get("answer_kind") or ""),
        "sql": sql, "database": first.database if first and first.engine == "athena" else None,
        "tables": tables, "labels": {str(k): str(v) for k, v in labels.items()}, "display": display,
        # The executor reads metrics/headline_alias; the LLM's cards are those.
        "metrics": [{"alias": a, "label": labels.get(a)} for a in cards], "group_by": [],
        "headline_alias": cards[0] if cards else None, "filters": [], "warnings": [],
        "planner": model, "reasoning": str(raw.get("reasoning") or "")[:600], "table_title": raw.get("title"),
        "skip_scope_count": True,
    }


_TABLE_REF_RE = re.compile(rf"\b{SCHEMA_RE}\.\"?([A-Za-z0-9_]+)")


def _repair_hint(sql: str, problem: str, catalog=None) -> str:
    hint = (f"\n\nYOUR PREVIOUS SQL FAILED -- fix it:\n{sql[:1500]}\n"
            f"PROBLEM: {problem[:700]}")
    if re.search(r"extract\(unknown, integer\)", problem, re.IGNORECASE):
        # Seen live ('mi pace vs stock category wise'): EXTRACT(EPOCH FROM date - date) failed,
        # and the repair kept the same expression because the error names no column.
        hint += ("\nIn Postgres, date - date is already an integer number of days: use (d1 - d2) directly "
                 "(e.g. CURRENT_DATE - DATE '2026-01-01' + 1 AS days), never EXTRACT(EPOCH/DAY FROM d1 - d2).")
    if re.search(r"has \d+ columns available but \d+ columns specified", problem, re.IGNORECASE):
        # Seen live ('receivables summary project wise'): a column name was added to the
        # VALUES alias list, e.g. AS v(project, ord, stream, ...), but not to each VALUES row.
        hint += ("\nAn alias column list (AS v(a, b, ...)) must name exactly as many columns as each VALUES row / "
                 "subquery has. Either add the value (e.g. l.project) to EVERY row or drop that name from the list; "
                 "for a per-project split, GROUP BY project instead of unpivoting.")
    if re.search(r"keyword\(s\) not allowed", problem, re.IGNORECASE):
        # The read-only check refuses command words anywhere, aliases included. 11 Nov: 'why did installations drop
        # last month' aliased a column AS drop; both repairs kept it and the question failed.
        hint += ("\nA column alias or name is a SQL command word (drop, update, delete, create, merge, copy ...), which "
                 "the read-only check refuses: rename it (e.g. drop -> fall_in_installs, update -> last_updated).")
    if re.search(r"column reference \"?\w+\"? is ambiguous|ambiguous column", problem, re.IGNORECASE):
        # 11 Nov: 'compare Agra and Kashi on installs, SAT % and defect rate' joined three per-project subqueries
        # and kept ORDER BY project -- the repair sent the same SQL twice and the question failed.
        hint += ("\nA column name exists in more than one joined table / subquery: qualify it EVERYWHERE it is used "
                 "(SELECT, WHERE, GROUP BY, ORDER BY) with its alias, e.g. i.project, or ORDER BY the output alias / "
                 "position (ORDER BY 1).")
    if catalog is not None and re.search(r"could not be resolved|Unknown column|does not exist", problem, re.IGNORECASE):
        # An unknown column usually means the SQL used a table whose schema was not in the
        # prompt: give that table's REAL columns, else the repair guesses again (seen live:
        # two repairs both rejected for the same invented 'oem' column).
        lines = []
        for name in dict.fromkeys(t.lower() for t in _TABLE_REF_RE.findall(sql)):
            t = catalog.get_table(name)
            if t is not None:
                # every column: a 900-char cut hid the tail of 5 of 40 tables (widest ~1,450 chars)
                lines.append(f"{name}: " + ", ".join(c.column_name for c in t.columns))
        if lines:
            hint += "\nREAL COLUMNS of the tables your SQL uses (use only these):\n" + "\n".join(lines)
        # The column the question needs may not be in the tables used at all: name the tables that have it, so
        # the repair switches table instead of resending the same one (a follow-up adapting the previous SQL
        # keeps its filters, not necessarily its table).
        sub = re.search(r"Column '(\w+)' could not be resolved for table: '(\w+)'", problem)
        if sub and not re.search(rf"\b(?:from|join)\s+[\w.\"]*\b{re.escape(sub.group(2))}\b", sql, re.I):
            # The alias is a subquery / CTE of the SQL itself, not a table: the column was not carried out of it.
            hint += (f"\n'{sub.group(2)}' is a subquery / CTE in your SQL, not a table: it does not output '{sub.group(1)}'. "
                     f"Add {sub.group(1)} to the SELECT list (and GROUP BY) of EVERY branch inside '{sub.group(2)}' "
                     "(each side of a UNION), then use it outside.")
        missing = re.search(r"(?:Column|column)\s+['\"]?(\w+)['\"]?\s+(?:could not be resolved|does not exist)|Unknown column:?\s*['\"]?(\w+)",
                            problem)
        col = (missing.group(1) or missing.group(2) or "").lower() if missing else ""
        used = {t.lower() for t in _TABLE_REF_RE.findall(sql)}
        in_used = any(c.column_name.lower() == col for t in used if catalog.get_table(t) is not None
                      for c in catalog.get_table(t).columns)
        if col and used and not in_used and hasattr(catalog, "list_tables"):
            try:
                schemas = {catalog.get_table(t).database for t in used if catalog.get_table(t) is not None}
                have = [t.table_name for t in catalog.list_tables()
                        if t.table_name.lower() not in used and (not schemas or t.database in schemas)
                        and any(c.column_name.lower() == col for c in t.columns)]
            except Exception:
                have = []
            if have:
                hint += (f"\nThe table(s) you used have no '{col}' column. Tables that DO have '{col}' (switch to the one "
                         f"that holds the same measure -- a follow-up keeps the previous filters, not necessarily its "
                         f"table): {', '.join(have[:8])}")
    return hint


_FILTER_LITERAL_RE = re.compile(r"(?:=|<>|!=|\bin\s*\(|\blike|,)\s*'([^']*)'", re.IGNORECASE)

_DATE_LITERAL_RE = re.compile(r"^\d{4}(-\d{2}){0,2}([ t][\d:.]+)?$")


def _filter_literals(sql: str) -> list[str]:
    """String values the SQL compares against (=, <>, IN (...), LIKE) -- not labels after
    THEN / ELSE / AS, and not dates."""
    return [v for v in _FILTER_LITERAL_RE.findall(sql) if v.strip() and not _DATE_LITERAL_RE.match(v.strip().lower())]


def _zero_is_genuine(sql: str) -> bool:
    """Zero rows with every filter value a REAL stored value: the filters are right, so zero
    is the answer (e.g. no project below a stock threshold) -- a repair round would only
    resend the same SQL. An unknown value (a likely misspelling / wrong column) still
    gets the repair."""
    # A literal compared case-sensitively (plain '=' / IN, no LOWER / UPPER / ILIKE around it) must be stored
    # in that exact case. 10 Nov retest: circle = 'EDC Agra' (stored 'edc agra') -> 0 rows kept as the answer
    # ('no 1PH installs') instead of a repair; the real figure was 536.
    literals = _filter_literals(sql)
    # Athena (hes_*) tables keep no sampled values, so 'known exactly' can only come from ANOTHER system's column.
    # 12 Nov: outage_ranking WHERE cluster = 'kashi' (stored 'Kashi') -> 0 rows accepted because WFM's project
    # column stores 'kashi'; the answer said Varanasi has no outage data. A case-sensitive text filter on an
    # Athena table that matched nothing gets the one repair round.
    if re.search(r"\bhes_\w+\.", sql, re.I) and any(not _case_insensitive(sql, v) for v in literals):
        return False
    return all(knowledge.known_value(v) and (_case_insensitive(sql, v) or knowledge.known_value(v, exact=True))
               for v in literals)


def _case_insensitive(sql: str, literal: str) -> bool:
    lit = re.escape(f"'{literal}'")
    # \s* after the operator: 'LOWER(x) = 'v'' (a space after '=') was never seen as case-insensitive.
    return bool(re.search(r"\b(?:lower|upper)\s*\([^()]*\)\s*(?:=|<>|!=|(?:not\s+)?in\s*\([^)]*?|(?:not\s+)?like)\s*" + lit,
                          sql, re.I) or re.search(r"\bilike\s*" + lit, sql, re.I))


def _table_columns(table_names: list[str], catalog) -> set[str] | None:
    """Column names of these catalog tables, for the entity check (None if any is unknown:
    then every check runs). Date-typed columns are tagged '<name>_date' so a 'ts' or
    'refreshed' timestamp still counts as a date column."""
    cols: set[str] = set()
    for name in table_names:
        t = catalog.get_table(name)
        if t is None:
            return None
        for c in t.columns:
            cols.add(c.column_name.lower())
            if re.search(r"date|time", str(c.sql_type).lower()):
                cols.add(f"{c.column_name.lower()}_date")
    return cols or None


def _is_empty(df: pd.DataFrame | None, plan: dict) -> bool:
    """No rows, or one row whose card values are all NULL/0 (a filter matched nothing)."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return True
    cards = [m["alias"] for m in plan["metrics"] if m["alias"] in df.columns]
    return len(df) == 1 and bool(cards) and all(pd.isna(df.iloc[0][c]) or df.iloc[0][c] == 0 for c in cards)


# Share-of-a-whole columns can never pass 100%. 10 Nov retest: 'Compare Kashi and Triveni on installs last month,
# SAT % and defect rate' divided all-time SAT by one month's installs -> 'SAT % 1,140,615.93', 'defect rate 14,261%'.
# Growth / change / vs-target / loading / variance columns can legitimately exceed 100 and are not matched.
_SHARE_COL = re.compile(
    r"(?:sat|defect|faulty|burnt|share|conversion|complet|accura|efficien|collect|realis|realiz|utili[sz]|coverage|"
    r"complian|concluded|confirmed|pending|eligible|invoiced|stuck|success|availability)\w*(?:pct|percent|rate|_%)"
    r"|^(?:pct|percent)_(?:of_|sat|defect|share|complet|collect|realis|utili|eligible|pending|confirmed)", re.I)
_NOT_SHARE = re.compile(r"change|growth|delta|diff|vs_?(?:prev|last|target)|increase|decrease|rise|fall|load|variance", re.I)


def _impossible_shares(df: pd.DataFrame | None) -> list[str]:
    """Share columns (SAT %, defect rate %, collection % ...) holding a value above 100."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return []
    out = []
    for c in df.columns:
        name = str(c)
        if not _SHARE_COL.search(name) or _NOT_SHARE.search(name):
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().any() and float(vals.max()) > 100.5:
            out.append(f"{name} = {float(vals.max()):,.2f}")
    return out


def _double_counted(df: pd.DataFrame | None) -> list[str]:
    """A column that is A + B where A and B are identical on every row: the same items counted twice.
    11 Nov: 'pending SAT by project' UNION-ed the same snapshot twice -> 527,236 eligible pending + 527,236
    'installed not SAT' = 1,054,472 (the real figure is 527,236)."""
    if not isinstance(df, pd.DataFrame) or len(df) < 2:
        return []
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in df.columns}
    num = {c: v for c, v in num.items() if v.notna().all() and (v != 0).any()}
    cols = list(num)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if not (num[a] == num[b]).all():
                continue
            for t in cols:
                if t not in (a, b) and ((num[a] + num[b] - num[t]).abs() < 0.5).all():
                    return [f"{t} = {a} + {b}, but {a} and {b} are identical on every row"]
    return []


_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _row_month(row) -> pd.Timestamp | None:
    """The month a result row is labelled with ('June', 'Jun 2026', 2026-06-01 ...), or None."""
    for v in row:
        if isinstance(v, (pd.Timestamp,)) or hasattr(v, "year") and hasattr(v, "month"):
            try:
                return pd.Timestamp(year=v.year, month=v.month, day=1)
            except Exception:
                continue
        s = str(v).strip().lower()
        m = re.fullmatch(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?:[\s-]+(\d{4}))?", s)
        if m:
            return pd.Timestamp(year=int(m.group(2) or pd.Timestamp.now().year), month=_MONTHS[m.group(1)], day=1)
        m = re.fullmatch(r"(\d{4})-(\d{2})(?:-\d{2})?", s)
        if m:
            return pd.Timestamp(year=int(m.group(1)), month=int(m.group(2)), day=1)
    return None


def _empty_periods(df: pd.DataFrame | None, tables: list[str] | None) -> list[str]:
    """Period rows whose every measure is 0 / empty although the source table holds that period (data skeleton).
    12 Nov: 'feeder loss June vs July' picked months from dt_load_profile's 10-day list (no June) -> June = 0
    feeders, NULL loss, and the answer said June data is missing; feeder_loss holds June."""
    if not isinstance(df, pd.DataFrame) or df.empty or len(df) > 40 or not tables:
        return []
    try:
        from gmr_agents.presentation.investigate import _table_starts
        from gmr_agents.retrieval import data_skeleton
        cards = {c.get("table"): c for c in (data_skeleton.load() or {}).get("tables") or []}
    except Exception:
        return []
    ends = []
    for t in tables:
        for col, span in ((cards.get(str(t).split(".")[-1]) or {}).get("dates") or {}).items():
            if col in ("data_date", "month_date", "period_start"):
                try:
                    ends.append(pd.Timestamp(span[1]))
                except Exception:
                    pass
    start = _table_starts(tables)
    if start is None or not ends:
        return []
    out = []
    for i in range(len(df)):
        nums = pd.to_numeric(df.iloc[i], errors="coerce").dropna()
        if len(nums) and (nums != 0).any():
            continue
        month = _row_month(df.iloc[i])
        if month is not None and start.normalize().replace(day=1) <= month <= max(ends):
            out.append(f"{month:%b %Y}")
    return out if len(out) < len(df) else []


def _run_one_extra(i: int, ex: dict, raw: dict, catalog, model: str) -> dict:
    """Safety-check and run one extra query; never raises."""
    sql = _clean_sql(ex.get("sql"))
    t0 = time.perf_counter()
    guard = sql_guard.check_sql_safety(sql, catalog)
    if not guard["ok"]:
        return {"i": i, "t0": t0, "problem": f"extra query {i} was rejected by the safety check: {guard['reason']}\nSQL: {sql[:800]}",
                "log": {"outcome": "rejected", "reason": guard["reason"][:160]}}
    plan = _to_plan({**raw, "display": {}, "labels": {}}, guard, catalog, model)
    result = executor.execute_sql(plan, catalog)
    if result.get("execution_error"):
        return {"i": i, "t0": t0, "problem": f"extra query {i} failed in the database: {result.get('error_text')}\nSQL: {sql[:800]}",
                "log": {"error": (result.get("error_text") or "")[:160]}}
    return {"i": i, "t0": t0, "log": {"rows": len(result.get("result", []))},
            "extra": {"purpose": str(ex.get("purpose") or f"extra query {i}")[:160], "sql": plan["sql"],
                      "result": result.get("result")}}


def _run_extras(state: dict, raw: dict, catalog, model: str) -> tuple[list[dict], str | None]:
    """Run the planner's extra queries in parallel (latency = the slowest one).
    Returns the results and the first problem (for a repair round), if any."""
    extras = raw.get("extra_queries") if isinstance(raw.get("extra_queries"), list) else []
    todo = [(i, ex) for i, ex in enumerate(extras[:3], 1) if isinstance(ex, dict) and _clean_sql(ex.get("sql"))]
    if not todo:
        return [], None
    with ThreadPoolExecutor(max_workers=len(todo)) as pool:
        done = list(pool.map(lambda a: _run_one_extra(a[0], a[1], raw, catalog, model), todo))
    out, problem = [], None
    for d in sorted(done, key=lambda d: d["i"]):
        _step(state, f"extra{d['i']}", d["t0"], **d["log"])
        if "extra" in d:
            out.append(d["extra"])
        problem = problem or d.get("problem")
    return out, problem


_MISSING_DATA_RE = re.compile(r"schema|not (?:available|present|provided|included|contain)|does not (?:contain|have|include)|"
                              r"missing|insufficient|no (?:data|table|column|source)|cannot be determined|lacks? ",
                              re.IGNORECASE)


def _widened_tables(triage: dict) -> list[str]:
    """Tables a refusal retry adds: the topics' tables and the tables used by the 2 best
    verified examples, minus those already sent."""
    names = business_rules.tables_for(triage["topics"])
    for ex in business_rules.pick_examples(triage.get("examples"), triage["question"], 2):
        for sql in [ex.get("sql") or ""] + [x.get("sql") or "" for x in ex.get("extra") or []]:
            names += _TABLE_REF_RE.findall(sql)
    have = {t.lower() for t in triage["tables"]}
    out = [t for t in dict.fromkeys(n.lower() for n in names) if t not in have]
    if not triage.get("cross_domain") and triage.get("domain") in ("wfm", "mdm"):
        # Only the planning catalog's own tables: the SQL guard rejects any other system's table, so offering one
        # (19 Nov: gold_mi_installation_day_agg from a SAT example on an MDM-routed question) wastes the retry.
        from gmr_agents.catalog.catalog import get_catalog
        own = {t.table_name.lower() for t in get_catalog(triage["domain"]).list_tables()}
        out = [t for t in out if t in own] if own else out
    return out

_PLAN_SYSTEM += "\n- " + injection.UNTRUSTED_RULE
