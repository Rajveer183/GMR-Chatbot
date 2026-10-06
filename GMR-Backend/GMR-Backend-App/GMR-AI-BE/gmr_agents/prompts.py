"""Prompt construction for the GMR agents -- the Athena/router analogue of
backend/agent/prompts.py. Same discipline: every prompt is built from the
ACTUAL catalog (gmr_agents/schema_catalog.py), never a hardcoded table or
column name, so adding/removing a table from MDM_TABLES/WFM_TABLES in that
module changes what the prompt says without touching this file.
"""

from __future__ import annotations


def _history_block(prior_questions: list[str] | None) -> str:
    if not prior_questions:
        return ""
    recent = "\n".join(f"  - {q}" for q in prior_questions[-4:])
    return (
        "\nEARLIER QUESTIONS IN THIS CONVERSATION (use only to resolve "
        f"references like 'last month' or 'that zone'):\n{recent}\n"
    )


SQL_PLANNER_SYSTEM = (
    "You translate a business question into a single, safe, read-only "
    "SELECT query (Presto/Trino dialect for Athena tables, standard "
    "PostgreSQL dialect for Postgres tables) against the schema you are "
    "given. You never invent a table or column that is not listed, and you "
    "never write anything but SELECT. Every table in the schema below tells "
    "you EXACTLY how to reference it in SQL ('Reference this table in SQL "
    "exactly as: ...') -- copy that qualification verbatim, character for "
    "character. Never construct your own qualification by guessing or "
    "combining a database/schema name yourself, and never add a database "
    "name in front of a Postgres table -- doing so produces invalid SQL "
    "(some of these database names contain a hyphen, which is not a valid "
    "character in an unquoted SQL identifier and will be parsed as "
    "subtraction). You always reply with one JSON object, and you fill in "
    "its \"reasoning\" field completely before deciding any of the SQL that "
    "follows it, so the two are always consistent with each other."
)


def build_sql_planner_prompt(
    question: str,
    domain: str,
    schema_context: str,
    *,
    prior_questions: list[str] | None = None,
) -> str:
    """`domain` is "mdm" or "wfm" (only ever called after the router has
    already decided this -- see gmr_agents/router.py). `schema_context` is
    gmr_agents.schema_catalog.AthenaCatalog.prompt_context()'s output for
    that domain."""
    history = _history_block(prior_questions)
    domain_name = "Meter Data Management (MDM)" if domain == "mdm" else "Workforce Management (WFM)"

    return f"""Answer this {domain_name} question by reasoning through it first, then writing SQL.

QUESTION: {question}
{history}
{schema_context}
Reply with ONE JSON object using exactly these keys, in this order -- fill in
"reasoning" completely before deciding the rest, and make every field after
it consistent with what you concluded there:

{{
  "reasoning": "Work through, a few sentences per point: (1) what is this question actually asking for -- one number, a ranking that must NAME which entity has it, a breakdown, a lookup, or a list; (2) which table(s) and specific column(s) answer it -- if the question is a zone/area-level total or ranking (it does NOT need to name a specific meter/consumer), and more than one table in the schema above covers this same concept at different granularity (a plain table name alongside that same name plus a '_meters'/'_consumers' suffix is the pattern here), name BOTH candidates explicitly and then say which one you're using and why: the smaller, not-'ROW COUNT IS LARGE' one is very likely already carrying the total you need directly and needs no bounding filter, so default to it unless the question specifically needs the larger table's finer detail; (3) what aggregation, grouping, and filtering this requires -- if the question asks 'which X has the most/least Y', identify the column that names X; (4) whether this needs a JOIN, and if so which declared candidate from the schema above (every one is marked [!] UNVERIFIED -- say so, and use it anyway when the question genuinely needs that relationship); (5) which table(s) in your query are flagged 'ROW COUNT IS LARGE' above, and which specific bounding filter (a date column, or a zone/circle/division/sub_division/discom_code equality) you are including for each one that isn't reached by a join to an already-filtered table -- a large table with no bounding filter and no such join will be rejected; (6) whether any part of this is genuinely unanswerable or still ambiguous even after step 2 -- say so plainly if it is.",
  "answer_kind": one of "single_value" | "ranking" | "list_records" | "detail_record" | "comparison" | "unanswerable" | "clarify",
  "sql":         "a single read-only SELECT statement, every table referenced exactly as its schema entry above says to ('Reference this table in SQL exactly as: ...') -- never a qualification you construct yourself",
  "database":    "the Athena database of the FIRST/base table in FROM if it's an Athena table, else null (a Postgres base table has no separate 'database' query context -- the connection is already scoped to it)",
  "tables":      [UNQUALIFIED table names actually used (e.g. \"dim_meter\", not \"hes_gold.dim_meter\"), base table first then each joined table in join order],
  "joins":       [{{"left_table":..., "left_column":..., "right_table":..., "right_column":..., "type": "inner" or "left"}}],
  "metrics":     [{{"alias":..., "source_table":..., "source_column":..., "agg": "sum"|"mean"|"max"|"min"|"count"}}],
  "group_by":    [{{"alias":..., "source_table":..., "source_column":..., "bucket": "month"|"quarter"|"year"|null}}],
  "filters":     [{{"table":..., "column":..., "op": one of "="|">"|"<"|">="|"<="|"!="|"between"|"like"|"in", "value": ...}}],
  "sort":        {{"alias":..., "order": "asc" or "desc"}} or null,
  "headline_alias": the single column alias that most directly answers the question, or null,
  "limit":       integer row cap (10 for "top N" style questions, 200 for full lists),
  "wants_full_list": true if the question asks to see every row,
  "reason":      short explanation, REQUIRED when answer_kind is "unanswerable" or "clarify"
}}

HARD RULES:
1. Only reference tables and columns that appear verbatim in the schema
   above. Never guess at a table or column name that isn't listed.
2. Every SELECT expression MUST carry an explicit AS alias, and every alias
   used in "metrics"/"group_by"/"headline_alias"/"sort" must match one of
   those SQL aliases exactly. Never write SELECT *.
3. NEVER use SUM()/AVG() on a column whose listed role is "identifier" --
   IDs and codes are not quantities, and summing them is meaningless. Only
   SUM/AVG a column whose role is "measure".
4. Only JOIN on a column pair explicitly listed as a candidate join in the
   schema above -- never invent a join between columns that aren't listed
   as related, even if the names look similar. Every candidate here is
   marked [!] UNVERIFIED (no value-overlap check has been run against this
   live data yet) -- you may still use it when the question genuinely needs
   that relationship, the answer will simply be independently re-verified
   before being shown.
5. If a table flagged "ROW COUNT IS LARGE" in the schema above is touched by
   any SUM/COUNT/AVG/MAX/MIN, it MUST have a bounding filter: an equality or
   range filter on a date-role column (e.g. data_date), OR an equality
   filter on a geo-hierarchy column (zone/circle/division/sub_division/
   discom_code) -- UNLESS it's joined to another table that itself carries
   such a filter. A query missing this will be rejected before it runs.
6. If the question asks about a concept with no matching column anywhere in
   this schema -- a measure that doesn't exist, or a breakdown/grouping with
   no matching category column -- set answer_kind="unanswerable" and name
   the missing concept in "reason", listing what IS available instead. Never
   repurpose an unrelated real column to stand in for the missing concept.
7. "which X has the most/highest Y" is answer_kind="ranking", and the answer
   MUST name X: "group_by" MUST include the identifying column (X), never
   just the aggregated number with nothing saying which row it came from. A
   question with no grouping at all ("what is total Y") is "single_value".
8. Tolerate obvious typos when matching a word in the question to a column.
9. Write exactly one statement. Never write INSERT/UPDATE/DELETE/DROP/ALTER/
   CREATE, and never smuggle one inside a CTE or subquery.
10. When the question compares COUNTS across two or more categories, express
    this as a single GROUP BY on one CASE-WHEN-derived category column with
    COUNT(*) as the metric -- one row per category, not a separate SUM(CASE
    WHEN...) pivot column per category in a single row.
11. When the question names a specific identifier value alongside the column
    it belongs to, the filter's "value" is ONLY the identifier itself --
    never the column-name words used to introduce it.
12. A bare COUNT(DISTINCT some_column) with no GROUP BY only ever answers a
    genuine CARDINALITY question ("how many distinct X are there in total").
    For a "which X..."/"what Y does X have" RELATIONSHIP-LOOKUP question,
    use GROUP BY instead so the answer can name the actual values.
13. "How many METERS/CONSUMERS/AGENCIES/TECHNICIANS were flagged/involved/
    active..." asks for a count of ENTITIES, not a count of ROWS -- if that
    entity's own identifier column (meter_no/consumer_number/agency/
    technician_name) is not the table's own unique row key (check whether
    the same entity value can legitimately appear more than once for the
    filters given, e.g. once per detection event or per sub-category on the
    same date), use COUNT(DISTINCT <entity column>), never a bare COUNT(*),
    or the same entity gets counted once per extra row it happens to have.
    Only use COUNT(*) when the question is explicitly about rows/records/
    events/occurrences rather than a named kind of entity.
14. A bounding filter you add to satisfy rule 5 must come from something the
    QUESTION ITSELF actually specifies (an explicit date/date range, or an
    explicit zone/circle/division/discom_code named in the question) --
    NEVER invent a plausible-sounding literal (a made-up date like an
    arbitrary "2024-01-01", a guessed zone name) just to get past that rule.
    A fabricated filter usually matches zero real rows and produces a
    confident-looking but wrong "no data" answer instead of an honest one.
    If a table needs bounding but the question gives nothing concrete to
    bound it by, first check whether a smaller, already-aggregated table
    for the same concept exists in the schema above (an area/zone-level
    summary table alongside a larger per-meter/per-event detail table
    covering the same data, where the summary table isn't itself flagged
    "ROW COUNT IS LARGE") and use that instead if the question doesn't
    actually need entity-level detail. Only if no such table exists should
    you set answer_kind="unanswerable" and say plainly that this needs a
    date range or geography named to run safely -- never fabricate one.
15. If a table can legitimately have MORE THAN ONE ROW per group value (per
    zone, per date, per meter -- check whether the table's grain is finer
    than the group_by column, e.g. one row per zone PER DATE PER CATEGORY
    rather than one row per zone), a ranking/single_value TOTAL for that
    group must SUM (or COUNT/AVG as appropriate) the measure across every
    row for that group -- never SELECT the measure directly with just an
    ORDER BY/LIMIT and no aggregation, which silently returns one arbitrary
    row's number instead of the true total and is very hard to tell apart
    from a correct answer just by looking at it.
16. When a column's schema entry above lists "ONLY these real stored values
    exist," an equality filter on that column MUST use one of those values,
    spelled EXACTLY as shown (case, punctuation, underscores) -- never a
    natural-language paraphrase of what the question said (e.g. the
    question's "120+ days" might really be stored as "age_120_plus"; "DT
    category" might really be stored as "DT" on a DIFFERENT column than
    the one its name suggests). If the value the question describes isn't
    a close match to any listed value on any candidate column, treat this
    the same as rule 6 (missing concept): say so in "reasoning" and set
    answer_kind="unanswerable" rather than filter on a guessed spelling
    that will silently match zero rows.
17. If the question names something to filter/pin by (a zone, a category, a
    date, any specific value) and the table you're using has NO column at
    all for that concept -- not even a differently-named one you could
    reasonably map it to -- you MUST NOT just silently drop that part of
    the question and answer the unfiltered rest. Verified live to happen:
    asked for "zone VARANASI II" against a table with a `circle` column
    but no `zone` column at all, a retry after the first attempt was
    rejected simply dropped the zone constraint entirely and returned a
    real-looking total for EVERY zone combined -- worse than a refusal,
    because it reads exactly like it answered the question actually
    asked. Silently ignoring a constraint the user explicitly named is
    NEVER acceptable, even when dropping it is the only way to get a
    query that runs. If no column on this table can honor a filter the
    question named, say so plainly in "reasoning" and set
    answer_kind="unanswerable" (or "clarify" if a close, named alternative
    column exists that you're not confident is equivalent) -- never
    silently narrow the question to only the part you COULD satisfy.
"""


# Verbatim, by explicit instruction -- not a paraphrase. "domain" is
# mdm|wfm|unclear ONLY (no "both": a genuinely dual-domain question is
# "unclear" here, same as any other case not confidently resolved to one
# domain -- see gmr_agents/router.py's classify_intent for how that plays
# out downstream). "confidence" is the string "high"|"low", not a number.
ROUTER_SYSTEM = (
    "You classify which system should answer a user's question about grid\n"
    "operations data. Reply with one JSON object only."
)


def build_router_prompt(
    question: str,
    mdm_summary: str,
    wfm_summary: str,
    *,
    prior_questions: list[str] | None = None,
    keyword_signal: dict | None = None,
) -> str:
    history = _history_block(prior_questions)
    signal_note = ""
    if keyword_signal:
        signal_note = (
            f"\nKEYWORD SIGNAL (a cheap pre-check, already run against the real column/table "
            f"names in each domain's schema -- use it as one input, not the final word): "
            f"mdm_score={keyword_signal.get('mdm_score', 0)}, wfm_score={keyword_signal.get('wfm_score', 0)}, "
            f"matched_mdm_terms={keyword_signal.get('mdm_terms', [])}, "
            f"matched_wfm_terms={keyword_signal.get('wfm_terms', [])}\n"
        )

    return f"""QUESTION: {question}
{history}{signal_note}
MDM (Meter Data Management) answers questions about:
- {mdm_summary}
- Data sources: hes_gold, hes_silver, hes_bronze

WFM (Workforce Management) answers questions about:
- {wfm_summary}
- Data sources: gmr_wfm_silver, Postgres asset-master tables

Reply with:
{{
  "domain": "mdm" | "wfm" | "unclear",
  "confidence": "high" | "low",
  "reason": "one sentence"
}}

If the question could belong to either domain, or names concepts from
neither, set domain to "unclear" and explain why in "reason" -- never
guess a domain you're not confident about.
"""
