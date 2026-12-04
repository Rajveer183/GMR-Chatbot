"""Verifier (no LLM): do the SQL's filters match what the question names?

Runs after the safety check (validation/sql_guard.py) and before execution.
Two error classes seen in testing, both cheap to catch:
  * MISSING  the question names a project / OEM / category / SAT stage / year /
             top-N that the SQL never mentions ("defects for SEIPL" without SEIPL)
  * LEAKED   the SQL filters on a project or OEM the question never named -- a
             filter copied from an example ("... = 'kashi'" for an all-projects ask)
A problem goes back to the query writer as one repair hint. It never rewrites SQL
and never blocks an answer on its own: it only flags clear mismatches.
`question` should be the resolved question (follow-ups already carry the
previous turn's entities), so carried filters are not reported as leaks.
"""

from __future__ import annotations

import re

from gmr_agents.execution.ist_today import today as _ist_today  # IST date on any machine

_PROJECTS = {"agra": ["agra"], "kashi": ["kashi", "kasi", "varanasi"],
             "triveni": ["triveni", "trivei", "prayagraj", "mirzapur"]}
_OEMS = {"aew": ["aew"], "cap": ["cap"], "hpl": ["hpl"], "seipl": ["seipl"]}
_CATEGORIES = {"CONSUMER": ["consumer meter", "consumer meters", "consumer only", "consumers only"],
               "DT": ["dtr", "dt meter", "dt meters", "transformer"],
               "FEEDER": ["feeder meter", "feeder meters", "feeders only", "feeder only"]}
# Consumer meter types: Postgres value -> aliases in the question, and the spellings that
# count as "used" in SQL (Athena silver writes e.g. 'NSM1-PH', so '1-ph' counts for 1PH).
_METER_TYPES = {"1PH-Consumer_meter": (["1ph", "1 ph", "1 phase", "1phase", "single phase", "singlephase"],
                                       ["1ph", "1-ph", "1_ph"]),
                "3PH-Consumer_meter": (["3ph", "3 ph", "3 phase", "3phase", "three phase", "threephase"],
                                       ["3ph", "3-ph", "3_ph"]),
                "LTCT-Consumer_meter": (["ltct", "lt ct"], ["ltct"]),
                "HTCT-Consumer_meter": (["htct", "ht ct"], ["htct"])}
# (unit, how the question asks for it, what the SQL's GROUP BY must contain)
_TIME_BREAKDOWNS = [
    ("weekly", r"\b(?:weekly|week[- ]?wise|weekwise|each week|every week|by week|week by week|per week)\b",
     r"(?:week|/\s*7)"),
    ("daily", r"\b(?:daily|day[- ]?wise|daywise|each day|every day|by day|day by day|date[- ]?wise)\b",
     r"(?:period_start|date|day)"),
    ("monthly", r"\b(?:monthly|month[- ]?wise|monthwise|each month|every month|by month|month by month)\b",
     r"(?:month|period_start)"),
]
_PER = {"weekly": "week", "daily": "day", "monthly": "month"}
_PLACE_RANK_RE = re.compile(r"\b(?:top|bottom|lowest|highest|worst|best|least|most|lagging|leading)\b", re.I)
# 'weekly summary', 'monthly billing estimate', 'daily average' describe a figure, not one row per period.
_NOT_BREAKDOWN = (r"(?:summary|report|update|review|meeting|status|off|billing|bill|estimate|rate|run[- ]rate|target|"
                  r"pace|avg|average|mean|limit|cap)\b")


def _time_grouped(low: str, bucket: str) -> bool:
    """The SQL groups by the period: the bucket is in GROUP BY, or GROUP BY uses positions /
    aliases and the bucket is in the SELECT list ("date_trunc('month', period_start) AS month ... GROUP BY 1")."""
    if not re.search(r"\bgroup\s+by\b", low):
        return False
    if re.search(r"\bgroup\s+by\b[^;]*?" + bucket, low, re.DOTALL):
        return True
    select_list = re.search(r"\bselect\b(.*?)\bfrom\b", low, re.DOTALL)
    return bool(select_list and re.search(bucket, select_list.group(1)))
_NUM_WORDS = {"three": 3, "five": 5, "ten": 10, "twenty": 20, "fifteen": 15}


def _words(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", str(text).lower()) + " "


# A correction names the value it takes BACK: 'Sorry, I meant Kashi, not Triveni' (12 Nov: the SQL was sent back
# for never using Triveni and then filtered IN ('kashi', 'triveni')).
_NEGATED_RE = re.compile(r"\b(?:not|instead of|rather than|na ki)\s+([a-z0-9]+)|\b([a-z0-9]+)\s+nahi\b", re.I)


def _named(text: str, table: dict[str, list[str]]) -> set[str]:
    w = _words(_NEGATED_RE.sub(" ", str(text or "")))
    return {key for key, aliases in table.items() if any(f" {a} " in w for a in aliases)}


def meter_types(question: str) -> list[str]:
    """Consumer meter types the question names ('1ph', 'single phase', 'LTCT' ...), as Postgres values."""
    w = _words(question)
    return [mt for mt, (aliases, _) in _METER_TYPES.items() if any(f" {a} " in w for a in aliases)]


def _filtered(sql: str, values: list[str]) -> set[str]:
    """Values the SQL uses as an equality / IN filter (not just a breakdown label)."""
    low = sql.lower()
    hits = set()
    for v in values:
        if re.search(rf"(=\s*'{v}'|in\s*\([^)]*'{v}'[^)]*\)|like\s*'%{v}%')", low):
            hits.add(v)
    return hits


def _grouped_by(low: str, column: str) -> bool:
    """The SQL breaks the result down by this column (GROUP BY / PARTITION BY ... column)."""
    return bool(re.search(rf"\b(?:group|partition)\s+by\b[^;]*?\b{column}\b", low, re.DOTALL))


_RANKING_RE = re.compile(r"\b(?:top|bottom|highest|lowest|most|least|rank\w*|worst|best|which|leading|lagging)\b", re.I)


def _grouped_by_place(low: str) -> bool:
    return any(_grouped_by(low, c) for c in ("zone", "circle", "division", "sub_division", "discom", "project"))


_SHARE_RE = re.compile(r"\b(?:share|percent|percentage)\b|%", re.I)
_COMPARE_RE = re.compile(r"\b(compare|compared|comparison|versus|vs|other|others|rank|ranking|"
                         r"highest|lowest|best|worst)\b")
_DATE_COLUMN_RE = re.compile(r"(date|time|_at$|^year|year$|month|period|^day|_day$|week)")


def _stock_filtered_by_place(sql: str) -> bool:
    """A query level that computes a stock balance (stock_consumed_count) and filters its OWN
    rows on zone / circle / division -- a zone used only inside a subquery that finds the
    zone's project is fine."""
    low = sql.lower()
    if "stock_consumed_count" not in low or "gold_meter_inventory_event_" not in low:
        return False
    try:
        import sqlglot
        from sqlglot import exp
        tree = sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return False
    for select in tree.find_all(exp.Select):
        own = lambda node: node.find_ancestor(exp.Select) is select
        if not any(c.name.lower() == "stock_consumed_count" and own(c) for c in select.find_all(exp.Column)):
            continue
        where = select.args.get("where")
        if where and any(c.name.lower() in _PLACE_LEVELS and c.find_ancestor(exp.Select) is select
                         for c in where.find_all(exp.Column)):
            return True
    return False


# Zone is not here: a zone filter on stock is right (it reads the event rows stored with that zone, like the
# dashboard's one-zone tiles; zone-wise breakdowns get warehouse stock placed by sql/hierarchy.py); circle /
# division have no stock.
_WITHOUT_SAT_RE = re.compile(r"\b(without|pending|awaiting|no|not)\s+(a\s+)?sat\b|\bsat\s+(pending|not done|baaki)\b|"
                             r"(?:\bnot|n't|\bnever|\byet\s+to)\s+(yet\s+)?(?:been\s+)?(clear(?:ed)?|pass(?:ed)?|through|done)\s+(?:the\s+)?sat\b",
                             re.I)
_AGEING_RE = re.compile(r"\b(age|ageing|aging|aged|old|older|band|bands|days?|since|how long|stuck|why)\b", re.I)
# 'eligible pending SAT' / 'eligible meters pending SAT' / 'eligible non-SAT' -- not 'eligible SAT vs pending SAT'.
_ELIGIBLE_PENDING_RE = re.compile(r"\beligible\s+(?:meters?\s+)?(?:pending|awaiting|non[- ]?sat|without\s+sat)\b", re.I)
_SAT_TICKET_RE = re.compile(r"\b(tickets?|complaints?|escalat\w*|o&m|non[- ]?comm)\b", re.I)
# The two tables the pending-SAT split reads (installed_not_sat; eligible_pending_sat = the Non-SAT Ageing card).
SAT_SPLIT_TABLES = ("gold_mi_sat_invoice_snapshot", "gold_non_sat_ageing_snapshot")


def pending_sat_count_question(question: str) -> bool:
    """A plain 'without SAT' / 'pending SAT' count: no age bands, not about O&M tickets, not one meter. The
    question side of the total-AND-split rule in check() (the SQL side adds its own exemptions there)."""
    return bool(_WITHOUT_SAT_RE.search(question) and not _AGEING_RE.search(question)
                and not _SAT_TICKET_RE.search(question) and not _SERIAL_RE.search(question))


# A meter serial in the question (letters then digits, e.g. AL1228741): the question side of the one-meter master
# rule in check() ('dim_meter UNION ALL dim_meter_replaced').
_MASTER_SERIAL_RE = re.compile(r"\b(?=[A-Za-z]{1,4}\d)[A-Za-z]{1,4}\d{6,10}\b")
# The serial only feeds a code lookup: (SELECT MAX(dtr_code) FROM hes_gold.dim_meter WHERE meter_no = '...').
_SERIAL_CODE_LOOKUP_RE = re.compile(
    r"\(\s*select\s+(?:max\s*\(\s*)?(dtr_code|feeder_code)\s*\)?\s+from\s+hes_gold\.dim_meter\s+(?:\w+\s+)?where\s+"
    r"(?:\w+\.)?meter_no\s*=\s*'[a-z]{1,4}\d{6,10}'\s*\)")


def required_tables(question: str, tables=()) -> list[str]:
    """Tables check() will ask for on this question whatever the SQL says, so the planner's FIRST prompt can hold
    them (agents/sql_writer/planner._plan_prompt). R15, 2 Dec: with lean scope the router often named only the
    Non-SAT Ageing table for a plain pending-SAT count; the split rule then demanded installed_not_sat from
    gold_mi_sat_invoice_snapshot, which the planner had never been shown. 30 days of logs: first attempt OK 14/36
    without that table in the schema vs 36/54 with it (split-rule repairs 19/36 vs 11/54).
    'ELIGIBLE pending SAT' is the ageing card alone (exempt in check()), so it needs nothing extra.
    `tables` = the tables already chosen for the first schema. R17, 2 Dec: a meter serial + dim_meter chosen ->
    check() demands dim_meter_replaced too (one-meter master rule); 30 days: 6/6 lean-path lookups with
    first schema ['dim_meter'] were sent back for it ('Details of consumer AL1157049', 'Which feeder is ...')."""
    out = []
    if pending_sat_count_question(question) and not _ELIGIBLE_PENDING_RE.search(question):
        out += list(SAT_SPLIT_TABLES)
    if _MASTER_SERIAL_RE.search(question) and any(str(t).lower() == "dim_meter" for t in tables):
        out.append("dim_meter_replaced")
    return out
_CONSUMER_RE = re.compile(r"\bconsumers?\b(?!\s*(number|no\b|id\b|name|account|code))", re.I)
_TYPE_WISE_RE = re.compile(r"\btype[- ]?wise\b|\bby (meter )?types?\b|\btypes? wise\b|\beach type\b", re.I)
_PLACE_LEVELS = {"circle", "division", "sub_division"}
_TREND_CUBE = "gold_mi_productivity_trend_month_agg"
# Words that name the Monthly Productivity trend card (KPI 3); the cube's own measure may also be asked by name.
# The card is monthly only: a 'daily / weekly productivity trend' is KPI 2's.
_KPI3_CARD_RE = re.compile(r"(?<!daily )(?<!weekly )\bproductivity trend\b|\b(?:monthly|month[- ]?wise) (?:mi )?productivity\b|"
                           r"\bkpi[- ]?3\b", re.I)
_KPI3_RE = re.compile(_KPI3_CARD_RE.pattern + r"|\b(?:average|avg\.?) active technicians\b", re.I)
_SUPPLY_CARD_RE = re.compile(r"\b(?:supply|inventory) utili[sz]ation\b|\butili[sz]ation rate\b|\bmi pace\b|"
                             r"\bpace vs\.? stock\b|\bstock availa?bi?li?ty\b", re.I)
_DISCOM_PROJECTS = {"puvvnl": ["kashi", "triveni"], "dvvnl": ["agra"]}
_DROPPED_TYPE_RE = re.compile(r"meter_type\s*(?:<>|!=)\s*'other-consumer_meter'|"
                              r"meter_type\s+not\s+in\s*\([^)]*'other-consumer_meter'|meter_type\s+is\s+not\s+null")
_REVENUE_AGEING_RE = re.compile(r"\brevenue\s+(?:not|un)[- ]?reali[sz]ed\b.*\b(?:ageing|aging|aged|age|old|days)\b|"
                                r"\brevenue\s+ageing\b", re.I)
_SERIAL_RE = re.compile(r"\b[A-Za-z]{1,4}\d{6,10}\b")
_STOCK_STAGE_RE = re.compile(r"\bwith (?:the )?(?:technicians?|supervisors?|agenc(?:y|ies))\b|"
                             r"\bin (?:the )?(?:gmr )?warehouses?\b", re.I)


_PLACE_LITERAL_RE = re.compile(r"\b(zone|circle|division|sub_division|filter_label)\b\s*\)?\s*"
                               r"(?:=\s*'([^']+)'|in\s*\(([^)]*)\))", re.I)


def _unknown_places(low: str) -> list[str]:
    """Place literals (zone / circle / division / sub-division / KPI 3 filter_label) that no stored place
    has, with the stored names that contain the asked words. Skipped until the place list has loaded."""
    from gmr_agents.execution import hierarchy

    places = hierarchy.place_names()
    if not places:
        return []
    known = set(places) | {"all", "unmapped", ""} | set(_PROJECTS) | {"puvvnl", "dvvnl"}
    out = []
    for m in _PLACE_LITERAL_RE.finditer(low):
        values = [m.group(2)] if m.group(2) is not None else re.findall(r"'([^']*)'", m.group(3) or "")
        for v in values:
            v = v.strip().lower()
            if v in known:
                continue
            words = [w for w in re.findall(r"[a-z]+", v) if len(w) > 2 and w not in {
                "edd", "edc", "eudc", "eudd", "edsd", "zone", "circle", "division", "sub"}]
            near = sorted(p for p in places if words and all(w in p for w in words))[:5]
            out.append(f"no stored {m.group(1)} is named '{v}'" + (f" -- the stored names are {near}" if near else "")
                       + " (place names are stored in full, e.g. 'edd chunar', 'edc agra')")
    return out


_PLACE_FILTER_RE = re.compile(r"(?:lower\(\s*)?\b(?:trimmed_)?(project|zone|circle|division|sub_division)\b\s*\)?\s*=\s*'([^']+)'")


def _without_subqueries(text: str) -> str:
    """`text` with every parenthesised SELECT removed (balanced parentheses)."""
    out, i = [], 0
    while i < len(text):
        m = re.compile(r"\(\s*select\b").search(text, i)
        if not m:
            out.append(text[i:])
            break
        out.append(text[i:m.start()])
        depth, j = 0, m.start()
        while j < len(text):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
            if depth == 0:
                break
        i = j
    return "".join(out)


def _union_place_gaps(low: str) -> list[str]:
    if "gold_meter_defect_event_day_agg" not in low or "gold_mi_installation_" not in low or "union all" not in low:
        return []
    legs = []
    for chunk in re.split(r"\bunion all\b", low):
        # the first leg starts after the outer query's '(' ; the last ends at the ')' closing it
        opens = [m.start() for m in re.finditer(r"\(\s*select\b", chunk)]
        while opens and chunk[opens[-1]:].count("(") > chunk[opens[-1]:].count(")"):
            chunk = chunk[opens[-1] + 1:]
            opens = [m.start() for m in re.finditer(r"\(\s*select\b", chunk)]
        depth = 0
        for k, ch in enumerate(chunk):
            depth += {"(": 1, ")": -1}.get(ch, 0)
            if depth < 0:
                chunk = chunk[:k]
                break
        legs.append(chunk)
    defect = [_without_subqueries(l) for l in legs if "gold_meter_defect_event_day_agg" in _without_subqueries(l)]
    installed = [_without_subqueries(l) for l in legs if "gold_mi_installation_" in _without_subqueries(l)]
    if not defect or not installed:
        return []
    wanted = {(c, v) for l in defect for c, v in _PLACE_FILTER_RE.findall(l)}
    have = {(c, v) for l in installed for c, v in _PLACE_FILTER_RE.findall(l)}
    return [f"the installed-meters leg also needs {c} = '{v}' (the defect leg filters it; the OEM subquery alone does "
            "not narrow the installed base)" for c, v in sorted(wanted - have)]


_PLACE_COLS = ("project", "discom", "zone", "circle", "division", "sub_division", "cluster")


def _union_filter_gaps(sql: str) -> list[str]:
    """A UNION ALL whose legs read tables must filter the same places in every leg. 11 Nov retest: 'their pending SAT
    counts' (Kashi, Triveni) filtered the Non-SAT leg to both projects but not the MI-vs-SAT leg -> an Agra row and a
    Total over all three projects."""
    try:
        import sqlglot
        from sqlglot import exp
        tree = sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return []
    out = []
    for union in tree.find_all(exp.Union):
        if isinstance(union.parent, exp.Union):
            continue  # handled from the top of the chain
        legs, stack = [], [union]
        while stack:
            u = stack.pop()
            for side in (u.left, u.right):
                (stack if isinstance(side, exp.Union) else legs).append(side)
        legs = [l for l in legs if isinstance(l, exp.Select)
                and isinstance((l.args.get("from") or l.args.get("from_") or exp.Null()).this, exp.Table)]
        if len(legs) < 2:
            continue

        def filtered(leg):
            where = leg.args.get("where")
            cols = set()
            if where is not None:
                for c in where.find_all(exp.Column):
                    if c.name.lower() in _PLACE_COLS:
                        cols.add(c.name.lower())
            return cols

        per_leg = [filtered(l) for l in legs]
        wanted = set().union(*per_leg)
        for leg, have in zip(legs, per_leg):
            missing = wanted - have
            if missing:
                table = (leg.args.get("from") or leg.args.get("from_")).this.name
                out.append(f"every UNION ALL leg needs the same place filter: the {table} leg has no "
                           f"{' / '.join(sorted(missing))} filter while another leg filters it")
    return out[:2]


_RUN_OUT_RE = re.compile(r"\brun(?:s|ning)? (?:out|dry)\b|\bdays? (?:of stock )?left\b|\bstock (?:will )?last\b|"
                         r"\bdays of stock\b|\bstock cover\b|\bkitne din\b", re.I)
_WAREHOUSE_ASK_RE = re.compile(r"\bwarehouses?\b|\bgodowns?\b|\bstores?\b|\bdepots?\b|\b\w+[ _](?:hw|zw|swh)\b", re.I)


def _stock_stage(words: str) -> str:
    return next(s for s in ("technician", "supervisor", "agenc", "warehouse") if s in words.lower()).replace("agenc", "agency")


_WAREHOUSE_RE = re.compile(r"\b(?!(?:a|an|the|each|every|per|by|any|one|this|that|which|all|some)\b)[a-z]+[ _-]?"
                           r"(?:hw|zw|swh|warehouse)\b", re.I)


_NON_COMM_TYPES = ("'never comm'", "'meter not in communication'")
_NEVER_COMM_RE = re.compile(r"\bnever[- ]?comm", re.I)
_NOT_IN_COMM_RE = re.compile(r"\bnot in communication\b", re.I)
_COMM_ASK_RE = re.compile(r"\bnon[- ]?comm|\bnever[- ]?comm|communicat|\bcomm(?:s)?\s+(?:fail|issue|problem|ticket|complaint)|"
                          r"\bnot\s+(?:in\s+)?comm(?:unicating)?\b|\boffline\b", re.I)
_OM_AGEING_RE = re.compile(r"\b(ageing|aging|age bands?|age wise|by age)\b", re.I)


def _om_problems(question: str, low: str, asked: str | None = None) -> list[str]:
    """O&M card mistakes seen live on 26 Oct 2026 (each against the WFM dashboard's own SQL). `asked` is the
    user's own wording: triage once widened 'Never comm tickets ageing' to both non-comm types."""
    asked = asked or question
    problems: list[str] = []
    # Technician-days are distinct (technician, day) pairs: the per-category rows are split by meter type, so
    # SUM(technician_day_count) counted a technician twice (2.42 instead of the card's 2.77); the month table's
    # period_start is the month, so COUNT(DISTINCT period_start) there gave '1 active day' (20.36 per day).
    if "gold_om_technician_productivity_" in low:
        if re.search(r"\bsum\s*\(\s*(?:\w+\.)?technician_day_count\s*\)", low):
            problems.append("O&M technician-days = COUNT(DISTINCT (technician_name, period_start)) on "
                            "gold_om_technician_productivity_day_agg, never SUM(technician_day_count)")
        if "gold_om_technician_productivity_month_agg" in low and re.search(r"productiv|per day|per technician",
                                                                            question, re.I):
            problems.append("O&M productivity reads gold_om_technician_productivity_day_agg (day rows), not the "
                            "month table -- its period_start is the month, so days and technician-days are lost")
    # escalation_count counts escalation events; the card counts tickets (Agra pending 3,896 instead of 3,895).
    if "gold_om_discom_escalation_snapshot" in low and "escalation_count" in low:
        problems.append("escalated tickets = SUM(ticket_count) (escalation_count counts repeat escalations of one "
                        "ticket) -- the card counts tickets")
    # The escalations card's summary includes the discom's average days to decide (sum / sum).
    if ("gold_om_discom_escalation_snapshot" in low and not re.search(r"\bgroup\s+by\b", low)
            and "attend_days_sum" not in low):
        problems.append("the escalations summary also gives the discom's average days to attend: "
                        "ROUND(SUM(attend_days_sum)::numeric / NULLIF(SUM(attended_count), 0), 2)")
    # The detail snapshot holds every open ticket; the Never / Non-comm card is its two communication types.
    # Only a communication question needs the two types: the rules send every 'tickets opened / raised / new
    # complaints' count and trend here too (raised_month). 12-25 Nov: 31 repair rounds on 'O&M tickets opened last
    # month by zone', 'trend of new complaints', 'tickets increased in November' -- each one a false alarm.
    if "gold_om_open_ticket_detail_snapshot" in low and _COMM_ASK_RE.search(asked):
        if not any(t in low for t in _NON_COMM_TYPES):
            problems.append("Never / Non-comm reads gold_om_open_ticket_detail_snapshot WHERE complaint_type IN "
                            "('NEVER COMM', 'METER NOT IN COMMUNICATION') -- the table holds every open ticket")
        elif not _grouped_by(low, "complaint_type"):
            one_type = not re.search(r"\bnon[- ]?comm|communication fail", asked, re.I)
            if one_type and _NEVER_COMM_RE.search(asked) and not _NOT_IN_COMM_RE.search(asked) and _NON_COMM_TYPES[1] in low:
                problems.append("the question asks about NEVER COMM tickets only -- complaint_type = 'NEVER COMM'")
            elif one_type and _NOT_IN_COMM_RE.search(asked) and not _NEVER_COMM_RE.search(asked) and _NON_COMM_TYPES[0] in low:
                problems.append("the question asks about METER NOT IN COMMUNICATION tickets only -- complaint_type = "
                                "'METER NOT IN COMMUNICATION'")
            elif (all(t in low for t in _NON_COMM_TYPES)
                  and not re.search(r"filter\s*\(\s*where\s+complaint_type", low)):
                # Live 26 Oct: 'communication failure tickets in Prayagraj II' gave 95,418 with no split.
                problems.append("a non-comm count also gives its split, like the card: SUM(ticket_count) FILTER "
                                "(WHERE complaint_type = 'NEVER COMM') AS never_comm and ... 'METER NOT IN "
                                "COMMUNICATION' AS not_in_communication")
    # HHU rows exist for today (partial uploads) but the card's window ends yesterday. Live 26 Oct: 'HHU readings
    # circle wise in Azamgarh zone in 2026' ran to '2026-12-31' -- EDC-MAU 68 instead of the card's 55.
    if "gold_om_hhu_reading_day_agg" in low:
        import datetime as _dt
        today = _ist_today().isoformat()
        late = [d for d in re.findall(r"'(\d{4}-\d{2}-\d{2})'", low) if d >= today]
        if late or not re.search(r"current_date\s*-\s*1\b|current_date\s*-\s*interval\s*'1 day'|'\d{4}-\d{2}-\d{2}'",
                                 low):
            problems.append("HHU windows end yesterday (period_start <= CURRENT_DATE - 1): the table holds today's "
                            "partial uploads, which the card never shows")
    # 'Tickets closed per technician per day' for a place is the team figure. Live 26 Oct: Triveni came back as
    # one row per technician-day, averaged to 1.67 instead of the card's 1.94.
    # A named technician ('Open tickets with technician "VI MANISH ..."', SQL technician_name ILIKE '%..%') or a
    # 'who is the laziest' ranking -- in the rewrite or the user's own (Hinglish) words -- is per technician by
    # design (1 Dec audit: 3 repairs, each one a false alarm).
    if ("gold_om_technician_productivity_" in low and _grouped_by(low, "technician_name")
            and not re.search(r"\btechnician_name\s*(?:i?like|=)\s*'", low)
            and not re.search(r"\b(top|best|worst|lowest|highest|bottom|most|least|which technician|each technician|"
                              r"technician[- ]?wise|"
                              r"by technician|per technician (?:list|wise)|technicians|named|support|performer"
                              r"|with technician|who|kaun|kon|lazi\w*|lazy|aalsi|slowest|fastest)\b"
                              r"|\bwhich\b[^?]{0,30}\btechnician|\btechnician\s*[\"']",
                              f"{question} {asked}", re.I)):
        problems.append("O&M productivity for a place is the team figure: one row (or one per place) of SUM(complaint_count) "
                        "/ COUNT(DISTINCT (technician_name, period_start)) -- not one row per technician")
    # Complaint meters by SAT status = the tab's tiles (counts), not a meter list. Live 26 Oct: 'Complaint meters SAT
    # status for Triveni in September 2026' listed meters.
    if ("gold_om_meter_complaints_agg" in low and re.search(r"\bsat (?:status|done)\b|\bnon[- ]?sat\b", asked, re.I)
            and not re.search(r"\b(top|most|which meters|list|worst)\b", asked, re.I) and "count(" not in low):
        problems.append("complaint meters by SAT status = the tab's tiles: COUNT(*) meters, SAT Done / Non-SAT meters and "
                        "%, total complaints and per SAT status -- not a list of meters")
    # Active ticket ageing card: every answer carries SAT Done / SAT Pending beside the bands.
    if ("gold_om_open_ageing_snapshot" in low and "age_key" in low and "sat_status" not in low
            and _OM_AGEING_RE.search(question)):
        problems.append("the O&M Active Ticket Ageing card shows SAT Done and SAT Pending beside the bands: add "
                        "SUM(ticket_count) FILTER (WHERE sat_status = 'SAT DONE') AS sat_done and ... 'SAT PENDING' "
                        "AS sat_pending")
    # The productivity table holds roll-up rows ('ALL' + one per category x meter type). Live 27 Oct: ARYENDRA's
    # September closures came back as 26 (13 counted twice) with no category filter.
    if "gold_om_technician_productivity_day_agg" in low and not re.search(r"\bcategory\s*(?:=|<>|!=|in\s*\()", low):
        problems.append("gold_om_technician_productivity_day_agg holds roll-up rows: filter category = 'ALL' (every "
                        "ticket once) or one category -- with no category filter every ticket counts twice")
    # Month wise on the day table needs a month bucket. Live 27 Oct: 'O&M productivity month wise for DT complaints
    # in 2026' grouped by period_start and returned 105 day rows labelled by month.
    if ("gold_om_technician_productivity_day_agg" in low
            and re.search(r"\bmonth(?:ly|[- ]?wise)\b|\beach month\b|\bby month\b|\btrend\b", question, re.I)
            and not re.search(r"\bdaily\b|\bday[- ]?wise\b|\bweekly\b|\bweek[- ]?wise\b", question, re.I)
            and re.search(r"\bgroup\s+by\b[^;]*\bperiod_start\b", low)
            and not re.search(r"date_trunc\s*\(\s*'month'", low)):
        problems.append("month wise = one row per month: GROUP BY date_trunc('month', period_start) (period_start is "
                        "the day here), technician-days still COUNT(DISTINCT (technician_name, period_start))")
    # Tickets closed by a technician are ticket rows by work completion: QC tickets have no closed_date and most
    # non-QC ones none either. Live 27 Oct: ARYENDRA's tickets 'not found' via closed_date (11 non-QC + 2 QC exist).
    if (re.search(r"\b(?:list|show|which)\b.*\btickets?\b.*\bclosed by\b|\btickets? closed by technician\b", asked, re.I)
            and "work_completed_at" not in low):
        problems.append("tickets a technician closed = ticket rows by work completion: unified_non_qc_complaints UNION "
                        "ALL unified_complaints WHERE work_completed_at in the window AND technician_name ILIKE "
                        "'%<name>%' (closed_date is mostly empty)")
    return problems


_MAPPING_TABLES = ("mapping_audit_summary", "mapping_audit_feeder", "mapping_audit", "mapping_audit_candidates",
                   "mapping_audit_evidence")
# HES tables outside _TECHNICAL_TABLES whose 'last month' is set by their own month rules, not the calendar.
_OWN_MONTH_HES_TABLES = ("dt_load_profile", *_MAPPING_TABLES)
# Meter categories as users name them ('DTs or feeders').
_CAT_OR = r"\b(?:dts?|dtrs?|transformers?|feeders?|consumers?|1ph|3ph|ht|single[- ]phase|three[- ]phase)\b"
# Periods the query encoder does not read: 'latest week', 'past 10 days', 'weekly report', 'MTD'. Festival names
# ('since Diwali') come from resolvers/festivals.py.
_NAMED_PERIOD_EXTRA = re.compile(
    r"\b(?:latest|recent|past|previous|current|this|last|next)\s+(?:\d{1,3}\s+|few\s+|couple of\s+)?"
    r"(?:days?|weeks?|fortnights?|months?|quarters?|years?)\b|\b(?:daily|weekly|monthly)\s+(?:report|summary|review|digest|update)\b"
    r"|\b(?:mtd|ytd|wtd)\b|\b(?:month|year|week)[- ]to[- ]date\b", re.I)
def _near(iso: str, day, days: int) -> bool:
    """True when the ISO date string is within `days` of `day`; an impossible date ('2026-02-30') is never near."""
    import datetime as _dt
    try:
        return abs((_dt.date.fromisoformat(iso) - day).days) <= days
    except ValueError:
        return False


# Change / trend wording: the question compares periods even when it names none.
_CHANGE_WORDING = re.compile(
    r"\b(?:increas\w*|decreas\w*|ris(?:e|es|ing)|rose|grow(?:s|n|ing|th)?|grew|declin\w*|drop(?:s|ped|ping)?"
    r"|fall(?:s|ing)?|fell|evolv\w*|over time|trend\w*|chang(?:e|es|ed|ing)|getting (?:worse|better)"
    r"|worsen\w*|improv\w*|deteriorat\w*|badh\w*|ghat\w*)\b", re.I)

# One date comparison on a date-like column: `raised_month = DATE '2026-11-01'`, `data_date >= '2026-10-01'`.
_DATE_CMP = re.compile(r"\b(?:\w+\.)?(\w+)\s*(=|>=|<=|>|<)\s*(?:date\s*)?'(\d{4}-\d{2}-\d{2})'")
_DATE_BETWEEN = re.compile(r"\b(?:\w+\.)?(\w+)\s+between\s+(?:date\s*)?'(\d{4}-\d{2}-\d{2})'\s+and\s+"
                           r"(?:date\s*)?'(\d{4}-\d{2}-\d{2})'")
_DATE_COL = re.compile(r"period_start|date|_at$|day|_month")


def _bucket(day, grain: str):
    return {"month": (day.year, day.month), "quarter": (day.year, (day.month - 1) // 3), "year": day.year}[grain]


def _two_periods(low: str) -> bool:
    """True only when the SQL itself shows two or more separate periods on ONE date column: two different `=` pins,
    two non-overlapping closed windows (`>= a AND < b`, BETWEEN), or one closed window bucketed by
    date_trunc('<grain>', that column) / grouped by it and spanning two or more buckets. Open-ended bounds,
    a lone window (even split by day inside one month), reversed/empty windows and dates on different columns are
    no evidence."""
    import datetime as _dt
    spans: dict[str, set] = {}

    def day(s):
        try:
            return _dt.date.fromisoformat(s)
        except ValueError:
            return None

    def add(col, a, b):
        if a and b and a <= b:
            spans.setdefault(col, set()).add((a, b))

    cmps = [(m.start(), m.end(), m.group(1), m.group(2), day(m.group(3))) for m in _DATE_CMP.finditer(low)
            if _DATE_COL.search(m.group(1))]
    used = set()
    for i, (_, end, col, op, d) in enumerate(cmps):
        if op == "=":
            add(col, d, d)
            continue
        if i in used or i + 1 >= len(cmps):
            continue
        _, _, col2, op2, d2 = cmps[i + 1]
        if col2 != col or not re.fullmatch(r"\s*and\s*", low[end:cmps[i + 1][0]]):
            continue
        lo, hi = (d, d2) if op[0] == ">" and op2[0] == "<" else (d2, d) if op[0] == "<" and op2[0] == ">" else (None, None)
        if lo is None or hi is None:
            continue
        lo_op, hi_op = (op, op2) if op[0] == ">" else (op2, op)
        lo = lo + _dt.timedelta(days=1) if lo_op == ">" else lo
        hi = hi - _dt.timedelta(days=1) if hi_op == "<" else hi
        add(col, lo, hi)
        used.add(i + 1)
    for m in _DATE_BETWEEN.finditer(low):
        if _DATE_COL.search(m.group(1)):
            add(m.group(1), day(m.group(2)), day(m.group(3)))
    group_by = " ".join(re.findall(r"\bgroup\s+by\s+(.*?)(?=\border\s+by\b|\bhaving\b|\blimit\b|;|$)", low, re.S))
    for col, ss in spans.items():
        ordered = sorted(ss)
        if any(a[1] < b[0] for a, b in zip(ordered, ordered[1:])):    # two separate periods
            return True
        if not group_by:
            continue
        grains = re.findall(rf"date_trunc\s*\(\s*'(day|week|month|quarter|year)'\s*,\s*(?:\w+\.)?{col}\b", low)
        if re.search(rf"\b(?:\w+\.)?{col}\b", group_by):
            grains.append("month" if "month" in col else "day")
        # Buckets no finer than a month: one month split by day is still one period.
        grains = {g if g in ("quarter", "year") else "month" for g in grains}
        if any(_bucket(a, g) != _bucket(b, g) for g in grains for a, b in ordered):
            return True
    return False


_MONTHS = {m: i for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"), 1)}


# Technical dashboard cards (power quality / DT load / load violation): one row per meter (or DT) per month.
_TECHNICAL_TABLES = ("voltage_deviation_index", "voltage_fluctuation_index", "voltage_unbalance_index", "voltage_drop",
                     "current_unbalance", "pct_time_out_of_band", "pct_time_current_imbalance", "low_voltage_pockets",
                     "low_voltage_pockets_meters", "high_voltage_pockets", "high_voltage_pockets_meters",
                     "dt_loading", "dt_loading_daily", "dt_peak_loading", "dt_peak_loading_feeder",
                     "dt_load_kva", "dt_load_rise", "load_violation", "load_assessed_consumers",
                     # 10 Nov 2026: Operation Analytics / Parameters, power factor, theft, energy audit cards
                     "voltage_imbalance", "current_imbalance", "voltage_imbalance_alerts", "current_imbalance_alerts",
                     "voltage_imbalance_reduction", "current_imbalance_reduction", "reverse_flow", "data_quality_issues",
                     "data_quality_issues_daily", "communication_failures", "hidden_outage_summary",
                     "hidden_outage_events", "consumption_spike_drop", "consumption_spike_drop_detail",
                     "lpf2_low_power_factor", "lpf2_low_power_factor_meters", "lpf2_low_power_factor_daily",
                     "power_factor_deterioration", "power_factor_deterioration_meters", "reliability_indices",
                     "outage_ranking", "reliability_improvement_trends", "overload_md_breach", "load_diversion",
                     "energy_theft_suspect", "theft_risk_by_area", "theft_reduction_trend", "total_anomalies_detected",
                     "repeat_anomaly_tracking", "feeder_loss", "feeder_loss_consumers", "dt_loss", "dt_loss_consumers",
                     "feeder_loss_ai", "feeder_loss_ai_consumers")
_THREE_PHASE_TABLES = ("voltage_unbalance_index", "current_unbalance", "pct_time_current_imbalance")
TECHNICAL_DEFAULT_MONTH = ("(SELECT MAX(month_date) FROM (SELECT month_date FROM hes_gold.dt_load_profile WHERE "
                           "month_date >= DATE '2026-06-01' GROUP BY month_date HAVING COUNT(DISTINCT data_date) >= 10) c)")


_PROJECT_ZONES = {"agra": ("agra", "aligarh", "etah", "firozabad", "mathura"),
                  "kashi": ("azamgarh", "varanasi i", "varanasi ii"),
                  "triveni": ("mirzapur", "prayagraj i", "prayagraj ii")}


# Not "<table>$partitions": Iceberg partition metadata (row counts per day), no readings scanned.
_SILVER_READINGS = re.compile(r"\bhes_silver\.(block_usage|daily_usage)\b(?!\$)", re.I)


_SILVER_EVENTS = re.compile(r"\bhes_silver\.(power_outage|meter_events)\b(?!\$)", re.I)
_SILVER_BILLING = re.compile(r"\bhes_silver\.billing\b(?!\$)", re.I)
_MONTH_NO = {"may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8}


def _event_billing_problems(question: str, low: str) -> list[str]:
    """hes_silver.power_outage (~0.1 GB a meter-week) / meter_events (~2.3 GB a meter-month): one meter and at most a
    month, both partitioned only by discom_code + data_date. hes_silver.billing: small, but month M's bill is the file
    dated M+1 (30 Nov 2026)."""
    from datetime import date
    problems: list[str] = []
    for t in sorted(set(_SILVER_EVENTS.findall(low))):
        if not re.search(r"\bmeter_no\s*(?:=\s*'|in\s*\(\s*'|in\s*\(\s*select\s+meter_no\s+from\s+hes_gold\.dim_meter\b)", low):
            problems.append(f"hes_silver.{t} is huge: filter meter_no = '<serial>' (or meter_no IN (SELECT meter_no FROM "
                            "hes_gold.dim_meter WHERE consumer_id = ...)) -- never a place filter instead; fleet outage "
                            "counts are the reliability card (hes_gold.outage_ranking)")
        days = re.findall(r"date\s*'(\d{4}-\d{2}-\d{2})'", low)
        if not re.search(r"\bdata_date\s*(?:=|between\b|>=|>|<=|<|in\s*\()", low) or not days:
            problems.append(f"hes_silver.{t}: pin data_date with DATE literals (no date asked = July 2026 on power_outage, "
                            "October 2026 on meter_events), plus one day after for the restoration")
        elif (date.fromisoformat(max(days)) - date.fromisoformat(min(days))).days > 32:
            problems.append(f"hes_silver.{t}: at most one month per query (plus one day for the restoration)")
        if re.search(r"select\s+\*", low):
            problems.append(f"hes_silver.{t}: name the columns (no SELECT *): every extra column is scanned")
        if re.search(r"\bmax\s*\(\s*data_date\s*\)", low):
            problems.append(f"hes_silver.{t}: never MAX(data_date) over the table (full scan)")
        if t == "power_outage":
            # A July window reads up to 1 Aug (the restoration day after the last start).
            if days and max(days) > "2026-08-01" and "meter_events" not in low:
                problems.append("hes_silver.power_outage ends 23 Jul 2026: August 2026 onwards = hes_silver.meter_events "
                                "event_code 101 / 102 (Kashi meters only)")
            if re.search(r"\bcast\s*\(\s*(?:occurrence_date|restoration_date|duration)\b", low) \
                    or (re.search(r"\b(?:occurrence_date|restoration_date)\b|\bcount\s*\(\s*\*", low) and "unnest" not in low):
                problems.append("power_outage occurrence_date / restoration_date are PACKED text lists of the day's "
                                "outages: UNNEST(split(regexp_replace(x, '^\\s*\\[|\\]\\s*$', ''), ',')) and pair each "
                                "start with the next restoration (topic rule) -- a row is a meter-day, not an outage")
        if t == "meter_events" and re.search(r"\bevent_ts_ist\s*\+|interval\s*'(?:330|5:30|19800)'", low):
            problems.append("meter_events.event_ts_ist is already IST (printed with a 'UTC' label): never add 5:30")
    if _SILVER_BILLING.search(low):
        if re.search(r"select\s+\*", low):
            problems.append("hes_silver.billing: name the columns (no SELECT *: ~100 columns)")
        files = set(re.findall(r"date\s*'(2026-\d{2}-01)'", low))
        if not re.search(r"\bdata_date\b", low):
            problems.append("hes_silver.billing: pin data_date to the bill's file -- month M's bill is dated the 1st of "
                            "M+1 (June 2026 = DATE '2026-07-01', May = DATE '2026-06-01'); no month = DATE '2026-07-01'")
        q = question.lower()
        named = {m for w, m in _MONTH_NO.items() if re.search(rf"\b{w}\b", q)}
        consumption = re.search(r"consum\w*|\bunits\b|\bkwh\b|\bused\b|\busage\b", q)
        for m in named:
            want = f"2026-{m + 1:02d}-01"
            if m >= 7:
                problems.append(f"no billing file closes month {m} of 2026 (only May and June bills exist): say so and "
                                "use hes_silver.daily_usage for July")
            elif files and want not in files:
                problems.append(f"month {m}'s bill is the file dated {want} (its MD timestamps fall in that month); the "
                                f"file dated 2026-{m:02d}-01 is the previous month's")
            elif consumption and m == 6 and "2026-06-01" not in files:
                problems.append("June's billed consumption = June bill reading (DATE '2026-07-01') minus May bill reading "
                                "(DATE '2026-06-01')")
    return problems


def _meter_reading_problems(question: str, sql_texts: list[str]) -> list[str]:
    """hes_silver.block_usage (~3.1 billion rows, partitioned only by discom_code / data_date: one meter-day scans
    0.4-0.8 GB) and daily_usage: one meter and a short literal date range, always (measured 10 Nov 2026)."""
    from datetime import date
    problems: list[str] = []
    for s in sql_texts:
        low = (s or "").lower()
        for t in sorted(set(_SILVER_READINGS.findall(low))):
            # Readings matched per meter + day to O&M ticket meters (gmr_wfm_silver, 25 Nov: 'were the ticket meters
            # communicating as per block data'). Cost is per day scanned, not per meter (block_usage ~0.45 GB a day
            # for meter_no + data_date, measured 25 Nov), so a ticket check may read up to one month, both ends pinned.
            per_meter = "gmr_wfm_silver." in low and re.search(r"\bmeter_no\b", low)
            ticket_join = per_meter and re.search(r"\bgmr_wfm_silver\.unified_\w*complaints\b", low)
            # Installed meters checked against their first readings ('installed in July, how many sent daily usage
            # within 7 days', 25 Nov): per meter like tickets, but the tickets' gap/tail wording does not apply.
            install_join = per_meter and not ticket_join and re.search(r"\bgmr_wfm_silver\.unified_installations\b", low)
            if install_join and not re.search(r"\bselect\s+(?:distinct\s+)?(?:\w+\.)?data_date\s+from\b", low):
                problems.append(f"HES readings have gaps (July 2026: 27-30 Jun, 5-8, 13-16, 20-23 Jul; none after 23 "
                                f"Jul in daily_usage): count only meters whose window holds a full HES day -- a days "
                                f"CTE (SELECT data_date FROM <the {t} CTE> GROUP BY data_date HAVING COUNT(*) >= "
                                "2000000) and EXISTS a day BETWEEN install date AND install date + N days -- report "
                                "installed, checkable and sent")
            if not per_meter and not re.search(r"\bmeter_no\s*(?:=\s*'|in\s*\(\s*'|in\s*\(\s*select\s+meter_no\s+from\s+hes_gold\.dim_meter\b)", low):
                problems.append(f"hes_silver.{t} is huge: filter meter_no = '<serial>' (or meter_no IN (SELECT meter_no "
                                "FROM hes_gold.dim_meter WHERE consumer_id = ...)) -- never a place filter instead")
            days = re.findall(r"date\s*'(\d{4}-\d{2}-\d{2})'", low)
            if not re.search(r"\bdata_date\s*(?:=|between\b|>=|>|<=|<|in\s*\()", low) or not days:
                problems.append(f"hes_silver.{t}: pin data_date with DATE literals (one day for half-hour readings; no "
                                "date asked = DATE '2026-08-02' on block_usage, July 2026 on daily_usage)")
            if ticket_join and not re.search(r"\bin\s*\(\s*select\s+(?:distinct\s+)?(?:\w+\.)?data_date\b", low) \
                    and not re.search(r"\bjoin\s*\(\s*select\s+distinct\s+(?:\w+\.)?data_date\b", low):
                # Live 25 Nov: tickets on days with no HES data counted as 'not communicating' (46,421 of 51,775).
                problems.append(f"HES readings have gaps (July 2026 has ~14 days): keep only ticket days that HAVE "
                                f"readings -- WHERE t.d IN (SELECT DISTINCT data_date FROM <the {t} CTE>) -- or a day "
                                "with no data counts as 'not communicating'")
            elif ticket_join and t == "block_usage" and not re.search(r"\bhaving\s+(?:sum|count)\s*\(", low):
                # Live 25 Nov: tail days (1/9/17/24 Jul: only the next day's 00:00 slot) counted -- 6,764 extra tickets,
                # nearly all 'not communicating'.
                problems.append("block_usage tail days (1 / 9 / 17 / 24 Jul, 3 Aug) hold only the next day's 00:00 slot: "
                                "keep FULL days only -- t.d IN (SELECT data_date FROM <the block CTE> GROUP BY data_date "
                                "HAVING SUM(blocks) >= 50000000)")
            if ticket_join and t == "block_usage" and len(days) < 2:
                problems.append("block_usage for ticket meters: pin BOTH ends -- data_date BETWEEN DATE '...' AND DATE "
                                "'...' (at most one month; no window asked = July 2026)")
            elif len(days) >= 2 and (date.fromisoformat(max(days)) - date.fromisoformat(min(days))).days > \
                    (3 if t == "block_usage" and not ticket_join else 40 if install_join else 32):
                problems.append("block_usage: at most 3 days per query (~0.5 GB a day) -- use daily_usage for consumption "
                                "over a longer range" if t == "block_usage" and not ticket_join else
                                f"{t}: at most the install month plus the follow-up days per query" if install_join else
                                f"{t}: at most one month per query")
            if re.search(r"select\s+\*", low):
                problems.append(f"hes_silver.{t}: name the columns (no SELECT *): every extra column is scanned")
            if t == "block_usage" and re.search(r"\bmax\s*\(\s*data_date\s*\)", low):
                problems.append("block_usage: never MAX(data_date) over the table (full scan) -- the latest full day is "
                                "DATE '2026-08-02'")
            if t == "block_usage" and re.search(r"\bpower_factor_total\b", low):
                problems.append("power_factor_total is always NULL: PF = wh_import / NULLIF(vah_import, 0)")
            if re.search(r"\bkwh_import\b|\bkvah_import\b", low) and not re.search(r"\bas\s+kwh_import\b|\bas\s+kvah_import\b", low):
                problems.append("hes_silver energy columns are wh_import / wh_export / vah_import (Wh): kWh = "
                                "wh_import / 1000.0 (kwh_import does not exist)")
        problems += _event_billing_problems(question, low)
        # Live 10 Nov: 'total units used by AL1159584 last month' read October on daily_usage (no data after August).
        if _SILVER_READINGS.search(low) and re.search(r"date\s*'2026-(?:09|1[0-2])-\d{2}'", low):
            problems.append("HES readings run June - early August 2026: 'last month' / 'this month' = July 2026 "
                            "(daily_usage) or the latest full day DATE '2026-08-02' (block_usage), never the calendar month")
        # Live 10 Nov: replaced meter AL1228741 'not found' -- swapped-out meters live only in dim_meter_replaced.
        if re.search(r"\bhes_gold\.dim_meter\b", low) and _MASTER_SERIAL_RE.search(question) \
                and "dim_meter_replaced" not in low and not _SILVER_READINGS.search(low):
            # P1-4, 3 Dec: 'consumers on DT meter AL1602143' only turns the serial into its dtr_code / feeder_code.
            # Not a false positive: 6,899 replaced DT serials of this shape (3,662 with consumers) keep their dtr_code
            # in dim_meter_replaced, so a dim_meter-only lookup answers 'no consumers'. Same rule, a message that
            # names the fix for that shape.
            code = _SERIAL_CODE_LOOKUP_RE.search(low)
            if code:
                problems.append(f"the serial's {code.group(1)}: resolve it from dim_meter UNION ALL dim_meter_replaced "
                                f"(SELECT MAX({code.group(1)}) FROM (SELECT {code.group(1)} FROM hes_gold.dim_meter WHERE "
                                f"meter_no = ... UNION ALL SELECT {code.group(1)} FROM hes_gold.dim_meter_replaced WHERE "
                                "meter_no = ...) m) -- a replaced meter keeps its code only there")
            else:
                problems.append("one meter's master row: dim_meter UNION ALL dim_meter_replaced (a replaced meter is only "
                                "in hes_gold.dim_meter_replaced) -- say which one it was found in")
        # Live 16 Nov: 'which feeder is consumer AL1157049 on' filtered consumer_id = 'AL1157049' -> 0 rows, "not
        # present". consumer_id holds digits only; a letters+digits value is a meter serial whatever word precedes it.
        serial = re.search(r"\bconsumer_id\b[^;\n]{0,90}?'\s*([a-z]{1,4}\d{6,10})\s*'", low)
        if serial:
            problems.append(f"'{serial.group(1).upper()}' is a meter serial, not a consumer number (consumer_id holds "
                            f"digits only): filter meter_no = '{serial.group(1).upper()}' even when the question calls it "
                            "a consumer")
        if re.search(r"\bhes_gold\.dim_meter_(?:energy|asof_\w+)\b", low):
            problems.append("use hes_gold.dim_meter (current) + dim_meter_replaced; dim_meter_energy is retired and "
                            "dim_meter_asof_* is a frozen 8 Sep copy")
    return problems


# A power-factor threshold the user states ('average power factor below 0.8', 'PF < 0.5', 'min pf under .7').
_PF_THRESHOLD_RE = re.compile(r"\b(?:power factor|pf)\b[^.?;]{0,25}?(?:below|under|less than|lower than|<=?|above|over|"
                              r"more than|greater than|>=?)\s*0?\.\d", re.I)
# ... unless the user also asks for the card's flagged meters.
_PF_CARD_WORDS_RE = re.compile(r"\blow (?:power factor|pf)\b|\bflagged\b|\bseverity\b|\bageing\b|\bcritical\b|"
                               r"\bborderline\b|\bpoor\b", re.I)


_LATE_MONTHS = {9: ("september", "sept?"), 10: ("october", "oct"), 11: ("november", "nov"), 12: ("december", "dec")}


def _month_not_loaded(tables: list[str], month: int) -> list[str] | None:
    """For a month the user named: the HES tables (of `tables`) whose data stops before 2026-<month>-01, as
    'x (data up to ...)'; [] when every one holds that month; None when any table's coverage is unknown (no data
    skeleton card) -- the caller then keeps the default-month rule. Reads the daily data skeleton, no query."""
    from gmr_agents.checks import freshness  # local: freshness pulls in the skeleton loader

    items = {i["table"]: i for i in freshness.check(list(tables), None)}
    if any(t not in items for t in tables):
        return None
    start = f"2026-{month:02d}-01"
    return [f"{t} ({freshness.label(items[t])})" for t in tables if items[t]["latest"] < start]


def _card_problems_nov10(question: str, sql_texts: list[str], asked: str | None = None) -> list[str]:
    """Cards added 10 Nov 2026. Each rule names the wrong figure it prevents, measured on live July data."""
    problems: list[str] = []
    q = question.lower()
    everyone = re.search(r"\b(?:all|every|fleet|assessed|checked|scored|compared|total meters)\b", q)
    for s in sql_texts:
        low = (s or "").lower()
        has = lambda t: re.search(rf"\bhes_gold\.{t}\b", low)  # noqa: E731
        counts = re.search(r"\bcount\s*\(|\bcount_if\s*\(|\bsum\s*\(", low)
        # Reduction tables hold every meter compared: unfiltered = ~168,000 'improved' (card 1,522 / 735).
        if (has("voltage_imbalance_reduction") or has("current_imbalance_reduction")) and counts \
                and not re.search(r"\bqualifies(?:_live|_relative)?\b", low) and not everyone:
            problems.append("the reduction tables hold every meter compared: count improved meters WHERE qualifies "
                            "(imbalance fell 30+ points)")
        # Low PF card counts Borderline-or-worse only (796,038 unfiltered vs 711,642); max ageing is a MAX (17, not 173,732).
        if has("lpf2_low_power_factor") and re.search(r"\bunique_meter_count\b", low) and "severity" not in low:
            problems.append("the Low PF card counts graded meters only: add severity NOT IN ('Normal', 'NoData')")
        # Live 10 Nov (PF hard set): flagged meters on the per-meter table without the 3-day ageing rule ->
        # 505 DTs for 484, 704,059 'both months' for 483,550 (the card only holds meters aged 3+ days).
        if has("lpf2_low_power_factor_meters") and re.search(r"\bseverity\s*(?:not\s+in\b|in\s*\(|=)", low) \
                and not re.search(r"\bageing_days\s*>=?\s*[1-9]|\bageing_bucket\b", low) \
                and not re.search(r"\bmeter_no\s*=\s*'", low):
            problems.append("a Low PF finding = severity NOT IN ('Normal', 'NoData') AND ageing_days >= 3 on "
                            "lpf2_low_power_factor_meters (the card's rule; 868,698 without the ageing filter vs 711,642)")
        # Live 25 Nov: 'SAT-cleared meters with average power factor below 0.8 in July' kept the card's flag
        # (severity + ageing_days >= 3) -> 116,554 for 144,708. A PF threshold the user states is its own filter.
        if has("lpf2_low_power_factor_meters") and _PF_THRESHOLD_RE.search(q) and not _PF_CARD_WORDS_RE.search(q) \
                and re.search(r"\b(?:avg_pf|min_pf)\s*[<>]", low) \
                and re.search(r"\bageing_days\s*>=?\s*[1-9]|\bseverity\s+not\s+in\s*\(\s*'normal'", low):
            problems.append("the question sets its own PF threshold: filter avg_pf / min_pf on it with severity <> "
                            "'NoData' only -- the Low PF card's flag (severity NOT IN ('Normal','NoData') AND "
                            "ageing_days >= 3) is for 'low PF / flagged' meters, not a stated threshold")
        # Live 10 Nov: 'median low PF % of flagged DT meters' took a percentile of rollup group means (40.19 vs 62.9).
        if has("lpf2_low_power_factor") and re.search(r"\bapprox_percentile\s*\(\s*(?:\w+\.)?avg_low_pf_pct\b", low):
            problems.append("a median / percentile of low PF % is over meters: APPROX_PERCENTILE(low_pf_pct, p) FROM "
                            "hes_gold.lpf2_low_power_factor_meters WHERE severity NOT IN ('Normal', 'NoData') AND "
                            "ageing_days >= 3")
        if re.search(r"\bsum\s*\(\s*max_ageing_days\b", low):
            problems.append("max_ageing_days is a maximum: combine groups with MAX(max_ageing_days), never SUM")
        # Area reliability indices are re-derived from sums (AVG(saidi) is a mean of feeders, not the card's 3,004.44).
        if has("reliability_indices") and re.search(r"\bavg\s*\(\s*(?:\w+\.)?(?:saidi|saifi|caidi|caifi|maifi)\b", low):
            problems.append("an area's index is re-derived from sums: SAIDI = SUM(dur) / SUM(total_consumers), SAIFI = "
                            "SUM(events) / SUM(total_consumers), CAIDI = SUM(dur) / SUM(events), CAIFI = SUM(events) / "
                            "SUM(affected), MAIFI = SUM(momentary) / SUM(total_consumers) -- never AVG of feeder ratios")
        # Energy audit: AVG(loss_pct) = -187.82% (feeders) vs the card's 61.42%; bare current_date is today in Athena.
        loss = any(has(t) for t in ("feeder_loss", "dt_loss", "feeder_loss_ai"))
        if loss and re.search(r"\bavg\s*\(\s*(?:\w+\.)?loss_pct\b", low):
            problems.append("area loss is energy-weighted: SUM(loss_kwh) * 100.0 / SUM(net_input), never AVG(loss_pct)")
        if loss and re.search(r'(?<!")\bcurrent_date\b(?!")', s or ""):
            problems.append('the window-end column is "current_date" in double quotes (bare current_date is today)')
        if loss and re.search(r"\bdata_date\s*=\s*date\s*'2026-(?:0[89]|1[0-2])-01'", low):
            problems.append("energy-audit tables hold June and July 2026 only (August was not computed): say so "
                            "instead of pinning August")
        # Slot / reading tables are 300M+ / 92M rows a month: one-meter lookups only.
        for big, small in (("hidden_outage_events", "hidden_outage_summary"),
                           ("consumption_spike_drop_detail", "consumption_spike_drop")):
            if has(big) and not re.search(r"\bmeter_no\s*(?:=|in\s*\()", low):
                problems.append(f"hes_gold.{big} is a per-slot table (hundreds of millions of rows): counts come from "
                                f"hes_gold.{small}; use {big} only WHERE meter_no = 'X'")
        # Flag filters: reverse_flow / consumption_spike_drop / energy_theft_suspect hold every meter checked.
        if has("reverse_flow") and counts and not re.search(r"\bis_anomaly\b|\banomaly_type\b|\bmeter_no\s*=", low) \
                and not everyone:
            problems.append("reverse_flow holds every consumer checked: flagged = COUNT_IF(is_anomaly) (133,844 in July, "
                            "not 3.75M)")
        if has("consumption_spike_drop") and counts and not re.search(r"\bis_spike_or_drop_suspect\b|\bmeter_no\s*=", low) \
                and not everyone:
            problems.append("consumption_spike_drop holds every meter checked: flagged = WHERE is_spike_or_drop_suspect")
        if has("energy_theft_suspect"):
            if re.search(r"\bdata_date\s*=", low) and "month_date" not in low:
                problems.append("energy_theft_suspect has one row per meter per DAY: filter month_date = <month>, not "
                                "data_date (that is a single day)")
            if counts and not re.search(r"\bis_theft_suspect\b|\bmeter_no\s*=", low) and not everyone:
                problems.append("energy_theft_suspect holds every meter: suspects = COUNT(DISTINCT meter_no) ... AND "
                                "is_theft_suspect")
            if re.search(r"\bcount\s*\(\s*\*\s*\)", low):
                problems.append("energy_theft_suspect rows are meter-days: count COUNT(DISTINCT meter_no)")
        if re.search(r"\bsum\s*\(\s*(?:\w+\.)?assessed_meters\b(?:(?!\bfrom\b).)*\bfrom\s+hes_gold\.overload_md_breach\b",
                     low, re.S):
            problems.append("assessed_meters repeats on every overload_md_breach row: never SUM it -- the denominator is "
                            "SUM(assessed_meters) FROM hes_gold.load_assessed_consumers with the same filters")
        if re.search(r"\bavg\s*\(\s*(?:\w+\.)?reduction_pct\b", low):
            problems.append("reduction % = (SUM(prev_suspects) - SUM(curr_suspects)) * 100.0 / NULLIF(SUM(prev_suspects), 0)")
        if re.search(r"\bavg\s*\(\s*(?:\w+\.)?pct_blocks_flagged\b", low):
            problems.append("% slots flagged = SUM(total_block_count_flagged) * 100.0 / SUM(total_block_count), never "
                            "AVG(pct_blocks_flagged)")
        hes = [t for t in _TECHNICAL_TABLES if has(t)]
        # Live 10 Nov: 'meter data in Varanasi zones last month' pinned DATE '2026-10-01' (no HES data after August).
        pinned = re.search(r"\b(?:data_date|month_date)\s*=\s*date\s*'2026-(09|1[0-2])-01'", low)
        if hes and pinned \
                and not re.search(r"\b(?:predict|forecast|project(?:ed|ion)?|next month|if the trend|will be)\b", q):
            # Live 30 Nov: a month the user NAMED is theirs -- 'feeders with max outages in October in Kashi' was
            # moved to July although outage_ranking holds October (ETL 26 Nov). Named + loaded: allowed; named +
            # not loaded: say so instead of answering another month. Unnamed ('last month'): the default month.
            month = int(pinned.group(1))
            name, short = _LATE_MONTHS[month]
            missing = _month_not_loaded(hes, month) if re.search(rf"\b(?:{name}|{short})\b", q) else None
            if missing:
                problems.append(f"the question names {name.title()} 2026 but {', '.join(missing)}: say {name.title()} "
                                "is not loaded yet for that table (give the latest month it holds) -- never answer "
                                "another month in its place")
            elif missing is None:
                problems.append("HES data runs June-August 2026: 'last month' / 'this month' / 'latest' = the "
                                f"dashboard default month {TECHNICAL_DEFAULT_MONTH}, never the calendar month")
        # Live 10 Nov (PF hard set): 'how many meters will have low PF in September 2026?' pinned September -> '0 meters'.
        if hes and re.search(r"\b(?:data_date|month_date)\s*(?:=|>=?)\s*date\s*'2026-(?:09|1[0-2])-01'", low) \
                and re.search(r"\b(?:predict\w*|forecast\w*|project(?:ed|ion)?|next month|if the trend|will be|"
                              r"will have|likely)\b", q):
            problems.append("HES data runs June-August 2026, so a later month has no rows: a forecast queries the "
                            "month-wise series (data_date BETWEEN DATE '2026-06-01' AND DATE '2026-08-01' GROUP BY "
                            "data_date) and projects from June and July -- never pin the future month")
        # Live 10 Nov: category = 'CONSUMER' (WFM's value) on current_imbalance -> 0 meters (card 290 of 52,720).
        # Live 10 Nov: 'Power factor deterioration in Agra' filtered LOWER(zone) = 'agra' (38,393; the project's
        # five zones hold 291,868). 'Agra' / 'Kashi' / 'Triveni' without the word zone = the project.
        for proj, zones in _PROJECT_ZONES.items():
            if hes and re.search(rf"\b{proj}\b", q) and not re.search(r"\bzones?\b", q) \
                    and re.search(rf"\bzone\s*\)?\s*(?:=|like)\s*'%?{proj}%?'", low) and "cluster" not in low:
                problems.append(f"'{proj.title()}' is the project: its zones UPPER(zone) IN "
                                f"({', '.join(repr(z.upper()) for z in zones)}) (or LOWER(cluster) = '{proj}' where the "
                                "table has cluster) -- not the single zone")
        # Live 10 Nov (PF hard set): 'consumers in Varanasi zones' read as the Kashi project and added AZAMGARH
        # (185,581 vs 117,449). '<stem> zone(s)' = the zones named after that stem only.
        # Read the user's own words: triage rewrote the question as 'Varanasi (Kashi) project'.
        user = (asked or question).lower()
        for stem, zones, others in (("varanasi", ("VARANASI I", "VARANASI II"), ("azamgarh",)),
                                    ("prayagraj", ("PRAYAGRAJ I", "PRAYAGRAJ II"), ("mirzapur",))):
            if hes and re.search(rf"\b{stem}\s+(?:i+\s+(?:and|&|,)\s+(?:{stem}\s+)?i+\s+)?zones?\b", user) \
                    and not re.search(r"\b(?:kashi|triveni|project)\b", user) \
                    and any(f"'{o}'" in low for o in others if not re.search(rf"\b{o}\b", user)):
                problems.append(f"'{stem.title()} zones' = UPPER(zone) IN ({', '.join(repr(z) for z in zones)}) only -- "
                                "not the whole project")
        # Live 10 Nov: category = 'DT' on total_anomalies_detected -> 0 rows (stored 'dt_meter').
        if hes and re.search(r"\bcategory\s*(?:=|in\s*\([^)]*?)\s*'(?:dt|dtr|dt meter|ht|1ph|3ph|lt|feeder meter)'", low):
            problems.append("HES category values are 'dt_meter', 'feeder', 'consumer_1_phase', 'consumer_3_phase', "
                            "'consumer_ht' -- never 'DT' / 'DTR' / 'HT'")
        # Live 10 Nov: 'Power factor deterioration in Agra' added the bands (361,738; a meter sits in several bands)
        # instead of the distinct total 291,868.
        # Live 10 Nov (PF hard set): 'for each project ... PF deterioration meters' summed every band too (361,738).
        if has("power_factor_deterioration") and not has("power_factor_deterioration_meters") \
                and (not re.search(r"\bbands?\b|-?\bwise\b|\bby\b|\beach\b|\bsplit\b|\bbreak", q)
                     or "pf_band" not in low):
            problems.append("a meter can sit in several PF bands: the total = COUNT(DISTINCT meter_no) FROM "
                            "hes_gold.power_factor_deterioration_meters (same month / place); give the band rows beside it, "
                            "never their sum")
        # Live 10 Nov: 'Did theft go down compared to June?' pinned June (the June row compares May -> June).
        if has("theft_reduction_trend") and re.search(r"\b(?:compared? (?:to|with)|vs\.?|versus|than|since|from) june\b", q) \
                and re.search(r"\bdata_date\s*=\s*date\s*'2026-06-01'", low):
            problems.append("theft_reduction_trend is dated by the CURRENT month: June -> July is data_date = "
                            "DATE '2026-07-01' (prev_period '2026-06')")
        if "unified_discom_escalations" in low:
            # Live 10 Nov: technician 'VI_ADITYA PATEL_8063894 PROBE' -> exact match on a shortened name, 0 rows.
            if re.search(r"\btechnician_name\s*\)?\s*\)?\s*=", low):
                problems.append("technician names carry suffixes (e.g. '... PROBE'): match UPPER(technician_name) "
                                "LIKE '%<NAME>%', never =")
            # The log holds consumer name / mobile / address -- never returned (G23 selected consumer_name).
            if re.search(r"\b(?:consumer_name|mobile_no|mobile_number|address|technician_number|"
                         r"escalation_supervisor_number|latitude|longitude)\b", low):
                problems.append("never return consumer_name / mobile_no / address / phone numbers / coordinates from "
                                "the escalation log -- ticket, meter, place, status and dates only")
        # Live 10 Nov: 'Pending escalations raised by technician X' read the gold card (no technician column).
        if re.search(r"\bescalat", q) and re.search(r"\btechnician\s+(?!remark|wise|-wise)[a-z_]+", q) \
                and "gold_om_discom_escalation_snapshot" in low and "technician_name" not in low:
            problems.append("one technician's escalations are in gmr_wfm_silver.unified_discom_escalations "
                            "(technician_name LIKE '%NAME%', latest escalation per ticket) -- the gold card has no technician")
        if hes and re.search(r"\bcategory\s*(?:=|in\s*\()\s*'consumer'", low):
            problems.append("HES meter types: category 'consumer_1_phase' / 'consumer_3_phase' / 'consumer_ht' / "
                            "'dt_meter' / 'feeder' (never 'CONSUMER'); consumers = category LIKE 'consumer%'")
        # Live 10 Nov: 'Low power factor for DT and feeder meters' filtered category = 'feeder' only.
        cat_filter = re.findall(r"\bcategory\s*(?:=\s*'([^']*)'|in\s*\(([^)]*)\))", low)
        if hes and cat_filter:
            vals = " ".join(a or b for a, b in cat_filter)
            for words, val in ((r"\bdts?\b|\bdtrs?\b|\bdt meters?\b|\btransformers?\b", "dt_meter"),
                               (r"\bfeeders?\b(?! loss)", "feeder")):
                if re.search(rf"(?:{words})[^?]*\b(?:and|&|,)\b|\b(?:and|&|,)\s*(?:{words})", q) and val not in vals:
                    problems.append(f"the question names both meter types: keep category '{val}' in the filter "
                                    "(category IN ('dt_meter', 'feeder') ... GROUP BY category)")
        # Live 10 Nov: 'feeders out of balance ... last month' took DATE_ADD('month', -1, <default month>) = June.
        if hes and re.search(r"\b(?:last|previous|this|current|latest) month\b", q) \
                and not re.search(r"\b(?:vs|versus|compare\w*|change\w*|rise|rose|fell|reduc\w*|improv\w*|than)\b", q) \
                and re.search(r"date_add\s*\(\s*'month'\s*,\s*-\s*1\s*,\s*(?:\(?\s*select\s+)?max\s*\(\s*month_date", low):
            problems.append("'last month' / 'this month' on an HES card = the dashboard default month itself "
                            f"({TECHNICAL_DEFAULT_MONTH}), not the month before it")
        if has("communication_failures") and re.search(r"\bnc_bucket\s*(?:=|in)\s*\(?\s*'\d", low):
            problems.append("nc_bucket is stored 'Non_Communicating_3_30_Days' style values, not '3-30 Days'")
    return problems


_GROUP_CLAUSE_RE = re.compile(r"\bgroup\s+by\b((?:(?!\b(?:having|order|limit|union|window|select|from|where)\b)[^;)])*)")


def group_by_clauses(low: str) -> list[str]:
    """The text of each GROUP BY clause (up to its next clause keyword or closing bracket). ROLLUP(...) is read
    through: its own brackets are opened first."""
    flat = re.sub(r"\b(rollup|cube|grouping\s+sets)\s*\(", r"\1 ", low)
    return [m.group(1) for m in _GROUP_CLAUSE_RE.finditer(flat)]


def _technical_problems(question: str, sql_texts: list[str], asked: str | None = None) -> list[str]:
    """Technical-card tables (6 Nov 2026 test): answers summed June-August (no month pin) or read August
    (MAX(data_date), 2-3 days of readings) instead of the dashboard's default month. `asked` = the user's own
    words: the rewrite can drop the trend ('If the trend continues, ...' -> 'How many ... in September 2026?')."""
    problems: list[str] = []
    said = f"{question} {asked or ''}"
    month_wise = re.search(r"\b(month[- ]?wise|monthly(?! peak)|trend|each month|every month|by month|over (?:the )?months|"
                           r"predict\w*|forecast\w*|project(?:ed|ion)|next month|will be|likely|"
                           r"june to|from june|month[- ]on[- ]month|compare(?:d)? (?:june|july|august))\b", said, re.I)
    # Change wording ('why has the outage frequency increased', 'is PF getting worse', 'stable month to month',
    # 'when did anomalies start / peak / return to normal') compares months: a month series answers it, so the
    # pin-one-month rules below stay quiet for SQL that IS a series (1 Dec audit: 9 repairs, each a false alarm;
    # 'stable month to month' was narrowed to one month). A sum over every month still fires.
    changing = bool(_CHANGE_WORDING.search(said) or re.search(
        r"\bmonth[- ]to[- ]month\b|\bstab(?:le|ility)\b|\banomal\w*[^?]*\b(?:start\w*|peak\w*|normal)\b", said, re.I))
    # 'low PF for 3 or more months' / 'over several months' spans months by design (per meter, see the 'for N+ months'
    # rule in check()): pinning one month would contradict it (19 Nov audit). Gates only the pin rule below.
    persistence = re.search(r"\b(?:for|over|across)\s+(?:\d+|two|three|four|five|six|several|multiple|many)\s*"
                            r"(?:\+|or more)?\s+(?:consecutive\s+)?months?\b|\b(?:\d+|two|three|four|five|six)\s*"
                            r"(?:\+|or more)?\s*consecutive\s+months?\b|\b\d+\s*\+\s*months?\b", question, re.I)
    for s in sql_texts:
        low = (s or "").lower()
        used = [t for t in _TECHNICAL_TABLES if re.search(rf"\bhes_gold\.{t}\b", low)]
        if not used:
            continue
        # Live 10 Nov: 'Month-wise load diversion suspects' joined the 10-day months only -> July alone.
        if month_wise and re.search(r"count\s*\(\s*distinct\s+data_date\s*\)\s*>=\s*10", low) \
                and not re.search(r"select\s+max\s*\(\s*month_date\s*\)", low):
            problems.append("month-wise = every month with data: data_date BETWEEN DATE '2026-06-01' AND DATE "
                            "'2026-08-01' GROUP BY data_date (label August partial) -- the 10-day rule only picks the "
                            "default month, it never drops months from a series")
        # reliability_improvement_trends: July holds two comparisons (months on 07-01, halves on 07-16) -> a range.
        # A month series: grouped by the month column or an open / ranged bound on it -- the default-month
        # subquery's own GROUP BY month_date / month_date >= DATE '2026-06-01' does not count.
        own = re.sub(r"select\s+month_date\s+from\s+hes_gold\.dt_load_profile[^)]*", "", low)
        series = re.search(r"\b(?:data_date|month_date)\b", " ".join(group_by_clauses(own))) \
            or re.search(r"\b(?:data_date|month_date)\s*>=?", own)
        if not month_wise and not persistence and not (changing and series) \
                and not re.search(r"\b(?:data_date|month_date)\s*(?:=|between\b|in\s*\()", low) \
                and not re.search(r"\bmeter_no\s*=\s*'", low) \
                and not (used == ["reliability_improvement_trends"] and re.search(r"\bdata_date\s*>=", low)):
            problems.append("these tables hold one row per meter per MONTH: pin one month -- data_date (month_date on "
                            f"dt_load_kva) = {TECHNICAL_DEFAULT_MONTH} when no month is asked (the dashboard's default "
                            "month), or DATE '2026-07-01' for a named month. Never add months together")
        # Meter type on the power-quality tables is `role`. Live 6 Nov: 'average voltage unbalance for DT meters'
        # filtered meter_type = '3PLTCTSM' (WFM's DT code) -> no rows.
        pq_tables = {"voltage_deviation_index", "voltage_fluctuation_index", "voltage_unbalance_index", "voltage_drop",
                     "current_unbalance", "pct_time_out_of_band", "pct_time_current_imbalance"}
        if pq_tables & set(used) and re.search(r"\bmeter_type\s*(?:=|in\b|like\b)", low):
            problems.append("meter type on these tables is role: '1ph', '3ph', 'ht', 'dtr' (DT meters), 'feeder' -- "
                            "filter role = 'dtr', never meter_type")
        # 10 Nov retest: 'How many DT meters have poor voltage unbalance?' copied the all-meters example (30,034;
        # DT meters = 17,381) -- the named meter type was dropped.
        elif pq_tables & set(used) and not re.search(r"\brole\b", low):
            role = next((val for rx, val in (
                (r"\b(?:dts?|dtrs?|transformers?)(?: meters?)?\b", "dtr"), (r"\bfeeder meters?\b", "feeder"),
                (r"\b(?:1|single|one)[- ]?(?:ph|phase)\b", "1ph"), (r"\b(?:3|three)[- ]?(?:ph|phase) consumers?\b", "3ph"),
                (r"\bht consumers?\b", "ht")) if re.search(rx, question, re.I)), None)
            if role and not re.search(r"\b(?:3|three)[- ]?(?:ph|phase) meters?\b|\beligible\b|\bdt[- ]?wise\b"
                                      r"|\b(?:by|per|each|under|behind|on|of|for)\s+(?:the\s+|a\s+|this\s+)?(?:dts?|dtrs?|transformers?)\b(?! meters?)"
                                      r"|\b(?:dt|dtr)\s+[A-Z0-9]*\d", question, re.I):
                problems.append(f"the question names a meter type: filter role = '{role}' (role values '1ph', '3ph', "
                                "'ht', 'dtr' = DT meters, 'feeder'; consumers = role IN ('1ph','3ph','ht'))")
        # A meter can sit in several low-voltage bands: a Total over band rows counts it twice. Live 6 Nov:
        # ROLLUP (band, ageing_bucket) over SUM(unique_meter_count) said 891,805 meters (card: 621,312 distinct).
        for side in ("low", "high"):     # high-voltage pockets (30 Nov 2026) mirror the low ones
            if f"{side}_voltage_pockets" in used and re.search(r"sum\s*\(\s*unique_meter_count\s*\)", low) \
                    and re.search(r"\brollup\b", low):
                problems.append(f"{side}-voltage meters in several bands are counted once per band: no ROLLUP Total "
                                "over SUM(unique_meter_count) -- give the per-band rows, and the total as "
                                f"COUNT(DISTINCT meter_no) FROM hes_gold.{side}_voltage_pockets_meters")
        # DT loading bands include their lower edge ('>120%' = 120 and above). Live 6 Nov: 'DT-days with peak loading
        # above 120%' filtered peak_pct_loading > 120 -> 758 (card 779; 21 DT-days sit at exactly 120%).
        if {"dt_load_kva", "dt_loading"} & set(used) and re.search(
                r"\b(?:peak_pct_loading|max_pct_loading|pct_loading)\s*>\s*(?:20|35|55|70|85|100|120)(?:\.0+)?\b(?!\s*=)", low):
            problems.append("DT loading bands include their lower edge: 'above 120%' = peak_band = '>120%' "
                            "(peak_block_band on dt_loading), i.e. >= 120 -- use the band column, not a strict >")
        # Ranked lists of individual DTs leave out implausible DTs, as the dashboard does. 10 Nov retest: 'transformers
        # running above their rating for the most hours' led with a 25 kVA DT at 275% (card: AL2930421, 148 hours).
        if {"dt_load_kva", "dt_peak_loading", "dt_load_rise"} & set(used) and re.search(r"\border\s+by\b", low) \
                and re.search(r"\blimit\s+\d", low) and re.search(r"\bselect\b[^;]*\bmeter_no\b", low) \
                and not re.search(r"\bmeter_no\s*=\s*'|\bdtr_code\s*=\s*'", low) \
                and not re.search(r"pct_(?:peak_)?loading\s*\)?\s*<\s*200", low):
            problems.append("lists of individual DTs leave out implausible ones, as the dashboard does: add "
                            "peak_pct_loading < 200 (dt_load_kva: HAVING MAX(peak_pct_loading) < 200; dt_peak_loading: "
                            "pct_peak_loading < 200) AND the plausible-CT condition")
        # A breakdown nobody asked for. Live 6 Nov: 'Load violation for 3-phase consumers in August' was split by
        # project and the headline % (violators / assessed of the whole) was never given.
        broke = re.findall(r"\bgroup\s+by\s+(?:rollup\s*\()?\s*(?:\w+\.)?(cluster|zone|circle|division|sub_division|"
                           r"category|role|feeder_code|dtr_code)\b", low)
        if broke and not re.search(r"-?\bwise\b|\bby\b|\beach\b|\bper\b|\bwhich\b|\btop\b|\bcompare|\bvs\b|\bversus\b|"
                                   r"\bsplit\b|\bbreak|\bdistribution\b|\brank|\bhighest\b|\blowest\b|\bmost\b|\bleast\b|"
                                   r"\bworst\b|\bbest\b|\bacross\b|\blist\b|\bshow\b|\bwhere\b|\bbetween\b"
                                   r"|,[^?]*\band\b|\b\w+ and \w+ meters\b|\b(?:zones|circles|divisions|projects)\b"
                                   r"|\bi and ii\b"
                                   # 'Are DTs or feeders worse on PF?' compares the two (1 Dec audit: 8 repairs
                                   # merged them into one figure).
                                   rf"|{_CAT_OR}[^?]{{0,25}}\bor\b[^?]{{0,25}}{_CAT_OR}"
                                   r"|\b(?:worse|better|higher|lower|greater|fewer)\b[^?]*\bor\b"
                                   r"|\bor\b[^?]*\b(?:worse|better|higher|lower|greater|fewer)\b",
                                   question, re.I):   # a listed set ('Agra, Kashi and Triveni') = a split
            problems.append(f"the question asks for one figure, not a {broke[0].replace('_', ' ')}-wise breakdown: "
                            "remove that GROUP BY and give the whole scope (e.g. violators, assessed and the % overall)")
        # Athena has no Postgres casts. Live 6 Nov: ROUND(COUNT(DISTINCT meter_no)::numeric, 2) -> 'mismatched input'.
        if re.search(r"::\s*\w+", low):
            problems.append("Athena SQL: no '::' casts -- use CAST(x AS DOUBLE) (or nothing for a count)")
        # AND ... OR ... without brackets: the OR side escapes the month / band filters. Live 6 Nov: 'critical low
        # voltage meters in Kashi' wrote band = 'Critical' AND zone IN (Agra) OR zone IN (Kashi) -> 63,481.
        flat = re.sub(r"--[^\n]*", "", low)
        while re.search(r"\([^()]*\)", flat):              # brackets (and the subqueries in them) -> x
            flat = re.sub(r"\([^()]*\)", "x", flat)
        for where in re.findall(r"\bwhere\b(.*?)(?=\bgroup\s+by\b|\border\s+by\b|\bhaving\b|\blimit\b|$)", flat, re.S):
            if re.search(r"\band\b", where) and re.search(r"\bor\b", where):
                problems.append("WHERE mixes AND with OR without brackets -- the OR side drops the month and other "
                                "filters: put the alternatives in brackets, e.g. AND (zone IN (...) OR ...)")
                break
        # One project asked: only its zones. Same query added Agra's zones to a Kashi question.
        asked_projects = [p for p in _PROJECT_ZONES if re.search(rf"\b{p}\b", question, re.I)]
        if len(asked_projects) == 1 and not _COMPARE_RE.search(question.lower()):
            for other, zones in _PROJECT_ZONES.items():
                if other != asked_projects[0] and re.search(rf"'{zones[0]}'", low):
                    problems.append(f"the question is about {asked_projects[0].title()} only: filter its zones "
                                    f"({', '.join(_PROJECT_ZONES[asked_projects[0]]).upper()}), not {other.title()}'s")
                    break
        # Live 6 Nov: 'DTs by monthly peak loading band' was answered as a June-August trend.
        # MAX(...) over a GROUP BY returns one row per qualifying month -- right today only because one month has
        # 10+ days (live 6 Nov, '% time beyond voltage band in Varanasi I zone').
        if re.search(r"max\s*\(\s*month_date\s*\)(?:\s+as\s+\w+)?\s+from\s+hes_gold\.dt_load_profile\s+"
                     r"(?:where\s[^)]*?)?group\s+by", low):
            problems.append(f"the default month must be one value: use exactly {TECHNICAL_DEFAULT_MONTH}")
        outer = re.sub(r"select\s+(?:max\s*\(\s*)?month_date\s*\)?(?:\s+as\s+\w+)?\s+from\s+hes_gold\.dt_load_profile[^)]*\)",
                       "", low)
        grouped = " ".join(re.findall(r"\bgroup\s+by\s+(?:rollup\s*\()?([\w\s,.]+)", outer))   # the GROUP BY lists only
        pinned = re.search(r"\b(?:data_date|month_date)\s*=", outer)   # grouping one pinned month is harmless
        if not month_wise and not changing and not pinned and re.search(r"\b(?:data_date|month_date)\b", grouped) \
                and not re.search(r"\b(?:june|july|august|months|vs|versus|compare)\b", question, re.I):
            problems.append("one month was asked (no month-wise / trend wording): pin data_date to the default month "
                            "and do not group by month")
        # Also 'SELECT MAX(data_date) AS m FROM hes_gold.dt_load_rise' (live 6 Nov: load-change bands for August).
        if re.search(rf"max\(\s*(?:data_date|month_date)\s*\)(?:\s+as\s+\w+)?\s+from\s+(?:hes_gold\.)?"
                     rf"(?:{'|'.join(_TECHNICAL_TABLES)})\b", low):
            problems.append("the default month is not MAX(data_date) (August 2026 holds only 2-3 days): use "
                            f"{TECHNICAL_DEFAULT_MONTH}")
        # Only months with data (June-August 2026): a later month is a forecast from the month-wise series, and
        # pinning it returns no rows (live 6 Nov: 'predict the average VDI for September 2026' -> '0 meters').
        named = [m for m in ("june", "july", "august") if re.search(rf"\b{m}\b", question, re.I)]
        if re.search(r"\b(?:predict|forecast|project(?:ed|ion)?|next month|if the trend|will be)\b", question, re.I):
            named = []
        # 'compared to June' names the baseline, not the month to pin (theft reduction / reliability comparisons).
        named = [m for m in named if not re.search(rf"\b(?:compared? (?:to|with)|vs\.?|versus|than|since|from) {m}\b",
                                                   question, re.I)]
        # The default-month subquery holds DATE '2026-06-01' itself -- it never pins June (live 6 Nov: 'load
        # violation percentage in June' ran on the default month and said June had no data).
        no_default = re.sub(r"\(\s*select\s+(?:max\s*\(\s*)?month_date\s*\)?(?:\s+as\s+\w+)?\s+from\s*\(?\s*(?:select\s+month_date\s+from\s+)?"
                            r"hes_gold\.dt_load_profile.*?count\s*\(\s*distinct\s+data_date\s*\)\s*>=\s*10\s*\)?\s*\w*\s*\)", "x", low, flags=re.S)
        if len(named) == 1 and not month_wise and f"-{_MONTHS[named[0]]:02d}-01" not in no_default:
            problems.append(f"the question names {named[0].title()}: pin DATE '2026-{_MONTHS[named[0]]:02d}-01' "
                            "(data_date = DATE '...', not the default month)")
        # Live 6 Nov: 'Load violation in EDC Ballia' took MAX(month_date) FROM dt_load_profile without the
        # 10-day condition and answered for August.
        if "dt_load_profile" in low and not re.search(r"count\s*\(\s*distinct\s+data_date\s*\)\s*>=\s*10", low):
            problems.append(f"the default month needs the 10-day condition -- use exactly {TECHNICAL_DEFAULT_MONTH}")
        # Athena: ROLLUP takes column references only. Live 6 Nov: 'Voltage unbalance by circle' grouped
        # ROLLUP (CASE WHEN circle IS NULL ... UPPER(circle) END) -> 'Queries of this type are not supported'.
        for inner in re.findall(r"rollup\s*\(([^)]*\([^)]*\)[^)]*|[^)]*\bcase\b[^)]*)\)", low):
            problems.append("Athena: GROUP BY ROLLUP (circle) on the bare column -- never on an expression "
                            f"({inner.strip()[:40]}...); label the Total row in SELECT with CASE WHEN GROUPING(circle) = 1")
            break
        for t in _THREE_PHASE_TABLES:
            if t in used and "blocks_3ph" not in low:
                problems.append(f"{t} is a 3-phase card: add blocks_3ph > 0 (the dashboard always applies it)")
        # Athena: a CASE label aliased with the grouped column's own name breaks GROUPING(col) in ORDER BY
        # (live 6 Nov: '% time current imbalance above 10% by circle').
        # (live 6 Nov again with peak_band: 'DTs by peak loading band' -- any grouped column, not only places)
        for m in re.finditer(r"\border\s+by\b[^;]*?\bgrouping\s*\(\s*(\w+)\s*\)", low):   # Athena fails only here
            col, head = m.group(1), low[:m.start()]
            # Subqueries out first: the default-month subquery's own SELECT is the last 'select' before ORDER BY
            # (live 10 Nov: B20 / D10 / D18 failed in Athena while this check looked only at that subquery).
            while re.search(r"\([^()]*\)", head):            # every bracket (the label sits outside them)
                head = re.sub(r"\([^()]*\)", "x", head)
            if re.search(rf"\bend\s+as\s+{col}\b", head[head.rfind("select"):]):     # ... in that same SELECT
                problems.append(f"Athena: the ROLLUP label must not be named {col} (alias it {col}_name)")
        # The global 'Unmapped' CASE label does not work here (live 6 Nov: 'which division has the highest % time
        # out of band' -> EXPRESSION_NOT_AGGREGATE): select and group the bare column.
        if "'unmapped'" in low and re.search(r"group\s+by\s+(?:rollup\s*\(\s*)?(?:upper|lower|case)\b", low):
            problems.append("on these tables select and GROUP BY the bare place column (circle / zone / division) -- "
                            "no 'Unmapped' CASE label; rankings add <col> IS NOT NULL")
        # The asked measure. Live 6 Nov: '% time under voltage by circle' answered the out-of-band total.
        if "pct_time_out_of_band" in used:
            for words, col in ((r"under[- ]?voltage|\buv\b|low voltage time", "uv_blocks"),
                               (r"over[- ]?voltage|\bov\b|high voltage time", "ov_blocks")):
                if re.search(words, question, re.I) and col not in low:
                    problems.append(f"the question asks for {col[:2].upper()} time: SUM({col}) * 100.0 / SUM(live_blocks)")
        # 'more than N points' = the card's band (lower bound included). Live 6 Nov: '> 20' gave 1,150, card 1,152.
        if "dt_load_rise" in used and re.search(r"load_rise_pp\s*>\s*\d", low) \
                and re.search(r"\b(?:more than|over|above)\s+\d+\s*(?:points|pp|percentage points)", question, re.I):
            problems.append("load-rise bands include their lower bound: 'more than 20 points' = load_rise_pp >= 20 "
                            "(the card's 'Rose >20 pp')")
        if (re.search(r"\b(?:which|top|most|highest|lowest|worst|best)\b", question, re.I)
                and re.search(r"\border\s+by\b", low)):
            # The place must be in a GROUP BY clause itself: 30 Nov 'Which feeders need immediate attention' (a
            # feeder list) matched GROUP BY month_date in the default-month subquery + 'zone' in the outer SELECT.
            col = next((c for c in ("sub_division", "division", "circle", "zone")
                        if any(re.search(rf"\b{c}\b", g) for g in group_by_clauses(low))), None)
            if col and not re.search(rf"\b{col}\s+is\s+not\s+null", low):
                problems.append(f"a {col.replace('_', ' ')} ranking must skip the blank area: add {col} IS NOT NULL")
    return problems


def _calendar_last_month_pin(low: str) -> bool:
    """data_date pinned to the calendar month before today's (IST) -- 'last month' counted from today."""
    first = _ist_today().replace(day=1)
    prev = (first.replace(year=first.year - 1, month=12) if first.month == 1
            else first.replace(month=first.month - 1))
    return bool(re.search(rf"\bdata_date\s*(?:=|>=)\s*date\s*'{prev.isoformat()}'", low))


def _mapping_problems(question: str, sql_texts: list[str]) -> list[str]:
    """Consumer-to-feeder mapping audit (the dashboard's mapping_audit / _feeder / _summary tables)."""
    problems: list[str] = []
    for s in sql_texts:
        low = (s or "").lower()
        if not any(f"hes_gold.{t}" in low or re.search(rf"\b{t}\b", low) for t in _MAPPING_TABLES):
            continue
        # One full copy per month: without a data_date pin, June + July + August are added together (3x).
        month_wise = re.search(r"\b(month[- ]?wise|monthly|trend|change|over time|each month|june to|from june)\b",
                               question, re.I)
        if "data_date" not in low and not month_wise:
            problems.append("the mapping audit tables hold one full copy per month: pin data_date = (SELECT "
                            "MAX(data_date) FROM hes_gold.mapping_audit_summary) for the latest month, or the "
                            "asked month (DATE '2026-07-01') -- never add months together")
        named = [m for m in _MONTHS if re.search(rf"\b{m}\b", question, re.I)]
        if len(named) == 1 and not month_wise and f"-{_MONTHS[named[0]]:02d}-01" not in low:
            problems.append(f"the question names {named[0].title()}: data_date = DATE '2026-{_MONTHS[named[0]]:02d}-01' "
                            "(the audit month), not the latest month")
        # The audit is monthly runs (June-August 2026): a calendar 'last month' from today has no rows. 19 Nov:
        # 'Compare it with its feeder' (August) -> 'What about last month?' pinned October and said 'no data'.
        # 20 Nov retest: the model wrote the calendar month itself (data_date = DATE '2026-10-01') -- same miss.
        if not named and re.search(r"\b(?:last|previous|prev|prior|pichl[ea]) (?:month|mahin[ea])\b|\bmonth before\b",
                                   question, re.I) and (re.search(r"\bcurrent_date\b|\bnow\(\)|current_timestamp", low)
                                                        or _calendar_last_month_pin(low)):
            problems.append("the mapping audit is a monthly run (June, July, August 2026): 'last / previous month' = the "
                            "audit month before the latest -- data_date = (SELECT MAX(data_date) FROM "
                            "hes_gold.mapping_audit_summary WHERE data_date < (SELECT MAX(data_date) FROM "
                            "hes_gold.mapping_audit_summary)) -- never a month counted back from today")
        # Feeder names carry their code ('METHAPAR_41638210383MET'): an exact match finds nothing.
        if re.search(r"\bfeeder_name\s*=\s*'", low):
            problems.append("feeder_name holds the name plus its code ('METHAPAR_41638210383MET'): match with "
                            "UPPER(feeder_name) LIKE '%METHAPAR%' and list one row per feeder_code")
        # Athena rejects ORDER BY GROUPING(x) when a SELECT alias is also named x. Live 27 Oct: 'auto indexing
        # concluded percentage zone wise in Kashi' failed with 'Invalid reference to output of SELECT clause'.
        # Only with ORDER BY GROUPING(col) (bare): the label alone runs fine (checked on Athena 30 Nov), and a
        # qualified GROUPING(t.col) is what planner._athena_grouping_qualify writes.
        first_order = re.search(r"\border\s+by\b", low)
        for col in {g.group(1) for g in re.finditer(r"\bgrouping\s*\(\s*(\w+)\s*\)", low)
                    if first_order and g.start() > first_order.start()}:
            if re.search(rf"grouping\s*\(\s*{col}\s*\)[^,]*?\bend\s+as\s+{col}\b", low):
                problems.append(f"Athena: the ROLLUP label must not be named {col} (alias it {col}_name) -- an alias "
                                f"with the grouped column's name breaks GROUPING({col}) in ORDER BY")
        # A named project must filter: live 27 Oct 'concluded % zone wise in Kashi' labelled zones Kashi / Other in
        # a CASE and returned every zone.
        for proj, zones in (("agra", "'agra'"), ("kashi", "'azamgarh'"), ("triveni", "'mirzapur'")):
            if (re.search(rf"\b{proj}\b", question, re.I) and not _COMPARE_RE.search(question.lower())
                    and not re.search(rf"(?:where|and)\s+(?:upper\(\s*(?:\w+\.)?zone\s*\)\s+in\s*\([^)]*{zones}"
                                      rf"|lower\(\s*(?:\w+\.)?cluster\s*\)\s*(?:=|in\s*\()\s*'{proj}'"
                                      rf"|(?:\w+\.)?cluster\s*=\s*'{proj}'|\w*proj\w*\s*=\s*'{proj}')", low)):
                problems.append(f"the question is about {proj.title()} only: filter it in WHERE -- LOWER(cluster) = "
                                f"'{proj}' on mapping_audit, or UPPER(zone) IN (its zones) on the summary / feeder tables")
        # A feeder NAME in feeder_code finds nothing. Live 27 Oct: feeder_code = 'LATGHAT' -> '0 review and no data'.
        if re.search(r"\bfeeder_code\s*=\s*'[a-z ]+'", low):
            problems.append("feeder_code values look like '42601220265LAT': a feeder named in the question is "
                            "UPPER(feeder_name) LIKE '%LATGHAT%'")
        # Joining the feeder table needs the feeder key. Live 27 Oct: 'consumers to move to feeder BARDEEHA PTW'
        # joined on data_date only and listed every reassigned meter.
        if (re.search(r"\bmapping_audit\b(?!_)", low) and "mapping_audit_feeder" in low
                # Only a JOIN of the feeder table itself -- a mapping_audit join next to a feeder_code IN
                # (SELECT ... FROM mapping_audit_feeder) subquery (the proof pack) is fine.
                and re.search(r"\bjoin\s+(?:hes_gold\.)?mapping_audit_feeder\b", low)
                and not re.search(r"\bon\b[^;]*feeder_code\s*=|=\s*\w+\.feeder_code\b", low)):
            problems.append("join mapping_audit_feeder on its feeder_code (= declared_feeder or auto_feeder) AND "
                            "data_date -- a feeder named in the question: auto_feeder IN (SELECT feeder_code FROM "
                            "hes_gold.mapping_audit_feeder WHERE ... UPPER(feeder_name) LIKE '%NAME%')")
        ranking = re.search(r"\b(?:which|top|most|highest|lowest|largest|least|best|worst)\b", question, re.I)
        if ranking and re.search(r"\border\s+by\b", low):
            # Rankings skip the blank place / feeder row (the 51,102 consumers with no hierarchy). Live 27 Oct:
            # 'which substation has the most consumers' answered with that blank row.
            if re.search(r"\bgroup\s+by\b", low) and not re.search(r"\bgroup\s+by\b[^;]*\bfeeder_code\b", low):
                # Only the finest grouped level is ranked (a substation row carries its zone).
                col = next((c for c in ("sub_station", "sub_division", "division", "circle", "zone")
                            if re.search(rf"\bgroup\s+by\b[^;]*\b{c}\b", low)), None)
                if col and not re.search(rf"\b{col}\s+is\s+not\s+null", low):
                    problems.append(f"a {col.replace('_', '')} ranking must skip the blank row of consumers with no "
                                    f"hierarchy: add {col} IS NOT NULL")
            # Only a ranking read FROM the feeder table; a LEFT JOIN that just adds feeder names (candidate
            # feeders of one meter) has no no-feeder row to skip.
            if (re.search(r"\bfrom\s+(?:hes_gold\.)?mapping_audit_feeder\b", low)
                    and "feeder_code is not null" not in low and "like" not in low
                    and re.search(r"\bfeeder", question, re.I)):
                problems.append("a feeder ranking must skip the no-feeder row (51,103 consumers): add feeder_code IS NOT NULL")
            # 'most / highest X' is a count unless a share is asked. Live 27 Oct: 'substation with the most pending
            # verification' was ranked by share (a 2-consumer substation at 100%).
            if (not re.search(r"\b(share|percent\w*|%|pct|rate|ratio|accuracy|confidence)\b", question, re.I)
                    and re.search(r"\b(?:most|highest|largest)\b", question, re.I)
                    and re.search(r"\border\s+by\s+\w*(?:_pct|share)\w*", low)):
                problems.append("'most / highest' asks for a COUNT: order by the count (e.g. pending consumers), "
                                "not by a share / percentage")
        # Totals over the feeder table include the no-feeder row, like the dashboard. Live 27 Oct: 'total MI across
        # all feeders' dropped it (4,111,811 instead of 4,162,914).
        if ("mapping_audit_feeder" in low and "feeder_code is not null" in low and re.search(r"\bsum\s*\(", low)
                and not re.search(r"\bgroup\s+by\b|\border\s+by\b|\blike\b|\bfeeder_code\s*(?:=|in)\b", low)):
            problems.append("feeder-table totals include every row (the no-feeder row too), like the dashboard: drop "
                            "feeder_code IS NOT NULL; feeders audited = COUNT(*) FILTER (WHERE mi > 0 OR "
                            "correct_tagging > 0)")
        # The evidence tables hold a row per consumer x candidate feeder (x 30-minute slot): ~15M / ~90-500M rows a
        # month. Without a meter or feeder the query scans the month and times out.
        for t in ("mapping_audit_candidates", "mapping_audit_evidence"):
            if f"hes_gold.{t}" in low and not re.search(
                    r"\bmeter_no\s*(?:=|in\b)|\b(?:declared|candidate)_feeder\s*(?:=|in\b)", low):
                problems.append(f"hes_gold.{t} is huge (a row per consumer x candidate feeder): filter meter_no = 'X' or "
                                "a feeder (declared_feeder / candidate_feeder = its feeder_code) as well as data_date")
        # The outage log has one row per 30-minute slot: outages are its event_ids. Live 28 Oct: 'outage windows
        # for meter AL1157377' counted slots per feeder and answered '5 outages, all dark' (17 outages, 12 dark).
        if ("hes_gold.mapping_audit_evidence" in low and re.search(r"\bgroup\s+by\b", low)
                and "event_id" not in low):
            problems.append("mapping_audit_evidence rows are 30-minute slots: count outages as COUNT(DISTINCT "
                            "event_id) and the ones the meter went dark in as COUNT(DISTINCT CASE WHEN consumer_dark "
                            "THEN event_id END) -- never COUNT(*)")
        # A per-feeder evidence summary must say which feeder is the meter's current one. Live 28 Oct: without it
        # the answer called the recommended feeder SAHAWAR PTW 'the declared feeder'.
        if (re.search(r"hes_gold\.mapping_audit_(?:evidence|candidates)\b", low)
                and re.search(r"\bgroup\s+by\b[^;]*\bcandidate_feeder\b|\bselect\b[^;]*\bcandidate_feeder\b", low)
                and "declared_feeder" not in low and "is_declared" not in low):
            problems.append("show which candidate is the meter's current (index-based) feeder: is_declared on "
                            "mapping_audit_candidates, or CASE WHEN candidate_feeder = MAX(declared_feeder) THEN "
                            "'Yes' ELSE 'No' END AS is_current_feeder on mapping_audit_evidence")
        # The summary and the meter table share only the month: joining them multiplies every row. Live 28 Oct:
        # 'correction queue in Triveni' summed consumer_count over the join -> 508,125,282,840.
        # (The month pin '(SELECT MAX(data_date) FROM hes_gold.mapping_audit_summary)' is not a use of the table.)
        tables_part = re.sub(r"select\s+max\s*\(\s*data_date\s*\)(?:\s+as\s+\w+)?\s+from\s+(?:hes_gold\.)?mapping_audit_summary\b",
                             "", low)
        if ("mapping_audit_summary" in tables_part
                and re.search(r"\b(?:from|join)\s+(?:hes_gold\.)?mapping_audit\b(?!_)", tables_part)):
            problems.append("never JOIN mapping_audit_summary with mapping_audit (they share only the month: every "
                            "row multiplies). Counts come from one table: SUM(consumer_count) on the summary, or "
                            "COUNT(*) on mapping_audit (verdict = 'REASSIGN' AND LOWER(cluster) = 'triveni')")
        # Reassign in and out are the same consumers counted at each end.
        if re.search(r"\b(out|inc)\s*\)?\s*\+\s*(sum\s*\()?\s*(inc|out)\b", low):
            problems.append("reassign out and reassign in count the SAME reassigned consumers at either end -- "
                            "never add them; total reassignments = SUM(out) (= SUM(inc))")
    return problems


_CR_SCALE_RE = re.compile(r"/\s*(?:10{5,}(?:\.0)?|1e[5-9])\b|\*\s*1e-?[5-9]\b")
_MONEY_RE = re.compile(r"\b(?:amount|crore|cr|rs|rupees?|money|invoiced amount|realised amount|realized amount)\b", re.I)


def _revenue_journey_problems(question: str, low: str, sql_texts: list[str], asked: str | None = None) -> list[str]:
    """Meter journey / current stage / receivables / revenue ageing mistakes seen live on 27 Oct 2026, each
    against the WFM dashboard's own SQL."""
    asked = asked or question
    words = f"{question} {asked}"
    problems: list[str] = []
    journey = "gold_meter_journey_stage_agg" in low
    # The journey card counts replacements; only the home tile drops them. Live 27 Oct: 'journey avg time category
    # wise' copied the tile's NOT is_replacement (Consumer 181.22 instead of the card's 181.38).
    if (journey and re.search(r"\bis_replacement\b", low)
            and not re.search(r"\breplace|\bheadline|\bnew install|\bhome\b", words, re.I)):
        problems.append("the meter journey card counts replacements: remove the is_replacement filter (only "
                        "'excluding replacements' or the home-page headline drops them)")
    # Consumer vs non-consumer is the home tile only. Live 27 Oct: 'journey avg time for meters installed in 2025'
    # came back as two columns, Consumer and Non-consumer.
    if (journey and re.search(r"upper\(category\)\s*<>\s*'consumer'|non[_ -]?consumer", low)
            and not re.search(r"\bnon[- ]?consumer|\bheadline|\bhome\b", words, re.I)):
        problems.append("journey answers are Total (or per category Consumer / DT / Feeder via GROUP BY ROLLUP "
                        "(category)) -- the Consumer vs Non-consumer split is the home tile only")
    # The year is the installation year. Live 27 Oct: 'total journey by category for 2026' filtered supply_month.
    if journey and re.search(r"\b20\d\d\b", question) and "installation_year" not in low:
        problems.append("the journey card's only year filter is installation_year (integer): WHERE installation_year = "
                        "<year> -- not supply_month")
    # Each stage keeps its own denominator. Live 27 Oct: 'slowest SAT to revenue circle in agra' divided by
    # meter_count (Agra 50.87 instead of the card's 64.35).
    if journey:
        for col, den in (("installation_to_sat_days_sum", "sat_meter_count"),
                         ("sat_to_revenue_realized_days_sum", "revenue_realized_meter_count"),
                         ("total_journey_days_sum", "revenue_realized_meter_count")):
            if re.search(rf"{col}\s*\)\s*(?:::\w+\s*)?/\s*nullif\s*\(\s*sum\s*\(\s*meter_count\s*\)", low):
                problems.append(f"{col} is averaged over {den}: ROUND(SUM({col}) / NULLIF(SUM({den}), 0), 2) -- "
                                "never over meter_count")
    # Several meters asked: every one is a row. Live 27 Oct: 'journey of meters AL1151970 and AL3188371' used
    # LIMIT 1 in each lookup and showed one meter (then described the second from the first's dates).
    serials = set(_SERIAL_RE.findall(question))
    if len(serials) > 1 and re.search(r"\blimit\s+1\b", low):
        problems.append(f"the question names {len(serials)} meters: return one row per meter (ROW_NUMBER() OVER "
                        "(PARTITION BY serial ORDER BY updated_at DESC) = 1), never LIMIT 1")
    # One meter lives in the silver tables; the gold snapshots hold counts only. Live 27 Oct: 'where is meter
    # SC10196043 stuck' filtered meter_serial_number on the stage snapshots and was rejected.
    if serials and re.search(r"gold_meter_(?:installation|revenue)_pending_stage_snapshot|gold_meter_journey_stage_agg|"
                             r"gold_revenue_ageing_snapshot", low):
        problems.append("one meter is looked up in the silver tables (unified_smart_meter_inventory, "
                        "unified_installations, sat_meter_mappings + sat_milestones) -- the gold stage / journey "
                        "tables hold counts only, with no meter serial")
    # Current stage: 'not installed' = the first four stages. Live 27 Oct: 'how many meters are not yet installed'
    # counted blank serials in unified_installations (0 instead of 109,837).
    if (re.search(r"\bnot (?:yet )?installed\b|\buninstalled\b", question, re.I)
            and "unified_installations" in low and "gold_meter_installation_pending_stage_snapshot" not in low):
        problems.append("meters not yet installed = SUM(meter_count) FROM public.gold_meter_installation_pending_stage_"
                        "snapshot (stages inventory, agency, supervisor, technician) -- the current-stage card")
    # Stage wise = all six stages. Live 27 Oct: both tables were read but filtered to the last two stages.
    if (re.search(r"\bstages?[- ]?wise\b|\bby stage\b|\beach stage\b", question, re.I)
            and "gold_meter_installation_pending_stage_snapshot" in low
            and re.search(r"current_stage\s+in\s*\(\s*'installation_done_sat_pending'\s*,\s*'sat_done_revenue_pending'\s*\)",
                          low)
            and not re.search(r"\binstalled\b|\bsat done\b|\bsat pending\b", question, re.I)):
        problems.append("stage wise = all six stages (inventory, agency, supervisor, technician, "
                        "installation_done_sat_pending, sat_done_revenue_pending) -- remove the current_stage filter")
    # Receivables are stored in crore already. Live 27 Oct: 'total invoiced amount in crore' divided by 1e8 (0 cr).
    if "revenue_receivables" in low and _CR_SCALE_RE.search(low):
        problems.append("revenue_receivables amounts are already in crore: never divide (or multiply) them by "
                        "10^5 / 10^7 -- SUM(lumpsum_invoiced) is the crore figure")
    # Outstanding = invoiced - realised (within timeline is unpaid too). Live 27 Oct: 'PMPM revenue outstanding'
    # subtracted within_timeline as well.
    if ("revenue_receivables" in low and re.search(r"\boutstanding\b|\bunpaid\b|\bpending amount\b", question, re.I)
            and not re.search(r"\boverdue\b", question, re.I)
            and re.search(r"_invoiced\s*-\s*\w*_realised\s*-\s*\w*_within_timeline", low)):
        problems.append("outstanding = invoiced - realised (Within Timeline + Overdue, all unpaid); "
                        "invoiced - realised - within_timeline is only the Overdue part")
    # Money questions are receivables (crore), never meter-count tables. Live 27 Oct: 'which project has the highest
    # outstanding amount' read the revenue ageing meter counts and said 'Rs 82,496 crore'.
    if (_MONEY_RE.search(question) and "revenue_receivables" not in low
            and re.search(r"gold_revenue_ageing_snapshot|gold_meter_revenue_pending_stage_snapshot", low)):
        problems.append("an amount (Rs / crore) is the receivables topic: public.revenue_receivables, latest row per "
                        "project, outstanding = invoiced - realised per stream -- the ageing table counts meters")
    # 'Outstanding' / 'revenue' meters are the revenue ageing snapshot, never the non-SAT ageing one. Live 27 Oct:
    # 'meters outstanding older than 90 days in triveni' read gold_non_sat_ageing_snapshot (91,805 vs 82,496).
    if (re.search(r"\boutstanding\b|\brevenue\b", question, re.I) and not re.search(r"\bnon[- ]?sat\b|\bsat pending\b",
                                                                                     question, re.I)
            and "gold_non_sat_ageing_snapshot" in low):
        problems.append("revenue outstanding meters = public.gold_revenue_ageing_snapshot (SUM(outstanding_count), age "
                        "from sat_date) -- gold_non_sat_ageing_snapshot is installed meters waiting for SAT")
    # GROUP BY LOWER(x) while the label shows x itself: Postgres rejects it, and grouping x and LOWER(x) together
    # (ROLLUP / GROUPING SETS) prints blank-label rows. Live 27 Oct: 'which project has the most meters pending with
    # agency' showed '' projects; 'revenue not realized ageing zone wise for kashi' failed twice.
    for col in set(re.findall(r"grouping\s*\(\s*lower\s*\(\s*(\w+)\s*\)\s*\)", low)):
        if re.search(rf"(?:upper|initcap)\s*\(\s*{col}\s*\)", low) or re.search(
                rf"(?:rollup|grouping\s+sets)\s*\([^;]*?\(\s*{col}\s*\)", low):
            problems.append(f"group by the column itself: GROUP BY ROLLUP ({col}) with CASE WHEN GROUPING({col}) = 1 "
                            f"THEN 'Total' ELSE UPPER({col}) END -- not LOWER({col}) beside {col}")
    # Every query carries the place the question names. Live 27 Oct: 'closures in triveni in September 2026' gave
    # the extra work-completed query for every project (17,475 called Triveni's).
    named = _named(words, _PROJECTS)
    if named and len(named) < len(_PROJECTS) and not _COMPARE_RE.search(question.lower()):
        for s in [t for t in sql_texts if t][1:]:
            ls = s.lower()
            if "gold_" in ls and not any(a in ls for p in named for a in _PROJECTS[p] + [p]):
                problems.append(f"every query needs the same project filter as the question "
                                f"({', '.join(sorted(named))}) -- an extra query has none")
                break
    # Each project files its own receivables rows: the table-wide MAX(created_at) is ONE project's latest filing.
    # Live 11 Nov: 'revenue impact of non-SAT meters over 90 days' joined the bands to that row -> Agra only
    # (96,372 of 263,243 meters; Kashi and Triveni vanished).
    for s in sql_texts:
        ls = (s or "").lower()
        if re.search(r"max\(\s*(?:\w+\.)?created_at\s*\)\s+from\s+public\.revenue_receivables\b(?![^)]*\bproject\b)", ls):
            problems.append("revenue_receivables holds rows per project: 'latest' = each project's latest row "
                            "(ROW_NUMBER() OVER (PARTITION BY project ORDER BY created_at DESC, id DESC) = 1), never "
                            "the table-wide MAX(created_at) (that is one project's filing); LEFT JOIN it so no "
                            "project drops out")
            break
    return problems


_SCALE_WORDS = {"k": 1e3, "thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "l": 1e5, "million": 1e6, "mn": 1e6,
                "m": 1e6, "crore": 1e7, "cr": 1e7, "billion": 1e9}
_ALIASED_INT_RE = re.compile(r"(?<![\w.'])(\d{5,}|\d{1,3}(?:_\d{3})+)(?:\.0+)?\s+as\s+\"?(\w+)", re.I)


def _stated_numbers(question: str) -> set[int]:
    out = set()
    for num, scale in re.findall(r"(\d+(?:[.,]\d+)*)\s*(k|thousand|lakhs?|lac|l|million|mn|m|crore|cr|billion)?\b", question, re.I):
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        out.add(round(v * _SCALE_WORDS.get(scale.lower(), 1)) if scale else round(v))
    return out


def _invented_constants(question: str, sql_texts: list[str]) -> list[str]:
    """A big literal number given a column name ('SELECT 5000000 AS target') that the question never stated is an
    assumption dressed up as data. 16 Nov: 'what would happen to the overall target if current performance
    continued?' answered against a 5,000,000 target that is stored nowhere."""
    out = []
    # 'Top 10 percentile' with PERCENT_RANK ordered DESC and kept >= 0.9 selects the BOTTOM 10%. 16 Nov: 'which
    # circles are in the top 10 percentile for open complaints?' returned the 4 smallest and answered 'none'.
    for s in sql_texts:
        sl = re.sub(r"\s+", " ", (s or "").lower())
        if re.search(r"percent_rank\(\) over \([^)]*order by [^)]*\bdesc\b", sl) and re.search(r">=?\s*0?\.9\b", sl) \
                and re.search(r"\btop\b|\bhighest\b|\bmost\b", question, re.I):
            out.append("PERCENT_RANK() ordered DESC and kept >= 0.9 is the BOTTOM 10%: order ASC (PERCENT_RANK() OVER "
                       "(ORDER BY x)) and keep >= 0.9 for the top 10 percentile")
    return out + _invented_figures(question, sql_texts)


def _backlog_scenario_in_sql(question: str, sql_texts: list[str]) -> list[str]:
    """A what-if % about a RATE applied to the BACKLOG in SQL. 17 Nov probe: 'if SAT completion rate improves by 10%,
    how much would the non-SAT backlog reduce' returned backlog * 0.10 = 26,325 as the reduction (twice, despite the
    planner hint). The rate series and the backlog are returned instead; presentation/stats.py applies the change."""
    from gmr_agents.presentation import stats as _stats
    change = _stats.scenario(question)
    if change is None or not _stats._BACKLOG_ASK_RE.search(question):
        return []
    factors = {round(abs(change), 4), round(1 + change, 4), round(1 - abs(change), 4)}
    for s in sql_texts:
        for lit in re.findall(r"\*\s*\(?\s*(\d*\.\d+|\d+)\s*\)?", s or ""):
            try:
                if round(float(lit), 4) in factors and float(lit) != 1:
                    return [f"the SQL applies the scenario factor {lit} itself -- a what-if % changes the RATE (installs / "
                            "SAT completions per day or month), never the backlog. Return the rate as a series (one row per "
                            "complete day for the last 30 days, or per month for the last 6 months; SAT completions = SAT "
                            "batches by sat_date from public.milestone_config) and the current backlog as a one-row extra "
                            "query (column named ..._pending / backlog); code computes the scenario. No factor in SQL."]
            except ValueError:
                continue
    return []


def _invented_figures(question: str, sql_texts: list[str]) -> list[str]:
    stated = _stated_numbers(question)
    bad = []
    for s in sql_texts:
        for num, alias in _ALIASED_INT_RE.findall(s or ""):
            v = int(num.replace("_", ""))
            if v not in stated and not (1900 <= v <= 2100):
                bad.append(f"{v} AS {alias}")
    if not bad:
        return []
    return [f"the SQL invents the figure(s) {', '.join(sorted(set(bad)))} -- no such number is stored and the question "
            "does not state it. Use stored data only; if the figure (e.g. a target) is not in any table, leave it out and "
            "return what is stored (installed so far, recent pace, meters still pending installation) -- the answer "
            "will say the target is not available"]


def unmapped_ranking_column(question: str, low: str, technical: bool) -> str | None:
    """The place column of a non-technical place ranking whose SQL lists an 'Unmapped' bucket and never filters the
    blank places out; None when that rule does not apply. Shared by check() and sql_autofix.unmapped_place_ranking so
    the fix fires on exactly the rule's trigger. Outer query only: 'Now only the top zone, by circle' picks the zone
    in a LIMIT 1 subquery and lists its circles."""
    if "'unmapped'" not in low or technical or not _PLACE_RANK_RE.search(question):
        return None
    outer = low
    while re.search(r"\([^()]*\)", outer):
        outer = re.sub(r"\([^()]*\)", " x ", outer)
    outer = outer[outer.rfind("select"):] if "select" in outer else outer
    if not (re.search(r"\border\s+by\b", outer) and re.search(r"\blimit\s+\d{1,2}\b", outer)):
        return None
    col = next((c for c in ("sub_division", "division", "circle", "zone", "discom")
                if re.search(rf"\bgroup\s+by\b[^;]*?\b{c}\b", low)), None)
    if col and not re.search(rf"\b{col}\s*\)?\s*(?:is\s+not\s+null|<>\s*''|!=\s*'')|"
                             rf"nullif\s*\(\s*(?:trim\s*\(\s*)?{col}\s*\)?\s*,\s*''\s*\)\s*is\s+not\s+null", low):
        return col
    return None


def technical_sql(low: str) -> bool:
    """check()'s 'technical' flag: the SQL reads a Technical-card / HES table (lower-cased SQL)."""
    return any(re.search(rf"\bhes_gold\.{t}\b", low) for t in _TECHNICAL_TABLES) \
        or bool(re.search(r"\bhes_silver\.(?:block_usage|daily_usage|power_outage|meter_events|billing)\b"
                          r"|\bhes_gold\.dim_meter(?:_replaced)?\b", low))


def check(question: str, sql_texts: list[str], columns: set[str] | None = None, asked: str | None = None) -> list[str]:
    """Problems found (empty = consistent). `columns` = the column names of the SQL's
    tables (None = unknown: every check runs). A check those tables cannot satisfy is
    skipped -- a year on a snapshot table with no date column ('as of 20 Sep 2026'),
    a meter category on a table with no category column -- since asking the query
    writer to fix it would only cost a repair round."""
    sql = "\n".join(s for s in sql_texts if s)
    low = sql.lower()
    cols = {c.lower() for c in columns} if columns is not None else None
    problems: list[str] = []
    asked_words = asked   # the user's own message (`asked` is reused for the encoder output below)
    comparing = bool(_COMPARE_RE.search(question.lower()))
    # The mapping audit's summary / feeder tables have no project column: a project is its zone list
    # (UPPER(zone) IN ('AGRA', ...)), and every meter in them is a consumer meter.
    mapping = any(m in low for m in _MAPPING_TABLES)
    # The Technical-card tables have their own place / category columns (zones for a project, role / category
    # instead of WFM's CONSUMER / DT / FEEDER and meter_type): the WFM category and meter-type checks don't apply
    # (live 6 Nov: 'top 10 consumers by excess load' was sent back for a CONSUMER filter load_violation lacks).
    technical = technical_sql(low)
    mapping = mapping or technical

    for label, table, column in (("project", _PROJECTS, "project"), ("OEM", _OEMS, "oem")):
        # The user's own words count too: live 27 Oct the rewrite turned 'seipl' into 'SEPL' and the OEM filter
        # was dropped (17,869 Kashi installs instead of 273 SEIPL).
        named = _named(question, table) | (_named(asked, table) if asked else set())
        # Every value named ('all projects (Agra, Kashi, Triveni)') = no filter needed. The SQL
        # breaking down by that dimension, for several named values, a comparison ('Agra vs
        # other projects', 'why does HPL have the highest ...') or a share ('what share of all
        # installed meters is from Triveni') = each named one is a row.
        if len(named) == len(table) or ((len(named) > 1 or comparing or _SHARE_RE.search(question))
                                         and _grouped_by(low, column)):
            named_ok = named
        else:
            named_ok = set()
        for key in named - named_ok:
            if not any(a in low for a in table[key]) and key not in low:
                problems.append(f"the question names {label} '{key}' but the SQL never uses it")
        # Leak: an equality / IN filter on a value the question never named (a named discom names its projects).
        if column == "project":
            named = named | {p for d, ps in _DISCOM_PROJECTS.items() if f" {d} " in _words(question) for p in ps}
        leaked = _filtered(sql, list(table)) - named
        # A filter on every value of the dimension (IN ('agra','kashi','triveni')) is a breakdown, not a leak.
        if leaked and len(leaked) < len(table) and not named and not mapping:
            problems.append(f"the SQL filters on {label} {sorted(leaked)} that the question does not mention -- "
                            f"remove that filter (it was probably copied from an example)")

    has_category = cols is None or any("category" in c for c in cols)
    words = _words(f"{question} {asked or ''}")
    named_cats = set()
    asked_cats = {cat for cat, aliases in _CATEGORIES.items()
                  if any(f" {a} " in _words(question) for a in aliases) or (cat == "CONSUMER" and _CONSUMER_RE.search(question))}
    # Several categories named and the SQL breaks down by category ('Split SAT 10 by DT, Consumer and
    # Feeder'): each one is a row, like the project / OEM breakdowns above. Bare 'DT' / 'feeder' count
    # here -- grouping by category returns every category whatever the word meant.
    mentioned = asked_cats | {cat for cat in _CATEGORIES if re.search(rf"\b{cat.lower()}r?s?\b", _words(question))}
    split = len(mentioned) > 1 and _grouped_by(low, r"\w*category")
    # Every category named ('by meter category (Consumer, DT, Feeder)') = no category filter needed, like 'all
    # projects (Agra, Kashi, Triveni)'. Live 18 Nov: a meter-wise complaints list (no GROUP BY) was sent back for
    # 'never filters CONSUMER'; the repair added category = 'CONSUMER' and the last attempt ran unchecked --
    # 937,411 complaints instead of 1,033,230, "Consumer = 100%".
    every_cat = len(mentioned) == len(_CATEGORIES)
    for cat, aliases in _CATEGORIES.items() if has_category and not mapping else ():
        named = cat in asked_cats
        if named and cat.lower() not in low and not split and not every_cat:
            problems.append(f"the question asks about {cat} meters but the SQL never filters/selects category '{cat}'")
        if named or any(f" {a} " in words for a in aliases) or (cat == "CONSUMER" and _CONSUMER_RE.search(words)) \
                or re.search(rf"\b{cat.lower()}s?\b", words):
            named_cats.add(cat)
    # Leak: a category filter nobody asked for on the defect-rate union (defects + installed base). Live 27 Oct:
    # 'defect rate for seipl meters in varanasi ii zone' kept only DT installs (0 installed, a 0.00% rate).
    # Split columns (FILTER (WHERE category = 'DT')) and CASE labels are not filters.
    where_only = re.sub(r"\bcase\b.*?\bend\b", " ", re.sub(r"filter\s*\(\s*where[^)]*\)", " ", low, flags=re.S), flags=re.S)
    if ("gold_meter_defect_event_day_agg" in low and "gold_mi_installation_" in low and not comparing
            and not meter_types(f"{question} {asked or ''}") and not re.search(r"\bcategor|\btype", words)):
        for cat in ("DT", "FEEDER", "CONSUMER"):
            if cat not in named_cats and re.search(rf"category\s*(?:=\s*'{cat.lower()}'|in\s*\([^)]*'{cat.lower()}')",
                                                   where_only):
                problems.append(f"the SQL filters category '{cat}' that the question does not ask for -- remove it "
                                "(every category counts)")

    # 'category wise' = every category. Live 27 Oct: 'productivity category wise in august 2026' ran as
    # category = 'DT' only (one row).
    # Any *_category column: live 18 Nov 'daily MI progress by project, category wise (consumer, DT, feeder)' ran as
    # progress_category = 'CONSUMER' only -- '\bcategory' never matched after the underscore. Naming two or more
    # categories asks for each of them too, unless the SQL splits by category anyway.
    # The second case needs a real split ask -- all three named, or a breakdown word -- and exactly one category value
    # filtered anywhere (HES unions filter 'dt_meter' / 'feeder' / ... one per part; 'a burnt DT meter -> how many
    # consumers' filters DT on purpose).
    cat_values = set(re.findall(r"\w*category\s*=\s*'([\w ]+)'", where_only))
    split_ask = len(mentioned) >= 3 or (len(mentioned) > 1 and re.search(r"\bwise\b|\bsplit|\beach\b|\bper\b|\bby\b", question, re.I))
    if (re.search(r"\bcategor(?:y|ies)[- ]?wise\b|\bby categor|\beach categor", question, re.I)
            and re.search(r"\w*category\s*=\s*'(?:dt|feeder|consumer)'", where_only)) or (
            split_ask and len(cat_values) == 1 and cat_values <= {"dt", "feeder", "consumer"}
            and not _grouped_by(low, r"\w*category")):
        problems.append("a category-wise answer has one row per category (Consumer / DT / Feeder): GROUP BY category, "
                        "with no filter to a single category")

    # A place name that is not stored is a 0-row answer. Live 27 Oct: 'Chunar division' ran as division = 'chunar'
    # (stored 'edd chunar') and the answer said 0 active days.
    # A band list that already carries its own Total row ((6, NULL, 'Total') in VALUES) under a ROLLUP: the ROLLUP
    # adds a second total over it, so every meter counts twice. Live 18 Nov: 'Non-SAT ageing by project' took the
    # verified band-list example and added GROUP BY ROLLUP (project, band) -- 526,488 non-SAT for 263,244.
    if re.search(r"\bnull\s*,\s*'total'\s*\)", low) and re.search(r"\brollup\s*\(", low):
        problems.append("the band list already has a Total row (NULL, 'Total'), and ROLLUP adds another total over it -- "
                        "every meter would count twice. Keep one: drop the ROLLUP (GROUP BY the columns plainly) or drop "
                        "the Total band")
    problems += _unknown_places(low)
    # The KPI 3 cube has no zone / circle columns: a place scope is filter_level + filter_label. Live 27 Oct:
    # 'Month-wise productivity in Agra zone' ran as project = 'agra' AND filter_level = 'zone' (every Agra zone
    # summed: 8.14 instead of 4.73).
    if (_TREND_CUBE in low and re.search(r"filter_level\s*=\s*'(?:zone|circle|division|sub_division)'", low)
            and "filter_label" not in low):
        problems.append("on gold_mi_productivity_trend_month_agg a place is filter_level = 'zone' AND "
                        "LOWER(filter_label) = 'agra' (the place's own name) -- filter_level alone sums every place")
    # filter_label is stored upper-case. Live 27 Oct: filter_label = 'agra' returned 0 rows.
    if _TREND_CUBE in low and re.search(r"(?<![\w(])filter_label\s*(?:=\s*'[^']*[a-z]|in\s*\([^)]*'[^']*[a-z])", sql):
        problems.append("filter_label is stored in UPPER case: filter_label = 'AGRA' (or LOWER(filter_label) = 'agra')")

    # The defect-rate union: every place filter of the defect leg also on the installed leg itself (not only inside
    # its OEM subquery). Live 27 Oct: SEIPL in Varanasi II divided 1,430 faulty by all 754,142 SEIPL installs (0.19%
    # instead of the card's 1.54%).
    problems += _union_place_gaps(low)
    problems += _union_filter_gaps(sql)

    # 'type wise' = Consumer / DTR / Feeder (category); 'consumer type wise' = the 4 consumer
    # types (1PH / 3PH / LTCT / HTCT) of CONSUMER meters only. Seen live: 'consumer stock ageing
    # type wise' came back as every meter type, DTR and Feeder included.
    if _TYPE_WISE_RE.search(question) and has_category and not technical:   # HES: category / role, no meter_type
        if _CONSUMER_RE.search(question) or re.search(r"\bmeter[- ]?types?\b", question, re.I):
            if "meter_type" not in low:
                problems.append("'consumer type wise' means one row per consumer meter type (1PH / 3PH / LTCT / HTCT) "
                                "-- GROUP BY meter_type with category = 'CONSUMER'")
        elif not re.search(r"\bcategor", low):
            problems.append("'type wise' means one row per category (Consumer / DTR / Feeder) -- GROUP BY category, "
                            "not meter_type")

    # 'without SAT' / 'pending SAT' counts: the total AND its split. The same question once
    # came back as 705 (all installed-not-SAT) and once as 364 (eligible only, the ageing card).
    # (O&M ticket questions filter tickets by their meter's SAT status -- 'open tickets of SAT pending meters'.)
    # Eligible pending = the Non-SAT Ageing card's total (gold_non_sat_ageing_snapshot): live 27 Oct, Kashi 75,066
    # there vs 75,070 from the MI-vs-SAT snapshot's flags.
    if (pending_sat_count_question(question)
            # A ranking over places ('top 10 divisions by pending SAT') reads one per-row figure -- the total + split
            # tiles don't apply (11 Nov retest: refused twice; 'which division has the highest pending SAT' passed).
            and not (_RANKING_RE.search(question) and _grouped_by_place(low)
                     and ("gold_non_sat_ageing_snapshot" in low or "sat_stage is null" in low))
            # 'ELIGIBLE pending SAT' names one figure -- the Non-SAT card itself (1 Dec audit: 9 of 12 kept repairs
            # since 10 Nov were this card read as asked, e.g. 'eligible pending SAT meters by zone for Triveni';
            # the repair could not satisfy the rule and kept the SQL). Plain 'pending SAT' still needs the split.
            and not (_ELIGIBLE_PENDING_RE.search(f"{question} {asked_words or ''}")
                     and "gold_non_sat_ageing_snapshot" in low)
            and not ("sat_stage is null" in low and (
                "gold_non_sat_ageing_snapshot" in low
                # a ranking / breakdown / what-if splits the snapshot's own flags per row
                or ("is_sat_eligible" in low and re.search(r"\b(worst|best|which|most|if|wise|by)\b", question, re.I))))):
        problems.append("a count of meters without / pending SAT needs the total AND its split: installed_not_sat = "
                        "SUM(meter_count) FILTER (WHERE sat_stage IS NULL) from public.gold_mi_sat_invoice_snapshot, "
                        "eligible_pending_sat = the Non-SAT card's (SELECT SUM(meter_count) FROM "
                        "public.gold_non_sat_ageing_snapshot ...same place filter), not_yet_due = the difference")

    # Eligible pending (the Non-SAT card) is a SUBSET of installed-not-SAT: never added together. 10 Nov retest:
    # 'Which project is worst?' (pending SAT) UNION ALL'ed both and summed -> Agra 282,207 (= 185,835 + 96,372).
    if "gold_non_sat_ageing_snapshot" in low and "gold_mi_sat_invoice_snapshot" in low \
            and re.search(r"\bunion\s+all\b", low) and re.search(r"sat_stage\s+is\s+null", low) \
            and re.search(r"\bsum\s*\(\s*(?:\w+\.)?meter_count\s*\)[^;]*\bfrom\s*\(\s*select\b", low, re.S):
        problems.append("eligible pending SAT (gold_non_sat_ageing_snapshot) is part of installed-not-SAT "
                        "(gold_mi_sat_invoice_snapshot WHERE sat_stage IS NULL): never UNION / add the two -- give "
                        "installed_not_sat, eligible_pending and not_yet_due (= the difference) as separate columns per row")

    # % SAT vs eligible MI = ALL SAT / eligible MI. Live 27 Oct: 'eligible sat % in kashi' came back as
    # SAT(eligible) / eligible = 94.18% instead of the card's 95.33%.
    if (re.search(r"\beligible\b", question, re.I) and re.search(r"%|percent|pct|\brate\b|\bratio\b", question, re.I)
            and re.search(r"filter\s*\(\s*where\s+(?:sat_stage\s+is\s+not\s+null\s+and\s+is_sat_eligible|"
                          r"is_sat_eligible\s+and\s+sat_stage\s+is\s+not\s+null)\s*\)(?:\s*,\s*0\s*\))?\s*\*\s*100", low)):
        problems.append("% SAT vs eligible MI = ALL SAT meters (FILTER (WHERE sat_stage IS NOT NULL), eligible or not) "
                        "* 100 / eligible MI -- the dashboard formula; never SAT(eligible) / eligible MI")

    # Un-utilised stock: its own snapshot, and its stage words. Live 27 Oct: 'consumer stock ageing type wise' read
    # the non-SAT ageing table; '90+ days stock still in the warehouse in triveni' dropped the stage (25,705 not 11,597).
    if (re.search(r"\b(stock|unused|un-?utili[sz]ed)\b", question, re.I) and "gold_non_sat_ageing_snapshot" in low
            and not re.search(r"\bsat\b", question, re.I)):
        problems.append("stock ageing reads public.gold_inventory_unutilized_stock_snapshot (SUM(stock_count), age = "
                        "CURRENT_DATE - inventory_date) -- gold_non_sat_ageing_snapshot is installed meters waiting for SAT")
    user_words = asked or question
    stage = _STOCK_STAGE_RE.search(question) or _STOCK_STAGE_RE.search(user_words)
    if "gold_inventory_unutilized_stock_snapshot" in low and "current_stage" not in low and stage:
        problems.append(f"'{stage.group(0)}' is a stock stage: filter current_stage = '{_stock_stage(stage.group(0))}' "
                        "(stages: warehouse, agency, supervisor, technician)")
    # Live 27 Oct: 'stock ageing warehouse wise in kashi' kept only current_stage = 'warehouse' (5,260 90+ instead
    # of the card's every-stage figures) -- 'warehouse wise' is the holding warehouse, not the stage. The user's
    # own words decide: the rewrite once turned 'warehouse wise' into 'in each warehouse'.
    if ("gold_inventory_unutilized_stock_snapshot" in low and not _STOCK_STAGE_RE.search(user_words)
            and not re.search(r"\bstages?\b|\btechnicians?\b|\bsupervisors?\b|\bagenc", user_words, re.I)
            and re.search(r"\bcurrent_stage\s*(?:=|in\s*\()", low)):
        problems.append("the question names no stock stage: count every stage (no current_stage filter) -- "
                        "'warehouse wise' means GROUP BY warehouse, the warehouse holding the stock")

    # inventory_date is each meter's receipt date, not a balance date. Live 27 Oct: 'remaining stock project wise' kept
    # inventory_date = MAX(inventory_date) (12,930 instead of 110,310) and 'remaining stock as of june 2026' kept
    # inventory_date <= '2026-06-30' (today's unused meters received by June, not June's stock).
    if (re.search(r"\b(?:remaining|left|balance)\b", question, re.I)
            and re.search(r"\binventory_date\s*(?:=|<=?|between)", low) and "gold_inventory_unutilized_stock_snapshot" in low
            and not _AGEING_RE.search(user_words)):
        problems.append("remaining stock = public.gold_meter_inventory_event_day_agg: SUM(inventory_count) - "
                        "SUM(stock_consumed_count) WHERE period_start <= the as-of date -- the stock snapshot's "
                        "inventory_date is each meter's receipt date, not a balance date")

    # Installs are MI progress (gold_mi_installation_*), never the inventory table's installed_count. Live 27 Oct:
    # 'how many dtr installed in chunar division in june 2026' read the inventory table (12 instead of 74).
    if ("gold_meter_inventory_event_" in low and "gold_mi_installation_" not in low
            and re.search(r"\binstall", question, re.I)
            and not _SUPPLY_CARD_RE.search(question)
            and not re.search(r"\b(stock|suppl\w*|receiv\w*|inventory|utili[sz]\w*|pace|remaining|warehouse|sku)\b",
                              f"{question} {asked or ''}", re.I)):
        problems.append("meters installed = MI progress: public.gold_mi_installation_day_agg / _month_agg (SUM(meter_count), "
                        "has_meter_serial AND progress_category IS NOT NULL AND NOT is_replacement) -- not the inventory "
                        "table's installed_count")

    # One meter: the query must look that meter up. Live 27 Oct: 'is meter CA8081038 eligible for sat' read only the
    # cutoff table, and 'is meter HP9000628 invoiced' answered 'not invoiced' without reading an invoice date.
    for serial in set(_SERIAL_RE.findall(question)):
        if serial.lower() not in low:
            problems.append(f"the question is about meter {serial} but no query looks it up -- filter its serial "
                            f"(new_meter_serial_number / meter_serial_number = '{serial}') in the main query")
        elif re.search(r"\binvoic", question, re.I) and "invoice_date" not in low:
            problems.append(f"whether meter {serial} is invoiced = its SAT batch's lumpsum_invoice_date / "
                            "pmpm_invoice_date (sat_meter_mappings LEFT JOIN sat_milestones on project AND sat_number)")

    # 'stage wise' on the current-stage card = all six stages; the revenue-pending table alone
    # is only the last two (seen live: 'revenue not realized stage wise' showed 2 stages).
    # 'revenue not realized meters' (KPI 16) counts not-installed meters too -- seen live: project
    # wise came back from the installed-only table (Agra 333,049 instead of 385,966).
    if ((re.search(r"\bstages?[- ]?wise\b|\beach stage\b|\bby stage\b|\bcurrent stage\b|\bwhich stage\b", question, re.I)
         or (re.search(r"\brevenue (not|un)[- ]?reali[sz]ed\b|\brevenue pending meters\b", question, re.I)
             and not re.search(r"\b(sat done|sat pending|installed|ageing|aging|age|days)\b", question, re.I)))
            and "gold_meter_revenue_pending_stage_snapshot" in low
            and "gold_meter_installation_pending_stage_snapshot" not in low):
        problems.append("a stage-wise answer needs all six stages: UNION ALL gold_meter_installation_pending_stage_snapshot "
                        "(inventory, agency, supervisor, technician) with gold_meter_revenue_pending_stage_snapshot "
                        "(installation_done_sat_pending, sat_done_revenue_pending)")
    # Live 27 Oct: 'revenue not realized meters project wise' (no age words) read the revenue ageing table
    # (157,979) instead of the current-stage card's six stages (1,132,826).
    elif (re.search(r"\brevenue (not|un)[- ]?reali[sz]ed\b", question, re.I)
            and not re.search(r"\b(sat done|sat pending|installed|ageing|aging|age|aged|days|old|older|outstanding|band)\b",
                              question, re.I)
            and "gold_revenue_ageing_snapshot" in low
            and "gold_meter_installation_pending_stage_snapshot" not in low):
        problems.append("'revenue not realized meters' (no age asked) = the current-stage card: all six stages from "
                        "gold_meter_installation_pending_stage_snapshot UNION ALL gold_meter_revenue_pending_stage_snapshot "
                        "-- the revenue ageing table is only for ageing / days questions")

    # '<level> wise' / 'by <level>' = one row per value of that column. Seen live: 'each step of the
    # meter journey in agra zone wise' ran as one row for zone = 'agra' (the breakdown was dropped).
    for lvl in ("zone", "circle", "division", "sub_division", "discom", "project", "warehouse", "oem"):
        # 'sub division wise' is the sub_division breakdown, not a division-wise one.
        word = lvl.replace("_", "[ _-]?") if lvl != "division" else r"(?<!sub )(?<!sub-)(?<!sub_)division"
        if (re.search(rf"\b{word}s?[- ]?wise\b|\bby {word}s?\b|\b(each|every|per) {word}\b|\b{word}s? breakdown\b",
                      question, re.I)
                and (cols is None or lvl in cols)
                and not (mapping and lvl == "project" and re.search(r"\bgroup\s+by\b[^;]*\b(?:proj|cluster)", low))
                and not _grouped_by(low, lvl) and len(re.findall(rf"\b{lvl}\s*=", low)) < 2
                # rows of a pre-aggregated table listed per value (no aggregate needed)
                and not (re.search(rf"^\s*select\b[^;]*?\b{lvl}\b[^;]*?\bfrom\b", low)
                         and not re.search(r"\b(sum|count|avg|min|max)\s*\(", low))):
            problems.append(f"the question asks for a {lvl.replace('_', '-')}-wise breakdown but the SQL never groups by "
                            f"{lvl} -- one row per {lvl} (GROUP BY {lvl}, usually with ROLLUP for the Total)")

    # Journey 'levels' / 'stages' / 'steps' = all six stages + Total; seen live: 'journey avg time
    # across the levels' came back as Total Journey only.
    if ("gold_meter_journey_stage_agg" in low
            and re.search(r"\b(levels?|stages?|steps?|each stage|stage[- ]?wise|per stage|breakdown)\b", question, re.I)
            and not all(c in low for c in ("inventory_to_agency_days_sum", "agency_to_supervisor_days_sum",
                                           "supervisor_to_technician_days_sum", "technician_to_installation_days_sum",
                                           "installation_to_sat_days_sum", "sat_to_revenue_realized_days_sum"))):
        problems.append("the journey 'levels' / stages are all six: DI to Agency, Agency to Supervisor, Supervisor to "
                        "Technician, Technician to Installation (/ meter_count), Installation to SAT (/ sat_meter_count), "
                        "SAT to Revenue (/ revenue_realized_meter_count) plus Total Journey -- one row (or column) each")

    # Journey stages BY a dimension = one row per zone / category ..., stages as columns. Seen
    # live: 'each step ... agra zone wise' came back as 42 zone x stage rows (LATERAL unpivot)
    # and the written answer covered only the first zone.
    if ("gold_meter_journey_stage_agg" in low and re.search(r"\blateral\b|\(\s*values\b", low)
            and re.search(r"\b\w+[- ]?wise\b|\bby (zone|circle|division|category|project|discom|meter type)", question, re.I)
            and not re.search(r"\b(stage|level|step)s?[- ]?wise\b", question, re.I)):
        problems.append("journey stages BY a dimension: return ONE ROW per that dimension (ROLLUP Total) with "
                        "di_to_agency, agency_to_supervisor, supervisor_to_technician, technician_to_installation, "
                        "installation_to_sat, sat_to_revenue, total_journey as COLUMNS -- no LATERAL/VALUES unpivot")

    # Invoice % (lumpsum / PMPM) is of Total SAT, never of all installed meters -- seen live: the
    # same 'PMPM invoice percentage' came back as 87.82% (of SAT) and 79.56% (of all meters).
    if (re.search(r"has_(pmpm|lumpsum)_invoice", low) and re.search(r"percent|pct|%|\bshare\b|\brate\b|\bratio\b", question, re.I)
            and re.search(r"\*\s*100|100(\.0)?\s*\*", low) and "sat_stage is not null" not in low):
        problems.append("invoice % = invoiced meters / Total SAT meters x 100 -- the denominator is SUM(meter_count) "
                        "FILTER (WHERE sat_stage IS NOT NULL), never all installed meters")

    # Meter type: '1ph consumer meters' once ran as meter_type = 'LTCT-Consumer_meter' (0 rows).
    has_type = (cols is None or any("meter_type" in c for c in cols)) and not technical
    named_types = meter_types(question) if has_type else []
    for mt in named_types:
        if not any(s in low for s in _METER_TYPES[mt][1]):
            problems.append(f"the question asks about {mt.split('-')[0]} meters but the SQL never uses that type "
                            f"-- filter meter_type = '{mt}'")
    if named_types and not (len(named_types) > 1 or comparing):
        for mt, (_, spellings) in _METER_TYPES.items():
            if mt not in named_types and re.search(rf"=\s*'[^']*({'|'.join(map(re.escape, spellings))})", low):
                problems.append(f"the SQL filters meter type {mt} that the question does not ask for -- "
                                f"use meter_type = '{named_types[0]}'")

    # active_days is 1 per technician-day row: SUM(active_days) counts rows (Chunar, Sep 2026:
    # 270 'active days' in a 30-day month). Active days = distinct calendar days with an install.
    # The KPI 3 cube is the exception: its active_days is already a distinct day count per month row.
    if re.search(r"\bsum\s*\(\s*(?:\w+\.)?active_days\s*\)", low) and _TREND_CUBE not in low:
        problems.append("SUM(active_days) counts technician rows, not days -- active days = COUNT(DISTINCT period_start) "
                        "on the *_day_agg table (calendar days with an install); technician-days = "
                        "SUM(technician_day_count)")

    # KPI 2 vs KPI 3: the cards count technician-days differently (Jan 2026: 5.56 vs 5.80), so the table follows the
    # question's words. Live 26 Oct: 'productivity circle wise in Kashi' was answered from the KPI 3 cube (3.23 vs 2.91).
    if _TREND_CUBE in low and not _KPI3_RE.search(question):
        problems.append("the question does not name the Monthly Productivity trend card, so MI productivity reads "
                        "gold_mi_technician_productivity_day_agg / _month_agg (the MI-Productivity per team card) -- "
                        "not gold_mi_productivity_trend_month_agg")
    elif _KPI3_CARD_RE.search(question) and "gold_mi_technician_productivity" in low and _TREND_CUBE not in low:
        problems.append("the question names the Monthly Productivity trend card (KPI 3): read "
                        "gold_mi_productivity_trend_month_agg (its own technician-day count), not the technician table")

    # Stock has no zone / circle / division (a meter gets its place when installed): a stock
    # balance filtered to one zone is always 0 ('stock left in Prayagraj II' -> '0 meters').
    if any(_stock_filtered_by_place(t) for t in sql_texts if t):
        problems.append("remaining stock has no circle / division (stock is held per warehouse, counted in its zone), so "
                        "a circle/division filter always gives 0 -- filter the ZONE (or project) for the stock "
                        "(extra query), and keep the circle/division filter only for supplied / installed")

    # The supply utilization / MI pace vs stock cards show supplies, installed, rate and stock together. Live 26 Oct:
    # 'supply utilization rate for OEM AEW' came back as 97.84% alone.
    if (_SUPPLY_CARD_RE.search(question) and "gold_meter_inventory_event_" in low
            and not any(re.search(ask, question.lower()) for _, ask, _ in _TIME_BREAKDOWNS)
            and not re.search(r"\btrend\b", question, re.I)
            and not (re.search(r"\bsum\s*\(\s*inventory_count\s*\)\s+as\b", low)
                     and re.search(r"\bsum\s*\(\s*installed_count\s*\)\s+as\b", low)
                     and "stock_consumed_count" in low)):
        problems.append("a supply utilization / MI pace vs stock answer gives the card's four figures as columns: "
                        "SUM(inventory_count) AS total_supplies, SUM(installed_count) AS total_installed, the "
                        "utilization %, and SUM(inventory_count) - SUM(stock_consumed_count) AS remaining_stock")

    # 'Agra HW' is the warehouse Agra_HW, not the Agra project. Live 26 Oct: 'stock ageing for Agra HW' was answered for
    # project = 'agra' (49,307 instead of 37,139).
    if _WAREHOUSE_RE.search(question) and (cols is None or "warehouse" in cols) and "warehouse" not in low:
        problems.append("the question names a warehouse (a name ending HW / ZW / SWH / Warehouse) -- filter "
                        "LOWER(warehouse) = 'agra_hw' (etc.), not the project")
    # A warehouse's run-out date needs that warehouse's own pace. 3 Dec: 'At the current installation pace, when
    # will the warehouse with the lowest stock run out?' divided GHAZIPUR_SWH's 688 meters by the all-projects
    # install pace (2,856 a day) and answered 'already run out'.
    if (_RUN_OUT_RE.search(question) and _WAREHOUSE_ASK_RE.search(question) and "warehouse" in low
            and (_INSTALL_TABLE_RE.search(low) or "stock_consumed_count" not in low)):
        problems.append("a warehouse's days left / run-out date divides ITS stock by ITS OWN pace: per warehouse, "
                        "average daily SUM(stock_consumed_count) from public.gold_meter_inventory_event_day_agg "
                        "(follow the warehouse-wise days-of-stock example) -- never the all-projects install pace "
                        "from gold_mi_installation_day_agg")

    # revenue_receivables has no discom column: a discom is its projects. Live 26 Oct: 'within timeline for PUVVNL'
    # summed all three projects (Agra is DVVNL).
    if "revenue_receivables" in low:
        for discom, projects in _DISCOM_PROJECTS.items():
            if f" {discom} " in _words(question) and not all(re.search(rf"'{p}'", low) for p in projects):
                problems.append(f"{discom.upper()} = project(s) {', '.join(projects)} -- revenue_receivables has no "
                                f"discom column, so filter LOWER(project) IN ({', '.join(repr(p) for p in projects)})")

    problems += _invented_constants(question, sql_texts)
    # The user's own wording too: the resolved question can lose the 'if' ('count after increasing ... by 15%').
    problems += _backlog_scenario_in_sql(question, sql_texts) or (
        _backlog_scenario_in_sql(asked, sql_texts) if asked else [])
    problems += _om_problems(question, low, asked)
    problems += _revenue_journey_problems(question, low, sql_texts, asked)
    problems += _mapping_problems(question, sql_texts)
    problems += _technical_problems(question, sql_texts, asked)
    problems += _card_problems_nov10(question, sql_texts, asked)
    problems += _meter_reading_problems(question, sql_texts)
    # A ROLLUP / GROUPING SETS total row has NULL in the grouped column: an 'Unmapped' label that does not test
    # GROUPING() first turns the total into an area and it is added again. Live 10 Nov: 'kal kitne meter lage the,
    # category ke hisaab se?' said 1,208 (Unmapped 604 + CONSUMER 604) for 604; Agra escalations 33,222 for 16,611.
    for s in sql_texts:
        sl = (s or "").lower()
        if re.search(r"\brollup\b|\bgrouping\s+sets\b|\bcube\b", sl):
            for col in set(re.findall(r"case\s+when\s+(?:\w+\.)?(\w+)\s+is\s+null(?:(?!\bend\b).)*?'unmapped'", sl, re.S)):
                if not re.search(rf"case\s+when\s+grouping\s*\(\s*(?:\w+\.)?{col}\s*\)\s*=\s*1\s+then\s+'total'", sl):
                    problems.append(f"the ROLLUP total row has {col} = NULL: label it first -- CASE WHEN GROUPING({col}) = 1 "
                                    f"THEN 'Total' WHEN {col} IS NULL OR {col} = '' THEN 'Unmapped' ELSE ... END, or the "
                                    "total is shown as 'Unmapped' and counted twice")
    # (A top-N LIMIT eaten by a Total-first ROLLUP row is fixed by code: planner._total_first_limit.)
    # Last year's rows shifted twice: 19 Nov, 'add last year for comparison' moved the 2025 months forward a year in
    # the CTE (period_start + INTERVAL '1 year' AS month) AND joined ON p.month = c.month + INTERVAL '1 year' -- no
    # row matched, COALESCE gave 0 and the answer said '0 meters installed in the same period last year'.
    for s in sql_texts:
        sl = (s or "").lower()
        for sign, alias in re.findall(r"([+-])\s*interval\s*'1 year'\s*\)?\s*(?:::\s*date\s*)?as\s+(\w+)", sl):
            esc = re.escape(sign)
            if re.search(rf"\bon\b[^;]*?\b\w+\.{alias}\s*=\s*\(?\s*\w+\.\w+\s*{esc}\s*interval\s*'1 year'", sl) or \
                    re.search(rf"\bon\b[^;]*?\(?\s*\w+\.\w+\s*{esc}\s*interval\s*'1 year'\s*\)?(?:::date)?\s*=\s*\w+\.{alias}\b", sl):
                problems.append(f"last year's rows are shifted by a year twice ('{alias}' already adds the year, and the "
                                "JOIN adds it again), so no row matches and every last-year value becomes 0: join ON "
                                f"p.{alias} = c.<month> (shift once)")
                break
        else:
            continue
        break
    # 'Meters with low PF for 3+ months' is a per-METER condition. 19 Nov: 'which Varanasi zone is worst' grouped by
    # zone with HAVING COUNT(DISTINCT data_date) >= 3 -- that tests the zone (always true), not each meter.
    for s in sql_texts:
        sl = (s or "").lower()
        m = re.search(r"\bgroup\s+by\s+([^()]{1,120}?)\s+having\s+count\s*\(\s*distinct\s+(?:\w+\.)?(?:data_date|month_date)\s*\)", sl)
        if m and "meter_no" in sl and "meter_no" not in m.group(1) \
                and re.search(r"\b(?:zone|circle|division|project|cluster|discom\w*|category|severity)\b", m.group(1)) \
                and not re.search(r"\b(?:month_date|data_date)\b", m.group(1)):
            problems.append("'for N+ months' is per meter: count months per meter first -- (SELECT meter_no, zone FROM ... "
                            "GROUP BY meter_no, zone HAVING COUNT(DISTINCT data_date) >= N) -- then count those meters "
                            "by zone; a HAVING on the zone groups tests the zone, not the meter")
            break
    # dt_loading holds one row per DT x loading band: counting rows (COUNT_IF / COUNT(*)) counts bands, not DTs.
    # Live 10 Nov: 'DTs that peaked above rating per project' said Kashi 648 for 85.
    for s in sql_texts:
        sl = (s or "").lower()
        if re.search(r"\bhes_gold\.dt_loading\b(?!_)", sl) and re.search(r"count_if\s*\(\s*peak_block_band|count\s*\(\s*\*\s*\)", sl) \
                and "count(distinct meter_no)" not in re.sub(r"\s+", "", sl).replace("count(distinctmeter_no)", "count(distinct meter_no)"):
            problems.append("dt_loading has one row per DT x loading band: count DTs with COUNT(DISTINCT meter_no) "
                            "(FILTER (WHERE peak_block_band IN ('100-120%', '>120%'))), never COUNT_IF / COUNT(*) of rows")
    # Every figure comes from the data. Live 6 Nov: 'Predict the average VDI for September 2026' ran
    # SELECT DATE '2026-09-01', 0 AS eligible_meters, NULL AS avg_vdi_pct ... -- no table at all.
    if sql_texts and not any(re.search(r"\b(?:from|join)\s+(?!\(|unnest\b)\"?[a-z_]", (s or ""), re.I) for s in sql_texts):
        problems.append("the SQL reads no table -- every figure must come from the data (for a forecast, query the "
                        "month-wise series and project from the complete months); never SELECT made-up values")

    # A meter-type exclusion nobody asked for. Live 26 Oct: 'invoice funnel zone wise in Triveni' added
    # meter_type <> 'OTHER-Consumer_meter' AND meter_type IS NOT NULL and lost 44 meters.
    # (On the productivity cubes meter_type IS NOT NULL picks the roll-up level, not an exclusion.)
    if (_DROPPED_TYPE_RE.search(low) and "productivity" not in low
            and not re.search(r"\b(other|unknown|unmapped|blank|null|excluding|exclude|without|except)\b", question, re.I)):
        problems.append("the SQL drops meter types the question never excluded (OTHER-Consumer_meter / NULL meter_type) -- "
                        "remove that filter; every meter counts")

    # A place ranking that labels blank places 'Unmapped' ranks that bucket with the real places. 26 Nov: 'Which 5
    # divisions in Agra have the lowest SAT %' listed UNMAPPED (0%) first. (MDM tables have their own check.)
    col = unmapped_ranking_column(question, low, technical)
    if col:
        problems.append(f"a {col.replace('_', ' ')} ranking ranks real places only: add WHERE NULLIF(TRIM({col}), '') "
                        f"IS NOT NULL (an 'Unmapped' bucket is not a {col.replace('_', ' ')})")

    # 'Revenue not realized ageing' is the SAT-done-PMPM-uncollected snapshot. Live 26 Oct: 'revenue not realized
    # ageing project wise' read the current-stage table (1,019,165 instead of 157,979).
    if _REVENUE_AGEING_RE.search(question) and "gold_revenue_ageing_snapshot" not in low:
        problems.append("revenue not realized ageing reads public.gold_revenue_ageing_snapshot (SUM(outstanding_count), "
                        "age from sat_date) -- not the current-stage tables")

    # Time breakdown asked but dropped: 'productivity weekly in august' once came back as one
    # monthly figure. An average ('daily average', 'avg monthly') is not a breakdown.
    ql = question.lower()
    # (A daily-rate what-if keeps this demand on purpose: stats._clearance_lines needs the dated daily series.)
    for unit, ask, bucket in _TIME_BREAKDOWNS:
        if (re.search(ask, ql) and not re.search(rf"\b(?:avg|average|mean)\s+{unit}|\b{unit}\s+{_NOT_BREAKDOWN}", ql)
                and not _time_grouped(low, bucket)
                and not (technical and re.search(r"\bmeter_no\s*=", low))):   # one meter's rows on a per-day HES table
            problems.append(f"the question asks for a {unit} breakdown but the SQL does not GROUP BY {_PER[unit]} -- "
                            f"return one row per {_PER[unit]} (plus the Total row)")

    # A range selects every stage inside it: 'SAT 1 to SAT 4' -> sat_stage BETWEEN 1 AND 4 (1 Dec audit: flagged
    # SAT-1 and SAT-4 as never selected; the repair kept the same SQL).
    sat_ranges = [(int(a), int(b)) for a, b in
                  re.findall(r"\bsat_stage\s+between\s+(\d{1,2})\s+and\s+(\d{1,2})\b", low)]
    for stage in re.findall(r"\bsat[\s-]?(\d{1,2})\b", question.lower()):
        if comparing and _grouped_by(low, "sat_stage"):
            continue  # 'why is SAT-13 lower than other batches': every stage is a row
        if any(a <= int(stage) <= b for a, b in sat_ranges):
            continue
        if not re.search(rf"(sat_stage\s*(=|in)\s*\(?\s*[^)]*\b{stage}\b|'sat-{stage}'|sat_stage\s*>=?\s*\d)", low):
            problems.append(f"the question is about SAT-{stage} but the SQL never selects sat_stage {stage}")

    has_dates = cols is None or any(_DATE_COLUMN_RE.search(c) for c in cols)
    for year in set(re.findall(r"\b(20\d\d)\b", question)) if has_dates else ():
        if year not in sql:
            problems.append(f"the question names the year {year} but the SQL has no {year} date")

    # 'top 10 percentile / percent / %' is a share cut, not 10 rows (30 Nov: the LIMIT 10 demand sent back the
    # repair that had dropped the Unmapped circle, and the answer fell back to the first SQL).
    top = re.search(r"\b(?:top|best|worst|first|bottom|lowest|highest|oldest|newest|latest)\s+"
                    r"(\d{1,3}|three|five|ten|fifteen|twenty)\b(?!\s*(?:%|percent|per\s+cent|percentile|pct)\b|\s*%)",
                    question.lower())
    # 'first 12 hours (midnight to noon)' is a time window, not 12 rows (25 Nov audit) -- after 'first' only:
    # 'top 5 days' still asks for 5 items.
    if top and top.group(0).startswith("first") \
            and re.match(r"\s+(?:hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?)\b", question.lower()[top.end():]):
        top = None
    if top:
        n = _NUM_WORDS.get(top.group(1)) or int(top.group(1))
        # A ROLLUP Total sorted first takes a slot: LIMIT n + 1 = Total + the n asked for (planner._total_first_limit).
        total_first = bool(re.search(r"\border\s+by\s+grouping\s*\([^)]*\)\s+desc\b", low)
                           and re.search(r"\b(?:rollup|grouping\s+sets|cube)\b", low))
        if not re.search(rf"(limit\s+{n}\b|<=\s*{n}\b|<\s*{n + 1}\b)", low) \
                and not (total_first and re.search(rf"\blimit\s+{n + 1}\b", low)):
            problems.append(f"the question asks for {n} items but the SQL has no LIMIT {n}")

    # 'Last month' is the previous calendar month. Live 27 Oct: 'which technician closed the most complaints in agra
    # last month' ran for 1-31 October (the current month) while the answer said September.
    if re.search(r"\blast month\b|\bprevious month\b|\bpichhle mahine\b", question, re.I):
        import datetime as _dt
        this_month = _ist_today().replace(day=1).isoformat()
        prev_month = (_ist_today().replace(day=1) - _dt.timedelta(days=1)).strftime("%Y-%m")
        pinned = re.findall(r"'(\d{4}-\d{2})-\d{2}'", low)
        # HES tables keep their own 'last month' (never counted back from today): the technical cards, the DT load
        # profile (the data month before the default month) and the mapping audit (the audit month before the
        # latest -- _mapping_problems). 30 Nov audit: June / July pins on dt_load_profile and mapping_audit_summary
        # were sent back for October here, and the answers said 'no data for last month'.
        hes = any(re.search(rf"\bhes_gold\.{t}\b", low) for t in (*_TECHNICAL_TABLES, *_OWN_MONTH_HES_TABLES)) \
            or "hes_silver." in low
        # 'this month vs last month' asks for both months: the current month's first day is then expected, as long
        # as the previous month is pinned too (30 Nov audit: Oct + Nov pins on 'installations this month vs last
        # month' were sent back). Only-current or current + another month still fires below.
        this_vs_last = bool(re.search(r"\bthis month\b|\bcurrent month\b|\bis mahine\b",
                                      f"{question} {asked_words or ''}", re.I)) and f"'{prev_month}-" in low
        if f"'{this_month}'" in low and "interval '1 month'" not in low and not this_vs_last:
            problems.append(f"'last month' is the previous calendar month -- {this_month} is the current month's first "
                            "day; use period_start >= (date_trunc('month', CURRENT_DATE) - INTERVAL '1 month')::date "
                            "AND period_start < date_trunc('month', CURRENT_DATE)::date")
        elif pinned and prev_month not in pinned and "interval '1 month'" not in low and not hes:
            # 12 Nov: 'If Triveni had installed at Kashi's average daily rate last month ...' pinned September
            # ('2026-09-01'..'2026-09-30') in November -- the answer then called September 'last month'.
            problems.append(f"'last month' is {prev_month} (the previous calendar month), but the SQL pins other months "
                            f"({', '.join(sorted(set(pinned)))}); use period_start >= (date_trunc('month', CURRENT_DATE) "
                            "- INTERVAL '1 month')::date AND period_start < date_trunc('month', CURRENT_DATE)::date")

    # Leak: a specific calendar date in the SQL when the question names no period at all
    # (no year / month / date / 'yesterday' / 'last N days' ...) -- 'No date = all time'.
    from gmr_agents.resolvers.query_encoder import encode

    asked = encode(question)
    # Technical-card tables: no period = the dashboard's default month (pinned by _technical_problems), never
    # all time. Live 6 Nov: this check called the default month's DATE '2026-06-01' bound a leak and the
    # repairs ended in SQL Athena could not run.
    technical = any(re.search(rf"\bhes_gold\.{t}\b", low) for t in _TECHNICAL_TABLES) \
        or bool(re.search(r"\bhes_silver\.(?:block_usage|daily_usage|power_outage|meter_events|billing)\b"
                          r"|\bhes_gold\.dim_meter(?:_replaced)?\b", low))
    # 'since Diwali', 'latest week', 'weekly report' name a period the encoder misses (1 Dec audit: the repair
    # dropped the Diwali date and answered all time).
    from gmr_agents.resolvers import festivals
    said = f"{question} {asked_words or ''}"
    fest = list(dict.fromkeys((w.title(), d) for w, d in festivals.resolve(said)))   # question + asked: once each
    named_extra = bool(_NAMED_PERIOD_EXTRA.search(said)) or bool(fest)
    # The festival's own date (the model guessed Diwali 2025 = 20 Oct 2025 for 'since Diwali' in Nov 2026).
    # A window around it ('Diwali week' = 5-11 Nov) is fine: only pins all far from every festival date fire.
    pins = set(re.findall(r"'(\d{4}-\d{2}-\d{2})'", low))
    if fest and pins and not any(_near(p, d, 10) for p in pins for _, d in fest):
        problems.append("; ".join(f"{w} is {d.isoformat()}" for w, d in fest)
                        + f" -- the SQL pins {', '.join(sorted(pins))} instead; use that date")
    if not technical and not named_extra \
            and not any(asked.get(k) for k in ("years", "months", "dates", "relative_period", "as_of")):
        dated = re.findall(r"(?:period_start|date|_at|_date|day|_month)\w*\s*(?:=|>=|<=|>|<|between)\s*(?:date\s*)?'(\d{4}-\d{2}-\d{2})'", low)
        # A change question ('what is driving the increase in open tickets') compares periods: two or more pinned
        # dates are the comparison, not a leak (30 Nov audit: Oct vs Nov FILTER columns were sent back, the repair
        # either kept them or dropped the trend). Two periods must be shown by the SQL itself (_two_periods): one
        # window's two bounds, one pinned date or dates on unrelated columns still fire.
        if dated and _CHANGE_WORDING.search(f"{question} {asked_words or ''}") and _two_periods(low):
            dated = []
        if dated:
            problems.append(f"the SQL filters on the date {dated[0]} but the question names no period -- "
                            "no date means all time; remove that date filter")
        problems += _install_window_problems(f"{question} {asked_words or ''}", low)
    problems += _fanout_problems(sql)
    # Two or more projects named, one IN (...) filter, no per-project rows: their figures come back added together.
    # 11 Nov retest: 'Now show their pending SAT counts' (Kashi, Triveni) -> one combined row, read back as
    # 'Kashi 340,756, Triveni 166,871' (true 75,066 / 91,805).
    named_projects = _named(question, _PROJECTS)
    if 1 < len(named_projects) < len(_PROJECTS) and re.search(r"\bproject\)?\s+in\s*\(", low) \
            and not _grouped_by(low, "project") and not re.search(r"\bfilter\s*\(\s*where[^)]*\bproject\b", low) \
            and not re.search(r"\b(?:combined|together|total of|sum of|altogether|overall)\b", question, re.I):
        problems.append(f"the question names {len(named_projects)} projects ({', '.join(sorted(named_projects))}): "
                        "give one row per project (GROUP BY project, or one FILTER column per project), never one "
                        "combined figure")
    problems += _varanasi_problems(asked_words or question, low)
    problems += _null_band_sum_problems(low)
    problems += _one_day_count_problems(low)
    problems += [p for p in _athena_slip_problems(sql_texts)
                 if not any(q.startswith(p.split(" (")[0]) for q in problems)]   # card checks may have said it already
    problems += _rollup_coalesce_problems(sql_texts)
    problems += _dead_filter_problems(sql_texts)
    problems += _defect_rate_base_problems(f"{question} {asked_words or ''}", low)
    problems += _bare_count_problems(f"{asked_words or ''} {question}", sql)
    problems += _week_window_problems(f"{asked_words or ''} {question}", low)
    problems += _last_n_months_problems(f"{asked_words or ''} {question}", low)
    problems += _snapshot_history_problems(low)
    problems += _non_sat_label_problems(low)
    problems += _receivables_month_problems(low)
    problems += _entity_grain_problems(asked.get("breakdown_by") or [], low, cols)
    problems += _all_projects_problems(asked_words or "", low)
    problems += _placeless_table_problems(question, asked_words or "", low)
    if re.search(r"\brollup\s*\(", low) and re.search(r"\bsum\s*\(\s*sum\s*\([^)]*\)\s*\)\s*over\s*\(\s*\)", low):
        # 18 Nov: 'in detail' -> share_pct = SUM(x) * 100 / SUM(SUM(x)) OVER () with GROUP BY ROLLUP: the window adds
        # the Total and subtotal rows too, so every share came out a fraction of the truth ('33.33%' for the Total).
        problems.append("a share computed with SUM(SUM(x)) OVER () over a GROUP BY ROLLUP also adds the Total / "
                        "subtotal rows, so every share is wrong -- drop the share column (shares are computed "
                        "afterwards from the Total row)")
    return problems


# Whole-programme headline rows with no place column: any place named makes their figures wrong for it.
_NO_PLACE_TABLES = ("gold_dashboard_stats_snapshot",)


def _placeless_table_problems(question: str, asked: str, low: str) -> list[str]:
    """4 Dec live: 'Show me everything about Agra' read gold_dashboard_stats_snapshot (all projects: 4,410,624
    installs) beside three Agra-filtered queries and showed it as Agra's (Agra = 1,680,351). The other queries'
    Agra filter let the place check pass."""
    used = [t for t in _NO_PLACE_TABLES if t in low]
    if not used:
        return []
    named = _named(question, _PROJECTS) | (_named(asked, _PROJECTS) if asked else set())
    if not named or len(named) == len(_PROJECTS):
        return []
    return [f"{used[0]} is the whole programme's headline row (no project column), so its figures are NOT "
            f"{', '.join(sorted(n.title() for n in named))}'s -- read the per-project tables filtered to it instead "
            "(installations: gold_mi_installation_day_agg; SAT: gold_mi_sat_invoice_snapshot; stock: "
            "gold_inventory_unutilized_stock_snapshot)"]


# One row per meter / DT / feeder / consumer. 18 Nov: 'give me meter wise breakdown' (resolved '... meter-wise')
# came back GROUP BY ROLLUP (project) -- the geo-level loop above has no entity grains, so it passed.
_ENTITY_COLS = {"meter": ("meter_serial_number", "meter_no", "meter_serial"),
                "dt": ("dtr_code", "dtr_name", "dt_code", "dtr"),
                "feeder": ("feeder_code", "feeder_name", "feeder"),
                "consumer": ("consumer_number", "consumer_id", "consumer_no", "meter_no")}


def _entity_grain_problems(levels: list[str], low: str, cols: set[str] | None) -> list[str]:
    problems = []
    # (feeder is left to the existing checks: the encoder's feeder level also fires on 'zone wise feeder installation'
    # and 'SAIFI by feeder category')
    for lvl in ("meter", "dt", "consumer"):
        if lvl not in levels:
            continue
        have = [c for c in _ENTITY_COLS[lvl] if cols is None or c in cols]
        name = {"dt": "DT", "meter": "meter", "feeder": "feeder", "consumer": "consumer"}[lvl]
        if not have:
            # 'by DT' / 'by consumer' on a WFM table usually means the meter category (CONSUMER / DT / FEEDER),
            # handled by the category checks; only a per-meter ask needs a per-meter table.
            if lvl == "meter" and cols is not None:
                problems.append("the question asks meter-wise (one row per meter) but these tables have no meter "
                                "column -- use the topic's per-meter table (meter_serial_number / meter_no), or if none "
                                "exists give the finest level the data has and say per-meter detail is not available")
            continue
        if any(_grouped_by(low, c) for c in have):
            continue
        # a per-entity table listed row by row (no GROUP BY at all) already is one row per entity
        if not re.search(r"\bgroup\s+by\b", low) and any(re.search(rf"\b{c}\b", low) for c in have):
            continue
        problems.append(f"the question asks for a {name}-wise breakdown but the SQL never lists or groups by "
                        f"{have[0]} -- return one row per {name} ({have[0]}, its figures, ORDER BY the main measure "
                        f"DESC LIMIT 50) and the overall total (number of {name}s and the summed measure) as an "
                        "extra query")
    return problems


_ALL_PROJECTS_RE = re.compile(r"\b(?:all (?:the )?(?:three |3 )?(?:projects|clusters)|every (?:project|cluster)|"
                              r"(?:project|cluster)[- ]?wise|overall)\b", re.I)


def _all_projects_problems(asked: str, low: str) -> list[str]:
    """'all clusters' / 'all projects' in the user's own words: no single-project filter. 18 Nov: 'also give me
    total complaints for all clusters' after a Kashi turn ran WHERE LOWER(project) = 'kashi'."""
    if not asked or not _ALL_PROJECTS_RE.search(asked) or _named(asked, _PROJECTS):
        return []
    one = re.findall(r"\b(?:project|cluster)\s*\)?\s*=\s*'(agra|kashi|triveni)'", low)
    if one and len(set(one)) == 1:
        return [f"the user asked for all projects (clusters = projects: Agra, Kashi, Triveni) but the SQL keeps only "
                f"{one[0].title()} -- remove that project filter and give one row per project with a Total "
                "(GROUP BY ROLLUP (project))"]
    return []


# A plain count with no breakdown asked ('Low PF flagged count', 'how many theft suspect meters') must come back as
# its total. 11 Nov retest: 'Low PF flagged count' was grouped by data month x zone x category with no total row
# and the answer read one row's figure as the count ('51 meters'; the card says 711,642).
_BARE_COUNT_RE = re.compile(r"\b(?:count|how many|total|number of|kitne|kitni|कितने)\b", re.I)
_BREAKDOWN_WORDS_RE = re.compile(
    r"\b(?:wise|by|each|per|split|break\w*|which|top|bottom|compare\w*|vs|versus|where|areas?|list|show|trend\w*|"
    r"highest|lowest|most|least|rank\w*|across|among|between|distribution|band\w*|bucket\w*|severity|categor\w*|"
    r"types?|daily|weekly|monthly|month|day|week|year|hisaab|alag)\b|-wise", re.I)


def _bare_count_problems(words: str, sql: str) -> list[str]:
    if not _BARE_COUNT_RE.search(words) or _BREAKDOWN_WORDS_RE.search(words):
        return []
    try:
        import sqlglot
        from sqlglot import exp
        tree = sqlglot.parse_one(sql, read="postgres") if ";" not in sql.strip().rstrip(";") else None
    except Exception:
        return []
    if not isinstance(tree, exp.Select):
        return []
    group = tree.args.get("group")
    if group is None or tree.args.get("limit") is not None:
        return []
    if "rollup" in group.sql().lower() or "cube" in group.sql().lower() or "grouping sets" in group.sql().lower():
        return []
    keys = [e for e in group.expressions if not (isinstance(e, exp.Column) and
                                                  e.name.lower() in ("data_date", "data_month", "month_date"))]
    if len(keys) >= 2:
        return ["the question asks for one count, no breakdown: return the TOTAL (one row, no GROUP BY) -- or keep "
                "the breakdown with GROUP BY ROLLUP so a Total row comes first; never only per-group rows"]
    return []


# Installed-meter counts with no period are all time (rule 'No date = all time'). 11 Nov retest: 'Kashi mein
# installed meters batao' ran CURRENT_DATE - 7 .. - 1 (5,539 vs 1,383,993) and 'Give me the Kashi installation
# figures' listed the last 30 days (ORDER BY period_start DESC LIMIT 30) and called their sum 'all time'.
_INSTALL_TABLE_RE = re.compile(r"\bpublic\.gold_mi_installation_(?:day|month)_agg\b")
_TREND_WORDS_RE = re.compile(r"\b(?:trend\w*|daily|weekly|monthly|day[- ]?wise|week[- ]?wise|month[- ]?wise|per (?:day|week|month)|"
                             r"each (?:day|week|month)|over time|pace|productiv\w*|dashboard|card|recent|latest|peak|"
                             r"declin\w*|growth|slow\w*|rate|past|curve|dip\w*|sag\w*|why|journey|time|days?|weeks?|"
                             r"months?|years?|today|compare\w*|vs|versus|"
                             # multi-KPI summaries mix all-time totals with a recent-activity figure (11 Nov: 'how is
                             # Triveni doing overall?')
                             r"overall|doing|health|summary|summari\w*|brief|scorecard|risk\w*|severity)\b", re.I)


# Pattern / change / forecast / anomaly questions read installs over time, not one all-time sum (1 Dec audit:
# 'weekday or seasonal pattern', 'increase in pending installations', 'forecast installations', 'when KPI
# anomalies started' -- 6 repairs, each a false alarm).
_INSTALL_OVER_TIME_RE = re.compile(r"\b(?:pattern\w*|season\w*|weekdays?|weekends?|forecast\w*|predict\w*|"
                                   r"project(?:ed|ions?)|anomal\w*|peak\w*|spikes?|when)\b", re.I)


def _install_window_problems(words: str, low: str) -> list[str]:
    if not _INSTALL_TABLE_RE.search(low) or _TREND_WORDS_RE.search(words) or _CHANGE_WORDING.search(words) \
            or _INSTALL_OVER_TIME_RE.search(words):
        return []
    if re.search(r"\bperiod_start\s*(?:>=|>|between|=)\s*\(?\s*current_date\b", low) \
            or re.search(r"\border\s+by\s+period_start\s+desc\b[^;]*\blimit\s+\d+", low):
        return ["the question names no period: installed meters with no date = ALL TIME -- one SUM over every "
                "period_start (no CURRENT_DATE bound, no recent-days LIMIT); say 'all time'"]
    return []


def _fanout_problems(sql: str) -> list[str]:
    """A SUM over a JOIN of a gold aggregate table with another table / grouped subquery repeats each row once per
    match. 11 Nov retest: installs JOIN the SAT snapshot on place -> '703.75 million installed, 3.51 billion SAT';
    the Non-SAT snapshot JOIN a (project, category) complaints subquery -> '76,978,299 open complaints'."""
    try:
        import sqlglot
        from sqlglot import exp
        trees = sqlglot.parse(sql, read="postgres")
    except Exception:
        return []
    for tree in trees:
        if tree is None:
            continue
        for sel in tree.find_all(exp.Select):
            srcs = [sel.args.get("from") or sel.args.get("from_")] + list(sel.args.get("joins") or [])
            srcs = [s.this for s in srcs if s is not None]
            gold = [s for s in srcs if isinstance(s, exp.Table)
                    and re.match(r"(?:gold_|lpf2_|power_factor|theft|outage|total_anomal)", s.name.lower())
                    and not s.name.lower().startswith("dim_")]
            if not gold or len(srcs) < 2:
                continue
            aliases = {}
            for s in srcs:
                if isinstance(s, (exp.Table, exp.Subquery)):
                    aliases[(s.alias_or_name or "").lower()] = s
            summed: set[str] = set()
            for agg in sel.find_all(exp.Sum, exp.Count, exp.Avg):
                if agg.parent_select is not sel:
                    continue
                for col in agg.find_all(exp.Column):
                    if col.table:
                        summed.add(col.table.lower())
            data_srcs = {a for a in summed if a in aliases}
            if len(data_srcs) >= 2 or any(isinstance(aliases[a], exp.Subquery) for a in data_srcs):
                names = ", ".join(sorted(t.name for t in gold))
                return [f"the SQL aggregates across a JOIN of {names} with another table / subquery: each row repeats "
                        "once per match, so the sums are multiplied. Aggregate EACH table on its own first (one "
                        "subquery per table, GROUP BY the same key), then join the per-key totals 1:1 -- or use "
                        "scalar subqueries / UNION ALL"]
        # Two ROW-LEVEL subqueries over gold tables joined on a place and summed: every row of one side meets every
        # row of the other. 1 Dec audit: 'SAT pending meters project-wise' FULL OUTER JOINed the MI-vs-SAT and Non-SAT
        # snapshots row by row on project -> 307,407,050 installed not SAT and a negative not-yet-due.
        problem = _rowlevel_subquery_fanout(tree, exp)
        if problem:
            return [problem]
    return []


def _rowlevel_gold_table(sub) -> str | None:
    """The gold table a subquery reads row by row (no GROUP BY, no aggregate, no DISTINCT), else None."""
    from sqlglot import exp
    inner = sub.this
    if not isinstance(inner, exp.Select) or inner.args.get("group") or inner.args.get("distinct") \
            or inner.args.get("joins") or any(a.parent_select is inner for a in inner.find_all(exp.AggFunc)):
        return None
    src = (inner.args.get("from") or inner.args.get("from_"))
    src = src.this if src is not None else None
    if isinstance(src, exp.Table) and re.match(r"gold_", src.name.lower()):
        return src.name
    return None


def _rowlevel_subquery_fanout(tree, exp) -> str | None:
    for sel in tree.find_all(exp.Select):
        joins = list(sel.args.get("joins") or [])
        if not joins:
            continue
        srcs = [sel.args.get("from") or sel.args.get("from_")] + joins
        srcs = [s.this for s in srcs if s is not None]
        rows = {(s.alias_or_name or "").lower(): t for s in srcs if isinstance(s, exp.Subquery)
                for t in [_rowlevel_gold_table(s)] if t}
        if len(rows) < 2:
            continue
        # a meter-level key joins 1:1 -- only place / category keys repeat rows
        if any(re.search(r"\bmeter_(?:no|serial\w*)\b", j.sql().lower()) for j in joins):
            continue
        summed = {c.table.lower() for agg in sel.find_all(exp.Sum, exp.Count, exp.Avg) if agg.parent_select is sel
                  for c in agg.find_all(exp.Column) if c.table}
        if summed & set(rows):
            names = ", ".join(sorted(set(rows.values())))
            return (f"the SQL joins row-level subqueries of {names} and then sums them: every row of one side is "
                    "repeated once per row of the other, so the sums are multiplied. Aggregate each table on its own "
                    "first (GROUP BY the key inside each subquery) and join the per-key totals 1:1 -- or put both in "
                    "one UNION ALL (one column per figure, 0 in the other leg) and SUM per key")
    return None


def _varanasi_problems(user: str, low: str) -> list[str]:
    """A bare 'Varanasi' = zones VARANASI I + II (rule 'Places'); only 'Varanasi project / cluster' or 'Kashi' is the
    whole Kashi project. 11 Nov retest: 'How many meters are installed in Varanasi?' -> project kashi (1,383,993;
    the two zones hold 854,706)."""
    u = user.lower()
    if not re.search(r"\bvaranasi\b(?!\s*(?:i|ii|1|2)\b)", u) or re.search(r"\b(?:kashi|kasi|project|cluster)\b", u) \
            or re.search(r"\bvaranasi[_ ]?hw\b|\bwarehouse\b", u) or "hes_" in low or "varanasi" in low:
        return []
    return ["'Varanasi' = zones VARANASI I + VARANASI II (LOWER(zone) IN ('varanasi i', 'varanasi ii')), not the whole "
            "Kashi project -- Azamgarh is a Kashi zone too"]


# SUM(...) FILTER (WHERE ...) over no matching row is NULL, and NULL + x is NULL. 11 Nov: 'revenue impact of meters
# stuck in non-SAT over 90 days' added the 91-120 and 120+ bands; Kashi has no 91-120 meters, so its 75,066 came
# back blank and the answer said 'Kashi has none'.
_FILTER_SUM_ALIAS_RE = re.compile(r"(coalesce\(\s*)?sum\((?:[^()]|\([^()]*\))*\)\s*filter\s*\(\s*where\s+(?:[^()]|\([^()]*\))*\)"
                                  r"\s*(?:,\s*0\s*\))?\s+as\s+(\w+)")


# Counting the days of a query pinned to ONE day always gives 1. 23 Nov: 'how much blockload data is available?' was
# pinned to DATE '2026-08-02' (block_usage cost rule) yet kept COUNT(DISTINCT data_date) AS total_days -- the answer
# then said the whole dataset is 'a single day' (it holds ~23 days).
_DAY_COUNT_RE = re.compile(r"\bcount\s*\(\s*distinct\s+(?:\w+\.)?(\w*date\w*)\s*\)")


def _one_day_count_problems(low: str) -> list[str]:
    for col in sorted(set(_DAY_COUNT_RE.findall(low))):
        if re.search(rf"\b{re.escape(col)}\s*=\s*(?:date\s*)?'\d{{4}}-\d{{2}}-\d{{2}}'", low) \
                and not re.search(rf"\b{re.escape(col)}\s*(?:>=|>|<=|<|between\b|in\s*\()", low):
            return [f"COUNT(DISTINCT {col}) is always 1 here: the WHERE pins {col} to one day. Drop that column (the "
                    "result is for that one day -- say so), or, for how many days the data covers, read the table's "
                    "date coverage instead of counting inside a one-day filter"]
    return []


def _null_band_sum_problems(low: str) -> list[str]:
    # Only parts ADDED together (bands summed into one total): a change 'b - a' that is NULL for a missing month is
    # a fair 'no data', and whole-table FILTER sums are never empty (verified examples e83, e187 do both).
    bare = {m.group(2) for m in _FILTER_SUM_ALIAS_RE.finditer(low) if not m.group(1)}
    for a1 in sorted(bare):
        for a2 in sorted(bare - {a1}):
            if re.search(rf"\b{re.escape(a1)}\s*\+\s*(?:\w+\.)?{re.escape(a2)}\b", low):
                return [f"'{a1}' and '{a2}' are SUM(...) FILTER (...), which is NULL when no row matches -- and NULL + x "
                        "is NULL, so that row's total disappears: write COALESCE(SUM(...) FILTER (WHERE ...), 0) for each"]
    return []


# A defect / failure RATE needs the installed base. 11 Nov: 'segment consumers by meter type and show defect rate'
# returned defect counts only; the answer divided faulty by all defects and called it '1PH defect rate 74.3%'
# (the real rate is ~1%).
_DEFECT_RATE_ASK_RE = re.compile(r"\b(?:defect(?:ive)?|failure|fault) (?:rate|probability|percentage|%)|"
                                 r"(?:probability|chance|likel\w+|propensity) .{0,40}\b(?:defective|fail|faulty|burn)", re.I)


def _defect_rate_base_problems(words: str, low: str) -> list[str]:
    if not _DEFECT_RATE_ASK_RE.search(words) or "gold_meter_defect_event_day_agg" not in low:
        return []
    if re.search(r"gold_mi_installation_(?:day|month)_agg|installed|meter_count", low):
        return []
    return ["a defect rate needs the installed base: SUM(defect_rate_numerator_count) (Meter Faulty) * 100 / installed, "
            "installed = SUM(meter_count) from public.gold_mi_installation_month_agg (NOT is_replacement AND "
            "has_meter_serial AND oem IS NOT NULL, the same place / category / meter-type filters) -- return both counts "
            "and the rate, never faulty / all defects"]


# COALESCE(col, 'label') under ROLLUP labels the grand-total row (NULL col) like a real item. 11 Nov: 'compare installed
# meters in WFM with HES per project' used COALESCE(project, 'Not placed') with ROLLUP -> the 4,340,272 total became a
# 'Not placed' project and the answer said 'WFM shows 8,680,544 installed'.
def _rollup_coalesce_problems(sql_texts: list[str]) -> list[str]:
    for s in sql_texts:
        sl = (s or "").lower()
        if not re.search(r"\brollup\b|\bgrouping\s+sets\b|\bcube\b", sl):
            continue
        # Only columns the ROLLUP rolls up: COALESCE(new_meter_serial_number, '') <> '' in a WHERE is a filter, not a
        # label (26 Nov: flagged on the installs x daily_usage query, whose ROLLUP is on zone).
        rolled = set()
        for inner in re.findall(r"(?:\brollup|\bcube|\bgrouping\s+sets)\s*\(((?:[^()]|\((?:[^()]|\([^()]*\))*\))*)\)", sl):
            rolled.update(re.findall(r"\b(\w+)\b", inner))
        for col in set(re.findall(r"coalesce\s*\(\s*(?:upper\s*\(|lower\s*\()?\s*(?:\w+\.)?(\w+)\s*\)?\s*,\s*'[^']*'\s*\)", sl)):
            if col in rolled and not re.search(rf"grouping\s*\(\s*(?:\w+\.)?{col}\s*\)", sl):
                return [f"the ROLLUP total row has {col} = NULL, so COALESCE({col}, '...') labels the TOTAL as an item and "
                        f"it is counted twice: write CASE WHEN GROUPING({col}) = 1 THEN 'Total' WHEN {col} IS NULL THEN "
                        "'<label>' ELSE ... END"]
    return []


# 'Last week' = the 7 days ending yesterday (business_rules.yaml, dates rule). 11 Nov: 'what drove the change in O&M
# tickets closed last week vs the week before' used date_trunc('week', CURRENT_DATE - 1) -- on a Monday that is
# today's week, so 'last week' was one day (358 closures) against a full week (1,497): a fake 76% drop.
_LAST_WEEK_RE = re.compile(r"\blast week\b|\bprevious week\b|\bweek before\b|\bpichl[ea] (?:hafte|hafta)\b|"
                           r"\bweek[- ]on[- ]week\b|\bwow\b", re.I)


_FILTER_RANGE_RE = re.compile(r"filter\s*\(\s*where\s+(?:\w+\.)?(\w+)\s+between\s+(.+?)\s+and\s+(.+?)\s*\)")
_BOUND_RE = re.compile(r"^\(?\s*(?:current_date(?:\s*-\s*(\d+))?|(?:date\s*)?'(\d{4}-\d{2}-\d{2})'(?:::date)?)\s*\)?$")


def _bound_day(text: str) -> int | None:
    import datetime as _dt
    m = _BOUND_RE.match(text.strip())
    if not m:
        return None
    if m.group(2):
        return _dt.date.fromisoformat(m.group(2)).toordinal()
    return _dt.date.today().toordinal() - int(m.group(1) or 0)


def _dead_filter_problems(sql_texts: list[str]) -> list[str]:
    """Two periods as FILTER columns while the WHERE keeps only one of them: the other column is always empty.
    19 Nov: 'Compare with the week before' ran FILTER (last 7 days) and FILTER (week before) under WHERE <week before>,
    and the answer said the last 7 days were 'not available'."""
    for s in sql_texts:
        low = re.sub(r"\s+", " ", (s or "").lower())
        filters = _FILTER_RANGE_RE.findall(low)
        if len(filters) < 2:
            continue
        outside = _FILTER_RANGE_RE.sub(" ", low)
        for col in {f[0] for f in filters}:
            m = re.search(rf"\bwhere\b[^()]*?\b(?:\w+\.)?{col}\s+between\s+(.+?)\s+and\s+(.+?)(?=\s+(?:and|or|group|order|limit)\b|\)|$)",
                          outside)
            if not m:
                continue
            w = (_bound_day(m.group(1)), _bound_day(m.group(2)))
            if None in w:
                continue
            for c, lo, hi in filters:
                f = (_bound_day(lo), _bound_day(hi))
                if c == col and None not in f and (f[1] < w[0] or f[0] > w[1]):
                    return [f"the WHERE keeps only {col} {m.group(1)} .. {m.group(2)}, so the FILTER column for "
                            f"{lo} .. {hi} is always empty: widen the WHERE to cover every period the FILTERs compare"]
    return []


# 'last N months' = rolling to yesterday (business rule since 23 Oct; user again 20 Nov: 'last 4 months' asked on
# 20 Nov = 19 Jul .. 19 Nov, July and November partial). The logs held 170 whole-month answers against 54 rolling --
# trend examples read the *_month_agg tables or a date_trunc('month', CURRENT_DATE) - INTERVAL lower bound.
_LAST_N_MONTHS_RE = re.compile(r"\b(?:last|past|previous|pichl[ea]|pichhl[ea])\s+(?:\d+|two|three|four|five|six|seven|"
                               r"eight|nine|ten|eleven|twelve|do|teen|chaar|paanch|chhe)\s+(?:months?|mahin[ea]?)\b", re.I)
_FULL_MONTHS_RE = re.compile(r"\b(?:full|complete|completed|whole|calendar)\s+months?\b", re.I)
# Month tables whose day twin holds the same columns (productivity cubes have no day twin: whole months there).
_DAY_TWIN = {"gold_mi_installation_month_agg": "gold_mi_installation_day_agg",
             "gold_meter_inventory_event_month_agg": "gold_meter_inventory_event_day_agg"}
_WHOLE_MONTH_LOW_RE = re.compile(r"(?:>=|>|\bbetween)\s*\(*\s*date_trunc\s*\(\s*'month'\s*,\s*\(?\s*current_date\b"
                                 r"[^;]{0,40}?interval\s*'\d+\s*months?'")


def _last_n_months_problems(question: str, low: str) -> list[str]:
    if not _LAST_N_MONTHS_RE.search(question) or _FULL_MONTHS_RE.search(question):
        return []
    if re.search(r"\bover\s*\(", low):
        return []  # a running balance (stock at each month end) reads whole month rows on purpose
    month = [t for t in _DAY_TWIN if re.search(rf"\b{t}\b", low)]
    if not month and not _WHOLE_MONTH_LOW_RE.search(low):
        return []
    day = _DAY_TWIN[month[0]] if month else "the day table"
    return [f"'last N months' is a ROLLING window ending yesterday, not whole calendar months: read {day} with "
            "period_start BETWEEN (CURRENT_DATE - 1 - INTERVAL 'N months')::date AND CURRENT_DATE - 1; month-wise = "
            "GROUP BY date_trunc('month', period_start)::date (its first and last months are partial -- code labels them)"]


def _week_window_problems(question: str, low: str) -> list[str]:
    if not _LAST_WEEK_RE.search(question):
        return []
    if re.search(r"date_trunc\s*\(\s*'week'", low) and re.search(r"current_date|now\(\)", low):
        return ["'last week' is the 7 days ending yesterday (CURRENT_DATE - 7 .. CURRENT_DATE - 1) and 'the week "
                "before' is CURRENT_DATE - 14 .. CURRENT_DATE - 8 -- never date_trunc('week', ...), which on a Monday "
                "makes 'last week' one day long"]
    return []


# Snapshots with no history (SAT / invoice, dashboard headline row): a 'previous month' read from them is the same
# rows again. 11 Nov: 'SAT completion kyun kam hua pichle mahine?' scanned gold_mi_sat_invoice_snapshot twice as
# 'latest_month' and 'prev_month' and answered 'no change' -- a comparison that never existed.
_NO_HISTORY_TABLES = ("gold_mi_sat_invoice_snapshot", "gold_dashboard_stats_snapshot")


def _receivables_month_problems(low: str) -> list[str]:
    """revenue_receivables filtered to this month's filings: 19 Nov, 'Why is Triveni's collection efficiency lower
    than Kashi's this month?' kept only November rows and answered 'the comparison could not be made'. Business rule:
    'this month' / 'now' = each project's latest row, never created_at in the month."""
    if "revenue_receivables" in low and re.search(
            r"\bcreated_at\s*(?:>=|>|between)\s*\(?\s*date_trunc\s*\(\s*'month'\s*,\s*(?:current_date|now\(\))", low):
        return ["revenue_receivables: 'this month' / 'now' = each project's LATEST row (ROW_NUMBER() OVER (PARTITION BY "
                "project ORDER BY created_at DESC, id DESC) = 1) -- never filter created_at to the month (a project that "
                "has not filed this month drops out)"]
    return []


_ELIGIBLE_ALIAS_RE = re.compile(r"\bas\s+\"?\w*eligib\w*", re.I)
_INSTALL_FROM_RE = re.compile(r"\bfrom\s+(?:public\.)?gold_mi_installation_(?:day|month)_agg\b(?:\s+(?:as\s+)?(?!where\b)\w+)?"
                              r"\s+where\b")
_CLAUSE_END_RE = re.compile(r"\b(?:group\s+by|order\s+by|limit|union|having)\b")


def _install_where_clauses(low: str) -> list[str]:
    """The WHERE text of each SELECT that reads gold_mi_installation_*_agg directly, up to its GROUP BY / ORDER BY
    / LIMIT / UNION or the parenthesis that closes its subquery."""
    out = []
    for m in _INSTALL_FROM_RE.finditer(low):
        i, depth = m.end(), 0
        while i < len(low):
            ch = low[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    break
            elif ch == ";" or (depth == 0 and _CLAUSE_END_RE.match(low, i)):
                break
            i += 1
        out.append(low[m.end():i])
    return out


def _non_sat_label_problems(low: str) -> list[str]:
    """is_non_sat_pending = every installed meter without SAT (eligible + not yet due). 20 Nov: 'Just the first
    one, month-wise.' (Kashi pending SAT) summed it per installation month as eligible_pending_sat -- 184,652, the
    installed-not-SAT figure; the eligible pending card says 75,067."""
    problems = []
    # 20 Nov retest: month-wise installed-not-SAT read the installation table with the installation filters
    # (NOT is_replacement, has_meter_serial, progress_category) -- its months added up to 170,356 right after the
    # answer said 184,657. The SAT snapshot counts replacements and every row: sat_stage IS NULL alone matches it.
    # Only the installation table's own WHERE: a FILTER column or another subquery (pace, MI progress) is untouched.
    if any(re.search(r"\b(?:sat_stage\s+is\s+null|is_non_sat_pending)\b", w)
           and re.search(r"\bnot\s+(?:\w+\.)?is_replacement\b|\bis_replacement\s*=\s*false\b|\bhas_meter_serial\b|"
                         r"\bprogress_category\s+is\s+not\s+null\b", w)
           for w in _install_where_clauses(low)):
        problems.append("installed-not-SAT by installation month must add up to the SAT snapshot's figure, which counts "
                        "replacements and every row: filter sat_stage IS NULL only -- drop NOT is_replacement, "
                        "has_meter_serial and progress_category IS NOT NULL")
    if "is_non_sat_pending" not in low or not _ELIGIBLE_ALIAS_RE.search(low):
        return problems
    if "sat_eligibility_config" in low or "eligibility_cutoff" in low:
        return problems
    return problems + ["is_non_sat_pending counts every installed meter without SAT (eligible pending + not yet due), so the "
            "column is not eligible pending: name it installed_not_sat, or keep eligible meters only with "
            "period_start <= the project's eligibility_cutoff_date (JOIN public.sat_eligibility_config c ON "
            "LOWER(c.project) = LOWER(project)) -- and give both when month-wise pending SAT is asked"]


def _snapshot_history_problems(low: str) -> list[str]:
    for t in _NO_HISTORY_TABLES:
        if len(re.findall(rf"\b{t}\b", low)) >= 2 and re.search(
                r"\b(?:prev\w*|last_month|prior\w*|earlier|before|this_month|latest_month|curr\w*_month)\b\s+as\s*\(", low):
            return [f"{t} is a snapshot with no history: reading it twice as two periods gives the same rows. Query it "
                    "once for the current figures (the answer says month-by-month history is not stored)"]
    return []


# Athena-only slips seen 11 Nov on MDM cards:
# * the dashboard default month ('latest month with 10+ days') read from the card's OWN monthly table -- one row per month,
#   so COUNT(DISTINCT data_date) >= 10 never holds: 0 rows, and the answer said 'feeder loss data is not loaded';
# * a Postgres '::' cast on Athena ('mismatched input ':'') -- the repair kept it.
def _athena_slip_problems(sql_texts: list[str]) -> list[str]:
    problems: list[str] = []
    for s in sql_texts:
        sl = (s or "").lower()
        athena = re.search(r"\b(?:hes_gold|hes_silver|gmr_wfm_silver)\.", sl)
        if not athena:
            continue
        if re.search(r"count\s*\(\s*distinct\s+data_date\s*\)\s*>=\s*10", sl) and "dt_load_profile" not in sl:
            problems.append("the dashboard default month comes from hes_gold.dt_load_profile: data_date = (SELECT MAX(month_date) "
                            "FROM (SELECT month_date FROM hes_gold.dt_load_profile WHERE month_date >= DATE '2026-06-01' GROUP BY "
                            "month_date HAVING COUNT(DISTINCT data_date) >= 10) c) -- a monthly card table has one row per month, "
                            "so counting its days returns nothing")
        if re.search(r"[\w)\]]\s*::\s*[a-z]", re.sub(r"'(?:[^']|'')*'", "''", sl)):
            problems.append("Athena (Trino) has no '::' cast: write CAST(x AS double) / CAST(x AS date)")
        # ORDER BY GROUPING(x) with a CASE label also aliased x: 'Invalid reference to output of SELECT clause from
        # grouping() expression in ORDER BY'. The card checks catch it on hes_gold cards only; 25 Nov it failed twice
        # on tickets x hes_silver.daily_usage (GROUPING(complaint_type)) -- the repair kept the alias.
        for m in re.finditer(r"\border\s+by\b[^;]*?\bgrouping\s*\(\s*(\w+)\s*\)", sl):
            col, head = m.group(1), sl[:m.start()]
            while re.search(r"\([^()]*\)", head):
                head = re.sub(r"\([^()]*\)", "x", head)
            if re.search(rf"\bend\s+as\s+{col}\b", head[head.rfind("select"):]):
                problems.append(f"Athena: the ROLLUP label must not be named {col} (alias it {col}_name; ORDER BY "
                                f"GROUPING({col}) then works)")
                break
    return problems
