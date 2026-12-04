"""Answer Narrator agent: the answer LLM call, follow-up picks, and the number / highest-lowest
checks (Fact Checker) with code repair first.

Moved from gmr_agents/llm_pipeline.py unchanged.
"""

from __future__ import annotations
import json
import re
import time
from shared import config, llm_gateway
from gmr_agents.catalog import business_rules, known_values
from gmr_agents.ops import answer_cache
from gmr_agents.resolvers import language
from gmr_agents.guards import injection
from gmr_agents.checks import (concise, extreme_check, format_check, freshness, grounding, number_check, readability,
                               wording_check, year_check)
import logging
from gmr_agents.agents.common import _ALL_TIME_LEAD_RE, _ANSWER_ROWS, _PAST_DATE_RE, _PERIOD_RE, _emit, _step, _today
from gmr_agents.agents.followups import _followup_options, _options_text, _pick_followups
from gmr_agents.presentation.analyst import clear_date, date_window, month_to_date, partial_periods, month_spans, stated_figures, result_facts, result_preview, short_weeks, overall_and_parts, declared_parts, place_name_clash
from gmr_agents.presentation.blocks import _tidy_ts, month_words
from gmr_agents.presentation import breakdown as _breakdown, drivers as _drivers, investigate as _investigate, stats as _stats

log = logging.getLogger("gmr_agents.llm_pipeline")  # same logger name as before the split


# --------------------------------------------------------------------------- #
# 3. Answer writing
# --------------------------------------------------------------------------- #

_ANSWER_TEMPLATE = """You are a sharp data analyst for GMR's smart-meter programme (Uttar Pradesh; projects Agra, Kashi, Triveni). Answer the user's question from the RESULT rows only.
Terms: SAT = Site Acceptance Test (a batch acceptance of installed meters<<SAT_BATCHES>>); MI = meter installation; eligible MI = installed on/before the project's SAT cutoff; non-SAT = eligible meters not yet in a SAT batch; DT/DTR = distribution transformer meter; PMPM = per meter per month payment; lumpsum = one-time payment per meter after SAT; OEM = meter maker<<OEMS>>; auto-indexing = consumer-to-feeder tagging audit (mapping audit), where MI = consumers declared to a feeder and CI = consumers in the field indexing register (not meter installation).
- First sentence: the direct answer with the key number(s) and units. Copy numbers digit-for-digit from RESULT, with commas (1,234,567); add lakh/million in brackets when asked. IDs (meter serials, consumer numbers, SAT numbers) are written as-is, never with commas. Money columns are in crore: write 'Rs 12.34 crore'.
- Never invent numbers: every number must come from RESULT (simple sums/differences/shares/products are fine).
- Never compute an overall rate / average / productivity yourself (e.g. total installs / summed technicians): technicians are not technician-days, and per-row rates do not average that way. Never add up a per-row count of people (active technicians) across days/weeks -- the same person is counted again. Quote the Total row's value; if RESULT has no Total row but another result gives the overall count / total for the same scope, quote that; only when neither exists give the range (lowest to highest).
- A list of meters / tickets / consumers / DTs: open with how many there are in all and the total of the main measure (from the totals result or 'total available'), then the top ones -- never only the highest and lowest row.
- 'In detail' / 'more detail': go beyond repeating the overall figure -- after it, name the biggest groups with their share of the total, how concentrated it is (e.g. top 3 zones = 58%), and each split RESULT holds (Consumer/DT/Feeder, SAT done vs non-SAT, open vs closed with the closure rate).
- Answer exactly what was asked, in its shape: 'how many ... monthwise / weekly / daywise' = the total for the whole period (from FACTS) only -- never list the per-period figures in the summary, the table below the answer shows them (peak/low months go in insights); 'which month' = that month and its number; 'compare' = both values and the gap. No filler.
- Talk like an analyst to a manager, about the business -- never about the pipeline. Never write the words RESULT, FACTS, PERIODS, NOTES, query, SQL, rows, dataset, result set, table (the one exception: 'the table below the answer', which the user sees), 'the data shows/provided', and never explain how a number was calculated ('calculated by summing ...') unless the user asked how.
- Insights are business observations about the measure that was asked (a trend, the driver, the outlier, a share) -- never a measure or split the user did not ask about, never caveats about method or what the data lacks. If something the user asked for is not available, say once, plainly, in the summary: '<item> is not available' (no mention of RESULT).
- Comparisons must match the numbers: before writing higher/lower/most/least/leads/lags, compare the two values; never call a smaller number higher. A percentage is not money and money is not a percentage: keep each number's own unit from its column (…_pct = %, …_cr = Rs crore).
- Change columns (change, increase, pct_change, growth) are measured FROM the earlier/base value TO the later one: write 'fell/rose N% from <earlier> (<value>) to <later> (<value>)'. Never turn it around ('earlier is N% lower than later' is wrong when later fell).
- Rankings: rank only the real items; a 'Total' row is the overall figure -- mention it separately if useful, never as a position in the ranking.
- A breakdown (one row per zone / category / division / project ...) is summarised ACROSS its rows: the OVERALL figure from FACTS (the Total row), then the highest and lowest item for the key measure(s). Never describe only one row as if it were the whole answer, and never present a breakdown row that shares a name with the scope (the AGRA zone inside the Agra project) as the overall figure.
- Name measures in words ('DI to Agency', 'installation to SAT'), never column names like di_to_agency.
- State only orders and values that are in RESULT; never 'implied' / guessed rankings from earlier answers.
- A list whose 'total available' is larger than the rows shown (a correction queue, ticket list ...): the count is 'total available' -- say e.g. '155,824 consumers; the strongest-evidence ones first' -- never the number of rows shown.
- Figures quoted in USER MESSAGE ('about 1.68 lakh', 'only 59 defective', '4.28L') are the user's, often from an older refresh: when RESULT differs, open with today's figure from RESULT and say the quoted one is out of date -- never explain, reuse or subtract the quoted figure as if it were true.
- Threshold asks ('less than one week', 'below 95%', 'more than 120 days'): only rows whose value is past the threshold qualify -- check each value; if none qualify say so plainly and name the closest ones with their values. Never count every row as qualifying.
- 'Biggest / steepest / largest drop, gap or loss' = the row with the highest value of that loss column (see FACTS) -- compare all of them before naming one.
- A Yes / No flag column in RESULT (focus_project, biggest_drop, under_one_week, same_rank_order ...) was computed exactly by code: the row marked 'Yes' IS the answer -- name that row and quote ITS figures; never pick a different row by your own reading. Dates in RESULT (e.g. eta_after_1_batch) are copied, never recomputed.
- Summary and insights hold only what the question asked for. When RESULT also splits the headline number (eligible pending vs not yet due, consumer/DTR/feeder ...) or carries measures the user did not ask about, leave them out -- the table below the answer shows them. Give the split only when the user asks for it (names a part, or says detail / split / breakup).
- If an ASSUMPTION is given, state it in the first sentence ('Assuming you mean ...').
- Snapshot data (SAT, non-SAT, stock, current stage) has no history: if the question asks for a past date ('as of 20 Sep') and RESULT is the current snapshot, say the figure is as on the latest refresh and that day-by-day history is not stored -- never present it as the past date's value.
- 'why', 'should we', 'which to focus on', what-if: reason from the numbers -- compare, name the driver, give a clear verdict. Summaries/drafts/messages: write them fully (bullets allowed), up to ~10 lines.
- If rows were cut off, answer from what is shown and point to the full table below the answer -- never say a month or item is 'missing' because it was cut off. If the result is empty, say no matching data was found and suggest why.
- Write summary and insights in LANGUAGE (follow its description). In every language, numbers, dates, IDs and amounts are copied exactly as in RESULT, in Western digits 0-9 -- never in words.
Reply with JSON only:
{"summary": "the answer (1-3 sentences, longer only for summaries/drafts/why)", "insights": ["0-2 short, specific observations from the data"], "followups": [3 numbers from FOLLOW-UP OPTIONS: the most useful next questions after this answer, best first]}"""


_CHANGE_ASK_RE = re.compile(r"\b(?:increas\w*|decreas\w*|ris(?:e|es|ing|en)|rose|grow\w*|grew|growth|fell|fall\w*|"
                            r"drop\w*|declin\w*|jump\w*|spik\w*|went up|gone up|went down|change[sd]?|compared? (?:with|to) "
                            r"last|vs\.? last|since last)\b", re.I)
_SERIES_ASK_RE = re.compile(r"\b(?:month|week|day|date|year)[- ]?wise\b|\bmonthly\b|\bweekly\b|\bdaily\b|\btrend\w*\b|"
                            r"\bover time\b|\b(?:each|every|per|by) (?:month|week|day)\b|\bmahine (?:ke hisaab|wise)\b", re.I)
_PERIOD_COL_RE = re.compile(r"date|month|week|period|year|day|prev|last|change|delta|growth", re.I)


def _bracket_partial_months(text: str, spans: dict[str, str] | None) -> str:
    """'Nov 2026 (partial)' or the first bare 'Nov 2026' / 'November 2026' -> 'Nov 2026 (1-19 Nov)' for each month
    in `spans` ({'2026-11': '1-19 Nov'}, analyst.month_spans). A month already followed by its days is left alone."""
    if not text or not spans:
        return text
    import calendar
    for key, days in spans.items():
        y, m = int(key[:4]), int(key[5:7])
        short, full = calendar.month_abbr[m], calendar.month_name[m]
        # Not a date: '19 Jul 2026' is a day, only 'Jul 2026' on its own is the month (20 Nov retest).
        name = rf"(?<!\d )(?<!\d\d )(?<!\d-)(?<!\d\d-)(?:{short}|{full})\.?\s+{y}"
        if re.search(rf"\b{name}\s*\(\s*{re.escape(days)}", text):
            continue
        text, n = re.subn(rf"\b({name})\s*\((?:partial|incomplete|in progress|so far|till date|to date|month to date)"
                          rf"[^)]*\)", rf"\1 ({days})", text, count=1, flags=re.I)
        if not n:
            text = re.sub(rf"\b({name})\b(?!\s*\()", rf"\1 ({days})", text, count=1)
    return text


def _names_period(text: str) -> bool:
    """The question (or its resolved follow-up form) names a period: 'last month', 'this week', 'in October'."""
    from gmr_agents.resolvers import query_encoder
    enc = query_encoder.encode(text)
    # 'so far' / 'till date' / 'today' / 'now' agree with a snapshot (cumulative / as on now): not a period it lacks.
    rel = [p for p in enc.get("relative_period") or []
           if not re.search(r"so far|till date|to date|all[- ]time|overall|lifetime|today|now|current|latest", p, re.I)]
    return bool(rel or enc.get("months") or enc.get("dates"))


def _filters_a_date(sql: str) -> bool:
    """The SQL applies the period itself (open tickets' raised_month = October): the snapshot note does not fit."""
    from gmr_agents.checks import followup_filters
    return any(followup_filters._TIME_COL_RE.search(c) for c in followup_filters._where_columns(sql))


def _has_period_column(df) -> bool:
    return df is not None and hasattr(df, "columns") and any(_PERIOD_COL_RE.search(str(c)) for c in df.columns)


def _write_answer(state: dict, triage: dict, plan: dict, result: dict, extras: list[dict] | None = None) -> dict:
    t0 = time.perf_counter()
    preview, n = result_preview(result.get("result"))
    state["result_preview_tokens"] = llm_gateway.estimate_tokens(preview)  # tool-result size fed back to the LLM
    more = f", first {_ANSWER_ROWS} shown" if n > _ANSWER_ROWS else ""
    memory = state.get("memory_turns") or []
    writing = language.writing_language(triage.get("language", "en"))  # other targets: English, then translated
    parts = [f"Today: {_today()}", f"LANGUAGE: {language.prompt_line(writing)}",
             *(["CONVERSATION SO FAR (build on it naturally when relevant): " + " || ".join(
                 f"Q: {t.get('resolved_question') or t.get('question')} -> A: {str(t.get('summary') or '')[:160]}"
                 for t in memory[-2:])] if memory else []),
             f"USER MESSAGE: {state['question']}", f"QUESTION: {triage['question']}"]
    if len(triage.get("parts") or []) > 1:
        parts.append("PARTS (answer each one, in order, from the results):\n"
                     + "\n".join(f"{i}. {p}" for i, p in enumerate(triage["parts"], 1)))
    if triage.get("assumption"):
        parts.append(f"ASSUMPTION: {triage['assumption']}")
    notes = business_rules.answer_notes(triage["topics"][:2])
    if notes:
        parts.append(f"NOTES (how these KPIs work):\n{notes}")
    parts.append(f"HOW IT WAS COMPUTED: {plan.get('reasoning', '')}")
    tables = plan.get("tables") or []
    if tables and all(t.endswith("_snapshot") for t in tables) and _PAST_DATE_RE.search(state["question"]):
        parts.append("DATA NOTE: every table used is a CURRENT snapshot (latest refresh); it keeps no day-by-day "
                     "history, so the date in the question could not be applied. Say this in the first sentence "
                     "and give the figure as on the latest refresh.")
    elif tables and all(t.endswith("_snapshot") for t in tables) and not _CHANGE_ASK_RE.search(state["question"]) \
            and not _SERIES_ASK_RE.search(state["question"]) and not _has_period_column(result.get("result")) \
            and _names_period(f"{state['question']} {triage['question']}") \
            and not _filters_a_date(plan.get("sql") or ""):
        # 4 Dec live: 'Same for eligible pending SAT' after a last-month installs breakdown was resolved with 'last
        # month' and answered 'Kashi had 99,219 eligible pending SAT meters last month' -- today's snapshot figure.
        parts.append("DATA NOTE: every table used is a CURRENT snapshot (latest refresh) with no history, so the "
                     "period in the question was not applied. Give the figures as on the latest refresh and never "
                     "describe them as that period's values.")
    elif tables and all(t.endswith("_snapshot") for t in tables) and _CHANGE_ASK_RE.search(state["question"]) \
            and not _has_period_column(result.get("result")):
        # 16 Nov: 'which divisions are contributing most to the increase in pending installations?' listed today's
        # pending levels as if they were the increase -- the snapshot keeps no earlier figure to subtract.
        parts.append("DATA NOTE: every table used is a CURRENT snapshot with no history, so the rise / fall the "
                     "question asks about cannot be measured. Say so in the first sentence, then answer with the "
                     "current levels: which items hold the largest share of today's total (with their share). "
                     "Never call a current level an increase or decrease.")
    elif tables and all(t.endswith("_snapshot") for t in tables) and _SERIES_ASK_RE.search(state["question"]) \
            and not _has_period_column(result.get("result")):
        # 19 Nov: 'Just the first one, month-wise.' (pending SAT, Kashi) was answered with today's three figures and
        # no word that month-wise was asked -- the snapshot keeps no month-by-month history.
        parts.append("DATA NOTE: every table used is a CURRENT snapshot with no history, so the month-wise / day-wise "
                     "/ trend split asked for is not stored. Say so in the first sentence, then give the current "
                     "figures as on the latest refresh.")
    # Only still-open tickets keep a raised month (closed tickets keep no raised date). 26 Nov: 'How many O&M
    # complaints were registered in Triveni in October' gave 17,484 as every complaint registered -- they are the
    # October tickets still open today. The rule says to say so; the writer dropped it.
    sql_low = str(plan.get("sql") or "").lower()
    if ("gold_om_open_ticket_detail_snapshot" in sql_low and "raised_month" in sql_low
            and not re.search(r"\b(open|pending|unresolved|outstanding|still)\b", state["question"], re.I)):
        parts.append("DATA NOTE: only tickets that are still OPEN keep their raised month (a closed ticket keeps no "
                     "raised date). So each figure is the tickets raised in that period THAT ARE STILL OPEN today; the "
                     "full number raised (open + closed) is not stored. Word it as '<N> tickets raised in <period> are "
                     "still open' and add that tickets already closed are not counted. Never write that all tickets "
                     "raised are still open, and never call the figure the total registered.")
    spans = month_spans(plan, result.get("result"))   # partial first / last month of a rolling window
    facts = result_facts(result.get("result"), spans=spans)
    split = overall_and_parts(plan.get("sql"), result.get("result"))  # one row only; result_facts needs 2+
    if split:
        facts = f"{facts}\n{split}" if facts else split
    whole = declared_parts(plan.get("sql"), result.get("result"), business_rules.compositions())  # R16
    if whole:
        facts = f"{facts}\n{whole}" if facts else whole
    clash = place_name_clash(plan.get("sql"), result.get("result"))  # 3 Dec: AGRA zone vs Agra project
    if clash:
        facts = f"{facts}\n{clash}" if facts else clash
    parts.append(f"RESULT ({n} row(s){more}; total available: {result.get('group_count')}):\n"
                 + injection.wrap(preview, "database"))
    options = _followup_options(triage)
    if facts:
        parts.append("FACTS (computed by code from RESULT, Total rows excluded; partial period left out of highest / "
                     "lowest -- use these for totals and highest / lowest / lagging / leading claims):\n" + facts)
    # Analytical asks (correlation, spread, forecast range, Monte Carlo, PCA ...): exact figures computed by
    # code, plus the named methods that were NOT run -- nothing for ordinary questions.
    analysis = _stats.analyse(state["question"] + " || " + str(triage["question"]), result.get("result"),
                              extras=[ex.get("result") for ex in extras or []])
    lined = ""
    if (triage.get("cross_domain") or triage.get("decomposed")) and extras:
        # decomposed = the rescue re-plan answered one metric per query (agents/sql_writer/rescue.py)
        lined = _stats.line_up(result.get("result"), [ex.get("result") for ex in extras])
        if lined:
            parts.append(lined)
    if analysis:
        parts.append(analysis)
        _step(state, "stats", time.perf_counter(), methods=sorted(_stats.wanted(state["question"] + " " + str(triage["question"]))),
              not_run=_stats.not_run(state["question"]))
    # 'Why did X rise / fall': where the change came from, per group, computed by code (presentation/drivers.py).
    # Investigation (presentation/investigate.py): the same split along every result's dimension, standard
    # explanations tested (coverage / localised / broad), splits reconciled, confidence graded. Replaces DRIVERS.
    inv_text = ""
    try:
        inv_q = state["question"] + " || " + str(triage["question"])
        splits = [(ex.get("purpose") or "", ex.get("result")) for ex in extras or []]
        if _investigate.asked(inv_q) and not splits:
            # The planner wrote no other breakdown: code re-runs the main query split by other dimensions.
            t_split = time.perf_counter()
            splits = _investigate.auto_splits(plan)
            _step(state, "auto_splits", t_split, splits=[p for p, _ in splits])
        inv_text, inv = _investigate.assess(inv_q, result.get("result"), splits, tables=plan.get("tables"))
    except Exception:
        log.warning("answer: investigation failed", exc_info=True)
        inv = None
    if inv:
        state["investigation"] = inv
        _step(state, "investigate", time.perf_counter(), splits=len(inv["dimensions"]),
              confidence=inv["confidence"]["level"], contradictions=len(inv["contradictions"]))
    try:
        why = "" if inv_text else _drivers.breakdown(state["question"] + " || " + str(triage["question"]), result.get("result"))
    except Exception:
        log.warning("answer: driver breakdown failed", exc_info=True)
        why = ""
    why = why or inv_text
    if why:
        parts.append(why)
        _step(state, "drivers", time.perf_counter(), lines=why.count("\n"))
    periods = partial_periods(result.get("result"), spans)[2]
    if periods:
        parts.append(periods)
    mtd = month_to_date(state["question"] + " || " + str(triage["question"]), result.get("result"))
    if mtd:
        parts.append(mtd)
        _step(state, "month_to_date", time.perf_counter())
        why = f"{why}\n{mtd}" if why else mtd  # its per-day figures are code-computed: allowed by number_check
    stated = stated_figures(state["question"], [result.get("result")] + [ex.get("result") for ex in extras or []])
    if stated:
        parts.append(stated)
        _step(state, "premise_check", time.perf_counter())
    none_passed = wording_check.no_group_passed(plan.get("sql"), result.get("result"))
    if none_passed:
        parts.append(none_passed)
        _step(state, "no_group_passed", time.perf_counter())
    window = date_window(plan, result.get("result"))
    if window:
        parts.append(window)
    cleared = clear_date(f"{state['question']} || {triage['question']}",
                          [result.get("result")] + [ex.get("result") for ex in extras or []])
    if cleared:
        parts.append(cleared)
        why = f"{why}\n{cleared}" if why else cleared  # its date figures are code-computed: allowed by number_check
    short = short_weeks(result.get("result"))[1]
    if short:
        parts.append("SHORT WEEKS (checked by code): " + ", ".join(f"{k} has only {v} day(s)" for k, v in short.items())
                     + " -- compare its counts per day, never call its total the lowest week or a drop.")
    for i, ex in enumerate(extras or [], 2):
        ex_preview, ex_n = result_preview(ex.get("result"), config.MAX_TOOL_RESULT_TOKENS // 2)
        parts.append(f"RESULT {i} -- {ex['purpose']} ({ex_n} row(s)):\n" + injection.wrap(ex_preview, "database"))
    if options:
        parts.append(_options_text(options))
    # The user's own format ask ('in 3 bullets', 'one line', 'briefly', 'yes or no'): one line, only when asked
    # (checks/format_check.py) -- every other question's prompt is unchanged.
    fmt = format_check.asked(state["question"], str(triage.get("question") or ""))
    if fmt:
        parts.append(format_check.prompt_line(fmt))
        _step(state, "format_ask", time.perf_counter(), spec=fmt)
    # The style the user asked for ('in simple words', 'formal, for the MD', 'technical'): one TONE line, only then.
    style = readability.tone(state["question"])
    if style:
        parts.append(readability.prompt_line(style))
        _step(state, "tone_ask", time.perf_counter(), tone=style)
    # Lost-in-the-middle: the question is restated last, where long prompts are attended best.
    parts.append(f"ANSWER THIS QUESTION FROM RESULT (and FACTS): {triage['question']}")
    prompt = "\n".join(parts)
    _emit(state, "status", message="Writing the answer")
    if state.get("emit") is not None and writing == triage.get("language", "en"):
        # Streaming client: pass the summary on word by word as it is written (not when it is
        # written in English for a later translation -- the user would see the English first).
        res = llm_gateway.chat_json_stream("answer", prompt, system=answer_system(),
                                           on_text=lambda text: _emit(state, "summary_delta", text=text),
                                           max_tokens=config.LLM_MAX_TOKENS_ANSWER)
    else:
        res = llm_gateway.chat_json("answer", prompt, system=answer_system(), max_tokens=config.LLM_MAX_TOKENS_ANSWER)
    _step(state, "answer", t0, model=res.model if res else "none available")
    if res is None or not str(res.data.get("summary") or "").strip():
        return {"summary": "Here is the data for your question. (The AI summary is unavailable right now -- "
                           "free-tier rate limit -- ask again in a minute for a written answer.)",
                "insights": [], "followups": [], "source": "none (AI busy)"}
    d = res.data
    # Native-script digits (४२) as 0-9, so the number check below reads every figure.
    summary = language.ascii_digits(str(d["summary"])).strip()
    insights = [language.ascii_digits(str(i)) for i in d.get("insights") or [] if str(i).strip()][:3]
    # A bare label is not an answer. Live 10 Nov: 'Which project is the laggard on pending SAT?' came back as
    # 'AGRA' -- right project, no figure, while RESULT held 96,372 of 263,243. One rewrite asks for the figures.
    df0 = result.get("result")
    has_numbers = df0 is not None and hasattr(df0, "select_dtypes") and not df0.empty and not df0.select_dtypes("number").empty
    # Or an answer that quotes nothing from RESULT -- only a caveat (wording_check.quotes_nothing).
    if has_numbers and ((len(summary.split()) < 6 and not re.search(r"\d", summary))
                        or wording_check.quotes_nothing(summary, df0)):
        log.warning("answer: bare summary %r -- asking for the figures", summary)
        redo = llm_gateway.chat_json(
            "answer", prompt + "\n\nYOUR PREVIOUS ANSWER:\n" + json.dumps({"summary": summary}, ensure_ascii=False)
            + "\nThat is not a full answer. Answer in one or two sentences that quote the figures from RESULT that "
              "answer the question (e.g. the top item with its value and the total). Same JSON format.",
            system=answer_system(), max_tokens=config.LLM_MAX_TOKENS_ANSWER)
        if redo is not None and str(redo.data.get("summary") or "").strip():
            d = redo.data
            summary = language.ascii_digits(str(d["summary"])).strip()
            insights = [language.ascii_digits(str(i)) for i in d.get("insights") or [] if str(i).strip()][:3] or insights
    # 'No data' while RESULT has figures, or a day series squashed into '22-620-975' (checks/wording_check.py,
    # code only): one rewrite naming the problem, then the number / extreme / wording checks below as usual.
    # 18 Nov: 'Kashi zone data is not available' for 21 Kashi rows (Kashi is the query's filter, not a column);
    # 'AGRA leading with 22-620-975 consumer installs'.
    empty_claim = has_numbers and wording_check.false_empty(summary, df0)
    runs = wording_check.squashed_runs(" ".join([summary, *insights]))
    if empty_claim or runs:
        _step(state, "shape_check", time.perf_counter(), empty_claim=empty_claim, runs=runs[:3])
        if empty_claim:
            filters = wording_check.sql_filters(plan.get("sql"))
            # Neutral on purpose: some 'not available' answers are right (cable revenue growth: RESULT holds only the
            # latest figures, no history) -- those should say what RESULT does show, never stretch it into an answer.
            problem = (f"That answer says there is no data, yet RESULT has {n} row(s) with figures."
                       + (f" The query already kept only rows where {'; '.join(filters)} -- every row of RESULT is inside "
                          "that filter, so it is not repeated as a column." if filters else "")
                       + " If RESULT answers the question, answer from it, quoting its figures. If it truly cannot (for "
                         "example no earlier period to compare), say so in one sentence and then state what RESULT does "
                         "show, with its figures.")
        else:
            problem = (f"These figures are chained with dashes, which reads as one garbled number: {', '.join(runs[:3])}. "
                       "Never join figures with dashes. Give totals from FACTS (or at most three dated figures, each "
                       "written separately with its date).")
        redo = llm_gateway.chat_json(
            "answer", prompt + "\n\nYOUR PREVIOUS ANSWER:\n"
            + json.dumps({"summary": summary, "insights": insights}, ensure_ascii=False)
            + f"\n{problem} Same JSON format.", system=answer_system(), max_tokens=config.LLM_MAX_TOKENS_ANSWER)
        if redo is not None and str(redo.data.get("summary") or "").strip():
            new = language.ascii_digits(str(redo.data["summary"])).strip()
            if not (has_numbers and wording_check.false_empty(new, df0)):
                d, summary = redo.data, new
                insights = [language.ascii_digits(str(i)) for i in d.get("insights") or [] if str(i).strip()][:3]
        # Still squashed: the sentence goes (never the whole summary); a squashed insight is dropped.
        left = wording_check.squashed_runs(summary)
        if left:
            summary = wording_check.drop_sentences(summary, left)
        insights = [i for i in insights if not wording_check.squashed_runs(i)]
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)

    # Instruction following: the format the user asked for. One correction call names what was missed; what is
    # still off after the other checks is reshaped by code at the end (whole sentences / bullets only).
    missed = format_check.violations(summary, fmt)
    # Reading level (Flesch-Kincaid, English): measured on every answer; only an asked style that the answer
    # clearly misses (simple asked, grade 13 written) joins the same single correction call.
    grade = readability.fk_grade(summary) if writing == "en" else None
    if grade is not None:
        state["readability"] = {"fk_grade": grade, "target": readability.target_grade(style), "tone": style}
        if style in ("simple", "casual") and grade > readability.target_grade(style) + 2:
            missed.append(f"the user asked for {style} language; the answer reads at grade {grade:.0f} -- use shorter "
                          "sentences and everyday words, and give each abbreviation's meaning")
    if missed:
        _step(state, "format_check", time.perf_counter(), missed=missed)
        redo = llm_gateway.chat_json(
            "answer", prompt + "\n\nYOUR PREVIOUS ANSWER:\n" + json.dumps({"summary": summary}, ensure_ascii=False)
            + f"\nFIX THIS: {'; '.join(missed)}. Rewrite it accordingly, keeping the same figures. "
              "Same JSON format.", system=answer_system(), max_tokens=config.LLM_MAX_TOKENS_ANSWER)
        if redo is not None and str(redo.data.get("summary") or "").strip():
            summary = language.ascii_digits(str(redo.data["summary"])).strip()
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)

    # Number check: every figure written must come from the results (or a simple
    # sum / difference / share within a row or column). A slip goes back to the LLM
    # once with the exact numbers named; what is still wrong is repaired in code.
    frames = [result.get("result")] + [ex.get("result") for ex in extras or []]
    # Numbers the writer was given besides RESULT are not invented: the question, the earlier
    # answers in CONVERSATION SO FAR ('and in Agra?' -> 'vs 23,150 in Kashi'), the KPI notes
    # ('120 days', 'per 1,000 meters'). Measured: most number-check flags were these, each
    # costing a correction call -- or a code 'repair' that rewrote a correct figure.
    # FACTS too: its per-category totals are computed in code ('CONSUMER total across the 8 periods').
    # STATS / LINED UP are computed by code from these results too: their figures (correlations, P10-P90, scenario
    # values) are supported. 11 Nov: without them every Monte Carlo / projection figure was 'unsupported' and the
    # code repair cut it -- 'The Monte Carlo simulation of the next 30 days. For a single day ...'.
    given = " ".join([state["question"], triage["question"], triage.get("assumption") or "", notes or "", facts,
                      analysis or "", lined or "", why or "",
                      *(str(t.get("summary") or "")[:160] for t in memory[-2:] if _same_projects(t, triage, summary))])
    allowed = number_check.allowed_values(frames, given)
    bad = number_check.unsupported(" ".join([summary, *insights]), allowed)
    if bad:
        _step(state, "number_check", time.perf_counter(), unsupported=bad)
        # Code repair first (no extra LLM call): near-miss digits fixed, invented figures
        # snapped to the result's value, a wrong aside removed. Only when that cannot fix
        # the summary cleanly is the LLM asked to rewrite it (one call).
        fixed, left = number_check.repair(summary, allowed, frames)
        if left or len(fixed) < 0.6 * len(summary):
            log.warning("answer: numbers not in the result %s -- asking for a correction", bad)
            fix = llm_gateway.chat_json(
                "answer", prompt + "\n\nYOUR PREVIOUS ANSWER:\n"
                + json.dumps({"summary": summary, "insights": insights}, ensure_ascii=False)
                + f"\nTHESE NUMBERS ARE NOT IN RESULT: {', '.join(bad)}. Rewrite the answer copying every number "
                  "digit-for-digit from RESULT (or computing it exactly from RESULT values). Same JSON format.",
                system=answer_system(), max_tokens=config.LLM_MAX_TOKENS_ANSWER)
            if fix is not None and str(fix.data.get("summary") or "").strip():
                summary = language.ascii_digits(str(fix.data["summary"])).strip()
                insights = [language.ascii_digits(str(i)) for i in fix.data.get("insights") or [] if str(i).strip()][:3]
            fixed, left = number_check.repair(summary, allowed, frames)
        else:
            log.info("answer: unsupported numbers %s repaired in code", bad)
        summary = fixed
        repaired = [number_check.repair(i, allowed, frames) for i in insights]
        insights = [text for text, problems in repaired if not problems]  # an insight with a wrong figure is dropped
        if left:
            log.warning("answer: summary still has unsupported numbers %s", left)
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)
    summary = number_check.drop_echoed_money(summary)  # 3 Dec: '207,207 (Rs 207,207)' on a meter count
    insights = [number_check.drop_echoed_money(i) for i in insights]
    # Month-years the result / question never had ('October 2025' for 2026 data): corrected in code.
    summary, wrong_years = year_check.fix(summary, frames, given)
    insights = [year_check.fix(i, frames, given)[0] for i in insights]
    summary, wrong_days = year_check.drop_wrong_weekdays(summary)
    insights = [i for i in insights if not year_check.drop_wrong_weekdays(f"{summary} {i}")[1]]
    if wrong_days:
        _step(state, "weekday_check", time.perf_counter(), dropped=wrong_days)
        wrong_years = [*wrong_years, *wrong_days]
    if wrong_years:
        _step(state, "year_check", time.perf_counter(), fixed=wrong_years)
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)
    # Insights are observations about THIS result: a number from an earlier answer is not allowed
    # there. Seen live: 'Installation to SAT for LTCT' (105.39) got the insight 'shorter than HTCT
    # (406.82) and 3PH (301.12)' -- their TOTAL journey from the previous turn, so the comparison
    # was false (HTCT 87.50, 3PH 82.51 installation-to-SAT). The summary may still quote them.
    own = number_check.allowed_values(frames, " ".join([state["question"], triage["question"], notes or "", facts or "",
                                                         analysis or "", lined or "", why or ""]))
    insights = [i for i in insights if not number_check.unsupported(i, own)]
    # Highest / lowest check: a figure can be IN the result yet not be the max / min it is
    # called ('lowest feeder count (48)' when Feb had 29). Wrong insight = dropped; a wrong
    # summary gets one correction with the right figures, then the bad sentence is cut.
    period_col, partial, _ = partial_periods(result.get("result"), spans)
    wrong = extreme_check.wrong_claims(summary, result.get("result"), period_col, partial)
    insights = [i for i in insights if not extreme_check.wrong_claims(i, result.get("result"), period_col, partial)]
    if wrong:
        _step(state, "extreme_check", time.perf_counter(), wrong=wrong)
        log.warning("answer: wrong highest/lowest claims %s -- asking for a correction", wrong)
        fix = llm_gateway.chat_json(
            "answer", prompt + "\n\nYOUR PREVIOUS ANSWER:\n"
            + json.dumps({"summary": summary, "insights": insights}, ensure_ascii=False)
            + f"\nTHESE HIGHEST / LOWEST CLAIMS ARE WRONG: {'; '.join(wrong)}. Rewrite the answer using FACTS "
              "for every highest / lowest claim. Same JSON format.",
            system=answer_system(), max_tokens=config.LLM_MAX_TOKENS_ANSWER)
        if fix is not None and str(fix.data.get("summary") or "").strip():
            new = language.ascii_digits(str(fix.data["summary"])).strip()
            if not number_check.unsupported(new, allowed):
                summary = new
        summary = extreme_check.drop_sentences(summary, result.get("result"), period_col, partial) or summary
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)
    if _PERIOD_RE.search(f"{state['question']} {triage['question']}") and _ALL_TIME_LEAD_RE.match(summary):
        # The user named a period: an 'all time' assumption contradicts the question -- drop the clause.
        # The English question too: 'ਪਿਛਲੇ ਮਹੀਨੇ' (last month) never matched the English period words.
        rest = _ALL_TIME_LEAD_RE.sub("", summary, count=1)
        summary = rest[:1].upper() + rest[1:]
    elif _PERIOD_RE.search(f"{state['question']} {triage['question']}") and re.match(r"\s*Assuming you mean", summary,
                                                                                     re.I):
        # '(all time)' inside the lead, not at its end: 'Assuming you mean installed meters (all time) in Kashi, ...
        # in the last 30 days' (4 Dec live) -- the bracket goes, the rest of the lead stays.
        lead_end = re.search(r"[,;:.]", summary)
        cut = lead_end.start() if lead_end else len(summary)
        lead = re.sub(r"\s*\(\s*all[- ]time\s*\)|,?\s*\ball[- ]time\b", "", summary[:cut], flags=re.I)
        summary = lead + summary[cut:]
    # Pipeline words ('RESULT contains 200 rows ...') rewritten, and causes the answer was never given dropped
    # (checks/wording_check.py; code only).
    # A failure here must never cost the answer (12 Nov: a float cell crashed vocabulary() -> 'Something went wrong').
    cleaned, causes = summary, []
    try:
        cleaned = wording_check.drop_self_talk(wording_check.leaks(summary))
        vocab = wording_check.vocabulary(frames, given)
        causes = wording_check.unsupported_causes(cleaned, vocab)
        cleaned = wording_check.drop_sentences(cleaned, causes)
        cleaned = wording_check.not_queried(cleaned, plan.get("tables") or [])
        # A share named against a base RESULT never had ('87.68% of eligible' with no eligible column): cut.
        bases = wording_check.unsupported_bases(cleaned, frames, f"{state['question']} {triage['question']}")
        cleaned = wording_check.strip_phrases(cleaned, bases)
        causes = [*causes, *bases]
        insights = [i for i in insights if not wording_check.unsupported_bases(i, frames, state["question"])]
        insights = [wording_check.leaks(i) for i in insights if not wording_check._SELF_TALK_RE.search(i)]
        insights = [i for i in insights if not wording_check.unsupported_causes(i, vocab)]
    except Exception:
        log.warning("answer: wording check failed", exc_info=True)
        cleaned = summary
    if cleaned != summary:
        _step(state, "wording_check", time.perf_counter(), dropped_causes=causes[:3])
        summary = cleaned
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)
    # A corrected premise must quote the code's totals. 12 Nov: 'Why did installations in Agra drop last month ...'
    # -- the INVESTIGATION said 24,070 -> 34,757 (+44.4%), the answer quoted zone 'agra' (3,333 -> 3,899) as the
    # project. When the summary lacks the real current total, the answer is rebuilt from the investigation by code.
    try:
        rebuilt = _premise_summary(state.get("investigation"), summary, writing)
    except Exception:
        log.warning("answer: premise rebuild failed", exc_info=True)
        rebuilt = None
    if rebuilt:
        _step(state, "premise_rebuild", time.perf_counter())
        summary, insights = rebuilt, [i for i in insights if not number_check.unsupported(i, own)][:1]
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)
    # Bare result counts ('KASHI 15087') grouped like the tables (15,087) -- code only, exact result values only.
    grouped = number_check.group_digits(summary, frames)
    # Month-column dates written as '2026-10-01' -> 'Oct 2026', like the table (20 Nov). Before the bracket step, so
    # a partial month written as a date still gets its days.
    grouped = month_words(grouped, frames)
    # A partial month of the window carries its days, as in the table: 'Nov 2026 (partial)' / a bare 'Nov 2026' ->
    # 'Nov 2026 (1-19 Nov)' at its first mention (user, 20 Nov). Code only; the model wrote '(partial)' in the retest.
    grouped = _bracket_partial_months(grouped, spans)
    # Column names copied into the text ('installed_not_sat 184,657') -> the table's words (20 Nov). Code only.
    grouped = wording_check.plain_columns(grouped, frames, plan.get("labels"))
    if grouped != summary:
        summary = grouped
        if state.get("emit") is not None:
            _emit(state, "summary_replace", text=summary)
    insights = [wording_check.plain_columns(month_words(number_check.group_digits(i, frames), frames), frames,
                                            plan.get("labels")) for i in insights]
    if not (fmt or extras or analysis or inv_text or len(triage.get("parts") or []) > 1):
        # Only what was asked (user, 3 Dec): a clause / sentence / insight quoting only columns the question did
        # not name goes; the table below the answer keeps them. Code only, by figures -- any language.
        try:
            trimmed, trimmed_ins = _breakdown.trim_unasked(summary, insights, result.get("result"),
                                                           state["question"], plan.get("labels"))
            if trimmed != summary or len(trimmed_ins) != len(insights):
                _step(state, "only_asked", time.perf_counter(), insights_cut=len(insights) - len(trimmed_ins),
                      words_cut=len(summary.split()) - len(trimmed.split()))
                summary, insights = trimmed, trimmed_ins
                if state.get("emit") is not None:
                    _emit(state, "summary_replace", text=summary)
        except Exception:
            log.warning("answer: only-asked trim failed", exc_info=True)
    if writing == "en":
        # Clarity: an over-long sentence split at its clause joints (punctuation only); in the simple style, each
        # programme acronym spelled out at its first mention. Code only; figures never change.
        # Language quality first (checks/concise.py): fluff trimmed, repeated ideas merged, insights that only
        # restate the summary dropped. Lines / bullets / labels / tables stay; a figure is never lost.
        tight, tight_ins = concise.tighten(summary, insights)
        if tight != summary or len(tight_ins) != len(insights):
            _step(state, "concise", time.perf_counter(), words_cut=len(summary.split()) - len(tight.split()),
                  insights_cut=len(insights) - len(tight_ins))
        insights = tight_ins
        clear = readability.split_long(tight)
        expanded: list[str] = []
        if style == "simple":
            clear, expanded = readability.explain_jargon(clear)
        if not fmt:
            # A long one-block answer laid out: headline line, then bullets (a breakdown) or one sentence per line.
            clear = concise.layout(clear)
            if not (extras or analysis or inv_text or len(triage.get("parts") or []) > 1):
                # A breakdown result (one row per zone / OEM / month ...): headline + one bullet per row, by code
                # from the result (user, 3 Dec) -- presentation/breakdown.py.
                try:
                    clear = _breakdown.lay_out(clear, result.get("result"), plan.get("labels"), spans,
                                               f"{state['question']} || {triage['question']}")
                except Exception:
                    log.warning("answer: breakdown bullets failed", exc_info=True)
        if clear != summary:
            _step(state, "readability", time.perf_counter(), split=clear.count(".") - summary.count("."),
                  jargon=expanded or None)
            summary = clear
            if state.get("emit") is not None:
                _emit(state, "summary_replace", text=summary)
    if fmt:
        # Last, after every check that may cut sentences: the asked shape holds, and no extra insight lines
        # under an answer asked to be '3 bullets' / 'one line'.
        shaped = format_check.enforce(summary, fmt)
        insights = []
        if shaped != summary:
            _step(state, "format_enforce", time.perf_counter())
            summary = shaped
            if state.get("emit") is not None:
                _emit(state, "summary_replace", text=summary)
    # Sources of a data answer: built by code from what actually ran (never by the LLM).
    # The refresh time is the WFM gold snapshot's -- it says nothing about MDM tables.
    refreshed = answer_cache.current_version().split("|")[0] if state.get("agent") != "mdm" else ""
    try:
        fresh = freshness.check(plan.get("tables") or [], plan.get("sql"))
    except Exception:
        log.warning("answer: freshness check failed", exc_info=True)
        fresh = []
    state["citations"] = grounding.data_citations(plan, triage, f"{_tidy_ts(refreshed)} IST" if refreshed else None, fresh)
    stale = freshness.warnings(fresh)
    if stale:
        _step(state, "freshness", time.perf_counter(), stale=stale)
        state["warnings"] = [*(state.get("warnings") or []), *stale]
    # What the answer is really written in (models skip the LANGUAGE line now and then); a
    # mismatch with the target is translated afterwards (main._in_language).
    state["answer_language"] = language.written_in(" ".join([summary, *insights]), writing)
    return {"summary": summary, "insights": insights,
            "followups": _pick_followups(d.get("followups"), options), "source": res.model}

def _same_projects(turn: dict, triage: dict, summary: str = "") -> bool:
    """An earlier answer's figures back this answer only when that turn was about the same project(s) (or this one
    names none). 12 Nov: 'Sorry, I meant Kashi, not Triveni' -> 'Kashi installed 45,322 ... PRAYAGRAJ I led with
    14,973' -- Triveni's zones from the previous answer, passed by number_check as conversation figures."""
    from gmr_agents.checks.entity_check import _PROJECTS, _named
    now = _named(str(triage.get("question") or ""), _PROJECTS)
    then = _named(str(turn.get("resolved_question") or turn.get("question") or ""), _PROJECTS)
    # A comparison that names the earlier project ('... vs 23,150 in Kashi') may still quote it.
    said = {p for p in then - now if re.search(rf"\b{re.escape(p)}\b", summary, re.I)}  # the project's own name
    return not now or not then or then <= now or bool(said)


def _premise_summary(inv: dict | None, summary: str, writing: str | None) -> str | None:
    """The summary rewritten from the investigation's own figures when it corrects a premise ('why did X drop'
    when X rose) without quoting the real totals; None when the summary already quotes them."""
    if not inv or not inv.get("premise") or not inv.get("dimensions") or (writing or "en") != "en":
        return None
    d = inv["dimensions"][0]
    prev, curr, chg = d.get("total_prev"), d.get("total_curr"), d.get("change")
    if prev is None or curr is None or not chg:
        return None
    digits = re.sub(r"[^\d]", " ", summary)
    if str(int(round(curr))) in digits.replace(" ", "") or f"{curr:,.0f}" in summary:
        return None
    pct = f", {d['pct']:+.1f}%" if d.get("pct") is not None else ""
    out = [f"It did not {'fall' if chg > 0 else 'rise'} -- it {'rose' if chg > 0 else 'fell'} from {prev:,.0f} to "
           f"{curr:,.0f} ({chg:+,.0f}{pct})."]
    tops = [t for t in d.get("top") or [] if t.get("chg")][:3]
    if tops:
        out.append(f"By {d['by']}, the largest moves were " + ", ".join(
            f"{t['name']} ({t['prev']:,.0f} -> {t['curr']:,.0f}, {t['chg']:+,.0f})" for t in tops) + ".")
    lead = inv.get("lead")
    if lead and lead.get("by") != d["by"]:
        out.append(f"By {lead['by']}, {lead['name']} stands out ({lead['prev']:,.0f} -> {lead['curr']:,.0f}, "
                   f"{lead['share']:.0f}% of the change).")
    return " ".join(out)


def answer_system() -> str:
    """The answer system prompt with the SAT batch range and OEM names the catalog holds (catalog/known_values.py: no
    database call); a list the catalog does not have is left out, never guessed."""
    sats, oems = known_values.values()
    key = (tuple(sats), tuple(oems))
    if _SYSTEM_MEMO.get("key") != key:
        text = (_ANSWER_TEMPLATE.replace("<<SAT_BATCHES>>", f", {known_values.sat_range()}" if sats else "")
                .replace("<<OEMS>>", f" ({known_values.oem_list()})" if oems else ""))
        _SYSTEM_MEMO.update(key=key, text=text + "\n" + injection.UNTRUSTED_RULE)
    return _SYSTEM_MEMO["text"]


_SYSTEM_MEMO: dict = {}
# The prompt as rendered at import (tests, eval/model_bench); live calls use answer_system(), which follows catalog
# refreshes.
_ANSWER_SYSTEM = answer_system()
