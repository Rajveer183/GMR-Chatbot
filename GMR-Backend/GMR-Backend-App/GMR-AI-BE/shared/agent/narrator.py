"""Facts -> prose, deterministically.

No LLM writes any part of the summary, insights, or followups here -- every
value in the fact sheet is already computed and formatted by
backend/agent/shape.py, so `_template_answer` only ever arranges those
verbatim values into a sentence. There is nothing to verify against
hallucination the way an LLM-written answer would need: a template can't
invent a number it was never given.

This app's two LLM providers are scoped narrowly and don't overlap:
OpenAI's only job is generating SQL (backend/agent/sql_planner.py) plus an
optional phrasing-only polish pass below (_llm_polish, numerically
validated before it's trusted); Groq's only job is turning this module's
already-decided text into speech for the "Play" button (backend/llm.py::
text_to_speech) -- neither one decides what number the summary reports.
"""

from __future__ import annotations

import json
import re
from typing import Any

from shared import config, openai_llm
from shared.agent.shape import MAX_PER_ENTITY_KPIS
from shared.profiler import SchemaProfile

# A question opening with an auxiliary/helping verb ("Is there...", "Does X
# map to...", "Will...", "Have any...") is a yes/no question in English
# grammar, and the honest, correct way to open its answer is with a direct
# "Yes"/"No" -- not "Found 2 results:" or "The query returned 2 rows.",
# which technically contains the same information but never actually
# answers the question as asked.
_YES_NO_STARTERS = {
    "is", "are", "was", "were", "am",
    "do", "does", "did",
    "will", "would", "shall", "should",
    "can", "could",
    "may", "might", "must",
    "has", "have", "had",
}


def _leading_word(text: str) -> str:
    text = text.strip()
    return text.split(None, 1)[0].strip("?.,!:;\"'()").lower() if text else ""


def _is_yes_no_question(question: str) -> bool:
    """Checks not just the question's very first word, but also the word
    right after its first comma -- a yes/no question very often opens with
    an introductory clause before the actual auxiliary verb ('For IO NO
    "1305" (Bharat Forge Infrastructure), DOES it have a matching row...?',
    'Given the current filters, IS there...?'). Checking only word #1 misses
    this whole common phrasing, which is exactly as much a yes/no question
    as one that leads with the verb."""
    if _leading_word(question) in _YES_NO_STARTERS:
        return True
    if "," in question:
        after_comma = question.split(",", 1)[1]
        if _leading_word(after_comma) in _YES_NO_STARTERS:
            return True
    return False


def _current_table_names(plan: dict, fact_sheet: dict) -> set[str]:
    """Identifies which table(s) this answer actually came from, so the
    deterministic followup builder below can prefer a same-topic question
    first. `plan["tables"]` is exact for the SQL engine; `fact_sheet
    ["source_file"]` (built by backend/agent/shape.py::build_fact_sheet's
    `dataset_name`) is the pandas-engine's display name -- checking both
    covers either engine without either needing to know about the other."""
    names = set(plan.get("tables") or [])
    for part in str(fact_sheet.get("source_file") or "").split(","):
        part = part.strip()
        if part:
            names.add(part)
    return names


def _generic_question_for_table(profile: SchemaProfile) -> str | None:
    dimension = profile.default_dimension()
    if profile.measures:
        measure_label = profile.label(profile.measures[0]).title()
        if dimension:
            return f"What is the total {measure_label} by {profile.label(dimension).title()}?"
        return f"What is the total {measure_label}?"
    if dimension:
        return f"How many distinct {profile.label(dimension).title()} are there?"
    return None


def _deterministic_followups(
    datasets: list[Any], plan: dict, fact_sheet: dict, *, limit: int = 3
) -> list[str]:
    """Real, always-answerable questions built directly from each table's own
    measures/dimensions -- genuine by construction, never vague or
    ungrounded, since every one names an actual column. The current
    table's own table is tried first (stays on-topic with the answer just
    given); the rest span the other loaded tables, so suggestions aren't
    confined to whichever one table this particular answer happened to
    come from."""
    if not datasets:
        return []
    current = _current_table_names(plan, fact_sheet)
    ordered = sorted(
        datasets, key=lambda d: not (d.dataset_id in current or d.display_name in current)
    )
    out: list[str] = []
    for d in ordered:
        question = _generic_question_for_table(d.profile)
        if question and question not in out:
            out.append(question)
        if len(out) >= limit:
            break
    return out


def _sort_order(plan: dict) -> str:
    """The pandas engine (backend/agent/planner.py) stores this as a flat
    plan["sort_order"] ("asc"/"desc"); the SQL engine (backend/agent/
    sql_planner.py) nests it as plan["sort"] = {"alias":..., "order":...}
    instead -- two different shapes for the same concept. Checking
    plan.get("sort_order") alone (what this used to do) silently always fell
    through to the "desc" default for every SQL-engine plan, regardless of
    the query's real direction -- verified in practice: "which project has
    the biggest LOSS" (found via ORDER BY profit_loss ASC, i.e. the most
    negative value) was described as having the "highest" profit/loss,
    backwards from what actually happened."""
    sql_sort = plan.get("sort")
    if isinstance(sql_sort, dict) and sql_sort.get("order"):
        return str(sql_sort["order"]).strip().lower()
    return str(plan.get("sort_order") or "desc").strip().lower()


def _headline_agg(plan: dict) -> str | None:
    """The SQL engine's `measure` label (fact_sheet["answer"]["measure"]) is
    just profile.label() of whatever column the headline metric counted/
    summed/etc -- for a COUNT, that's the column literally named in
    COUNT(col) (e.g. "io_no" for COUNT(io_no)), not a description of the
    aggregation itself. Without knowing the agg, the template can't tell
    "the SUM of REVENUE is 500" (measure IS a total, reads fine) apart from
    "the COUNT of IO NO is 4,724" (measure is a per-row identifier being
    tallied, NOT itself equal to 4,724 -- "IO NO is 4,724" reads as if the
    identifier IS that number, verified confusing in practice). Looks up
    the metric behind whichever alias the plan actually reports as its
    headline, so the phrasing can special-case a count.

    Only the SQL engine's plan shape has "metrics" as a list of dicts with
    an "alias" key -- the pandas fallback engine (backend/agent/planner.py)
    builds "metrics" as a plain list of column-name STRINGS and never sets
    "headline_alias" at all. Calling `.get()` on one of those strings raised
    an uncaught AttributeError all the way to an HTTP 500 for every pandas-
    engine single_value/ranking answer (the two most common shapes) --
    verified in practice, and a real risk any time OpenAI is unavailable
    (network blip, quota) and the app falls back to this engine mid-demo."""
    alias = plan.get("headline_alias")
    for m in plan.get("metrics") or []:
        if not isinstance(m, dict):
            continue
        if m.get("alias") == alias:
            return str(m.get("agg") or "").strip().lower() or None
    return None


def _template_answer(fact_sheet: dict, plan: dict, question: str = "") -> str:
    """The entire summary-writing logic. Must read like a sentence a person
    wrote, using only values already sitting in the fact sheet."""
    answer = fact_sheet.get("answer")
    rows = fact_sheet.get("result_row_count") or 0
    groups = fact_sheet.get("total_groups_available") or 0
    order = "lowest" if _sort_order(plan) == "asc" else "highest"
    yes_no = _is_yes_no_question(question)

    comparison_rows = fact_sheet.get("top_rows") or []
    if (
        plan.get("answer_kind") == "comparison"
        and comparison_rows
        and len(comparison_rows) <= MAX_PER_ENTITY_KPIS
    ):
        # A comparison naming a HANDFUL of specific entities wants EACH of
        # their values stated, not one crowned "winner" -- shape.py/
        # sql_executor.py still build a single `answer` headline from the
        # top row (every answer_kind does), but reusing the generic ranking
        # phrasing here ("X has the highest Y at Z. It leads N entries in
        # total") reads as if only one entity mattered and silently drops
        # the rest, including a genuinely meaningful 0 for an entity that
        # has none of the measure (verified in practice: "profit/loss of
        # HEEP-Haridwar, HPVP-Visakhapatnam" -- the second unit's real 0
        # never appeared in the sentence at all). List every named entity's
        # own value instead -- but ONLY up to the same small-N cap
        # build_blocks uses for one-KPI-per-entity (MAX_PER_ENTITY_KPIS):
        # OpenAI also tags a full "here's the whole Top-10 breakdown"-style
        # answer as answer_kind="comparison", and that shape has no small,
        # fixed set of named entities at all -- listing all 10+ rows inline
        # in one sentence is far worse than the generic phrasing below, so
        # this branch intentionally does not apply past that cap.
        #
        # Joining just the VALUES ("BAP-Ranipet / 12.5 / 1305") discards the
        # labels shape.py::_row_values already computed as the dict keys --
        # with 2+ columns a non-technical reader has no way to tell which
        # number is which (is 1305 a second money figure, or an ID?).
        # Keying each value by its own label removes that ambiguity
        # regardless of column count.
        listed = "; ".join(", ".join(f"{k}: {v}" for k, v in row.items()) for row in comparison_rows)
        prefix = "Yes, " if yes_no else ""
        return f"{prefix}{listed}."

    if not answer:
        if rows == 0:
            if yes_no:
                return "No -- nothing in the loaded data matches that request."
            return "Nothing in the loaded data matches that request."
        top_rows = fact_sheet.get("top_rows")
        if top_rows:
            # A plain multi-row listing has no single headline value to name
            # (e.g. "does unit code X map to more than one name" -- no
            # aggregation, just a set of rows) -- list what was actually
            # found instead of a content-free row count. Keyed by label (not
            # a bare " / "-joined value list) so a multi-column row is never
            # ambiguous about which number is which.
            listed = "; ".join(", ".join(f"{k}: {v}" for k, v in row.items()) for row in top_rows)
            opener = "Yes," if yes_no else "Found"
            if rows > len(top_rows):
                return f"{opener} {rows} results, including: {listed}."
            return f"{opener} {rows} result{'s' if rows != 1 else ''}: {listed}."
        values = fact_sheet.get("values")
        if values:
            # build_fact_sheet (backend/agent/shape.py) puts a lone matching
            # row here instead of top_rows whenever the result has exactly
            # one row and no aggregation was computed (a detail_record /
            # single-row list_records answer, e.g. "is BAP-Ranipet doing
            # well" or "any test data in here"). Before this branch existed,
            # that row's real data -- correct and already sitting in the
            # fact sheet -- was silently dropped in favor of "The query
            # returned 1 rows.", which answers nothing. Keyed by label, same
            # reason as the top_rows branch above.
            listed = ", ".join(f"{k}: {v}" for k, v in values.items())
            opener = "Yes," if yes_no else "Found"
            return f"{opener} 1 result: {listed}."
        return f"The query returned {rows} rows."

    label = answer.get("label")
    value = answer.get("value")
    measure = answer.get("measure")
    yes_prefix = "Yes -- " if yes_no else ""
    is_count = _headline_agg(plan) == "count"

    if plan.get("group_by"):
        # gmr_agents-only: set by athena_guard.py::_detect_implicit_all_time_scope
        # when this ranking/single_value answer aggregated (MAX/MIN/SUM/AVG/
        # COUNT) across a table that has a date column, with no date filter
        # and no date in GROUP BY -- e.g. "which feeder has the worst SAIFI"
        # with no period named answers with that feeder's all-time peak, not
        # a specific date's value. A legitimate way to answer (verified
        # live -- not an arbitrary-row bug), but the time scope is otherwise
        # never stated anywhere in the sentence, which is its own way of
        # silently answering a different, narrower question than it looks
        # like it did. backend/'s SQLite plans never set this key, so this
        # is always False (no-op) on that side.
        all_time_prefix = "across all recorded dates, " if plan.get("implicit_all_time_scope") else ""
        if is_count:
            # "has the highest IO NO at 76" describes IO_NO itself as
            # having a value, when what's actually true is that this group
            # has the most IO_NO ROWS -- "most"/"fewest" plus "records"
            # names the tally instead of implying the identifier column is
            # the number.
            count_word = "fewest" if order == "lowest" else "most"
            sentence = f"{yes_prefix}{all_time_prefix}{label} has the {count_word} {measure} records at {value}."
        else:
            sentence = f"{yes_prefix}{all_time_prefix}{label} has the {order} {measure} at {value}."
        if groups > 1:
            sentence += f" It leads {groups} entries in total"
            if rows and rows < groups:
                sentence += f", of which the top {rows} are shown"
            sentence += "."
        # Only the "across all recorded dates" prefix (lowercase, so it also
        # reads correctly stitched after "Yes -- ") can leave the sentence
        # starting with a lowercase letter -- capitalize the first character
        # to fix that; idempotent when the sentence already starts upper.
        return sentence[:1].upper() + sentence[1:] if sentence else sentence

    if is_count:
        plural = str(value).replace(",", "") != "1"
        opener = "Yes --" if yes_no else "Found"
        return f"{opener} {value} matching {measure} record{'s' if plural else ''}."

    return f"{yes_prefix}{measure} is {value}."


_NUMERIC_TOKEN_RE = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b")


def _extract_numeric_tokens(text: str) -> list[str]:
    return _NUMERIC_TOKEN_RE.findall(text or "")


def _validate_polished_summary(template_summary: str, polished_summary: str, question: str, fact_sheet: dict) -> bool:
    """A polished summary may use any number that traces back to a TRUSTED
    source: the deterministic template itself, the user's OWN question
    text (restating a date/threshold/count the user already named back to
    them isn't hallucination -- it's the whole point of the fix this
    exists for), or the structured fact sheet (every number this app
    actually computed, including each filter's own bounding value).

    Was previously exact multiset equality against the template ALONE --
    verified too strict for what this function is now asked to do:
    letting the polish step weave the question's own filters (a date, a
    zone, a threshold) into the sentence, e.g. "How many ... as of 20
    September 2026?" needed to be able to say "as of September 20, 2026"
    in the answer, but "20" and "2026" appear nowhere in the bare template
    ("Meter Count is 428,492."), so the old check rejected every such
    rewrite outright. Still rejects any number that isn't traceable to
    ANY of these three trusted sources, so a genuinely fabricated number
    is still caught exactly as before -- this loosens WHERE a legitimate
    number may come from, not whether one still has to come from
    somewhere real."""
    trusted_text = f"{template_summary}\n{question}\n{json.dumps(fact_sheet, default=str)}"
    trusted_numbers = set(_extract_numeric_tokens(trusted_text))
    polished_numbers = set(_extract_numeric_tokens(polished_summary))
    return polished_numbers <= trusted_numbers


def _llm_polish(template_summary: str, fact_sheet: dict, question: str) -> str | None:
    if not config.OPENAI_ENABLED or not openai_llm.available():
        return None

    prompt = (
        "Rewrite the following summary so it reads as a direct, natural answer "
        "to the ORIGINAL QUESTION below -- not just a generic restatement of the "
        "number. If the question named a specific constraint (a zone/circle, a "
        "date or date range, a category, a status like \"pending\"/\"active\"/"
        "\"unassigned\"), weave that same constraint into the sentence so the "
        "answer clearly reads as relevant to what was actually asked, not a "
        "bare fact. Example: given the question \"How many consumer meters "
        "currently have SAT pending as of 20 September 2026?\" and the summary "
        "\"Meter Count is 428,492.\", a good rewrite is \"As of 20 September "
        "2026, 428,492 consumer meters currently have SAT pending.\" -- restated "
        "in the question's own terms, not just the bare number.\n\n"
        "You are ENRICHING the summary with the question's own context, never "
        "shortening it -- every fact, clause, and number already in the SUMMARY "
        "below (including a trailing sentence like \"It leads N entries in "
        "total\") MUST still be present in your rewrite, just possibly "
        "reworded; dropping any of them is as wrong as inventing a new one. But "
        "state the SAME headline number only ONCE -- weave the question's "
        "constraint (the zone/date/category) into the SAME clause that states "
        "the number, don't restate the number a second time in a trailing "
        "\"found as ... records\" clause (e.g. write \"There are 8,472 "
        "complaints in the VARANASI II zone.\", never \"There are 8,472 "
        "complaints in the VARANASI II zone, found as 8,472 matching "
        "records.\").\n\n"
        "Do NOT add, remove, change, or round any number. Do NOT introduce any "
        "name, entity, date, or fact that is not ALREADY present somewhere in "
        "the ORIGINAL QUESTION, the SUMMARY, or the FACT_SHEET below -- you may "
        "only restate what's already there, in the question's own words, never "
        "invent something new. Return JSON: {\"summary\": \"...\"}\n\n"
        "ORIGINAL QUESTION:\n"
        f"{question}\n\n"
        "SUMMARY:\n"
        f"{template_summary}\n\n"
        "FACT_SHEET:\n"
        f"{json.dumps(fact_sheet, default=str, indent=2)}\n"
    )

    response = openai_llm.chat_json(prompt, temperature=0.0)
    if not isinstance(response, dict):
        return None

    summary = response.get("summary")
    if not isinstance(summary, str):
        return None

    if not _validate_polished_summary(template_summary, summary, question, fact_sheet):
        return None

    return summary


def narrate(
    question: str,
    fact_sheet: dict,
    plan: dict,
    *,
    style: str,
    datasets: list[Any] | None = None,
) -> dict[str, Any]:
    """Returns ``{"summary", "insights", "followups", "source"}``. `style` is
    accepted for interface compatibility with the caller (backend/agent/
    graph.py) but unused -- the deterministic template writes the same
    sentence regardless of desired verbosity; there is no LLM call left here
    to steer with it. `question` IS used, to open a yes/no question's
    answer with a direct "Yes"/"No"."""
    del style
    datasets = datasets or []
    summary = _template_answer(fact_sheet, plan, question)
    if config.OPENAI_ENABLED:
        polished = _llm_polish(summary, fact_sheet, question)
        if polished:
            summary = polished
    return {
        "summary": summary,
        "insights": [],
        "followups": _deterministic_followups(datasets, plan, fact_sheet),
        "source": "template",
    }
