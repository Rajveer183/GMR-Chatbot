"""Structured conversation state and the deterministic follow-up classifier (4 Dec 2026).

Nothing new is stored: the active state is rebuilt on each request from what every answered turn already keeps
(SessionStore.recent_turns -> {question, resolved_question, summary, context}; context written by
main._turn_context). Code only -- no LLM call, no query, well under a millisecond.

    state = active_state(prior_turns, places)      # what the conversation is about now, with provenance
    label = classify(message, prior_turns, places)  # {"type": ..., "cues": [...], "reference": bool}

Types: CONTINUE REFINE DRILL_DOWN ROLL_UP COMPARISON TREND RELATED NEW_TOPIC CLARIFICATION.

The label is a hint for code paths that need one (the no-context ask-back, result memory, the planner's
instruction on how to adapt the previous SQL, the dropped-filter check). The triage LLM call still resolves the
standalone question; the label is not sent to it. English, Hindi (Devanagari) and Hinglish cues are matched
directly, so the label does not depend on a translation.
"""

from __future__ import annotations

import re

TYPES = ("CONTINUE", "REFINE", "DRILL_DOWN", "ROLL_UP", "COMPARISON", "TREND", "RELATED", "NEW_TOPIC",
         "CLARIFICATION")

# Hinglish / Hindi cue words -> the English cue they stand for. Only cue words: the message is not translated.
_HINGLISH = (
    (r"\bsabse\s+(?:zyada|jyada|adhik|bada|badi|upar)\b|सबसे\s+(?:ज़्यादा|ज्यादा|अधिक)", " highest "),
    (r"\bsabse\s+(?:kam|kum|neeche|chhota|choti)\b|सबसे\s+कम", " lowest "),
    (r"\b(?:kis|kaun|konsa|kaunsa|konsi|kaunsi|kisme|kisne)\b|किस|कौन", " which "),
    (r"\b(?:pichle|pichhle|pichla|pichhla)\b|पिछले|पिछला", " last "),
    (r"\b(?:compare|tulna|muqabla|mukabla)\s+(?:karo|kare|kijiye|kar|karke)\b|तुलना|मुकाबला", " compare "),
    (r"\bse\s+compare\b", " compare "),
    (r"\b(?:isme|isme|ismein|isko|iska|iski|iske|usme|usmein|uska|uski|uske|unme|unmein|unka|unki|unke|inka|inki|"
     r"inke|inme|inmein|wahan|waha|vahan|yahan)\b|इसमें|इसका|इसकी|उसमें|उसका|उनका|इनका|वहाँ|वहां", " it "),
    (r"\b(?:dono|donon)\b|दोनों", " both "),
    (r"\b(?:sirf|keval|kewal|bas)\b|सिर्फ|केवल", " only "),
    (r"\b(?:kul|total)\s+(?:batao|bata|dikhao|do)\b|कुल", " total "),
    (r"\b(?:kyun|kyon|kyu|wajah|kaaran|karan)\b|क्यों|वजह|कारण", " why "),
    (r"\baur\s+(?=\w+\s+(?:ka|ki|ke|mein|me)\b)", " what about "),
    (r"\b(?:ka|ki|ke)\s+kya\b", " what about "),
    (r"\b(?:trend|rujhan)\s+(?:batao|dikhao)\b|रुझान", " trend "),
    (r"\b(?:mahine|mahina|month)\s+(?:wise|war|vaar)\b|महीनेवार|माहवार", " month-wise "),
    (r"\b(\w+)\s+(?:wise|war|vaar)\s+(?:batao|dikhao|do|chahiye)\b", r" \1-wise "),
    (r"\b(?:aur|zyada)\s+(?:detail|vistar)\b|विस्तार", " in detail "),
)

# A reference to something said before: pronouns / demonstratives with no noun of their own, 'same', 'both',
# 'the one', bare 'and X?'. 'this month' / 'this year' / 'that day' name a period, not a reference.
_REFERENCE_RE = re.compile(
    r"\b(?:it|its|it's|them|they|their|theirs|those|these|both|same|the one|the ones|which one|which ones|"
    r"the (?:lowest|highest|worst|best|top|bottom|first|second|last|previous|above) (?:one|ones)|"
    r"(?:that|this)(?!\s+(?:month|week|year|quarter|day|morning|time|fy|financial))(?:\s+\w+)?|"
    r"further|instead|also|as well|of those|among them|break (?:it|that|this) down)\b|^\s*(?:and|what about|how about)\b",
    re.I)
_ROLL_UP_RE = re.compile(r"\b(?:(?:the|a|just the|only the|one|overall|grand) total|total instead|in total|overall"
                         r"(?: figure| number)?|sum (?:it|them|this) up|roll (?:it )?up|without (?:the )?(?:breakdown|"
                         r"split)|not (?:by|per) \w+|combined|all together|altogether)\b", re.I)
_DRILL_RE = re.compile(r"\b(?:break (?:it|that|this|them|these|those)?\s*down|breakdown|drill[- ]?down|further|deeper|"
                       r"in (?:more |full )?detail|split (?:it|that|this|them)?\s*(?:by|into)|details?)\b", re.I)
_COMPARE_RE = re.compile(r"\b(?:compare|compared|comparison|vs\.?|versus|against|both|difference|how does (?:it|that|"
                         r"this) compare|than (?:last|previous|the previous)|same period|side by side)\b", re.I)
_TREND_RE = re.compile(r"\b(?:trend|trends|over time|over the last|month[- ]?(?:wise|on[- ]month)|monthly|weekly|"
                       r"daily|day[- ]?wise|week[- ]?wise|last \d+ (?:days|weeks|months)|since|growth|"
                       r"(?:rising|falling|increasing|decreasing))\b", re.I)
_SUPERLATIVE = (r"(?:highest|lowest|most|least|max(?:imum)?|min(?:imum)?|top|bottom|best|worst|biggest|smallest|"
                r"largest)")
_ANALYZE_RE = re.compile(rf"\b(?:which|who|what)\b.*\b{_SUPERLATIVE}\b|\b{_SUPERLATIVE}\b.*\b(?:which|who)\b|"
                         r"\brank\b|\branking\b", re.I)
_WHY_RE = re.compile(r"\b(?:why|reason|reasons|cause|causes|because|explain)\b", re.I)
_FILTER_RE = re.compile(r"\b(?:only|just|exclude|excluding|except|without|leave out|remove|limit (?:it |this |that )?to|"
                        r"older than|newer than|more than|less than|fewer than|above|below|over|under|at least|"
                        r"at most|greater than|pending|open|closed|wale|wali|vale|vali)\b|[<>]=?\s*\d", re.I)

_SERIAL_RE = re.compile(r"\b(?=[A-Za-z]{0,4}\d)[A-Za-z0-9]{6,14}\b")  # a meter serial / consumer / feeder code
_RANK = {"project": 0, "discom": 0, "cluster": 0, "zone": 1, "circle": 2, "division": 3, "sub_division": 4,
         "substation": 5, "feeder": 6, "dt": 7, "consumer": 8, "meter": 8}
_TIME_LEVELS = {"month", "week", "day"}


def normalize(message: str) -> str:
    """The message with Hinglish / Hindi cue words replaced by English cue words (cue matching only)."""
    text = f" {message or ''} "
    for rx, cue in _HINGLISH:
        text = re.sub(rx, cue, text, flags=re.I)
    return " ".join(text.split())


def _measure_re():
    from gmr_agents.agents.router.triage import _MEASURE_RE  # lazy: triage imports resolvers
    return _MEASURE_RE


def _measures(text: str) -> set[str]:
    return {m.group(0).lower()[:6] for m in _measure_re().finditer(text or "")}


def latest_data_turn(prior_turns: list[dict] | None) -> dict | None:
    """The latest turn that answered from the data (the one a follow-up continues), or None."""
    for turn in reversed((prior_turns or [])[-4:]):
        if (turn.get("context") or {}).get("domain") not in (None, "", "memory"):
            return turn
    return None


def _found_places(text: str, places: dict[str, str] | None) -> dict[str, str]:
    from gmr_agents.resolvers import scope
    return scope.found(text, places or {})


def active_state(prior_turns: list[dict] | None, places: dict[str, str] | None = None) -> dict:
    """What the conversation is about now. Every entity carries its provenance:
    {"value", "level", "turn" (1 = oldest recalled), "source": "user" (the user typed it) | "resolved" (filled in
    from context by the resolver) | "answer" (singled out by the answer)}. {} when there is no data turn."""
    from gmr_agents.resolvers import query_encoder

    turns = list(prior_turns or [])
    latest = latest_data_turn(turns)
    if latest is None:
        return {}
    idx = turns.index(latest) + 1
    ctx = latest.get("context") or {}
    asked = str(latest.get("question") or "")
    resolved = str(latest.get("resolved_question") or asked)
    src = lambda name: "user" if name.lower() in asked.lower() else "resolved"  # noqa: E731
    enc = query_encoder.encode(resolved)
    earlier = next((t for t in reversed(turns[:idx - 1]) if (t.get("context") or {}).get("domain")
                    not in (None, "", "memory")), None)
    state = {
        "turn": idx,
        "domain": ctx.get("domain"),
        "topic": (ctx.get("topics") or [None])[0],  # [] on routed / memory turns
        "previous_topic": (((earlier or {}).get("context") or {}).get("topics") or [None])[0],
        "question": resolved,
        "answer": str(latest.get("summary") or "")[:220],
        "sql": ctx.get("sql"),
        "tables": sorted(set(re.findall(r"\b[a-z_]+\.([a-z0-9_]+)", str(ctx.get("sql") or "").lower()))),
        "filters": list(ctx.get("filters") or []),
        "group_by": list(ctx.get("group_by") or []),
        "breakdown": [b for b in enc.get("breakdown_by") or []],
        "places": [{"value": n, "level": lvl, "turn": idx, "source": src(n)}
                   for n, lvl in _found_places(resolved, places).items()],
        "period": {k: enc[k] for k in ("relative_period", "months", "years", "dates") if enc.get(k)},
        "result": {k: ctx[k] for k in ("key_column", "ranks", "complete", "row_count") if k in ctx},
        "language": ctx.get("language"),
    }
    if ctx.get("singled_out"):
        state["places"].append({"value": ctx["singled_out"], "level": (ctx.get("ranks") or {}).get("label"),
                                "turn": idx, "source": "answer"})
    last = turns[-1]
    if last is not latest and not (last.get("context") or {}).get("domain") and str(last.get("summary") or "").rstrip().endswith("?"):
        state["pending_clarification"] = str(last.get("summary"))[:220]
    return {k: v for k, v in state.items() if v not in (None, [], {}, "")}


_CUE_WORDS = set("""highest lowest which why reason trend compare total instead only just older newer pending open
closed greater less fewer above below least most top bottom first second whole show batao dikhao karo hai hain kitne
kitna kitni wale wali mein me ka ki ke se aur bhi please one ones it""".split())


def _novel_words(low: str, prev_q: str, named: dict) -> set[str]:
    """Content words of the message that neither the previous question nor the cue lexicon has."""
    from gmr_agents.agents.router.triage import _content_words  # lazy: triage imports resolvers
    place_words = {w for n in named for w in re.findall(r"[a-z]+", n.lower())}
    return {w for w in _content_words(low) - _content_words(prev_q) - _CUE_WORDS - place_words
            if not w.isdigit() and len(w) >= 2}


def _breakdown_levels(text: str) -> list[str]:
    from gmr_agents.resolvers import query_encoder
    return list(query_encoder.encode(text).get("breakdown_by") or [])


def classify(message: str, prior_turns: list[dict] | None, places: dict[str, str] | None = None) -> dict:
    """The follow-up type of `message` against the conversation so far, by code. Returns
    {"type", "cues": [...why...], "reference": bool}."""
    text = normalize(message)
    low = text.lower()
    reference = bool(_REFERENCE_RE.search(low))
    own_measures = _measures(text)
    latest = latest_data_turn(prior_turns)
    cues: list[str] = []

    if latest is None:
        # Nothing to continue (a new chat, an expired / unknown session, or only small talk so far).
        # Only when the reference is all the message has: 'How many consumers are confirmed on their declared
        # feeder?' / 'AL1595117 check about this' / 'substation of this meter WATER WORKS' are complete on their own
        # (replay 4 Dec: 4 of 56 would have been asked back).
        if (reference and not own_measures and len(low.split()) <= 10 and not _SERIAL_RE.search(message or "")
                and len(_novel_words(low, "", {})) <= 1):
            return {"type": "CLARIFICATION", "cues": ["reference with no earlier data turn"], "reference": True}
        return {"type": "NEW_TOPIC", "cues": ["no earlier data turn"], "reference": reference}

    prev_q = str(latest.get("resolved_question") or latest.get("question") or "")
    prev_measures = _measures(prev_q)
    new_measures = own_measures - prev_measures
    levels = _breakdown_levels(text)
    space_levels = [lv for lv in levels if lv not in _TIME_LEVELS]
    prev_levels = [lv for lv in _breakdown_levels(prev_q) if lv not in _TIME_LEVELS] or \
        [str(g).lower() for g in ((latest.get("context") or {}).get("group_by") or [])]
    named = _found_places(text, places)
    prev_named = _found_places(prev_q, places)
    words = len(low.split())

    if new_measures:
        cues.append(f"new measure {sorted(new_measures)}")
        # A different measure on the thing just discussed ('outages on that feeder', 'its SAT') is related; a
        # complete question about something else is a new topic.
        if reference or (words <= 6 and not named):
            return {"type": "RELATED", "cues": cues + ["refers back"], "reference": reference}
        return {"type": "NEW_TOPIC", "cues": cues, "reference": reference}
    if own_measures and not reference and words >= 7 and not (named and named.keys() & prev_named.keys()):
        # A complete question that happens to share the measure: still answered on its own.
        if not (_COMPARE_RE.search(low) or _ROLL_UP_RE.search(low) or levels):
            return {"type": "NEW_TOPIC", "cues": ["complete question"], "reference": False}

    novel = _novel_words(low, prev_q, named)
    if not reference and len(novel) >= 2 and words >= 5:
        # 'What is the DI to agency average time for kashi?' after an installation-to-SAT time: its own ask in words
        # the measure lexicon does not know -- complete on its own (log replay 4 Dec: 7 such were typed REFINE).
        return {"type": "NEW_TOPIC", "cues": [f"own words {sorted(novel)[:4]}"], "reference": False}
    if _ROLL_UP_RE.search(low):
        return {"type": "ROLL_UP", "cues": ["total / overall asked"], "reference": reference}
    if space_levels:
        finer = [lv for lv in space_levels if _RANK.get(lv, 9) > max((_RANK.get(p, 0) for p in prev_levels), default=-1)]
        if prev_levels and not finer:
            return {"type": "ROLL_UP", "cues": [f"coarser level {space_levels}"], "reference": reference}
        return {"type": "DRILL_DOWN", "cues": [f"level {space_levels}"], "reference": reference}
    if _TREND_RE.search(low) or (levels and set(levels) <= _TIME_LEVELS):
        return {"type": "TREND", "cues": ["over time"], "reference": reference}
    if _COMPARE_RE.search(low):
        return {"type": "COMPARISON", "cues": ["compare"], "reference": reference}
    if _DRILL_RE.search(low):
        return {"type": "DRILL_DOWN", "cues": ["break down / detail"], "reference": reference}
    if named and set(named) - set(prev_named):
        return {"type": "REFINE", "cues": [f"place {sorted(set(named) - set(prev_named))}"], "reference": reference}
    if _ANALYZE_RE.search(low) or _WHY_RE.search(low):
        return {"type": "CONTINUE", "cues": ["question about the answer"], "reference": reference}
    if _FILTER_RE.search(low):
        return {"type": "REFINE", "cues": ["filter"], "reference": reference}
    if reference or words <= 5:
        return {"type": "CONTINUE", "cues": ["short / refers back"], "reference": reference}
    return {"type": "NEW_TOPIC", "cues": ["nothing carried"], "reference": False}
