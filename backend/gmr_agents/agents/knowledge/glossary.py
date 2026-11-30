"""Glossary: a plain definition question ('What is block load?', 'What does DTR mean?', 'SAT full form',
'PMPM kya hai') answered by code from catalog/data/glossary.yaml -- no LLM call, no retrieval, no database.

Called first in understand_node (agents/router/agent.py). It answers ONLY when the WHOLE message is a definition ask
about ONE glossary term; anything else in the message (a place, a period, a number, a second term, 'how many', 'how is
it calculated', 'why') leaves the question to the normal pipeline untouched -- `match()` returns None and nothing
else runs. The answer is written in English; main._in_language translates it when the user asked in another language.

Switch: GLOSSARY_ENABLED=0 turns it off (default on; read here so no .env change is needed).
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import threading
import time
from functools import lru_cache
from typing import Any

import yaml

log = logging.getLogger("gmr_agents.glossary")
_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "catalog", "data", "glossary.yaml")
_lock = threading.Lock()
_loaded: tuple[float, dict] | None = None  # (file mtime, data) -- reloaded when the file changes, like the catalog


def enabled() -> bool:
    return os.environ.get("GLOSSARY_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


def _norm(text: str) -> str:
    text = str(text or "").lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[\"`]", " ", text)
    text = re.sub(r"[^a-z0-9&%'/+\- ]", " ", text)
    return " ".join(text.split())


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9&%]", "", text)


_EMPTY = {"terms": {}, "aliases": {}, "compact": {}}


def _data() -> dict:
    """The parsed glossary, cached per file version. A broken or missing file is logged ONCE per version and
    behaves as an empty glossary (every question goes to the normal pipeline) -- never re-parsed per question."""
    global _loaded
    try:
        mtime = os.path.getmtime(_PATH)
    except OSError:
        mtime = -1.0
    if _loaded is None or _loaded[0] != mtime:
        with _lock:
            if _loaded is None or _loaded[0] != mtime:
                try:
                    with open(_PATH, encoding="utf-8") as fh:
                        raw = yaml.safe_load(fh) or {}
                except Exception as exc:
                    log.warning("glossary.yaml not loaded (%s) -- definition questions take the normal path", exc)
                    _loaded = (mtime, _EMPTY)
                    _fuzzy.cache_clear()
                    return _EMPTY
                terms = raw.get("terms") or {}
                aliases: dict[str, str] = {}
                for tid, t in terms.items():
                    for a in [tid.replace("_", " "), t.get("term", ""), *(t.get("aliases") or [])]:
                        key = _norm(a)
                        if key:
                            aliases.setdefault(key, tid)  # first entry wins; the test keeps aliases unique
                compact = {}
                for key, tid in aliases.items():
                    compact.setdefault(_compact(key), tid)
                _loaded = (mtime, {"terms": terms, "aliases": aliases, "compact": compact})
                _fuzzy.cache_clear()
    return _loaded[1]


def terms() -> dict[str, dict]:
    return _data()["terms"]


# --------------------------------------------------------------------------- #
# Recognising a definition ask
# --------------------------------------------------------------------------- #

_LEAD = (r"^(?:(?:hi|hello|hey|ok|okay)\s+)?(?:(?:please|pls|plz|kindly)\s+)?"
         r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+|pls\s+)?)?(?:(?:tell|explain\s+to)\s+me\s*(?:,|:|-)?\s*)?")

# Wording that can only mean "define it" -- used for every term.
_STRONG = [re.compile(_LEAD + p + r"$") for p in (
    r"what\s+(?:does|do)\s+(?:the\s+)?(?:term\s+|word\s+|abbreviation\s+|acronym\s+|short\s+form\s+)?(?P<t>.+?)\s+"
    r"(?:mean|means|stand\s+for|stands\s+for|refer\s+to|refers\s+to|signify)(?:\s+(?:here|exactly))?",
    r"(?:define|definition\s+of|meaning\s+of|full\s+form\s+of|expansion\s+of|abbreviation\s+of)\s+(?P<t>.+)",
    r"what(?:'s|\s+is)\s+(?:the\s+)?(?:meaning|definition|full\s+form|expansion)\s+of\s+(?P<t>.+)",
    r"what\s+is\s+meant\s+by\s+(?P<t>.+)",
    r"what\s+do\s+you\s+mean\s+by\s+(?P<t>.+)",
    r"(?P<t>.+?)\s+(?:meaning|full\s+form|definition|stands\s+for|ka\s+matlab(?:\s+kya\s+(?:hai|hota\s+hai|h))?|"
    r"matlab\s+kya\s+(?:hai|hota\s+hai|h)|ka\s+full\s+form(?:\s+kya\s+hai)?|ka\s+arth(?:\s+kya\s+hai)?)",
)]

# Wording that is a definition for a concept ('What is SAT?') but usually asks for the value of a metric ('What is
# the defect rate?') -- used for concept terms only.
_WEAK = [re.compile(_LEAD + p + r"$") for p in (
    r"(?:what|wat|wht|whats|what's)\s*(?:is|are|'s|s)?\s+(?P<art>(?:the|a|an)\s+)?(?P<t>.+)",
    r"(?:explain|describe)\s+(?P<art>(?:the|a|an)\s+)?(?:term\s+|concept\s+(?:of\s+)?)?(?P<t>.+?)(?:\s+(?:briefly|in\s+short|in\s+brief|in\s+simple\s+(?:words|terms)))?",
    r"(?P<t>.+?)\s+(?:kya\s+(?:hai|hain|hota\s+hai|hote\s+hain|h|he)|kise\s+kehte\s+hain|kisko\s+kehte\s+hain)",
)]

_TERM_HEAD = re.compile(r"^(?:the|a|an|term|word|abbreviation|acronym|short form)\s+")
_TERM_TAIL = re.compile(r"\s+(?:in\s+(?:gmr|this\s+programme|this\s+program|smart\s+metering|electricity|the\s+power\s+sector|"
                        r"power\s+sector|simple\s+(?:words|terms)|short|brief)|briefly|exactly|actually|term|abbreviation|"
                        r"acronym|stands?\s+for|means?)$")


@lru_cache(maxsize=1024)
def _fuzzy(term: str) -> str | None:
    """One typo in a long term ('block lod', 'site acceptence test'): the single best alias at ratio >= 0.9."""
    if len(term) < 6 or len(term) > 40 or term.count(" ") > 4 or re.search(r"\d", term):
        return None  # a long remainder ('total sat for agra and kashi') is never a one-typo alias
    aliases = _data()["aliases"]
    best = difflib.get_close_matches(term, [a for a in aliases if len(a) >= 6], n=2, cutoff=0.9)
    if not best:
        return None
    if len(best) == 2 and aliases[best[0]] != aliases[best[1]] \
            and difflib.SequenceMatcher(None, term, best[0]).ratio() == difflib.SequenceMatcher(None, term, best[1]).ratio():
        return None  # two different terms equally close: not sure which one
    return aliases[best[0]]


def _lookup(term: str) -> str | None:
    data = _data()
    term = term.strip(" -'/")
    for _ in range(3):  # 'the term SAT in gmr' -> 'SAT'
        stripped = _TERM_TAIL.sub("", _TERM_HEAD.sub("", term)).strip(" -'/")
        if stripped == term:
            break
        term = stripped
    if not term:
        return None
    if term in data["aliases"]:
        return data["aliases"][term]
    if len(_compact(term)) >= 4 and _compact(term) in data["compact"]:
        return data["compact"][_compact(term)]  # 'blockload' / 'block-load' / 'o & m'
    return _fuzzy(term)


def match(question: str, prior_turns: list[dict] | None = None) -> dict | None:
    """The glossary entry (with its id) when the whole message asks what ONE term means; else None."""
    if not enabled():
        return None
    q = _norm(question).strip(" ?.!-")
    if not q or len(q) > 90 or re.search(r"\b(?:how|why|when|where|which|who|whom|whose|kitne|kitna|kab|kahan|kyu|kyon)\b", q):
        return None
    data = _data()
    if not data["terms"]:
        return None
    for strong, patterns in ((True, _STRONG), (False, _WEAK)):
        for rx in patterns:
            m = rx.match(q)
            if not m:
                continue
            tid = _lookup(m.group("t"))
            if not tid:
                continue
            entry = data["terms"][tid]
            if not strong:
                if entry.get("kind") != "concept":
                    continue  # 'What is the defect rate?' asks for the number
                # Mid-conversation, 'what is THE X' / 'what are the X' usually points at the previous answer ('what is
                # the MD' of the consumer just shown): leave it to the pipeline, which sees the conversation.
                if prior_turns and (m.groupdict().get("art") or "").strip() == "the" and not tid.startswith("mdm_vs"):
                    continue
            return {"id": tid, **entry}
    return None


# --------------------------------------------------------------------------- #
# The answer
# --------------------------------------------------------------------------- #

def answer_text(entry: dict) -> tuple[str, list[str]]:
    """(summary, insights): the definition only. Plain text, as the UI shows it. 'Related terms' are not shown
    (user, 30 Nov); `related` in glossary.yaml is kept for maintainers only."""
    summary = f"{entry['term']}: {' '.join(str(entry['definition']).split())}"
    return summary, []


def answer(state: dict, entry: dict, followup_options) -> dict[str, Any]:
    """Fill the pipeline state the way the explain path does, with no LLM call. `followup_options(triage)` is
    agents.followups._followup_options (verified example questions, fuzzy search only)."""
    t0 = time.perf_counter()
    summary, insights = answer_text(entry)
    probe = {"question": entry.get("ask") or entry["term"], "domain": entry.get("domain"), "examples": []}
    try:
        followups = followup_options(probe)[:3] if entry.get("domain") else []
    except Exception:
        followups = []
    return {"summary": summary, "insights": insights, "followups": followups, "term": entry["id"],
            "ms": round((time.perf_counter() - t0) * 1000, 1)}
