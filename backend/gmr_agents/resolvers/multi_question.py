"""Several questions in one message -> the separate questions, each answered in turn.

Before: 'How many meters were installed yesterday? And what is the SAT % by project?' ran as one
question and only the first part was answered (the planner picked one KPI). Now each part runs
as its own turn (main.answer_message), so a later part can lean on an earlier one ('... in Kashi?
And by zone?') through the normal follow-up handling, and the answers are shown together.

Split only on clear separators -- never on a bare 'and' / 'aur' / 'vs', which join the parts of
ONE question ('installations and SAT by project', 'compare Agra and Kashi'):
    numbered parts        '1. ... 2. ...', '1) ... 2) ...', 'Q1 ... Q2 ...'
    separate lines        two or more lines that each read as a question / request
    question marks        '...? ...?' with words on both sides
    explicit add-ons      '; also ...', 'and also ...', 'also tell me ...', 'plus, ...', 'aur ye bhi ...'
A part must have at least 3 words (or be a short follow-up such as 'And by zone?'). At most
MAX_PARTS run; the rest are returned separately so the answer can say they were not answered.
"""

from __future__ import annotations

import re

MAX_PARTS = 3

_NUMBERED = re.compile(r"(?:^|\s)(?:\(?\d{1,2}[.)]|q\d{1,2}[.:)]?)\s+(?=\S)", re.I)
_ADDON = re.compile(
    r"\s*(?:;\s*(?:and\s+)?also\b|,?\s+and\s+also\b|,?\s+also\s+(?:tell|show|give|share|list|let me know)\b|"
    r"[,;]\s*plus,?\s+|,?\s+aur\s+(?:ye|yeh|saath)\s+(?:hi|bhi|mein)\b)\s*", re.I)
_ASK_START = re.compile(
    r"^(?:and\s+|also\s+|aur\s+)?(?:how|what|which|who|when|where|why|is|are|was|were|do|does|did|can|could|show|list|"
    r"give|tell|share|compare|find|get|display|plot|draw|kitne|kitna|kitni|kya|kaun|kab|kahan|kyun|kyon|batao|"
    r"dikhao|top|total|count|number|percentage|%|sat|install|stock|revenue)\b", re.I)
_FOLLOWUP_TAIL = re.compile(r"^(?:and|also|aur)?\s*(?:by|for|in|per|only|just|what about|how about|ab|sirf)\b", re.I)


def _words(s: str) -> int:
    return len(re.findall(r"\w+", s))


def _ok(part: str) -> bool:
    return _words(part) >= 3 or bool(_FOLLOWUP_TAIL.search(part) and part.rstrip().endswith("?") and _words(part) >= 2)


def _clean(part: str) -> str:
    part = re.sub(r"^\s*(?:and|also|aur|plus)\b[\s,]*", "", part.strip(" \t;,"), flags=re.I).strip()
    return part[:1].upper() + part[1:] if part else part


def _accept(parts: list[str]) -> list[str] | None:
    parts = [p.strip() for p in parts if p and p.strip()]
    if len(parts) >= 2 and all(_ok(p) for p in parts):
        return [_clean(p) for p in parts]
    return None


def split(message: str) -> tuple[list[str], list[str]]:
    """(questions to answer, extra questions beyond MAX_PARTS). One question -> ([message], [])."""
    text = (message or "").strip()
    if _words(text) < 6:
        return [text], []
    found = None
    # Numbered parts
    marks = list(_NUMBERED.finditer(text))
    if len(marks) >= 2 and marks[0].start() <= 2:
        found = _accept([text[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(text))]
                         for i, m in enumerate(marks)])
    # Separate lines that each read as a question / request
    if not found:
        lines = [l.strip(" -*•\t") for l in text.splitlines() if l.strip(" -*•\t")]
        if len(lines) >= 2 and all(l.endswith("?") or _ASK_START.search(l) for l in lines):
            found = _accept(lines)
    # Question marks with words on both sides
    if not found and (text.count("?") >= 2 or re.search(r"\?\s+\S", text)):
        parts = [p for p in re.split(r"(?<=\?)\s+", text) if p.strip()]
        if len(parts) >= 2:
            found = _accept(parts)
    # Explicit add-ons ('; also', 'and also', 'also tell me', 'aur ye bhi')
    if not found:
        parts = _ADDON.split(text)
        if len(parts) >= 2 and all(_ASK_START.search(_clean(p)) or _words(p) >= 4 for p in parts[1:]):
            found = _accept(parts)
    if not found:
        return [text], []
    # An instruction about HOW to answer ('Answer in 3 bullets.', 'Explain in simple words.', 'Yes or no.') belongs
    # to the question before it -- never its own question. 1 Dec live test: 'How many ... in Kashi? Answer in 3
    # bullets.' was split and part 2 got 'Please let me know which data you would like'.
    merged: list[str] = []
    for p in found:
        if merged and _instruction_only(p):
            merged[-1] = f"{merged[-1].rstrip()} {p[:1].lower() + p[1:]}"
        else:
            merged.append(p)
    if len(merged) < 2:
        return [text], []
    found = merged
    # A scenario and its consequences are ONE question: 'What if daily installations increase by 15%? When will
    # we finish the remaining meters?' was split (16 Nov) and the second part answered at today's pace.
    if _CONDITIONAL.search(found[0]) or any(_DEPENDENT.search(p) for p in found[1:]):
        return [text], []
    # 'Is there a correlation between A and B? Does more A cause more B?' / '... by project? Correlation or causation?':
    # the causation part is about the same figures. 17 Nov probe: split, the second part was answered with no data
    # ("the definitions do not provide any analysis") or contradicted the first.
    if any(_CAUSAL_PART.search(p) for p in found[1:]):
        return [text], []
    return found[:MAX_PARTS], found[MAX_PARTS:]


def _instruction_only(part: str) -> bool:
    """A short format / tone instruction with nothing to look up ('Answer in 3 bullets.', 'Keep it brief.')."""
    from gmr_agents.checks import format_check, readability  # lazy: keeps this resolver import-light
    if _words(part) > 7:
        return False
    return bool(format_check.asked(part) or readability.tone(part))


_CONDITIONAL = re.compile(r"^\s*(?:what\s+if|what\s+happens\s+if|if\b|suppose|supposing|assum\w*|in case|agar|maan lo)", re.I)
_DEPENDENT = re.compile(r"^\s*(?:then\b|in that case|so\b|after that|with that|at that (?:pace|rate))", re.I)
_CAUSAL_PART = re.compile(r"\bcaus\w*|\bcorrelation\b|\bdriv(?:e|es|ing)\b|\bcoinciden\w*|"
                          r"\bjust (?:a )?(?:link|association)\b", re.I)
