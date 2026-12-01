"""Readability and tone of the written answer (code only, no LLM call of its own).

- tone(question)          the style the user asked for: 'simple' | 'casual' | 'formal' | 'technical' | None
- prompt_line(tone)       one TONE line for the writer -- only when a style was asked, so every other prompt is unchanged
- fk_grade(text)          Flesch-Kincaid grade level of English text (measured on every answer, kept in the trace)
- target_grade(tone)      the grade the audience reads comfortably (manager by default)
- split_long(text)        clarity: an over-long sentence split at its '; ' / ' -- ' joints (whole clauses, no word changed)
- explain_jargon(text)    simple style: each programme acronym spelled out once, at its first mention
"""

from __future__ import annotations

import re

_SIMPLE_RE = re.compile(r"\b(?:in\s+)?simple\s+(?:words|terms|language|english|hindi)\b|\bsimply\b|\blayman\w*\b|"
                        r"\beli5\b|\bnon[- ]?technical\b|\bplain\s+(?:english|words|language)\b|\beasy\s+(?:words|language)\b|"
                        r"\baasan\s+(?:bhasha|shabdo\w*)\b|\bsaral\b|\bsamjha\s+ke\b|\bfor a (?:beginner|newcomer|layman)\b|"
                        r"सरल|आसान भाषा", re.I)
_CASUAL_RE = re.compile(r"\bcasual(?:ly)?\b|\binformal(?:ly)?\b|\bchat(?:ty)?\s+style\b|\bfriendly\s+(?:tone|way)\b|"
                        r"\blike a friend\b", re.I)
_FORMAL_RE = re.compile(r"\bformal(?:ly)?\b|\bprofessional\s+(?:tone|way|language)\b|\b(?:for|to)\s+(?:the\s+)?(?:cxo|ceo|"
                        r"cfo|coo|md|management|board|director\w*|leadership|client|discom)\b|\bexecutive\s+summary\b|"
                        r"\bofficial\s+(?:note|mail|email|letter)\b", re.I)
_TECHNICAL_RE = re.compile(r"\btechnical(?:ly)?\b(?!\s+terms?\b)|\bfor (?:an? )?(?:engineer|analyst|expert)s?\b|"
                           r"\b(?:in\s+)?technical\s+detail\b|\bmethodolog\w*\b", re.I)


def tone(*texts: str) -> str | None:
    """The style the user's message asks for, else None (the default analyst-to-manager voice)."""
    text = " || ".join(t for t in texts if t)
    if _SIMPLE_RE.search(text):
        return "simple"
    if _TECHNICAL_RE.search(text) and not re.search(r"\bnon[- ]?technical\b", text, re.I):
        return "technical"
    if _FORMAL_RE.search(text):
        return "formal"
    if _CASUAL_RE.search(text):
        return "casual"
    return None


_LINES = {
    "simple": "plain everyday words for someone new to the programme: short sentences (under 20 words), no "
              "abbreviation without its meaning in brackets the first time, no jargon",
    "casual": "friendly and conversational, like a colleague in chat; short sentences; still exact figures",
    "formal": "formal and professional, for senior management: complete sentences, no slang or exclamation, "
              "lead with the conclusion",
    "technical": "technical and precise for an analyst / engineer: keep the exact KPI names, thresholds and units, "
                 "name the basis of each figure",
}


def prompt_line(style: str | None) -> str:
    return f"TONE (the user asked for this style): {_LINES[style]}." if style in _LINES else ""


# --------------------------------------------------------------------------- #
# Flesch-Kincaid grade (English only)
# --------------------------------------------------------------------------- #

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d[\d,.]*%?")
_SENT_END_RE = re.compile(r"[.!?]+(?=\s|$)|\n+")


def _syllables(word: str) -> int:
    w = word.lower()
    if not w.isalpha():
        return 1 if len(w) <= 4 else 2  # a figure ('45,322') is read as a word of a syllable or two
    if w.isupper() and len(w) <= 5:
        return len(w)  # acronyms are spelled out: 'SAT' = 3
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w) or w
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def fk_grade(text: str) -> float | None:
    """Flesch-Kincaid grade level (0.39 * words/sentence + 11.8 * syllables/word - 15.59). None when the text
    is not English or too short to measure (< 8 words)."""
    text = re.sub(r"^\s*[•\-\*]\s*", "", str(text or ""), flags=re.M)
    words = _WORD_RE.findall(text)
    if len(words) < 8 or sum(1 for w in words if w[0].isalpha()) < 0.6 * len(words):
        return None
    sents = max(1, len([s for s in _SENT_END_RE.split(text) if _WORD_RE.search(s)]))
    syl = sum(_syllables(w.replace("'", "")) for w in words)
    return round(0.39 * len(words) / sents + 11.8 * syl / len(words) - 15.59, 1)


def target_grade(style: str | None) -> float:
    """The highest grade the audience reads comfortably: a programme manager by default (12), a newcomer (8)."""
    return {"simple": 8.0, "casual": 10.0, "technical": 16.0}.get(style or "", 12.0)


# --------------------------------------------------------------------------- #
# Clarity: over-long sentences split at their clause joints
# --------------------------------------------------------------------------- #

_LONG_WORDS = 35
_JOINT_RE = re.compile(r"\s*(?:;|\s--\s|\s—\s)\s*")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s[:1].islower() else s


def split_long(text: str, limit: int = _LONG_WORDS) -> str:
    """Each English sentence over `limit` words split at its '; ' / ' -- ' joints into separate sentences. Only
    punctuation changes -- never a word or figure. Bullet lines keep their bullet."""
    out_lines = []
    for line in str(text or "").split("\n"):
        m = re.match(r"^(\s*(?:[•\-\*]|\d{1,2}[.)])\s+)?(.*)$", line)
        lead, body = m.group(1) or "", m.group(2)
        parts = re.split(r"(?<=[.!?])\s+", body)
        new = []
        for s in parts:
            if len(s.split()) > limit and _JOINT_RE.search(s) and fk_grade(s) is not None:
                pieces = [p.strip() for p in _JOINT_RE.split(s) if p.strip()]
                if len(pieces) > 1 and all(len(p.split()) >= 4 for p in pieces):
                    s = " ".join(_cap(p if re.search(r"[.!?]$", p) else p + ".") for p in pieces)
                    s = re.sub(r"\.(\.)+$", ".", s)
            new.append(s)
        out_lines.append(lead + " ".join(new))
    return "\n".join(out_lines)


# --------------------------------------------------------------------------- #
# Jargon: programme acronyms spelled out once (simple style)
# --------------------------------------------------------------------------- #

JARGON = {
    "SAT": "Site Acceptance Test -- the batch sign-off of installed meters",
    "MI": "meter installation",
    "DTR": "distribution transformer",
    "DT": "distribution transformer",
    "PMPM": "per meter per month payment",
    "OEM": "meter maker",
    "PF": "power factor -- how efficiently power is used",
    "SAIDI": "average outage hours per consumer",
    "SAIFI": "average number of outages per consumer",
    "MDM": "meter data system",
    "HES": "head-end system that collects meter readings",
    "WFM": "field work system",
    "O&M": "operation and maintenance",
    "DISCOM": "power distribution company",
    "KPI": "key measure",
}


def explain_jargon(text: str) -> tuple[str, list[str]]:
    """Each acronym in JARGON spelled out in brackets at its first mention (unless already followed by a bracket),
    and the acronyms expanded. Code only, English text only."""
    done: list[str] = []
    out = str(text or "")
    for term, meaning in JARGON.items():
        rx = re.compile(rf"(?<![\w&/-]){re.escape(term)}(?![\w&/-])(?!\s*\()(?!-\d)")
        m = rx.search(out)
        if not m or term in done:
            continue
        if term == "DT" and "DTR" in done:
            continue
        out = out[:m.end()] + f" ({meaning})" + out[m.end():]
        done.append(term)
    return out, done
