"""Instruction following for the answer's FORMAT (code only, no LLM call of its own).

The user's own format / length asks -- 'answer in 3 bullets', 'in one line', 'under 50 words', 'briefly',
'yes or no', 'just the number' -- are read from the message by code (`asked`), passed to the answer writer as
one FORMAT line (`prompt_line`), checked on the written answer (`violations`) and, when the model still missed
them, enforced by code (`enforce`). A message with no format ask gives None everywhere: prompts unchanged.
"""

from __future__ import annotations

import re

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "a": 1, "an": 1, "single": 1, "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4,
              "paanch": 5, "panch": 5}
_N = r"(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|ek|teen|chaar|char|paanch|panch)"

# Bullets: 'bullets' on its own is unambiguous; 'points' only with an ask around it ('in 3 points', '3 points
# mein') -- 'PF dropped 5 points' is a measure, not a format.
_BULLETS_N_RE = re.compile(
    rf"\b{_N}\s+(?:(?:short|key|main|crisp|important|major|top|crucial|critical|salient|quick|core)\s+)?(?:bullet[- ]?points?|bullets?|pointers?)\b|"
    rf"\b(?:in|as|into|with|using|give(?:\s+me)?|list|share|write|summari[sz]e(?:\s+(?:it|this))?(?:\s+in)?|top|key)\s+"
    rf"{_N}\s+(?:(?:short|key|main|important|major|crucial|critical|salient|quick|core)\s+)?points?\b|"
    rf"\b{_N}\s+points?\s+(?:mein|me|main|only)\b", re.I)
_BULLETS_RE = re.compile(r"\b(?:in|as|with|using)\s+(?:short\s+)?bullet(?:[- ]?points?|s)?\b|\bbullet[- ]?points?\b|"
                         r"\bpoint[- ]?wise\b|\bpointwise\b|\bin points\b|\bpoints? mein\b", re.I)
_SENTENCES_RE = re.compile(rf"\b(?:in|within|using|with|under|max(?:imum)?|at most|only)\s+{_N}\s+sentences?\b", re.I)
_LINES_RE = re.compile(rf"\b(?:in|within|using|with|under|max(?:imum)?|at most|only)\s+{_N}\s+lines?\b|"
                       rf"\b{_N}\s+lines?\s+(?:mein|me|main|only)\b", re.I)
_ONE_LINE_RE = re.compile(r"\bone[- ]liner\b|\b(?:in\s+)?(?:a|one|single)\s+(?:line|sentence)\b|\bek line\b", re.I)
_WORDS_RE = re.compile(rf"\b(?:in|within|under|less than|fewer than|max(?:imum)?(?:\s+of)?|at most|no more than|"
                       rf"up\s?to|only)\s+{_N}\s+words?\b|\b{_N}\s+words?\s+(?:or less|max|only|mein|me)\b", re.I)
_ONE_WORD_RE = re.compile(r"\b(?:in\s+)?(?:a|one|single)\s+word\b", re.I)
_YES_NO_RE = re.compile(r"\byes\s*(?:or|/)\s*no\b|\bhaa?n\s+(?:ya|or)\s+(?:na|nahi)\b", re.I)
_NUMBER_ONLY_RE = re.compile(r"\b(?:just|only|sirf)\s+(?:the\s+)?(?:number|figure|count|value|total)\b|"
                             r"\b(?:number|figure|count)\s+only\b", re.I)
_SHORT_RE = re.compile(r"\bbriefly\b|\bin (?:short|brief)\b|\bshort (?:answer|reply|version)\b|\bkeep it (?:short|brief)\b|"
                       r"\btl;?dr\b|\bquick (?:answer|summary)\b|\bconcise(?:ly)?\b|\bsankshep\b|\bshort mein\b|"
                       r"\bto the point\b|संक्षेप", re.I)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[•\-\*·▪●]|\d{1,2}[.)])\s+")
# Sentence ends: '. ' before a capital / digit / bullet / quote; '12.34' and 'Rs.' followed by a digit stay whole.
_SENT_SPLIT_RE = re.compile(r"(?<!\b[Rr]s)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<=[.!?।])\s+(?=[\"'(•A-Z0-9ऀ-෿])")


def _num(s: str) -> int | None:
    s = (s or "").lower()
    n = int(s) if s.isdigit() else _NUM_WORDS.get(s)
    return n if n and 0 < n <= 500 else None  # word limits run to a few hundred ('under 60 words', 'in 200 words')


def _first(rx: re.Pattern, text: str) -> int | None:
    m = rx.search(text)
    if not m:
        return None
    return next((_num(g) for g in m.groups() if g and _num(g)), None)


def asked(*texts: str) -> dict | None:
    """The format the user asked for, from the raw message (and the resolved English question): keys bullets
    (count, 0 = any), sentences, words (max), yes_no, number_only, short. None when nothing was asked."""
    text = " || ".join(t for t in texts if t)
    if not text:
        return None
    spec: dict = {}
    n = _first(_BULLETS_N_RE, text)
    if n:
        spec["bullets"] = n
    elif _BULLETS_RE.search(text):
        spec["bullets"] = 0
    n_lines = _first(_LINES_RE, text)
    n = _first(_SENTENCES_RE, text) or n_lines
    if n and "bullets" not in spec:
        spec["sentences"] = n
        if n_lines and n > 1:
            spec["lines"] = True  # '3 line mein' = three separate lines, not one paragraph
    elif _ONE_LINE_RE.search(text) and "bullets" not in spec:
        spec["sentences"] = 1
    n = _first(_WORDS_RE, text)
    if n:
        spec["words"] = n
    elif _ONE_WORD_RE.search(text):
        spec["words"] = 1
    if _YES_NO_RE.search(text):
        spec["yes_no"] = True
    if _NUMBER_ONLY_RE.search(text):
        spec["number_only"] = True
    if _SHORT_RE.search(text) and not spec.keys() & {"bullets", "sentences", "words"}:
        spec["short"] = True
    return spec or None


def prompt_line(spec: dict | None) -> str:
    """The FORMAT line for the writer: the user's ask overrides the default summary length."""
    if not spec:
        return ""
    rules = []
    if spec.get("bullets"):
        rules.append(f"write the summary as exactly {spec['bullets']} bullet line(s), each on its own line starting "
                     "with '• ' (the first bullet = the direct answer with its figure); no text before or after them")
    elif "bullets" in spec:
        rules.append("write the summary as short bullet lines, each on its own line starting with '• ' (the first "
                     "bullet = the direct answer with its figure), at most 6")
    if spec.get("sentences"):
        rules.append(f"the summary is at most {spec['sentences']} sentence(s)"
                     + (", each sentence on its own line" if spec.get("lines") else ""))
    if spec.get("words"):
        rules.append(f"the summary is at most {spec['words']} word(s) (figures count as words)")
    if spec.get("yes_no"):
        rules.append("the summary starts with 'Yes' or 'No', then the figure that decides it")
    if spec.get("number_only"):
        rules.append("the summary is just the figure with its unit and scope (e.g. '45,322 meters'), nothing else")
    if spec.get("short"):
        rules.append("the summary is one short sentence with the key figure")
    return ("FORMAT (the user asked for this; it overrides the default summary length -- every other rule still "
            "applies): " + "; ".join(rules) + ". Insights: none.")


def sentences(text: str) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        out += [s.strip() for s in _SENT_SPLIT_RE.split(line.strip()) if s.strip()]
    return out


def bullet_lines(text: str) -> list[str]:
    return [ln.strip() for ln in (text or "").splitlines() if _BULLET_LINE_RE.match(ln)]


def violations(summary: str, spec: dict | None) -> list[str]:
    """What the summary breaks of the user's format ask, in words for a correction prompt; [] = followed."""
    if not spec or not summary:
        return []
    out = []
    bullets = bullet_lines(summary)
    if spec.get("bullets") and len(bullets) != spec["bullets"]:
        out.append(f"the user asked for exactly {spec['bullets']} bullet(s); the answer has {len(bullets)}")
    elif "bullets" in spec and not spec["bullets"] and not bullets:
        out.append("the user asked for bullet points; the answer has none")
    if spec.get("sentences") and len(sentences(summary)) > spec["sentences"]:
        out.append(f"the user asked for at most {spec['sentences']} sentence(s); the answer has {len(sentences(summary))}")
    if spec.get("words") and len(summary.split()) > spec["words"]:
        out.append(f"the user asked for at most {spec['words']} word(s); the answer has {len(summary.split())}")
    if spec.get("yes_no") and not re.match(r"^\W*(?:yes|no|haa?n|nahi|नहीं|हाँ|हां)\b", summary, re.I):
        out.append("the user asked for a yes or no answer; the answer does not start with Yes or No")
    if spec.get("short") and len(sentences(summary)) > 2:
        out.append("the user asked for a brief answer; the answer is longer than two sentences")
    return out


def enforce(summary: str, spec: dict | None) -> str:
    """The summary cut / reshaped by code to the asked format -- only whole sentences / bullets are kept, never
    a figure changed. Used after the one correction call, so it rarely changes anything."""
    if not spec or not summary:
        return summary
    text = summary.strip()
    if "bullets" in spec:
        bullets = bullet_lines(text)
        if not bullets:  # sentences -> bullets
            bullets = sentences(text)
        items = [_BULLET_LINE_RE.sub("", b).strip() for b in bullets if _BULLET_LINE_RE.sub("", b).strip()]
        limit = spec.get("bullets") or 6
        text = "\n".join(f"• {b}" for b in items[:limit]) or text
    limit = spec.get("sentences") or (2 if spec.get("short") else None)
    if limit and "bullets" not in spec and len(sentences(text)) > limit:
        text = " ".join(sentences(text)[:limit])
    if spec.get("lines") and "bullets" not in spec:
        text = "\n".join(sentences(text))
    if spec.get("words") and len(text.split()) > spec["words"]:
        if "bullets" in spec:
            kept, count = [], 0
            for ln in text.splitlines():
                if kept and count + len(ln.split()) - 1 > spec["words"]:
                    break
                kept.append(ln)
                count += len(ln.split()) - 1  # the '•' is not a word
            text = "\n".join(kept)
        else:
            parts, kept = sentences(text), []
            for s in parts:
                if kept and len(" ".join([*kept, s]).split()) > spec["words"]:
                    break
                kept.append(s)
            text = " ".join(kept)
            if len(text.split()) > spec["words"] and spec["words"] >= 3:
                text = " ".join(text.split()[:spec["words"]]).rstrip(",;:-") + "…"
    return text
