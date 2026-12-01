"""Language quality of the written answer (code only, no LLM call of its own, English only).

- trim(text)                  fluff out: filler openers ('It is worth noting that', 'Based on the data,'), empty
                              intensifiers ('very', 'really', 'basically') and wordy phrases ('in order to' -> 'to')
- dedupe(text)                repeated ideas merged: a sentence that says again what an earlier one said (same
                              figures, same words) is dropped
- dedupe_insights(ins, text)  an insight that only repeats the summary (or an earlier insight) is dropped
- tighten(text, insights)     all three, in order

The answer's STRUCTURE never changes: every line, bullet marker, numbering, heading and table row stays where it
was; only words inside a sentence, or a repeated sentence inside a line, go -- never a whole line. A sentence is dropped only when every figure
in it is still in the answer, so no number is ever lost. Lines that look like tables ('|') or code are untouched.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# Fluff
# --------------------------------------------------------------------------- #

# Openers that carry nothing: removed at the start of a sentence, the next word capitalised.
_OPENER_RE = re.compile(
    r"^(?:"
    r"it\s+(?:is|'s)\s+(?:worth\s+(?:noting|mentioning)|important\s+to\s+(?:note|mention)|interesting\s+to\s+note)\s+that\s+|"
    r"it\s+should\s+be\s+noted\s+that\s+|please\s+note\s+that\s+|"
    r"(?:as\s+(?:we|you)\s+can\s+see|as\s+can\s+be\s+seen|as\s+(?:shown|seen)\s+(?:above|below|in\s+the\s+(?:table|data)))\s*,\s*|"
    r"(?:based\s+on|according\s+to|looking\s+at|from)\s+the\s+(?:(?:available|provided|given|above)\s+)?"
    r"(?:data|results?|figures|numbers|query\s+results?)(?:\s+(?:provided|available|shown|above))?\s*,\s*|"
    r"(?:basically|essentially|interestingly|generally\s+speaking|in\s+essence|to\s+be\s+honest)\s*,\s*|"
    r"(?:in\s+conclusion|to\s+sum\s+up|to\s+summari[sz]e|in\s+summary|all\s+in\s+all)\s*,\s*"
    r")", re.I)

# Wordy phrase -> short phrase (whole words, case kept for the first letter).
_WORDY = [
    (r"in\s+order\s+to", "to"),
    (r"due\s+to\s+the\s+fact\s+that", "because"),
    (r"owing\s+to\s+the\s+fact\s+that", "because"),
    (r"in\s+spite\s+of\s+the\s+fact\s+that", "although"),
    (r"at\s+this\s+(?:point\s+in\s+time|moment\s+in\s+time)", "now"),
    (r"at\s+the\s+present\s+time", "now"),
    (r"for\s+the\s+purpose\s+of", "for"),
    (r"in\s+the\s+event\s+that", "if"),
    (r"each\s+and\s+every", "every"),
    (r"first\s+and\s+foremost", "first"),
    (r"in\s+the\s+month\s+of", "in"),
    (r"has\s+the\s+ability\s+to", "can"),
    (r"is\s+able\s+to", "can"),
    (r"out\s+of\s+a\s+total\s+of", "out of"),
]
_WORDY_RE = [(re.compile(rf"\b{p}\b" if not p.endswith(")") else rf"\b{p}", re.I), r) for p, r in _WORDY]

# Intensifiers / hedges that add nothing. 'quite a few' and 'very first' keep their meaning without help, but
# 'quite' before 'a' / 'an' is a quantity ('quite a few') and stays.
_INTENSIFIER_RE = re.compile(r"(?<![\w'-])(?:very|really|actually|basically|essentially|literally|"
                             r"quite(?!\s+(?:a|an)\b)|extremely|truly)\s+(?=[a-z])", re.I)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s[:1].islower() else s


def _skip_line(line: str) -> bool:
    """Table rows, code and headings are never rewritten."""
    s = line.strip()
    return (not s or "|" in s or s.startswith(("```", "    ", "#", ">")) or "`" in s
            or bool(re.fullmatch(r"\*\*[^*]+\*\*:?|[^.!?]{1,60}:", s)))


_LEAD_RE = re.compile(r"^(\s*(?:(?:[•\-\*·▪●]|\d{1,2}[.)])\s+)?)(\*\*[^*]{1,60}\*\*:?\s+|[A-Z][\w &/-]{0,40}:\s+)?(.*)$",
                      re.S)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9₹])")


def _split(line: str) -> tuple[str, list[str]]:
    """(lead, sentences): the bullet marker plus any 'Label:' prefix stays as the lead, untouched."""
    m = _LEAD_RE.match(line)
    lead = (m.group(1) or "") + (m.group(2) or "")
    body = m.group(3)
    return lead, [s for s in _SENT_SPLIT_RE.split(body) if s]


def _trim_sentence(s: str) -> str:
    out = s
    for _ in range(2):  # 'Based on the data, it is worth noting that ...'
        new = _OPENER_RE.sub("", out)
        if new == out:
            break
        out = _cap(new)
    for rx, rep in _WORDY_RE:
        out = rx.sub(lambda m, r=rep: (_cap(r) if m.group(0)[:1].isupper() else r), out)
    out = _INTENSIFIER_RE.sub(lambda m: "", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if s[:1].isupper():
        out = _cap(out)
    # Never shrink a sentence into nothing / a fragment.
    return out if len(out.split()) >= 2 else s


def trim(text: str) -> str:
    """Filler openers, empty intensifiers and wordy phrases removed. Lines, bullets and labels stay as they are."""
    out = []
    for line in str(text or "").split("\n"):
        if _skip_line(line):
            out.append(line)
            continue
        lead, sents = _split(line)
        out.append(lead + " ".join(_trim_sentence(s) for s in sents))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Repeated ideas
# --------------------------------------------------------------------------- #

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-z]+")
_STOP = frozenset("""a an the of in on at to for from by with and or but is are was were be been being this that these
those it its as than then so which who what there their they we our you your has have had do does did
also overall about around nearly roughly approximately over under while whereas meanwhile""".split())


# Words that change what a sentence says: a sentence that adds one of these is never a repeat.
_MEANING = frozenset("""not no never none without rose fell rise fall up down increase increased decrease decreased
higher lower more less most least best worst top bottom gain gained drop dropped above below before after only
except but however total sum combined""".split())


def _names(s: str) -> set[str]:
    """Capitalised words (place / project / team names) -- lower-cased."""
    toks = re.findall(r"[A-Za-z][\w&-]*", s)
    return {t.lower() for t in toks if t[:1].isupper()}


def _nums(s: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM_RE.findall(s)}


def _words(s: str) -> set[str]:
    return {w for w in _WORD_RE.findall(s.lower()) if w not in _STOP and len(w) > 1}


def _repeats(s: str, earlier: tuple[set[str], set[str]]) -> bool:
    """True when sentence `s` says nothing an earlier sentence did not: all its figures are there, and its words
    are (nearly) the same."""
    nums, words = _nums(s), _words(s)
    e_nums, e_words = earlier
    if not words or not nums <= e_nums:
        return False
    new = words - e_words
    if new & _MEANING or new & _names(s):
        return False
    inter = len(words & e_words)
    jaccard = inter / len(words | e_words)
    covered = inter / len(words)
    # A short restatement ('That is 45,322 meters.') needs its figure to be the point of the earlier sentence.
    return jaccard >= 0.7 or (covered >= 0.85 and len(words) >= 3) or (bool(nums) and covered >= 0.75)


def dedupe(text: str) -> str:
    """Each sentence that repeats an earlier one dropped from its line. A line is never dropped: when every
    sentence of a line repeats, the line stays as written (bullets, numbering and asked shapes unchanged)."""
    seen: list[tuple[set[str], set[str]]] = []
    out = []
    for line in str(text or "").split("\n"):
        if _skip_line(line):
            out.append(line)
            continue
        lead, sents = _split(line)
        kept = []
        for s in sents:
            if any(_repeats(s, e) for e in seen):
                continue
            kept.append(s)
            seen.append((_nums(s), _words(s)))
        out.append(lead + " ".join(kept) if kept else line)
    result = "\n".join(out)
    # A figure can only leave with a sentence that repeated it; check it is still somewhere, else keep the input.
    return result if _nums(text) <= _nums(result) and result.strip() else str(text or "")


def dedupe_insights(insights: list[str], summary: str) -> list[str]:
    """Insights that only restate the summary (or an earlier insight) dropped."""
    seen = [(_nums(s), _words(s)) for line in str(summary or "").split("\n") if not _skip_line(line)
            for s in _split(line)[1]]
    out = []
    for ins in insights or []:
        text = str(ins or "")
        sents = _split(text)[1]
        if sents and all(any(_repeats(s, e) for e in seen) for s in sents):
            continue
        out.append(ins)
        seen.extend((_nums(s), _words(s)) for s in sents)
    return out


def tighten(summary: str, insights: list[str] | None = None) -> tuple[str, list[str]]:
    """Fluff trimmed, repeated ideas merged, repeating insights dropped -- structure unchanged."""
    s = dedupe(trim(summary))
    ins = dedupe_insights([trim(i) for i in insights or []], s)
    return s, ins


# --------------------------------------------------------------------------- #
# Layout: a long one-paragraph answer split into a headline + lines / bullets
# --------------------------------------------------------------------------- #

_LAYOUT_MIN_SENTS = 3
_LAYOUT_MIN_WORDS = 40


def layout(text: str) -> str:
    """A summary written as one block of 3+ sentences (40+ words) laid out for reading: the first sentence (the
    direct answer) on its own line, the rest below it -- as '• ' bullets when each carries a figure (a breakdown),
    else one sentence per line. Text that already has lines, bullets or a table is left alone; no word changes."""
    from gmr_agents.checks.format_check import sentences

    raw = str(text or "")
    body = raw.strip()
    if not body or "\n" in body or "|" in body or "`" in body or len(body.split()) < _LAYOUT_MIN_WORDS:
        return raw
    sents = sentences(body)
    if len(sents) < _LAYOUT_MIN_SENTS:
        return raw
    head, rest = sents[0], sents[1:]
    if all(_NUM_RE.search(s) for s in rest):
        return head + "\n" + "\n".join(f"• {s}" for s in rest)
    return "\n".join([head, *rest])
