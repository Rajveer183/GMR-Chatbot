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


_FIG = r"₹?\d[\d,]*(?:\.\d+)?%?"
# 'Installed meters not yet SAT: 589,691 (AGRA 205,671; KASHI 200,838; TRIVENI 183,182).'
_METRIC_SENT_RE = re.compile(rf"^(?P<label>[A-Za-z][^:\d()]{{1,60}}?):\s+(?P<total>{_FIG})\s*\((?P<parts>[^()]+)\)\.?$")
_PART_RE = re.compile(rf"^(?P<name>[A-Za-z][^\d:;()]{{0,50}}?)\s*[:–—-]?\s+(?P<val>{_FIG})$")
_PART_SPLIT_RE = re.compile(r";\s*|,\s+(?=[A-Za-z])")
# A breakdown item: 'MIRZAPUR – 63,817 (...)'.
_ITEM_RE = re.compile(r"^[A-Za-z][^\d:]{0,50}?\s[–—-]\s₹?\d")


def _int(fig: str) -> int | None:
    s = fig.replace(",", "").lstrip("₹")
    return int(s) if s.isdigit() else None


def _lower_label(label: str) -> str:
    """'Eligible pending SAT' -> 'eligible pending SAT'; an acronym ('SAT pending') keeps its case."""
    return label[:1].lower() + label[1:] if len(label) > 1 and label[1:2].islower() else label


def _plain_label(label: str, first: bool = False) -> str:
    """'Eligible Pending SAT' -> 'eligible pending SAT' (Title-Case words lowered, acronyms kept); the first label
    of a line keeps a capital: 'Installed Not SAT' -> 'Installed not SAT'. 'SAT done' stays 'SAT done'."""
    words = label.split(" ")
    out = [w if (w[:1].isupper() and w[1:2].isupper()) or not w[:1].isupper() else w.lower() for w in words]
    text = " ".join(out)
    if first:
        return text[:1].upper() + text[1:]
    return _lower_label(text)


def _metric(sent: str):
    """(label, total, [(name, value)]) of a 'Label: total (NAME n; NAME n)' sentence, else None."""
    m = _METRIC_SENT_RE.match(sent.strip())
    if not m:
        return None
    parts = []
    for p in _PART_SPLIT_RE.split(m.group("parts").strip()):
        pm = _PART_RE.match(p.strip())
        if not pm:
            return None
        parts.append((pm.group("name").strip(), pm.group("val")))
    return (m.group("label").strip(), m.group("total"), parts) if len(parts) >= 2 else None


def _pivot(sents: list[str]) -> list[str] | None:
    """Several measures each written as 'Label: total (A x; B y; C z)' over the SAME places -> one line per place,
    the way a zone breakdown reads: a headline with the totals, then '• A – x (y label2, z label3).' (user, 2 Dec).
    When the first measure is the sum of the others (whole and its parts, total and every place) the parts go in
    brackets after the whole; otherwise every measure is named. Same figures and labels -- only the order changes."""
    run, start = [], None
    for i, s in enumerate(sents):
        m = _metric(s)
        if m and (not run or [n for n, _ in m[2]] == [n for n, _ in run[0][2]]):
            start = i if start is None else start
            run.append(m)
        elif len(run) >= 2:
            break
        else:
            run, start = ([m], i) if m else ([], None)
    if len(run) < 2:
        return None
    names = [n for n, _ in run[0][2]]
    labels = [r[0] for r in run]
    totals = [r[1] for r in run]
    per_place = [[r[2][k][1] for r in run] for k in range(len(names))]
    head, rows = _pivot_lines(labels, totals, names, per_place)
    return [*sents[:start], head, *rows, *sents[start + len(run):]]


def _pivot_lines(labels: list[str], totals: list[str], names: list[str],
                 per_place: list[list[str]]) -> tuple[str, list[str]]:
    """Headline + one '• NAME – ...' bullet per place. When the first measure is the sum of the others (the total
    and every place) the parts go in brackets after the whole; otherwise every measure is named."""
    def whole_and_parts(vals) -> bool:
        n = [_int(v) for v in vals]
        return None not in n and n[0] == sum(n[1:])

    first, rest = _plain_label(labels[0], first=True), [_plain_label(lb) for lb in labels]
    if whole_and_parts(totals) and all(whole_and_parts(v) for v in per_place):
        def brackets(vals):
            return ", ".join(f"{v} {lb}" for v, lb in zip(vals[1:], rest[1:]))
        head = f"{first}: {totals[0]} ({brackets(totals)})."
        rows = [f"• {nm} – {v[0]} ({brackets(v)})." for nm, v in zip(names, per_place)]
    else:
        head = "; ".join(f"{first if i == 0 else lb}: {t}" for i, (lb, t) in enumerate(zip(rest, totals))) + "."
        rows = [f"• {nm} – " + ", ".join(f"{lb} {v}" for lb, v in zip(rest, vals)) + "."
                for nm, vals in zip(names, per_place)]
    return head, rows


# 'Installed Not SAT: 207,207; Eligible Pending SAT: 96,372; Not Yet Due: 110,835.'
_LABELLED_TOTAL_RE = re.compile(rf"^(?P<label>[A-Za-z][^:\d();]{{0,60}}?):\s+(?P<val>{_FIG})$")
# 'Zone-wise: ETAH 62,694 / 37,545 / 25,149; FIROZABAD 40,377 / 19,725 / 20,652.'
_SLASH_LEAD_RE = re.compile(r"^(?P<lead>[A-Za-z][^\d:;]{2,40}):\s+(?P<body>.+)$")
_SLASH_SEP = r"[   ]*/[   ]*"
_SLASH_ITEM_RE = re.compile(rf"^(?P<name>[A-Za-z][^\d:;/()]{{0,50}}?)[   ]+(?P<vals>{_FIG}(?:{_SLASH_SEP}{_FIG})+)$")


def _slash(sents: list[str]) -> list[str] | None:
    """'L1: t1; L2: t2; L3: t3.' followed by 'Zone-wise: A a1 / a2 / a3; B b1 / b2 / b3.' (3 Dec live, Agra pending
    SAT zone-wise) -> the same headline + one bullet per place as _pivot, the lead-in on its own line. Every item
    must carry exactly one figure per labelled total, else nothing changes. Same figures, same order."""
    for i in range(len(sents) - 1):
        heads = [_LABELLED_TOTAL_RE.match(p.strip()) for p in sents[i].strip().rstrip(".").split(";")]
        if len(heads) < 2 or not all(heads):
            continue
        k = len(heads)
        body, lead = sents[i + 1].strip().rstrip("."), None
        lm = _SLASH_LEAD_RE.match(body)
        if lm and _SLASH_ITEM_RE.match(lm.group("body").split(";")[0].strip()):
            lead, body = lm.group("lead").strip(), lm.group("body")
        names, per_place = [], []
        for item in body.split(";"):
            m = _SLASH_ITEM_RE.match(item.strip())
            vals = re.split(_SLASH_SEP, m.group("vals")) if m else []
            if len(vals) != k:
                names = []
                break
            names.append(m.group("name").strip())
            per_place.append(vals)
        if len(names) < 2:
            continue
        head, rows = _pivot_lines([h.group("label").strip() for h in heads], [h.group("val") for h in heads],
                                  names, per_place)
        return [*sents[:i], head, *([f"{lead}:"] if lead else []), *rows, *sents[i + 2:]]
    return None


def _split_head(head: str, rest: list[str]) -> tuple[str, list[str]]:
    """'SAT pending counts by zone: PRAYAGRAJ II – 101,080 (...).' over bullets of the same shape -> the lead-in on
    its own line and the first place as the first bullet, like the others."""
    m = re.match(r"^([^\d:]{3,80}):\s+(.+)$", head)
    if m and _ITEM_RE.match(m.group(2)) and rest and all(_ITEM_RE.match(s) for s in rest):
        return m.group(1).rstrip() + ":", [m.group(2), *rest]
    return head, rest


# '• Zone‑wise: ETAH 62,694 (...)' followed by '• FIROZABAD 40,377 (...)' bullets.
_BULLET_LEAD_RE = re.compile(r"^(?:•\s+)?(?P<lead>[A-Za-z](?:[^\d:•]|\d(?![\d,.]))(?:[^\d:•]|(?<![\d,.])\d(?![\d,.])){1,79}):\s+(?P<item>[A-Z][^\d:]{0,50}?\s[–—-]?\s?₹?\d.*)$")
_BULLET_ITEM_RE = re.compile(r"^•\s+[A-Z][^\d:]{0,50}?\s[–—-]?\s?₹?\d")


def _split_bullet_lead(text: str) -> str:
    """A lead-in glued to the first place of a breakdown ('• Zone‑wise: ETAH 62,694 (...)', 3 Dec live) when the
    next bullets are places of the same shape -> 'Zone‑wise:' on its own line and ETAH as a bullet like the others."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = _BULLET_LEAD_RE.match(line.strip())
        nxt = [ln.strip() for ln in lines[i + 1:] if ln.strip()]
        if m and nxt and _BULLET_ITEM_RE.match(nxt[0]):
            lines[i:i + 1] = [f"{m.group('lead').rstrip()}:", f"• {m.group('item')}"]
            return "\n".join(lines)
    return text


# One item of an inline breakdown: 'ETAH 62,694', 'SAT-1: 142,283', 'FIROZABAD (19,725)', 'AEW – 17,099 meters',
# 'AEW 3,093,366 installed, 2,841,201 SAT done' (semicolon lists carry more after the first figure).
_NAME = r"(?:[A-Z]|\d[A-Z])[^:;()–—]{0,60}?(?:\s\([A-Za-z ]{1,20}\))?"
_VAL = r"(?:(?:Rs\.?|INR|₹)\s?)?(?!(?:19|20)\d\d\b(?![.,%]\d|%))₹?\d[\d,]*(?:\.\d+)?%?"
_SIMPLE_ITEM_RE = re.compile(rf"^(?:and\s+)?(?P<name>{_NAME})(?:\s*[:–—-]\s+|\s*\(\s*|\s+|:\s*)(?P<val>{_VAL})"
                             rf"(?P<tail>\s*\)|\s+[A-Za-z%][\w%‑ -]{{0,25}})?$")
_RICH_ITEM_RE = re.compile(rf"^(?:and\s+)?(?P<name>{_NAME})(?:\s*[:–—-]\s+|\s+|:\s*)(?P<val>{_VAL}.*)$")
_NUMBERED_RE = re.compile(r"(?:^|\s)(\d{1,2})\)\s+")
_LEAD_END_RE = re.compile(r"(?::\s+|\s(?:are|were|is)\s+(?=[A-Z0-9]))")
_LIST_MIN_ITEMS = 3
_RANK_RE = re.compile(r"\d{1,2}\. ")


_NAME_LINKS = frozenset("to of and in per by & /".split())


def _clean_name(name: str) -> bool:
    """A place / category / item name ('ETAH', 'DI to Agency', 'SAT-10', 'EDD KUNDA,PRATAPGARH'), not a clause
    ('AGRA has', 'Kashi led at', 'Good ≤', 'POOR 80,011 meters')."""
    words = name.split()
    if not words or not re.search(r"[\w)]$", name) or re.search(r"(?:^|\s)(?!(?:19|20)\d\d(?:\s|$))\d[\d,.]*%?(?:\s|$)", name):
        return False
    return all(w[:1].isupper() or w[:1].isdigit() or w.lower() in _NAME_LINKS or w.startswith("(")
               or w.endswith(")") for w in words)


def _items(text: str) -> list[tuple[str, str]] | None:
    """[(name, figure text)] of a whole inline list, else None. Semicolons first (each item may carry more than
    one figure); else commas, with 'and' before the last."""
    text = text.strip().rstrip(".")
    numbered = _NUMBERED_RE.split(text)
    nums: list[str] = []
    if len(numbered) >= 2 * _LIST_MIN_ITEMS + 1 and not numbered[0].strip():
        parts, nums = [p.strip() for p in numbered[2::2]], numbered[1::2]
        regex = _RICH_ITEM_RE
    elif text.count(";") >= _LIST_MIN_ITEMS - 1:
        parts, regex = [p.strip() for p in text.split(";")], _RICH_ITEM_RE
    else:
        parts = re.split(r",\s+(?:and\s+)?|\s+and\s+(?=(?:[A-Z]|\d[A-Z]))", text)
        regex = _SIMPLE_ITEM_RE
    if len(parts) < _LIST_MIN_ITEMS:
        return None
    out = []
    for k, p in enumerate(parts):
        m = regex.match(p)
        if not m or len(m.group("name").split()) > 7:
            return None
        val = m.group("val").strip()
        tail = (m.groupdict().get("tail") or "").strip()
        name = re.sub(r"\s+at$", "", m.group("name").strip())  # 'AGRA at 89.06%' -> AGRA – 89.06%
        if _clean_name(name):
            item = f"{name} – " + (f"{val} {tail}".strip() if tail and tail != ")" else val)
        else:  # 'AGRA has 1,637,409 MI', 'Kashi led at 3.4': a sentence, not a name -- the writer's words stay
            item = re.sub(r"^and\s+", "", p.rstrip(";, "))
            item = item[:1].upper() + item[1:]
        out.append((name, f"{nums[k]}. {item}" if nums else item))
    names = [n for n, _ in out]
    return out if len(set(names)) == len(names) else None


def _inline_list(sents: list[str]) -> list[str] | None:
    """A breakdown written inline -- 'SAT percentage by project: AGRA 88.99%, KASHI 87.86%, TRIVENI 86.53%, Total
    87.89%.' -> the lead-in on its own line and one '• NAME – figure' bullet per item, like the zone answer the user
    approved (3 Dec). Sentences before it stay as the headline, sentences after it go on their own lines. A
    'Total' item moves into the lead-in. Every figure is kept, or nothing changes."""
    for i, s in enumerate(sents):
        body = s.strip()
        cands = [(body[:m.start()].strip(), body[m.end():]) for m in _LEAD_END_RE.finditer(body)]
        cands.append(("", body))
        for lead, rest in cands:
            items = _items(rest)
            if not items:
                continue
            total = [v.split(" – ", 1)[1] for n, v in items if n.lower() in ("total", "overall") and " – " in v]
            items = [(n, v) for n, v in items if not (n.lower() in ("total", "overall") and " – " in v)]
            if len(items) < _LIST_MIN_ITEMS:
                continue
            if lead:
                lead = lead.rstrip(":").rstrip()
                if total:
                    lead += f" (total {total[0]})"
                lead += ":"
            elif total:
                lead = f"Total {total[0]}:"
            rows = [("" if _RANK_RE.match(v) else "• ") + v for _, v in items]
            out = [*([" ".join(sents[:i])] if i else []), *([lead] if lead else []), *rows, *sents[i + 1:]]
            if sorted(_NUM_RE.findall(" ".join(out))) != sorted(_NUM_RE.findall(" ".join(sents))):
                return None
            return out
    return None


def _space_leads(text: str) -> str:
    """One blank line before a breakdown's lead-in ('Zone‑wise:' over '• ETAH ...' bullets) when text sits above
    it, and one after the bullets when a plain sentence follows, so the breakdown reads as its own block (user,
    3 Dec). Nothing else moves; idempotent."""
    def bullet(s: str) -> bool:
        return s.startswith("•") or bool(_RANK_RE.match(s))

    lines = text.split("\n")
    out: list[str] = []
    for i, line in enumerate(lines):
        s = line.strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        prev = out[-1].strip() if out else ""
        lead = s.endswith(":") and not bullet(s) and bullet(nxt)
        if prev and (lead or (s and not bullet(s) and bullet(prev))):
            out.append("")
        out.append(line)
    return "\n".join(out)


_INLINE_NO_RE = re.compile(r"(?:(?<=^)|(?<=[\s:;,(]))(\d{1,2})[.)]\s+(?=[^\d\s])")


def unnumber_inline(text: str, keep_numbers: bool = True) -> str:
    """'Top 5 zones: 1. PRAYAGRAJ II – 69,295, 2. MIRZAPUR – 49,757, 3. ...' on ONE line: the '1.' / '2.' markers
    are cut. The sentence splitter ended a sentence at each 'N.', and the layout came out as 'Top 5 zones ...: 1.'
    over the bullets, then 'PRAYAGRAJ II – 69,295 meters, 2.' (4 Dec live). Only a run 1, 2, 3 ... (3+) inside one
    line; real numbered lines, decimals and a lone '2.' are left alone. No figure changes."""
    out = []
    for line in str(text or "").split("\n"):
        marks = list(_INLINE_NO_RE.finditer(line))
        nums = [int(m.group(1)) for m in marks]
        if len(nums) >= 3 and nums == list(range(1, len(nums) + 1)) and marks[0].start() > 0 \
                and any(m.group(0)[len(m.group(1))] == "." for m in marks):
            # '1. X, 2. Y' -> '1) X 2) Y': the form _inline_list lays out as one numbered line per item.
            for m in reversed(marks):
                head = re.sub(r"[,;]\s*$", " ", line[:m.start()])
                line = head + (f"{m.group(1)}) " if keep_numbers else "") + line[m.end():]
        out.append(line)
    return "\n".join(out)


def layout(text: str) -> str:
    # The one-block path bullets every later sentence, so a lead-in glued to the first place ('• Zone‑wise: ETAH
    # 62,694 ...', 3 Dec live) is only visible after it -- split it there too.
    return _space_leads(_split_bullet_lead(_layout(unnumber_inline(text))))


def _layout(text: str) -> str:
    """A summary written as one block of 3+ sentences (40+ words) laid out for reading: the first sentence (the
    direct answer) on its own line, the rest below it -- as '• ' bullets when each carries a figure (a breakdown),
    else one sentence per line. Several measures each listed over the same places ('Label: total (A x; B y)') are
    turned into one bullet per place, at any length. Text that already has lines, bullets or a table is left alone;
    no figure changes."""
    from gmr_agents.checks.format_check import sentences

    raw = str(text or "")
    body = raw.strip()
    if "\n" in body and "|" not in body and "`" not in body:
        return _split_bullet_lead(raw)
    if not body or "|" in body or "`" in body:
        return raw
    sents = sentences(body)
    pivoted = _slash(sents) or _pivot(sents) or _inline_list(sents)
    if pivoted:
        return "\n".join(pivoted)
    if len(body.split()) < _LAYOUT_MIN_WORDS or len(sents) < _LAYOUT_MIN_SENTS:
        return raw
    head, rest = sents[0], sents[1:]
    if all(_NUM_RE.search(s) for s in rest):
        head, rest = _split_head(head, rest)
        return head + "\n" + "\n".join(f"• {s}" for s in rest)
    return "\n".join([head, *rest])
