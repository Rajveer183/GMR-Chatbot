"""Breakdown answers laid out as a headline + one bullet per row, built by code from the result (user, 3 Dec).

The writer's first sentence stays as the headline (the direct answer). Below it, one '• NAME – figure' bullet per
row of a breakdown result (one row per zone / OEM / warehouse / month ...), the figures copied from the result the
way the table shows them. A whole and its parts (installed not SAT = eligible pending + not yet due) read
'• ETAH – 62,694 (37,545 eligible pending SAT, 25,149 not yet due)' only when the question asks for the split
(names a part, or 'detail' / 'split' / 'breakup'); else each bullet carries the whole and the table below
keeps the parts (user, 3 Dec: summary shows what was asked, the rest stays in the table). The writer's later sentences that only repeat
bullet figures go; a sentence with anything else (a total, a share, a reason) stays below the bullets.
Code only -- no LLM call, no figure invented, every figure the writer wrote is still in the answer.
"""

from __future__ import annotations

import re

import pandas as pd

from gmr_agents.checks import concise
from gmr_agents.presentation.analyst import headline_column
from gmr_agents.presentation.blocks import _is_subtotal, month_cols, raw_cols
from shared.formatting import format_number

_MIN_ROWS, _MAX_ROWS, _MAX_MEASURES = 2, 12, 5
# A later sentence that mostly repeats bullet figures is a restatement of them (its share / aside goes with it).
_RESTATED_SHARE = 0.6
_FIG_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PCT_COL_RE = re.compile(r"pct|percent|(?:^|_)rate$|share|_%|%", re.I)
# 'Which zone has the most ...?' asks for one item: the headline answers it, the table shows the rest.
_ONE_ITEM_ASK_RE = re.compile(r"^\s*(?:which|who)\b(?!.*\b(?:wise|each|every|all|breakdown|split|rank)\b)", re.I)
_LEAD_TAIL_RE = re.compile(r"[\s,:;–—-]*(?:\b(?:are|were|is|was|stood at|of|at|with)\b[\s:]*)?$", re.I)
_DANGLING_RE = re.compile(r"\b(?:from|a|an|the|high|low|highest|lowest|between|of|by|with|to|as|than|and|or|led|"
                          r"followed|ranged|ranging|including|namely)$", re.I)
_MONTHS ="Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def _figs(text: str) -> set[str]:
    return {f.replace(",", "").rstrip("0").rstrip(".") if "." in f else f.replace(",", "") for f in _FIG_RE.findall(text)}


_ACRONYMS = {"sat", "mi", "dt", "dtr", "pf", "kwh", "kvah", "om", "oem", "hes", "mdm", "pmpm", "dcu", "mu", "id", "wfm"}
_UNIT_WORDS_RE = re.compile(r"\s*(?:\(%\)|%|\bpct\b|\bpercent(?:age)?\b)\s*", re.I)


def _words(col: str, labels: dict, pct: bool = False) -> str:
    """The column in words, as the table heads it ('Utilization Rate %' -> 'utilization rate'); a % column's
    figure carries the % sign, so the label does not repeat it."""
    text = str(labels.get(col) or " ".join(w.upper() if w.lower() in _ACRONYMS else w for w in str(col).split("_") if w))
    if pct:
        text = _UNIT_WORDS_RE.sub(" ", text).strip() or text
    return concise._plain_label(text)


def _is_pct(col: str, labels: dict) -> bool:
    return bool(_PCT_COL_RE.search(f"{col} {labels.get(col) or ''}"))


def _value(v, col: str, labels: dict) -> str:
    out = format_number(float(v))
    return out + "%" if _is_pct(col, labels) else out


def _name(v, is_month: bool, spans: dict | None) -> str:
    text = str(v).strip()
    m = re.match(r"^(\d{4})-(\d{2})", text) if is_month else None
    if not m:
        return text
    name = f"{_MONTHS[int(m.group(2)) - 1]} {m.group(1)}"
    span = (spans or {}).get(f"{m.group(1)}-{m.group(2)}")
    return f"{name} ({span})" if span else name


# 'in detail', 'split', 'breakup', 'bifurcation': the user wants the parts of each figure, not only the whole.
_SPLIT_ASK_RE = re.compile(r"\b(?:detail\w*|split\w*|break\s?-?\s?ups?|break\s?downs?|bifurcat\w*|segregat\w*|"
                           r"components?|parts?|composition)\b", re.I)
_STOP = frozenset("the a an of in on by for to and or not yet sat mi meters meter count total number no".split())


def parts_asked(question: str, parts: list[str], labels: dict | None = None) -> bool:
    """True when the question asks for the parts of a whole: a split word, or a part named in its own words
    ('eligible', 'not yet due') -- words the whole's own name does not already carry."""
    q = str(question or "")
    if _SPLIT_ASK_RE.search(q):
        return True
    low = re.sub(r"[^a-z0-9 ]", " ", q.lower())
    for c in parts:
        words = [w for w in re.findall(r"[a-z]+", _words(c, labels or {}).lower()) if w not in _STOP and len(w) > 2]
        if words and all(re.search(rf"\b{re.escape(w)}", low) for w in words):
            return True
    return False


_SUFFIX_RE = re.compile(r"(?:ations?|ions?|ed|ing|es|s)$")


def _stem(w: str) -> str:
    return _SUFFIX_RE.sub("", w) if len(w) > 5 else w


def _term_hit(w: str, qwords: set[str]) -> bool:
    s = _stem(w)
    return any(t == w or _stem(t) == s or (len(s) >= 4 and _stem(t).startswith(s)) or
               (len(_stem(t)) >= 5 and s.startswith(_stem(t))) for t in qwords)


# The user's word -> the column's word ('open complaints' is the open_tickets column).
_SAME = {"complaint": "ticket", "complaints": "tickets", "installs": "installations", "install": "installation",
         "percentage": "pct", "percent": "pct"}
_UNIT_WORDS = frozenset("pct percent percentage per".split())


def column_scores(df: pd.DataFrame, question: str, labels: dict | None = None) -> dict[str, int] | None:
    """{figure column: how many of its label words the question names (0 = not named, or a word missing)}; None
    when the question names none of them or asks for detail / a split -- then every column counts as asked."""
    q = str(question or "")
    if not isinstance(df, pd.DataFrame) or df.empty or _SPLIT_ASK_RE.search(q):
        return None
    qwords = set(re.findall(r"[a-z]+", q.lower()))
    qwords |= {_SAME[w] for w in qwords if w in _SAME}
    raw = {df.columns[i] for i in raw_cols(df.columns)}
    out = {}
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]) or c in raw:
            continue
        words = [w for w in re.findall(r"[a-z]+", _words(c, labels or {}).lower())
                 if w not in _STOP and w not in _UNIT_WORDS and len(w) > 2]
        out[c] = sum(1 for w in words if _term_hit(w, qwords))
    if not any(out.values()):
        return None
    # The best-named column(s) are what was asked: 'Productivity (Installs/Tech/Day)' over 'Active Technicians'
    # for 'productivity per technician per day', 'Defect Rate %' over 'Total Defective' for 'defect rate'.
    top = max(out.values())
    return {c: (s if s == top else 0) for c, s in out.items()}


_JOIN_CLAUSE_RE = re.compile(r",?\s*\b(?:comprising|of which|including|split into|made up of|with|across)\b[^.;\n]*", re.I)


def trim_unasked(summary: str, insights: list[str], df: pd.DataFrame | None, question: str,
                 labels: dict | None = None) -> tuple[str, list[str]]:
    """Summary and insights hold what the question asked (user, 3 Dec): a clause / later sentence / insight that
    quotes only figures of columns the question did not name ('comprising 96,372 eligible pending ...' under
    'installed not SAT zone-wise') goes -- the table below the answer keeps them. Unchanged when the question
    names no column or asks for detail / a split, or when the summary would lose all its figures."""
    scores = column_scores(df, question, labels)
    if not scores:
        return summary, insights
    def figs_of(cols):
        return _figs(" ".join(format_number(float(v)) for c in cols for v in df[c].dropna()))
    unasked = figs_of([c for c, s in scores.items() if not s]) - figs_of([c for c, s in scores.items() if s])
    if not unasked:
        return summary, insights
    only_unasked = lambda t: bool(_figs(t)) and _figs(t) <= unasked
    # An insight about an unasked measure goes, by its figures or by its name ('the lowest not‑yet‑due share').
    norm = lambda t: " " + re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip() + " "
    names = [norm(_words(c, labels or {})) for c, s in scores.items() if not s]
    names = [n for n in names if len(n.split()) >= 2 and n not in norm(question)]
    kept_ins = [i for i in insights if not (_figs(i) & unasked) and not any(n in norm(i) for n in names)]
    text = _JOIN_CLAUSE_RE.sub(lambda m: "" if only_unasked(m.group(0)) else m.group(0), str(summary or ""))
    # '(eligible 37,545, not yet due 25,149)', '(73 defects on 3,951 installs)': a bracket of unasked figures.
    dated = re.compile(r"\b(?:" + "|".join(_MONTHS) + r")[a-z]*\b|\d{4}-\d\d", re.I)   # '(01 Nov .. 30 Nov)' stays
    text = re.sub(r"\s*\([^()\n]*\)",
                  lambda m: "" if only_unasked(m.group(0)) and not dated.search(m.group(0)) else m.group(0), text)
    from gmr_agents.checks.format_check import sentences

    lines: list[str] = []
    for line in text.split("\n"):
        st = line.strip()
        if st.startswith("•"):
            if not only_unasked(st):
                lines.append(line)
            continue
        if not st:
            lines.append(line)
            continue
        sents = sentences(st)
        first = not any(ln.strip() for ln in lines)
        keep = [s for k, s in enumerate(sents) if (k == 0 and first) or not only_unasked(s)]
        if len(keep) == len(sents):
            lines.append(line)
        elif keep:
            lines.append(" ".join(keep))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not (_figs(text) - unasked):
        return summary, kept_ins
    return text, kept_ins


def _first_is_sum(df: pd.DataFrame, nums: list) -> tuple[str, list[str]] | None:
    """(first figure column, the next columns it is the exact sum of on every row) -- installed not SAT = eligible
    pending SAT + not yet due. Counts only (no % columns); the parts must be the columns right after it."""
    if len(nums) < 3 or any(_is_pct(c, {}) for c in nums[:3]):
        return None
    values = df[nums].apply(pd.to_numeric, errors="coerce").fillna(0)
    for size in range(min(len(nums) - 1, _MAX_MEASURES - 1), 1, -1):
        parts = nums[1:1 + size]
        if not any(_is_pct(c, {}) for c in parts) and \
                ((values[parts].sum(axis=1) - values[nums[0]]).abs() < 0.5).all() and values[nums[0]].abs().sum():
            return nums[0], parts
    return None


def rows(df: pd.DataFrame | None, labels: dict | None = None, spans: dict | None = None,
         question: str | None = None) -> tuple[str, list[str]] | None:
    """('By zone:', ['• ETAH – 62,694 (...)', ...]) for a breakdown result, else None. A breakdown: one text column
    (not an ID), 2-12 rows besides a Total row, at least one figure column."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    labels = labels or {}
    # A text column with one value on every row (data_month = 2026-07-01 for all) is the period, not the split.
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
                 and df.loc[~df[c].map(_is_subtotal), c].astype(str).nunique() > 1]
    raw = {df.columns[i] for i in raw_cols(df.columns)}
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and c not in raw]
    if len(text_cols) != 1 or text_cols[0] in raw or not nums:
        return None
    label = text_cols[0]
    body = df[~df[label].map(_is_subtotal)]
    if not _MIN_ROWS <= len(body) <= _MAX_ROWS or body[label].isna().any():
        return None
    is_month = list(df.columns).index(label) in month_cols(df)
    head = headline_column(df) or _first_is_sum(df, nums)
    if head:
        whole, parts = head[0], head[1][:_MAX_MEASURES - 1]
        if question is not None and not parts_asked(question, parts, labels):
            whole, measures = None, [whole]   # the parts stay in the table below the answer
        else:
            measures = [whole, *parts]
    else:
        whole, measures = None, nums[:_MAX_MEASURES]
        # The measure(s) the question names, when it names any ('Defect rate by OEM' -> the rate only); the
        # other columns stay in the table below the answer.
        scores = column_scores(df, question, labels) if question is not None else None
        if scores:
            top = max(scores.values())
            measures = [c for c in nums if scores.get(c) == top][:_MAX_MEASURES]
    out = []
    for _, r in body.iterrows():
        if any(pd.isna(r[c]) for c in measures):
            return None
        vals = [(c, _value(r[c], c, labels)) for c in measures]
        if whole:
            text = f"{vals[0][1]} (" + ", ".join(f"{v} {_words(c, labels, _is_pct(c, labels))}" for c, v in vals[1:]) + ")"
        elif len(vals) == 1:
            text = vals[0][1]
        else:
            text = ", ".join(f"{v} {_words(c, labels, _is_pct(c, labels))}" for c, v in vals)
        out.append(f"• {_name(r[label], is_month, spans)} – {text}")
    return f"By {_words(label, labels)}:", out


def lay_out(summary: str, df: pd.DataFrame | None, labels: dict | None = None, spans: dict | None = None,
            question: str = "") -> str:
    """The summary with the breakdown as bullets below its first sentence (see the module note). Unchanged when
    the result is not a breakdown, the question asks for one item, or the summary already has bullets / a table."""
    from gmr_agents.checks.format_check import sentences

    text = concise.unnumber_inline(str(summary or "").strip(), keep_numbers=False)
    if not text or "|" in text or "`" in text or _ONE_ITEM_ASK_RE.match(question or ""):
        return summary
    if re.search(r"^\s*(?:[•\-*]|\d{1,2}[.)])\s", text, re.M):
        return summary
    # The split follows the user's own words (the rewritten question may spell out parts they never asked for).
    built = rows(df, labels, spans, str(question or "").split(" || ")[0])
    if not built:
        return summary
    lead, bullets = built
    shown = _figs(" ".join(bullets))
    sents = sentences(text.replace("\n", " "))
    if not sents:
        return summary
    head, rest = sents[0], sents[1:]
    # A bracket split by the sentence splitter ('(01 Nov 2026 .. 30 Nov 2026)') is put back together.
    while rest and head.count("(") > head.count(")"):
        head, rest = f"{head} {rest[0]}", rest[1:]
    # A headline that is itself the list ('... are 29,998; 17,869; ... respectively', 'Defect rate OEM-wise: HPL
    # 1.47%, SEIPL 1.20%, ...'): its lead-in words head the bullets instead -- cut before the first row name or
    # figure, and only when what is left reads as a lead-in ('... ranged from a high' does not: the headline stays).
    names = [bl[2:].split(" – ")[0].split(" (")[0] for bl in bullets]
    head_figs = _FIG_RE.findall(head)
    if sum(1 for f in head_figs if _figs(f) <= shown) >= 3:
        cuts = [head.find(f) for f in head_figs if _figs(f) <= shown]
        cuts += [m.start() for n in names for m in [re.search(rf"(?<!\w){re.escape(n)}(?!\w)", head, re.I)] if m]
        lead_in = _LEAD_TAIL_RE.sub("", head[:min(cuts)]).rstrip(" (,:;–—-")
        if len(lead_in.split()) >= 3 and not _DANGLING_RE.search(lead_in):
            head, lead = None, lead_in + ":"
    def restates(s: str) -> bool:
        f = _figs(s)
        return bool(f) and len(f & shown) >= _RESTATED_SHARE * len(f)
    kept = [s for s in rest if not restates(s)]
    lines = [*([head] if head else []), lead, *bullets, *kept]
    out = "\n".join(lines)
    # Every result figure the writer wrote is still in the answer, or nothing changes (a share worked out in a
    # restating sentence may go with it).
    in_result = _figs(" ".join(format_number(float(v)) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                               for v in df[c].dropna()))
    return concise._space_leads(out) if (_figs(text) & in_result) <= _figs(out) else summary
