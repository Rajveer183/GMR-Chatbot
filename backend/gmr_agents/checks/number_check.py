"""Number check for written answers: every figure in the summary / insights must
come from the query result.

The answer LLM is told to copy numbers digit-for-digit, but small models still
slip (1,277,180 written as 1,127,180; 3,326,409 as 332,6409). This check finds
each number in the text and accepts it when it matches -- after rounding, or in
lakh / crore / million -- a value in the result, or a simple sum / difference /
share / ratio of two values (the prompt allows those). Anything else is reported
so the pipeline can ask the LLM to correct it, and `repair` fixes what is still
wrong afterwards: a near-miss (same length, at most two digits different) is
replaced by the result's value, otherwise the sentence carrying it is dropped.
"""

from __future__ import annotations

import bisect
import itertools
import math
import re

import pandas as pd

_UNIT = {"lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "l": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7,
         "million": 1e6, "mn": 1e6, "m": 1e6, "k": 1e3, "thousand": 1e3, "billion": 1e9, "bn": 1e9}
# A number (Indian or western grouping, optional decimals) and an optional scale word.
_NUM = re.compile(r"(?<![\w.])(-?\d+(?:,\d+)*(?:\.\d+)?)\s*(%|lakhs?|lac|crores?|cr|million|mn|thousand|billion|bn|[lLkKmM])?(?![\w])")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}:\d{2}\b")


def _grid(df: pd.DataFrame) -> list[list[float | None]]:
    rows = []
    num = df.apply(lambda c: pd.to_numeric(c, errors="coerce")).head(200)
    for r in num.itertuples(index=False):
        rows.append([None if pd.isna(v) or not math.isfinite(float(v)) else float(v) for v in r])
    return rows


def _values(frames: list[pd.DataFrame]) -> list[float]:
    out = {v for df in frames if isinstance(df, pd.DataFrame) and not df.empty
           for row in _grid(df) for v in row if v is not None}
    return sorted(out)


_PCT_COL = re.compile(r"pct|percent|rate|share|efficiency|ratio", re.I)
_MONEY_BEFORE = re.compile(r"(?:rs\.?|inr|₹)\s*$", re.I)


class Allowed(set):
    """The values an answer may state; `.money` leaves out percentage columns, so
    'Rs 65.83 crore' is not accepted just because 65.83 is a % in the result."""
    money: set


def allowed_values(frames: list[pd.DataFrame], extra_text: str = "") -> Allowed:
    """Every value an answer may state: result cells and column totals, plus the
    sum, difference, share (a / b * 100) and ratio of two values in the SAME row
    or the SAME column (Feb vs Jan, SAT / MI, project / total), and a share's
    complement (100 - x); plus the numbers in `extra_text` -- everything the answer
    writer was GIVEN besides the result: the question, the earlier answers it was
    shown, the KPI notes."""
    out = Allowed(_allowed(frames, extra_text, keep_pct=True))
    out.money = _allowed(frames, extra_text, keep_pct=False)
    return out


def _allowed(frames: list[pd.DataFrame], extra_text: str, keep_pct: bool) -> set[float]:
    allowed: set[float] = {abs(n) for n, _u in _numbers(extra_text)}

    def pairs(vals: list[float]) -> None:
        vals = vals[:60]
        allowed.update(vals)
        if keep_pct:  # the complement of a share: 97.56% installed -> 2.44% not installed
            allowed.update(100 - v for v in vals if 0 <= v <= 100)
        for x, y in itertools.permutations(vals, 2):
            allowed.update((x + y, abs(x - y)))
            if y and keep_pct:  # a ratio / share is never a money amount
                allowed.update((x / y * 100, x / y, (x - y) / y * 100, abs(x - y) / abs(y) * 100))

    # One-row results of the same answer (main query + extra query) are one set of facts: their
    # difference / share is computed, not invented. 10 Nov retest: installed-not-SAT 524,818 (main) and
    # eligible pending 263,243 (extra) -> 'not yet due 261,575' was cut, leaving "Of these."
    one_row = [df if keep_pct else df[[c for c in df.columns if not _PCT_COL.search(str(c))]]
               for df in frames if isinstance(df, pd.DataFrame) and len(df) == 1]
    if len(one_row) > 1:
        pairs([v for df in one_row if len(df.columns) for v in _grid(df)[0] if v is not None])
    for df in frames:
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        # Numbers in column names ('non_sat_120_plus', 'pct_time_gt_10') are stated by the result too:
        # '120+ days' was flagged and every sentence carrying it cut (10 Nov retest: 'Across these ten divisions.').
        for c in df.columns:
            allowed.update(abs(n) for n, _u in _numbers(re.sub(r"[_]+", " ", str(c))))
        # Numbers inside label cells ('91-120 days', '120+ days', 'SAT-10') are stated by the
        # result too: '120' was once flagged and the repair cut the answer to "shows 10,".
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                for v in df[c].dropna().astype(str).head(200):
                    allowed.update(abs(n) for n, _u in _numbers(v))
        if not keep_pct:
            df = df[[c for c in df.columns if not _PCT_COL.search(str(c))]]
            if df.empty or not len(df.columns):
                continue
        grid = _grid(df)
        for row in grid:
            pairs([v for v in row if v is not None])
        for c in range(len(df.columns)):
            col = [row[c] for row in grid if row[c] is not None]
            if col:
                allowed.add(sum(col))
                pairs(col + ([sum(col)] if len(col) > 1 else []))
        allowed.update(_label_subtotals(df))
    return {abs(v) for v in allowed if math.isfinite(v)}


_TOTAL_LABEL = re.compile(r"^\s*(?:total|grand total|all|subtotal)\s*$", re.I)


def _label_subtotals(df: pd.DataFrame) -> set[float]:
    """Zone x category results: each category's total over the zones (and each zone's over the categories) is a
    plain sum of shown rows that a ROLLUP (zone, category) has no row for. 4 Dec live: 'CONSUMER for 84,858
    (VARANASI II 41,163, AZAMGARH 31,114, VARANASI I 12,581)' was cut as invented. Only with 2+ label columns; rows
    labelled Total in any label column are left out (they would be counted twice)."""
    labels = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(labels) < 2 or not nums or len(df) > 500:
        return set()
    body = df[~df[labels].astype(str).apply(lambda s: s.str.match(_TOTAL_LABEL)).any(axis=1)]
    out: set[float] = set()
    for lab in labels:
        for _, grp in body.groupby(lab, dropna=True):
            for c in nums:
                v = pd.to_numeric(grp[c], errors="coerce").dropna()
                if len(v) > 1:
                    out.add(float(v.sum()))
    return out


def _numbers(text: str) -> list[tuple[float, str]]:
    text = _DATE.sub(" ", str(text or ""))
    # Range notation '0..6,800' (STATS lines) read as 0 and 800: 12 Nov the scenario answer quoted 6,800 from
    # STATS, it was flagged as invented, and the repair cut the answer to one line.
    text = re.sub(r"(\d)\.\.+(?=\d)", r"\1 to ", text)
    out = []
    for raw, unit in _NUM.findall(text):
        try:
            out.append((float(raw.replace(",", "")), (unit or "").lower()))
        except ValueError:
            continue
    return out


def _tolerance(raw: str, scale: float) -> float:
    """A decimal may be rounded OR truncated: one unit of its last digit ('10.72%' for
    10.7259 -- measured as a frequent false flag, each costing a correction call;
    '42.15 lakh' -> 1,000, '86.7' -> 0.1). A whole number stays exact (half a unit: '363' -> 0.5)."""
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    return (1.0 if decimals else 0.5) * 10 ** -decimals * scale + 1e-9


def _supported(raw: str, unit: str, allowed: set[float], sorted_allowed: list[float]) -> bool:
    value = abs(float(raw.replace(",", "")))
    options = [(value, 1.0)]
    if unit in _UNIT:
        options.append((value * _UNIT[unit], _UNIT[unit]))  # 42.15 lakh -> 4,215,000
    for v, scale in options:
        tol = _tolerance(raw, scale)
        i = bisect.bisect_left(sorted_allowed, v - tol)
        if i < len(sorted_allowed) and sorted_allowed[i] <= v + tol:
            return True
    return False


_GROUPED = re.compile(r"-?\d{1,3}(,\d{3})+(\.\d+)?|-?\d{1,2}(,\d{2})*,\d{3}(\.\d+)?")


def unsupported(text: str, allowed: set[float]) -> list[str]:
    """The numbers in `text` (as written) that no allowed value supports. Small whole
    numbers (3 risks, 30 days, SAT-13) and years are not checked; every figure from
    100 up and every decimal / percentage / lakh-crore figure is."""
    sorted_allowed = sorted(allowed)
    sorted_money = sorted(getattr(allowed, "money", allowed))
    bad = []
    clean = _DATE.sub(" ", str(text or ""))
    for m in _NUM.finditer(clean):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        if not (unit in _UNIT or unit == "%" or "." in raw or abs(value) >= 100):
            continue
        if 1990 <= value <= 2100 and "," not in raw and "." not in raw:
            continue  # years
        if "," in raw and not _GROUPED.fullmatch(raw):
            bad.append(m.group(0).strip())  # malformed grouping like 332,6409
        elif not _supported(raw, unit, allowed, sorted_money if _is_money(clean, m, unit) else sorted_allowed):
            bad.append(m.group(0).strip())
    return bad


def _is_money(text: str, m: re.Match, unit: str) -> bool:
    return unit in ("crore", "crores", "cr") or bool(_MONEY_BEFORE.search(text[max(0, m.start() - 6):m.start()]))


def _near_miss(raw: str, values: list[float]) -> float | None:
    """The result value written with the same number of digits and at most two of
    them different (a transcription slip), when exactly one such value exists."""
    digits = re.sub(r"\D", "", raw.split(".")[0])
    if len(digits) < 4:
        return None
    hits = set()
    for v in values:
        vd = str(int(round(abs(v))))
        if len(vd) == len(digits) and sum(a != b for a, b in zip(vd, digits)) <= 2:
            hits.add(int(round(abs(v))))
    return hits.pop() if len(hits) == 1 else None


def _closest(raw: str, values: list[float]) -> str | None:
    """A figure within 0.5% of exactly one result value (561.37 when the result
    says 561.0) -> that value, written like the result (same decimals)."""
    value = abs(float(raw.replace(",", "")))
    near = {v for v in values if v and abs(abs(v) - value) / abs(v) <= 0.005}
    if len(near) != 1:
        return None
    v = abs(near.pop())
    if float(v).is_integer():
        return _fmt_like(raw, int(v)) if "," in raw or v >= 1000 else str(int(v))
    return f"{v:,.4f}".rstrip("0").rstrip(".")


def _fmt_like(raw: str, value: int) -> str:
    if "," not in raw:
        return str(value)
    if re.search(r"\d,\d{2},\d{3}", raw):  # Indian grouping 12,77,180
        s = str(value)
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        return ",".join(parts + [tail]) if parts else tail
    return f"{value:,}"


_CLAUSE_SEP = r"(?:[,;](?=\s)|\s[–—-](?=\s)|[–—])"


def repair(text: str, allowed: set[float], frames: list[pd.DataFrame]) -> tuple[str, list[str]]:
    """Fix what is still unsupported: replace near-miss figures with the result's
    value; drop sentences whose figure has no match. Returns (text, problems left)."""
    original = text
    original_sentences = set(re.split(r"(?<=[.!?])\s+", text.strip()))
    values = _values(frames)
    for bad in unsupported(text, allowed):
        raw = re.match(r"-?\d[\d,]*(?:\.\d+)?", bad)
        fix = _near_miss(raw.group(0), values) if raw else None
        if fix is not None:
            text = text.replace(raw.group(0), _fmt_like(raw.group(0), fix), 1)
            continue
        snap = _closest(raw.group(0), values) if raw else None
        if snap is not None:
            text = text.replace(raw.group(0), snap, 1)
    # Smallest cut first: a bracketed aside or a comma / dash clause holding the bad figure
    # ("= 505,761.36 (Rs 505.76 lakh)") -- then whole sentences, if others remain.
    for bad in unsupported(text, allowed):
        aside = re.search(r"\s*[(\[][^()\[\]]*" + re.escape(bad) + r"[^()\[\]]*[)\]]", text)
        if aside is None:   # a dash-pair aside: ' – roughly 3,333 fewer – '
            aside = re.search(r"\s[–—]\s[^–—.]*" + re.escape(bad) + r"[^–—.]*\s[–—](?=\s)", text)
        if aside is None:
            # Clause edges are real separators only: ', ' '; ' and spaced / long dashes -- never the comma inside
            # '10,279', the hyphen in 'non-SAT' or the point in '5.13' (10 Nov retest: 'with 10,279 ...' was cut
            # to 'with 10' and 'have non-SAT ...' to 'have non.').
            body = r"(?:(?!" + _CLAUSE_SEP + r"|\.(?:\s|$)).)*"
            aside = re.search(r"\s*" + _CLAUSE_SEP + body + r"?" + re.escape(bad) + body
                              + r"(?=" + _CLAUSE_SEP + r"|\.(?:\s|$)|$)", text)
        if aside is not None:
            start, end = aside.start(), aside.end()
            # Never leave half a bracket: 4 Dec live, 'CONSUMER for 87,712 (VARANASI II 41,163, AZAMGARH 31,114, ...)'
            # lost only 'CONSUMER for 87,712 (VARANASI II 41,163' and read 'AZAMGARH 31,114, VARANASI I 12,581)'.
            while text[start:end].count("(") > text[start:end].count(")") and text.find(")", end) != -1:
                end = text.find(")", end) + 1
            while text[start:end].count(")") > text[start:end].count("(") and ")" in text[start:end]:
                start = text.index(")", start) + 1  # the bracket belongs to the item before: keep it whole
            text = (text[:start] + text[end:]).strip()
    left = unsupported(text, allowed)
    if left:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        kept = [s for s in sentences if not unsupported(s, allowed)]
        if kept:
            text = " ".join(kept)
    # A cut can leave a lead-in with nothing after it ('Of these.', 'Across these ten divisions.'): drop
    # such stubs -- short, no figure, ending where the removed clause was.
    if text != original:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        kept = [s for s in sentences if not _STUB.match(s) or s in original_sentences]
        if kept and len(kept) < len(sentences):
            text = " ".join(kept)
    return text, unsupported(text, allowed)


_STUB = re.compile(r"^(?:(?:of|across|among|in|for|from|with|between|out of)\s+(?:these|them|which|those|this|the)"
                   r"\b[^.!?\d]{0,30}|[^.!?\d\s]+(?:\s+[^.!?\d\s]+){0,2})[.!?]?$", re.I)


# A whole number written with no thousands separator ('KASHI 15087', '1334 meters') that IS a value of the result:
# grouped like the tables show it (15,087). 19 Nov: gpt-oss-20b answers printed bare counts beside comma tables.
# Only exact result values, never years, never identifier columns (consumer numbers, codes, serials).
_BARE_INT = re.compile(r"(?<![\w.,/:#-])(\d{4,})(?![\w/:]|[,.-]\d)")
_ID_COL = re.compile(r"(?:^|_)(?:id|no|num|number|code|serial|account|acct|phone|mobile|pin|pincode|year|yr|batch)(?:$|_)",
                     re.I)


_COUNT_BEFORE_RE = re.compile(r"[:=]\s*$")
_COUNT_AFTER_RE = re.compile(r"\s+(?:meters?|units?|consumers?|tickets?|complaints?|installations?|feeders?|dtrs?|"
                             r"transformers?|readings?|kwh|cases?|batches?|items?)\b", re.I)


def _count_context(text: str, m: re.Match) -> bool:
    """A 1900-2100 figure that is a count, not a year: right after 'label:' / '=' or followed by a unit word.
    20 Nov: month-wise list 'Jun 2025: 1958' stayed bare among grouped values."""
    return bool(_COUNT_BEFORE_RE.search(text[:m.start()]) or _COUNT_AFTER_RE.match(text, m.end()))


def group_digits(text: str, frames: list) -> str:
    if not text or not _BARE_INT.search(text):
        return text
    values: set[int] = set()
    for df in frames:
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        for c in df.columns:
            if _ID_COL.search(str(c)) or not pd.api.types.is_numeric_dtype(df[c]):
                continue
            for v in pd.to_numeric(df[c].head(500), errors="coerce").dropna():
                if math.isfinite(float(v)) and float(v).is_integer() and abs(v) >= 1000:
                    values.add(int(abs(v)))
    if not values:
        return text

    def fix(m: re.Match) -> str:
        n = int(m.group(1))
        if n not in values:
            return m.group(0)
        if 1900 <= n <= 2100 and not _count_context(text, m):
            return m.group(0)   # a year, unless it is plainly a count ('Jun 2025: 1958', '1958 meters')
        return f"{n:,}"
    return _BARE_INT.sub(fix, text)


_ECHOED_MONEY = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*\(\s*(?:rs\.?|inr|₹)\s*(\d[\d,]*(?:\.\d+)?)\s*\)", re.I)


def drop_echoed_money(text: str) -> str:
    """'207,207 (Rs 207,207)': the same number repeated in brackets as rupees. 3 Dec live: a meter count came
    back with this tail (1 of 15,446 logged answers). A bracketed copy of the figure just stated never adds
    anything, and as Rs it gives a count a money unit -- dropped by code."""
    def keep(m: re.Match) -> str:
        same = m.group(1).replace(",", "") == m.group(2).replace(",", "")
        return m.group(1) if same else m.group(0)
    return _ECHOED_MONEY.sub(keep, text)
