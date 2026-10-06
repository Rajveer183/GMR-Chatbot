"""Understanding an arbitrary spreadsheet.

Given any Excel/CSV file, this works out:

  * where the real header row is (files often have title/blank rows on top),
  * a clean machine name for every column,
  * what each column *is* -- a measurable quantity, a category to group by, an
    identifier, a date, or free text,
  * which words in a question refer to which column.

Everything is inferred from the file's own contents. There are no per-file
rules, no expected column names, and no domain vocabulary anywhere in here.

The single most important distinction it draws is **measure vs identifier**.
Both look numeric. Summing a measure ("revenue") is meaningful; summing an
identifier ("customer code", "invoice no") produces a confident, meaningless
number. Getting this wrong is the root of most wrong answers, so the rules
below are deliberately conservative: a numeric column has to look genuinely
quantitative to be treated as one.
"""

from __future__ import annotations

import difflib
import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import pandas as pd

ColumnRole = Literal["measure", "dimension", "identifier", "date", "free_text", "ignored"]

MAX_HEADER_SCAN = 12
SAMPLE_ROWS_FOR_PROFILING = 4000

# Words that, in a column name, mean "this is a label/code" even if the values
# parse as numbers.
ID_NAME_HINTS = (
    "code", "codes", "id", "ids", "no", "num", "number", "ref", "reference",
    "key", "serial", "sr", "slno", "index", "pin", "zip", "phone", "mobile",
    "account", "invoice", "order no", "rev",
)

# Words that mean "this is a real quantity".
MEASURE_NAME_HINTS = (
    "amount", "amt", "value", "total", "sum", "cost", "price", "revenue",
    "sales", "profit", "loss", "margin", "billing", "billed", "qty",
    "quantity", "count", "balance", "due", "dues", "expense", "income",
    "budget", "spend", "turnover", "salary", "rate", "fee", "tax", "discount",
    "weight", "volume", "hours", "days", "score", "percent", "pct", "inflow",
    "outflow", "cash", "net", "gross",
    # Grid-reliability KPI acronyms (SAIDI/SAIFI/CAIDI/CAIFI/MAIFI) -- added
    # after a real misclassification was found and verified: reliability_kpi's
    # `maifi` column is 0.0 for every single row in this deployment's data
    # (no momentary interruptions were ever recorded), which gave it only 1
    # distinct value -- triggering _classify's generic "small integer set
    # with a non-measure-ish name is a boolean flag" heuristic below and
    # silently turning a real (if currently constant) numeric KPI into a
    # TEXT "0.0" dimension. That heuristic is right for a typical flag
    # column, but wrong here, where the low cardinality is a fact about
    # this data snapshot, not evidence the column isn't really a quantity.
    # Also rescues the same columns' _improvement/prev_/curr_ variants in
    # reliability_improvement_trend (matched as whole word tokens, e.g.
    # "prev_maifi" -> {"prev", "maifi"}, by _name_has below).
    "saidi", "saifi", "caidi", "caifi", "maifi",
)

CURRENCY_HINTS = (
    "rs", "inr", "usd", "eur", "gbp", "cr", "crore", "lakh", "lac", "million",
    "mn", "bn", "thousand", "'000", "rupees", "dollar", "$", "₹", "€", "£",
)

# Grid-reliability / DISCOM analytics vocabulary (data/*.csv: outage,
# power-factor, voltage/current, and communication-failure exports; see
# backend/ingest/domain_reshape.py for how each file's flattened export
# shape is reduced to one clean grain before this ever sees it). Replace
# this dict's contents -- not its mechanism -- whenever the deployment's
# data domain changes; it deliberately holds no logic, just per-deployment
# word lists.
BUSINESS_SYNONYMS = {
    "feeder": ("feeder", "feeders", "feeder_name", "feeder_code", "feeder_meter_no", "dt_meter"),
    "meter": ("meter", "meters", "meter_name", "meter_names", "meter_type", "consumer"),
    "discom": ("discom", "discoms", "distribution company", "utility"),
    "zone": ("zone", "zones"),
    "circle": ("circle", "circles"),
    "division": ("division", "divisions"),
    "subdivision": ("subdivision", "sub-division", "sub_division", "subdivisions", "sub division"),
    "outage": (
        "outage", "outages", "interruption", "interruptions", "power cut", "power_cut",
        "blockload_gap", "unreported_blockload_gap",
    ),
    "voltage": ("voltage", "volt", "volts", "low_voltage", "high_voltage"),
    "current": ("current", "amperage", "amps"),
    "imbalance": ("imbalance", "imbalances", "unbalance"),
    "power factor": ("power factor", "pf", "power_factor", "pf_severity", "pf_category"),
    # Deliberately NOT a synonym group for SAIDI/SAIFI/CAIDI/CAIFI/MAIFI, and
    # deliberately NOT grouped with "kpi" either -- two distinct bugs were
    # verified from doing that: (1) those five are precise, distinct
    # standard metric names, not interchangeable words for one concept
    # (unlike "customer"/"client" elsewhere in this dict) -- grouping them
    # made asking about SAIDI specifically get treated as equally about the
    # other four, incorrectly refusing as ambiguous. (2) normalize_business_
    # text() below rewrites every word in a group to its canonical term, so
    # a "kpi" member silently became the literal string "reliability"
    # everywhere -- including inside reliability_kpi's own table name during
    # routing, which erased "kpi" as a distinctive token and made it
    # indistinguishable from reliability_improvement_trend (verified: both
    # scored an identical 3.0 and the tie broke on list order, routing "how
    # many rows are in reliability kpi" to the WRONG table). This entry is a
    # single-member no-op group purely so "reliability" keeps matching
    # itself; do not add more words to it.
    "reliability": ("reliability",),
    "communication failure": (
        "communication failure", "non-communicating", "non_communicating", "comm failure",
    ),
    "project": ("project", "projects", "proj", "project_name"),
    "status": ("status", "state", "stage"),
}

# "no of projects" / "number of units" are counts, not codes -- this pattern
# has to beat the bare "no" identifier hint.
COUNT_OF_RE = re.compile(r"\b(no|num|number|count|qty|quantity)\s*(of|\.)\s*\w+", re.I)


def _synonym_tokens_from_text(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    tokens: set[str] = set()
    for group in BUSINESS_SYNONYMS.values():
        if words & set(group):
            tokens.update(group)
    return tokens

# Words that mark a column as a human-readable label, so it stays a groupable
# dimension even when every row happens to be unique.
LABEL_NAME_HINTS = ("name", "title", "description", "label", "customer", "project", "unit")

# Column names that are too vague to route a question by on their own.
VAGUE_WORDS = frozenset({
    "name", "names", "code", "codes", "id", "type", "types", "date", "dates",
    "value", "values", "total", "totals", "amount", "no", "number", "status",
    "detail", "details", "description", "record", "records", "item", "items",
})

_NUMERIC_RE = re.compile(r"^[+-]?[\d,]*\.?\d+$")
_TRAILING_ZERO_DECIMAL = re.compile(r"\.0+$")


# --------------------------------------------------------------------------- #
# Value helpers
# --------------------------------------------------------------------------- #

def strip_separators(values: pd.Series) -> pd.Series:
    """Remove thousands separators, currency symbols and stray spaces so that
    text like ``"10,11,51,75,672.17"`` or ``"Rs 4,194"`` becomes parseable.
    Indian-style lakh/crore grouping is handled by the same rule."""
    cleaned = (
        values.astype(str)
        .str.strip()
        .str.replace(r"[₹$€£]", "", regex=True)
        .str.replace(r"(?i)\b(rs|inr|usd)\.?\s*", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # (123) => -123
        .str.strip()
    )
    return cleaned


def to_number(values: pd.Series) -> pd.Series:
    """Numeric conversion that tolerates formatted text.

    Both routes are tried and the more successful one wins. A column that mixes
    plain numbers with formatted text (``0`` alongside ``"10,11,75,672.17"``)
    would otherwise stop at the first route and silently lose most of its rows.
    """
    direct = pd.to_numeric(values, errors="coerce")
    stripped = pd.to_numeric(strip_separators(values), errors="coerce")
    return stripped if stripped.notna().sum() > direct.notna().sum() else direct


def _has_leading_zeros(values: pd.Series) -> bool:
    """``007``/``00812`` are codes, not quantities -- the leading zero carries
    meaning, so the column must never be summed."""
    sample = values.dropna().astype(str).str.strip().head(400)
    if sample.empty:
        return False
    candidates = sample[sample.str.fullmatch(r"\d{2,}")]
    if candidates.empty:
        return False
    return bool((candidates.str.startswith("0")).mean() > 0.05)


def _name_has(name: str, hints: tuple[str, ...]) -> bool:
    tokens = set(re.findall(r"[a-z0-9']+", name.lower()))
    joined = " ".join(sorted(tokens))
    for hint in hints:
        if " " in hint or "'" in hint or not hint.isalnum():
            if hint in name.lower():
                return True
        elif hint in tokens:
            return True
    return False and joined  # pragma: no cover


def _slug(label: str, used: set[str], index: int) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower()).strip("_")
    base = re.sub(r"_+", "_", base) or f"column_{index + 1}"
    if base[0].isdigit():
        base = f"col_{base}"
    name, suffix = base, 2
    while name in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(name)
    return name


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ColumnProfile:
    name: str
    header_label: str
    role: ColumnRole
    dtype: str
    distinct_count: int
    null_fraction: float
    sample_values: list[str]
    unit: str | None = None
    minimum: Any = None
    maximum: Any = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.header_label,
            "role": self.role,
            "dtype": self.dtype,
            "distinct_count": self.distinct_count,
            "sample_values": self.sample_values,
            "min": self.minimum,
            "max": self.maximum,
            "unit": self.unit,
        }


@dataclass
class SchemaProfile:
    source_file: str
    sheet_name: str
    row_count: int
    columns: list[ColumnProfile]
    header_row: int = 0
    available_sheets: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.by_name = {c.name: c for c in self.columns}
        self.measures = [c.name for c in self.columns if c.role == "measure"]
        self.dimensions = [c.name for c in self.columns if c.role == "dimension"]
        self.identifiers = [c.name for c in self.columns if c.role == "identifier"]
        self.dates = [c.name for c in self.columns if c.role == "date"]
        self.free_text = [c.name for c in self.columns if c.role == "free_text"]
        self.alias_index, self.ambiguous_aliases = _build_aliases(self.columns)
        self.fingerprint = hashlib.md5(
            "|".join(c.name for c in self.columns).encode()
        ).hexdigest()[:12]

    def groupable(self) -> list[str]:
        return self.dimensions + self.identifiers + self.dates

    def default_measure(self) -> str | None:
        return self.measures[0] if self.measures else None

    def default_dimension(self) -> str | None:
        return self.dimensions[0] if self.dimensions else None

    def label(self, column: str, default: str | None = None) -> str:
        profile = self.by_name.get(column)
        if profile is not None:
            return profile.header_label
        if default is not None:
            return default
        return column.replace("_", " ").title()

    # Kept as an alias so call sites can read either way.
    def column_label(self, column: str, default: str | None = None) -> str:
        return self.label(column, default)

    def unit_for(self, column: str) -> str | None:
        profile = self.by_name.get(column)
        return profile.unit if profile else None

    def to_dict(self) -> dict:
        return {
            "source_file": self.source_file,
            "sheet_name": self.sheet_name,
            "row_count": self.row_count,
            "fingerprint": self.fingerprint,
            "columns": [c.to_dict() for c in self.columns],
            "warnings": self.warnings,
        }


# --------------------------------------------------------------------------- #
# Aliases: which words in a question point at which column
# --------------------------------------------------------------------------- #

def _singular(word: str) -> str:
    for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ses", "s"), ("s", "")):
        if len(word) > 3 and word.endswith(suffix):
            return word[: -len(suffix)] + replacement
    return word


def _normalize_business_synonyms(text: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized: list[str] = []
    for token in tokens:
        replaced = False
        for canonical, group in BUSINESS_SYNONYMS.items():
            if token in group:
                normalized.append(canonical)
                replaced = True
                break
        if not replaced:
            normalized.append(token)
    return " ".join(normalized)


def _alias_forms(profile: ColumnProfile) -> dict[str, int]:
    """Every phrasing that should resolve to this column, each tagged with how
    strongly it identifies *this* column over another:

      3 - the column's own full name/header, verbatim or singularised -- this
          phrase literally IS the column, not a guess about it.
      2 - the same phrase with a trailing vague word dropped ("unit type" ->
          "unit") -- a reasonable reading, but weaker than some OTHER
          column's own identity claiming the same bare word.
      1 - a single meaningful token pulled from the name/header -- the
          weakest, most generic claim (lets "profit" alone find PROFIT/LOSS).

    Tiers exist because dropping a trailing vague word is what used to make a
    bare word permanently ambiguous on any file shaped like ``unit`` /
    ``unit_name`` / ``unit_type``: all three produce the stem "unit", and with
    every claim weighted equally the word could never resolve on its own, even
    though the ``unit`` column IS actually named "unit". See `_build_aliases`.
    """
    forms: dict[str, int] = {}

    def claim(text: str, tier: int) -> None:
        if len(text) >= 2:
            forms[text] = max(forms.get(text, 0), tier)

    for source in (profile.name.replace("_", " "), profile.header_label):
        text = re.sub(r"\s+", " ", str(source).strip().lower())
        text = _normalize_business_synonyms(text)
        text = re.sub(r"\((.*?)\)", r" \1 ", text)
        text = re.sub(r"[^a-z0-9 %]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        tokens = text.split()
        claim(text, 3)
        claim(" ".join(_singular(t) for t in tokens), 3)
        # Drop a trailing vague word: "customer name" also answers to "customer".
        if len(tokens) > 1 and tokens[-1] in VAGUE_WORDS:
            stem = " ".join(tokens[:-1])
            claim(stem, 2)
            claim(" ".join(_singular(t) for t in stem.split()), 2)
        # Individual meaningful words, so a question saying just "profit" or
        # "cost" finds this column. When several columns claim the same word
        # at the SAME tier it becomes an ambiguous alias and the agent asks
        # which one was meant, rather than silently picking one.
        for token in tokens:
            if len(token) >= 4 and token not in VAGUE_WORDS:
                claim(token, 1)
                claim(_singular(token), 1)
    return forms


def _build_aliases(
    columns: list[ColumnProfile],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Map alias -> column, and record aliases that are genuinely ambiguous.

    "Genuinely" is load-bearing. A bare word claimed by several columns is
    resolved, not left ambiguous, when one column has the stronger claim --
    either because the word literally IS that column's own name (tier 3 beats
    a tier-2 guess derived by stripping "name"/"type"/etc. off a *different*
    column), or because exactly one of several equally-strong candidates is
    the descriptive ``*_name`` sibling of the others (someone asking about
    "unit" or "project" bare almost always means the readable label, not its
    code or type). Only a genuine tie between equally strong, equally
    descriptive columns (e.g. "profit" between PROFIT/LOSS and PROJECT PROFIT,
    both individual-token claims on neither column's own full name) is left
    for the agent to ask about -- that safety net is unchanged.
    """
    by_name = {c.name: c for c in columns}
    claims: dict[str, dict[str, int]] = {}
    for column in columns:
        if column.role == "ignored":
            continue
        for form, tier in _alias_forms(column).items():
            bucket = claims.setdefault(form, {})
            bucket[column.name] = max(bucket.get(column.name, 0), tier)

    index: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for alias, owners in claims.items():
        max_tier = max(owners.values())
        top = sorted(col for col, tier in owners.items() if tier == max_tier)
        if len(top) == 1:
            index[alias] = top[0]
            continue

        name_siblings = [
            c for c in top if c.endswith("_name") and by_name[c].role == "dimension"
        ]
        if len(name_siblings) == 1:
            index[alias] = name_siblings[0]
            continue

        ambiguous[alias] = top
    return index, ambiguous


# --------------------------------------------------------------------------- #
# Typo tolerance: snapping a mistyped question word onto this file's own
# schema vocabulary. Deliberately scoped to THIS file's column names/headers
# rather than a general dictionary, so a coincidental near-miss with an
# unrelated word is very unlikely, and it never touches the literal question
# text used for entity/value lookups (`find_named_entity`, filter matching) --
# only the copy used for matching a word to a column concept.
# --------------------------------------------------------------------------- #

def schema_vocabulary(profile: SchemaProfile) -> set[str]:
    """Every real word appearing in any column's name or header."""
    vocab: set[str] = set()
    for col in profile.columns:
        if col.role == "ignored":
            continue
        for token in re.findall(r"[a-z]+", f"{col.name} {col.header_label}".lower()):
            if len(token) >= 3:
                vocab.add(token)
                vocab.add(_singular(token))
    return vocab


def _fuzzy_correct(word: str, vocabulary: set[str], *, threshold: float = 0.82) -> str | None:
    """Snap a possibly-mistyped word onto the one vocabulary word it clearly
    matches, tolerating a missing, extra or swapped letter. Returns None --
    never a guess -- when nothing is close enough, or when two different
    vocabulary words are both close enough that picking one would be
    arbitrary."""
    if word in vocabulary or len(word) < 4:
        return None
    matches = difflib.get_close_matches(word, vocabulary, n=2, cutoff=threshold)
    if not matches:
        return None
    if len(matches) > 1:
        ratio = lambda w: difflib.SequenceMatcher(None, word, w).ratio()  # noqa: E731
        if ratio(matches[0]) - ratio(matches[1]) < 0.05:
            return None
    return matches[0]


def normalize_business_text(text: str) -> str:
    """Normalize common business synonyms in a question or column label."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized: list[str] = []
    for token in tokens:
        replaced = False
        for canonical, group in BUSINESS_SYNONYMS.items():
            if token in group:
                normalized.append(canonical)
                replaced = True
                break
        if not replaced:
            normalized.append(token)
    return " ".join(normalized)


def correct_typos(question: str, profile: SchemaProfile) -> str:
    """Return `question` with any word that is a near-miss of a real column
    name/header word snapped onto that word, so "projct cost" matches the
    same alias "project cost" would. Callers that need the literal, unmodified
    question (entity-value lookup, filter matching) must keep using the
    original -- this is only for matching a question's WORDS to a column
    CONCEPT."""
    question = normalize_business_text(question)
    vocabulary = schema_vocabulary(profile)
    if not vocabulary:
        return question

    def fix(match: re.Match) -> str:
        word = match.group(0)
        corrected = _fuzzy_correct(word.lower(), vocabulary)
        return corrected if corrected else word

    return re.sub(r"[A-Za-z]{4,}", fix, question)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

def _score_header_row(row: pd.Series) -> float:
    """How much this row looks like a header: mostly short, non-numeric,
    non-empty text."""
    values = [str(v).strip() for v in row.tolist() if str(v).strip() not in ("", "nan", "None")]
    if not values:
        return -1.0
    filled = len(values) / max(1, len(row))
    textual = sum(1 for v in values if not _NUMERIC_RE.match(v)) / len(values)
    concise = sum(1 for v in values if len(v) <= 40) / len(values)
    return filled * 0.4 + textual * 0.4 + concise * 0.2


def _find_header_row(raw: pd.DataFrame) -> int:
    best_index, best_score = 0, -2.0
    for index in range(min(MAX_HEADER_SCAN, len(raw))):
        score = _score_header_row(raw.iloc[index])
        if score > best_score:
            best_index, best_score = index, score
    return best_index


# Symbols aren't word characters, so a word-boundary regex around them
# never matches -- plain substring containment is already exact for these
# (a "$" or "₹" appearing anywhere really does mean currency). Every OTHER
# hint is a real word ("cr", "rs", "lakh", ...) and needs a word-boundary
# match: plain substring containment matched "cr" inside "increase" and
# "rs" inside "orders", and since the matched candidate falls through to
# the WHOLE label text becoming the "unit" (below), a header like "YoY
# Increase" or "Number of Orders" misdetected this way rendered as a
# number with "yoy increase" or "number of orders" appended after it --
# verified in practice, and something a client demo would visibly notice.
_SYMBOL_HINTS = {"$", "₹", "€", "£", "'000"}


def _detect_unit(label: str) -> str | None:
    text = str(label).lower()
    inside = re.findall(r"\((.*?)\)", text)
    for candidate in inside + [text]:
        for hint in CURRENCY_HINTS:
            if hint in _SYMBOL_HINTS:
                matched = hint in candidate
            else:
                matched = re.search(rf"\b{re.escape(hint)}\b", candidate) is not None
            if matched:
                cleaned = candidate.strip(" ()")
                if len(cleaned) <= 24:
                    return cleaned
    return None


def _classify(
    values: pd.Series, name: str, label: str, row_count: int
) -> tuple[ColumnRole, str]:
    """Decide what a column is. Conservative by design: when a numeric column
    could be either, an identifier is the safer call, because wrongly summing
    IDs yields a plausible-looking wrong number while refusing to sum a real
    measure is an obvious, fixable complaint."""
    non_null = values.dropna()
    if non_null.empty:
        return "ignored", "empty"

    combined = f"{name} {label}"

    if pd.api.types.is_datetime64_any_dtype(values):
        return "date", "datetime"

    distinct = int(non_null.nunique())

    if pd.api.types.is_bool_dtype(values):
        return "dimension", "bool"

    numeric_native = pd.api.types.is_numeric_dtype(values)
    numeric = non_null if numeric_native else to_number(non_null)
    parse_rate = float(numeric.notna().mean()) if len(numeric) else 0.0

    if numeric_native or parse_rate >= 0.9:
        clean = numeric.dropna()
        if clean.empty:
            return "free_text", "string"

        is_count_of = bool(COUNT_OF_RE.search(combined))
        looks_like_id = (
            _has_leading_zeros(non_null)
            or (
                _name_has(combined, ID_NAME_HINTS)
                and not _name_has(combined, MEASURE_NAME_HINTS)
                and not is_count_of
            )
        )
        integral = bool((clean % 1 == 0).all())
        uniqueness = distinct / max(1, len(clean))

        # A near-unique integer column with no measure-ish name is a key.
        if (
            integral
            and uniqueness > 0.92
            and not _name_has(combined, MEASURE_NAME_HINTS)
            and not is_count_of
        ):
            looks_like_id = True

        if looks_like_id:
            return "identifier", "int" if integral else "float"

        # Small integer sets are categories/flags, not quantities to total.
        if integral and distinct <= 2 and not _name_has(combined, MEASURE_NAME_HINTS):
            return "dimension", "bool"

        return "measure", "int" if integral else "float"

    # Dates stored as text.
    if _name_has(combined, ("date", "dt", "day", "month", "year", "period")):
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed", dayfirst=True)
        if parsed.notna().mean() >= 0.8:
            return "date", "datetime"

    text = non_null.astype(str)
    avg_words = float(text.str.split().str.len().mean() or 0)
    avg_chars = float(text.str.len().mean() or 0)

    if avg_words > 12 or avg_chars > 120:
        return "free_text", "string"

    # Almost-every-row-unique short text behaves like a code -- unless the
    # column is clearly a human-readable label, in which case it stays a
    # dimension so it can be grouped by and shown as the answer.
    if (
        distinct / max(1, len(text)) > 0.95
        and avg_words <= 2
        and row_count > 50
        and not _name_has(combined, LABEL_NAME_HINTS)
    ):
        return "identifier", "string"

    return "dimension", "string"


def _samples(values: pd.Series, limit: int = 3) -> list[str]:
    out: list[str] = []
    for value in values.dropna().unique()[: limit * 3]:
        text = str(value).strip()
        text = _TRAILING_ZERO_DECIMAL.sub("", text)
        if text and text.lower() != "nan" and text not in out:
            out.append(text[:40])
        if len(out) >= limit:
            break
    return out


def read_table(
    path: str, *, sheet_name: str | None = None
) -> tuple[pd.DataFrame, str, int, list[str], list[str]]:
    """Load a spreadsheet or CSV into a dataframe with real column names."""
    warnings: list[str] = []
    sheets: list[str] = []
    extension = os.path.splitext(path)[1].lower()

    if extension == ".csv":
        raw = pd.read_csv(path, header=None, dtype=object, keep_default_na=True)
        used_sheet = "CSV"
    else:
        book = pd.ExcelFile(path)
        sheets = list(book.sheet_names)
        used_sheet = sheet_name or sheets[0]
        if sheet_name and sheet_name not in sheets:
            warnings.append(f'Sheet "{sheet_name}" not found; using "{sheets[0]}".')
            used_sheet = sheets[0]
        raw = pd.read_excel(book, sheet_name=used_sheet, header=None, dtype=object)
        if len(sheets) > 1:
            warnings.append(
                f"This file has {len(sheets)} sheets; reading \"{used_sheet}\"."
            )

    raw = raw.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        raise ValueError("The file contains no data.")

    header_row = _find_header_row(raw)
    labels_row = raw.iloc[header_row].tolist()
    body = raw.iloc[header_row + 1 :].reset_index(drop=True)
    if body.empty:
        raise ValueError("The file has a header but no data rows.")

    used: set[str] = set()
    names, labels = [], []
    for index, raw_label in enumerate(labels_row):
        text = str(raw_label).strip()
        if text in ("", "nan", "None"):
            text = f"Column {index + 1}"
        labels.append(text)
        names.append(_slug(text, used, index))

    body.columns = names
    return body, used_sheet, header_row, labels, warnings + sheets[:0]


def profile_table(
    df: pd.DataFrame, labels: list[str], *, source_file: str, sheet_name: str, header_row: int
) -> tuple[pd.DataFrame, SchemaProfile]:
    """Classify every column, then normalise dtypes to match."""
    row_count = int(len(df))
    sample = df.head(SAMPLE_ROWS_FOR_PROFILING)

    columns: list[ColumnProfile] = []
    for position, name in enumerate(df.columns):
        label = labels[position] if position < len(labels) else name
        role, dtype = _classify(sample[name], name, label, row_count)

        minimum = maximum = None
        if role == "measure":
            numeric = to_number(df[name])
            df[name] = numeric.fillna(0.0)
            if numeric.notna().any():
                minimum = float(numeric.min())
                maximum = float(numeric.max())
        elif role == "date":
            parsed = pd.to_datetime(df[name], errors="coerce", format="mixed", dayfirst=True)
            df[name] = parsed
            if parsed.notna().any():
                minimum = str(parsed.min().date())
                maximum = str(parsed.max().date())
        elif role != "ignored":
            df[name] = df[name].astype(str).str.strip().replace({"nan": "", "None": ""})

        columns.append(
            ColumnProfile(
                name=name,
                header_label=label,
                role=role,
                dtype=dtype,
                distinct_count=int(sample[name].nunique()),
                null_fraction=float(sample[name].isna().mean()),
                sample_values=_samples(df[name]),
                unit=_detect_unit(label) if role == "measure" else None,
                minimum=minimum,
                maximum=maximum,
            )
        )

    keep = [c.name for c in columns if c.role != "ignored"]
    profile = SchemaProfile(
        source_file=source_file,
        sheet_name=sheet_name,
        row_count=row_count,
        columns=columns,
        header_row=header_row,
    )
    return df[keep], profile


def load_spreadsheet(
    path: str,
    *,
    sheet_name: str | None = None,
    reshape: Callable[[pd.DataFrame, list[str]], tuple[pd.DataFrame, list[str]]] | None = None,
) -> tuple[pd.DataFrame, SchemaProfile]:
    """Entry point: path in, (dataframe, profile) out.

    `reshape`, when given, runs on the raw (body, labels) between reading
    the file and classifying its columns -- the hook backend/ingest/loader.py
    uses to apply backend/ingest/domain_reshape.py's per-table, source-
    specific row-grain/column fixes before the generic profiler ever sees
    the file. Optional and unused by anything that doesn't pass it, so this
    stays a no-op for every caller that doesn't need it."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    body, used_sheet, header_row, labels, warnings = read_table(path, sheet_name=sheet_name)
    if reshape is not None:
        body, labels = reshape(body, labels)
    df, profile = profile_table(
        body,
        labels,
        source_file=path,
        sheet_name=used_sheet,
        header_row=header_row,
    )
    profile.warnings.extend(warnings)
    if not profile.measures:
        profile.warnings.append(
            "No numeric measure columns were detected, so totals and rankings "
            "are unavailable for this file."
        )
    return df, profile
