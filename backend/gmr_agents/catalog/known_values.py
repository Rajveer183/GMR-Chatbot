"""SAT batches and OEM names quoted in the triage and answer system prompts -- read from the live catalog, not typed
into the prompts.

The catalog refresh (catalog.py, at startup and hourly, off the request path) samples the real distinct values of
small Postgres dimension columns. The prompts used to hard-code 'SAT-1 .. SAT-13 (no SAT-14 yet)' and 'AEW, CAP, HPL,
SEIPL' in two places; a new batch or maker now reaches every prompt with the next catalog refresh.

- SAT batches: public.milestone_config.sat_number -- the batch configuration (one row per project + SAT batch with
  its milestone dates). Data tables (complaints, mappings) are not used: a stray value there is not a batch.
- OEMs: the `oem` column of the WFM gold tables (union), placeholders ('UNKNOWN', blank) left out.

No database call: catalog.cached_tables() serves memory, else the cache file. With no values (no catalog yet, column
not sampled) the prompt text simply leaves that list out -- it never falls back to a typed list.
"""

from __future__ import annotations

import re
import threading

_SAT_RE = re.compile(r"^SAT-(\d+)$")
_NOT_A_MAKER = re.compile(r"^(?:|UNKNOWN|NA|N/A|NULL|NONE|OTHERS?|-+)$")
_SAT_TABLE = "milestone_config"

_LOCK = threading.Lock()
_MEMO: dict = {"key": None, "values": ([], [])}


def _wfm_catalog():
    from gmr_agents.catalog.catalog import get_catalog
    return get_catalog("wfm")


def _extract(tables: list) -> tuple[list[str], list[str]]:
    sats: set[int] = set()
    oems: set[str] = set()
    for t in tables:
        for c in t.columns:
            vals = c.sample_values or []
            if t.table_name == _SAT_TABLE and c.column_name == "sat_number":
                for v in vals:
                    m = _SAT_RE.match(re.sub(r"\s+", "", str(v).upper()))
                    if m:
                        sats.add(int(m.group(1)))
            elif c.column_name == "oem":
                for v in vals:
                    name = str(v).strip().upper()
                    if not _NOT_A_MAKER.match(name):
                        oems.add(name)
    return [f"SAT-{n}" for n in sorted(sats)], sorted(oems)


def values() -> tuple[list[str], list[str]]:
    """(SAT batches in order, OEM names) from the catalog; recomputed only when the catalog's table list is replaced
    (a refresh). Before the catalog is in memory the cache file is read once, not on every call."""
    try:
        cat = _wfm_catalog()
        loaded = getattr(cat, "_tables", None)
        key = loaded if loaded is not None else "file"   # the list object itself (held, so its id is never reused)
        with _LOCK:
            if _MEMO["key"] is not key:
                _MEMO["key"], _MEMO["values"] = key, _extract(loaded if loaded is not None else cat.cached_tables())
            return _MEMO["values"]
    except Exception:
        return [], []


def _contiguous(sats: list[str]) -> bool:
    nums = [int(s[4:]) for s in sats]
    return len(nums) >= 2 and nums == list(range(nums[0], nums[0] + len(nums)))


def sat_range(sep: str = "..") -> str:
    """'SAT-1..SAT-13' (contiguous) or 'SAT-1, SAT-2, SAT-5'; '' when unknown."""
    sats = values()[0]
    if not sats:
        return ""
    return f"{sats[0]}{sep}{sats[-1]}" if _contiguous(sats) else ", ".join(sats)


def next_sat() -> str:
    """The first batch number after the last real one ('SAT-14'); '' when unknown."""
    sats = values()[0]
    return f"SAT-{int(sats[-1][4:]) + 1}" if sats else ""


def oem_list() -> str:
    """'AEW, CAP, HPL, SEIPL'; '' when unknown."""
    return ", ".join(values()[1])
