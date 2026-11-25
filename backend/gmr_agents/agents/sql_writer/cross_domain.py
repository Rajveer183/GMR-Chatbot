"""Questions that span both systems: WFM (installation, SAT, O&M, stock, revenue) and MDM (HES meter data, power
quality, losses, reliability, theft, mapping audit).

Triage picks ONE domain, so 'do zones with more non-comm O&M tickets show more meters stopped communicating in MDM?'
was planned on the WFM catalog only and refused ('Unknown table communication_failures'). Here the SQL writer adds the
other system's best topic and plans on both catalogs; each query still runs on one engine (the SQL guard enforces it)
and the other system's figures come from a parallel extra query, grouped by the same place key so the answer -- and
the statistics in presentation/stats.py -- can line them up.
"""

from __future__ import annotations

import re

from gmr_agents.catalog import business_rules

# Words that only make sense in one system. Kept narrow: 'supply' (power supply), 'installed' (HES install date)
# and 'meters' alone appear in both, so they do not count.
_MDM_RE = re.compile(r"\bmdm\b|\bhes\b|meter data|stopped communicat|communication failure|feeder loss|\blt loss|"
                     r"\bdt loss|energy loss|energy audit|voltage|power factor|\bsaidi\b|\bsaifi\b|\bcaidi\b|reliability|"
                     r"outage|theft|load violation|dt load|overload|md breach|mapping audit|auto.?index|reverse flow|"
                     r"phase imbalance|current unbalance|consumption spike|hidden outage|data quality|data completeness|"
                     r"net.?meter|non.?net\b|kwh export|export(?:ing|ed|s)? (?:energy|power|kwh|units)|"
                     r"meters? (?:\w+ )?export(?:ing|ed|s)?\b", re.I)
_WFM_RE = re.compile(r"\bwfm\b|install|\bsat\b|o&m|\bom\b|ticket|complaint|stock|inventory|technician|defect|"
                     r"non.?comm|revenue|invoice|receivable|collection|journey|warehouse", re.I)
# WFM words that never describe meter data, for a question triage already sent to an MDM card: there the MDM side is
# given (its card wording need not be in _MDM_RE -- 25 Nov: 'number of non net meter exporting which are sat done'
# went to the Reverse Flow card and 'SAT done' was dropped). Not 'install' (HES install date) or 'non-comm' (MDM's
# non-communicating meters).
_WFM_STRICT_RE = re.compile(r"\bwfm\b|\bsat\b|\bnon[- ]?sat\b|o&m|\bom\b|ticket|complaint|technician|warehouse|"
                            r"\binvoice|receivable|journey", re.I)
# A WFM status of each meter (SAT done / not SAT): answered per METER, not per place.
_METER_SAT_RE = re.compile(r"\b(?:non[- ]?)?sat\b", re.I)
_SAT_TABLE = "sat_meter_mappings"

PLAN_HINT = (
    "CROSS-SYSTEM QUESTION: WFM tables (public.* on Postgres, gmr_wfm_silver.* on Athena) and MDM tables (hes_gold.* "
    "on Athena) are different systems. Put one system's figures in the main SQL and the other's in "
    "extra_queries, each grouped by the SAME key (project / zone / circle, UPPER(name)) and each following its own "
    "topic rules (MDM: one month, the dashboard default when none is asked). The answer lines them up by that key. "
    "EXCEPTION -- MDM meters filtered by their SAT status ('flagged meters which are SAT done', 'not SAT'): one Athena "
    "query, the MDM card table JOINed per meter to (SELECT DISTINCT meter_serial_number FROM "
    "gmr_wfm_silver.sat_meter_mappings) s ON s.meter_serial_number = <hes_gold table>.meter_no -- SAT done = matched, "
    "not SAT = LEFT JOIN ... WHERE s.meter_serial_number IS NULL; keep the card's own filters and month rule, and give "
    "the card's figure too (e.g. COUNT(*) AS flagged, COUNT(s.meter_serial_number) AS sat_done). Never JOIN a "
    "hes_gold table to a public.* (Postgres) table.")


# A planner refusal whose only reason is that the data sits in two systems / engines (25 Nov: 'SAT status and reverse
# flow data reside in different database engines and cannot be joined directly'). Never a reason to refuse.
_SPLIT_REFUSAL_RE = re.compile(
    r"\b(?:different|separate|two|both|multiple)\s+(?:database\s+)?(?:engines?|databases?|systems?|sources?)\b"
    r"|\bcannot\s+be\s+(?:directly\s+)?(?:joined|combined|linked|matched)|\bcan(?:not|'t)\s+(?:directly\s+)?(?:join|combine)\b"
    r"|\bcross[- ](?:engine|database|system)\b", re.I)

SPLIT_RETRY = (
    "\n\nRE-PLAN: your last plan refused because the data sits in two systems / engines. That is NOT a reason to refuse. "
    "If every table is on Athena (hes_gold.* and gmr_wfm_silver.*), JOIN them in one query (per meter: hes_gold "
    "meter_no = gmr_wfm_silver meter_serial_number). Otherwise run each part as its OWN query -- one engine's part in "
    "\"sql\", the other's in \"extra_queries\" -- grouped by the same key (project / zone / circle, or meter number), "
    "and the answer combines the results. Do not return answer_kind \"unanswerable\".")


def split_refusal(reason) -> bool:
    """True when a refusal's only stated reason is that the data lives in two systems / engines."""
    return bool(_SPLIT_REFUSAL_RE.search(str(reason or "")))


def cross_domain(question: str, triage: dict) -> str | None:
    """The other domain ('wfm' / 'mdm') when the question needs both systems, else None."""
    if triage.get("source") == "router" or triage.get("kind") not in (None, "data"):
        return None
    q = str(question or "")
    mdm, wfm = bool(_MDM_RE.search(q)), bool(_WFM_RE.search(q))
    if not (mdm and wfm) and not (triage.get("domain") == "mdm" and _WFM_STRICT_RE.search(q)):
        return None
    other = "mdm" if triage.get("domain") == "wfm" else "wfm"
    topics = business_rules.topics()
    if any(topics.get(t, {}).get("domain", "wfm") == other for t in triage.get("topics") or []):
        return None   # already has a topic of the other system
    return other


def widen(question: str, triage: dict, other: str) -> dict:
    """Triage with the other system's best topic and its tables added (own best topic kept first)."""
    topics = business_rules.topics()
    ranked = [t for t in business_rules.rank_topics(question, len(topics))
              if t in topics and topics[t].get("domain", "wfm") == other]
    if not ranked:
        return triage
    own = list(triage.get("topics") or [])[:1]
    extra_tables = business_rules.tables_for(ranked[:1])
    if other == "wfm" and _METER_SAT_RE.search(str(question or "")):
        # MDM meters by SAT status: the per-meter SAT table (Athena, joinable to hes_gold) -- the ranked SAT topic
        # often brings only Postgres snapshots, which have no meter column.
        extra_tables = [_SAT_TABLE, *[t for t in extra_tables if t != _SAT_TABLE]]
    return {**triage, "topics": [*own, ranked[0], *list(triage.get("topics") or [])[1:]][:3],
            "tables": list(dict.fromkeys([*(triage.get("tables") or []), *extra_tables])),
            "cross_domain": other}
