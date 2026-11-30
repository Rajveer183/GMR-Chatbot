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
                     r"meters? (?:\w+ )?export(?:ing|ed|s)?\b|"
                     r"block ?(?:load|data|readings?)|blockload|daily (?:usage|readings?)|\bhes data", re.I)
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
# O&M tickets checked against the meters' own readings ('were the ticket meters communicating as per block data'):
# per meter AND day, tickets (Athena) x half-hour block readings (Athena). block_usage, not daily_usage: measured
# 25 Nov on 14 Jul ticket meters, daily_usage (00:00 register read) missed 51 of 348 meters that sent blocks.
_TICKET_RE = re.compile(r"ticket|complaint|o&m|\bom\b", re.I)
_READINGS_RE = re.compile(r"block ?(?:load|data|readings?)|blockload|daily (?:usage|readings?)|\bhes data|"
                          r"communicat|reporting|readings?", re.I)
_TICKET_READING_TABLES = ["unified_active_complaints", "block_usage"]
# Installed meters checked against their first readings (25 Nov: 'installed in July, how many sent daily usage
# within 7 days, zone-wise'): per meter, installations (Athena) x daily_usage (Athena).
_INSTALL_RE = re.compile(r"\binstall", re.I)
_INSTALL_READING_TABLES = ["unified_installations", "daily_usage"]

_HINT_BASE = (
    "CROSS-SYSTEM QUESTION: WFM tables (public.* on Postgres, gmr_wfm_silver.* on Athena) and MDM tables (hes_gold.* "
    "on Athena) are different systems. Put one system's figures in the main SQL and the other's in "
    "extra_queries, each grouped by the SAME key (project / zone / circle, UPPER(name)) and each following its own "
    "topic rules (MDM: one month, the dashboard default when none is asked). The answer lines them up by that key. "
    "Never JOIN a hes_gold / hes_silver table to a public.* (Postgres) table. ")
_HINT_SAT = (
    "EXCEPTION -- MDM meters filtered by their SAT status ('flagged meters which are SAT done', 'not SAT'): one Athena "
    "query, the MDM card table JOINed per meter to (SELECT DISTINCT meter_serial_number FROM "
    "gmr_wfm_silver.sat_meter_mappings) s ON s.meter_serial_number = <hes_gold table>.meter_no -- SAT done = matched, "
    "not SAT = LEFT JOIN ... WHERE s.meter_serial_number IS NULL; keep the card's own filters and month rule, and give "
    "the card's figure too (e.g. COUNT(*) AS flagged, COUNT(s.meter_serial_number) AS sat_done) -- but a threshold the "
    "user states replaces the card's flag ('average power factor below 0.8' = avg_pf < 0.8 AND severity <> 'NoData', "
    "no severity / ageing_days filter). ")
_HINT_COMPLAINTS = (
    "MDM meters that HAVE open O&M complaints / tickets ('net meters not exporting which have open "
    "complaints'): JOIN per meter to (SELECT DISTINCT UPPER(TRIM(old_meter_serial_number)) AS m FROM "
    "gmr_wfm_silver.unified_active_complaints) c ON c.m = UPPER(TRIM(<hes_gold table>.meter_no)) -- never two zone "
    "totals side by side for a 'which have' question. ")
_HINT_TICKET_READINGS = (
    "EXCEPTION -- O&M tickets checked against block / meter readings ('were the meters of raised tickets communicating "
    "as per block data'): one Athena query per meter AND day: tickets t = SELECT DISTINCT UPPER(TRIM("
    "old_meter_serial_number)) AS meter_no, CAST(complaint_created_date AT TIME ZONE 'Asia/Kolkata' AS date) AS d, "
    "complaint_type FROM gmr_wfm_silver.unified_active_complaints (ticket raised date in the window); block data u = "
    "SELECT meter_no, data_date, COUNT(*) AS blocks FROM hes_silver.block_usage WHERE data_date BETWEEN two DATE "
    "literals at most one month apart GROUP BY meter_no, data_date (only these two columns -- cost is ~0.45 GB per day "
    "scanned; no window asked = July 2026: BETWEEN DATE '2026-07-01' AND DATE '2026-07-31'); keep only ticket days that "
    "are FULL block-data days (t.d IN (SELECT data_date FROM u GROUP BY data_date HAVING SUM(blocks) >= 50000000)) -- "
    "HES has gaps, and tail days (1 / 9 / 17 / 24 Jul, 3 Aug: only the next day's 00:00 slot) would count every meter "
    "as silent; say how many days were checked; then LEFT JOIN u ON u.meter_no = "
    "t.meter_no AND u.data_date = t.d: communicating = matched (blocks > 0), not communicating = unmatched; also "
    "full day = blocks >= 46 of 48, partial = 1-45; give tickets checked, communicating (full / partial), not "
    "communicating (and by complaint_type). Not daily_usage (a register read, misses meters that sent blocks). ")
_HINT_INSTALL_READINGS = (
    "EXCEPTION -- installed meters checked against their first readings ('meters installed in July, how many sent daily "
    "usage within 7 days'): one Athena query per meter: i = SELECT UPPER(TRIM(new_meter_serial_number)) AS meter_no, "
    "MIN(mi_date) AS d, MAX(UPPER(TRIM(zone))) AS zone FROM gmr_wfm_silver.unified_installations WHERE mi_date in the "
    "month AND TRIM(COALESCE(new_meter_serial_number,'')) <> '' AND UPPER(TRIM(report_category)) IN ('CONSUMER','DTR',"
    "'FEEDER') GROUP BY 1; u = SELECT meter_no, data_date FROM hes_silver.daily_usage WHERE data_date BETWEEN the "
    "month's 1st AND its last day + N days GROUP BY 1, 2; days = SELECT data_date FROM u GROUP BY data_date HAVING "
    "COUNT(*) >= 2000000 (full HES days); checkable = EXISTS a days.data_date BETWEEN i.d AND i.d + INTERVAL 'N' DAY; "
    "sent = a u row for the meter in that window. Give installed, checkable, sent and sent % of checkable per place "
    "(ROLLUP, label zone_name) and say HES data has gaps (daily_usage ends 23 Jul 2026), so later installs cannot be "
    "checked. ")
PLAN_HINT = _HINT_BASE + _HINT_SAT + _HINT_COMPLAINTS + _HINT_TICKET_READINGS + _HINT_INSTALL_READINGS


def plan_hint(question: str) -> str:
    """The cross-system hint with only the recipes this question needs (the full hint is ~770 tokens and pushed
    25 Nov's installs x daily usage prompt past Groq's 8,000 tokens-per-minute limit)."""
    q = str(question or "")
    ticket = bool(_TICKET_RE.search(q))
    readings = bool(_READINGS_RE.search(q))
    parts = [_HINT_BASE]
    if _METER_SAT_RE.search(q):
        parts.append(_HINT_SAT)
    if ticket and readings:
        parts.append(_HINT_TICKET_READINGS)
    elif ticket:
        parts.append(_HINT_COMPLAINTS)
    elif _INSTALL_RE.search(q) and readings:
        parts.append(_HINT_INSTALL_READINGS)
    return "".join(parts) if len(parts) > 1 else PLAN_HINT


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
    # Also when triage already listed a topic of the other system: planning still needs BOTH catalogs (a single-domain
    # catalog drops the other system's tables -- planner._widened_tables / the SQL guard).
    return "mdm" if triage.get("domain") == "wfm" else "wfm"


def widen(question: str, triage: dict, other: str) -> dict:
    """Triage with the other system's best topic and its tables added (own best topic kept first)."""
    topics = business_rules.topics()
    listed = [t for t in triage.get("topics") or [] if topics.get(t, {}).get("domain", "wfm") == other]
    ranked = listed or [t for t in business_rules.rank_topics(question, len(topics))
                        if t in topics and topics[t].get("domain", "wfm") == other]
    if not ranked:
        return {**triage, "cross_domain": other}
    own = list(triage.get("topics") or [])[:1]
    extra_tables = business_rules.tables_for(ranked[:1])
    if other == "wfm" and _METER_SAT_RE.search(str(question or "")):
        # MDM meters by SAT status: the per-meter SAT table (Athena, joinable to hes_gold) -- the ranked SAT topic
        # often brings only Postgres snapshots, which have no meter column.
        extra_tables = [_SAT_TABLE, *[t for t in extra_tables if t != _SAT_TABLE]]
    if _TICKET_RE.search(str(question or "")) and _READINGS_RE.search(str(question or "")):
        extra_tables = [*_TICKET_READING_TABLES, *[t for t in extra_tables if t not in _TICKET_READING_TABLES]]
    elif _INSTALL_RE.search(str(question or "")) and _READINGS_RE.search(str(question or "")):
        extra_tables = [*_INSTALL_READING_TABLES, *[t for t in extra_tables if t not in _INSTALL_READING_TABLES]]
    elif other == "wfm" and _TICKET_RE.search(str(question or "")):
        # MDM meters that have open complaints: the per-meter ticket table (Athena), not only the gold snapshots.
        extra_tables = ["unified_active_complaints", *[t for t in extra_tables if t != "unified_active_complaints"]]
    return {**triage, "topics": list(dict.fromkeys([*own, ranked[0], *list(triage.get("topics") or [])[1:]]))[:3],
            "tables": list(dict.fromkeys([*(triage.get("tables") or []), *extra_tables])),
            "cross_domain": other}


_MDM_TABLE_RE = re.compile(r"\bhes_(?:gold|silver)\.", re.I)
_WFM_TABLE_RE = re.compile(r"\b(?:public|gmr_wfm_silver)\.", re.I)


def missing_side(triage: dict, sql_texts: list[str]) -> str | None:
    """On a question widened to both systems: the problem text when the plan's queries (main + extras) read only ONE
    system, else None. Live 30 Nov: 'Do meters with repeated O&M complaints also show more hidden outages?' -- the
    plan's reasoning promised a zone-wise hidden-outage query from Athena, but only the complaints SQL was written, and
    the answer said the hidden-outage data was 'not available'. Same once-only retry as every entity problem."""
    other = (triage or {}).get("cross_domain")
    if other not in ("wfm", "mdm"):
        return None
    text = " ".join(str(s or "") for s in sql_texts)
    mdm, wfm = bool(_MDM_TABLE_RE.search(text)), bool(_WFM_TABLE_RE.search(text))
    if not text.strip() or (mdm and wfm):
        return None
    missing = "MDM (hes_gold.*, Athena)" if wfm else "WFM (public.* / gmr_wfm_silver.*)"
    return (f"the question needs both systems but every query reads only one: add the {missing} part -- as "
            "extra_queries grouped by the same key, or one Athena query JOINed per meter")
