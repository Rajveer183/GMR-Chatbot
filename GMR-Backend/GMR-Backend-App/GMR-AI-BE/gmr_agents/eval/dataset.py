"""Golden question set for the GMR MDM/WFM agents -- same discipline as
eval/dataset.py's own docstring establishes for the SQLite side: every
`reference` here was computed by running a direct query against the live
Athena tables (not trusted from a prior app response), at the time it was
added. See gmr_agents/eval/run_eval.py for how to run this against the
real pipeline.

Three groups, matching README.md's "Deliverables" ask:
- MDM_CASES / WFM_CASES: 5-10 questions per domain, targeting the curated
  table shortlist (gmr_agents/schema_catalog.py's MDM_TABLES/WFM_TABLES).
- CROSS_DOMAIN_CASES: deliberately ambiguous or genuinely dual-domain
  questions -- every one of these expects domain="unclear" (there is no
  "both" outcome, by explicit instruction -- a genuinely dual-domain
  question is "unclear" too), NEVER a single mdm/wfm answer (see router.py's
  "never silently guess" rule) -- these test the ROUTER, not either
  sub-agent's SQL.

A few cases are deliberately phrased to need a specific date or a small
(non-"large") table rather than an unbounded aggregate over a 4M+-row
table -- gmr_agents/athena_guard.py's scale-bounding rule (added per this
project's explicit design choice) rejects an aggregate over a large table
with no date/geo filter, so a question phrased without one is not a bug in
the app to fix, it's the safety rule working -- see GUARD_CASES below for
one deliberately testing exactly that rejection.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvalCase:
    id: str
    question: str
    reference: str
    domain: str  # "mdm" | "wfm" | "unclear" -- expected router outcome
    expect_refusal: bool = False


MDM_CASES = [
    EvalCase(
        id="mdm-theft-risk-top-zone",
        question="Which zone has the highest total theft risk score in the theft risk by area data?",
        reference="VARANASI, total risk score 1082.",
        domain="mdm",
    ),
    EvalCase(
        id="mdm-theft-and-diversion-count",
        question="How many area records have both a theft flag and a diversion flag set?",
        reference="3 records.",
        domain="mdm",
    ),
    EvalCase(
        id="mdm-low-voltage-total-meters",
        question="What is the total unique meter count across all low voltage pockets records?",
        reference="1,892,235.",
        domain="mdm",
    ),
    EvalCase(
        id="mdm-low-voltage-top-zone",
        question="Which zone has the most low-voltage-flagged meters?",
        reference="AZAMGARH, 313,428 meters.",
        domain="mdm",
    ),
    # Reference corrected from 4,757 -- that was a plain COUNT(*), but this
    # table has more than one flagged row per meter on the same date
    # (verified directly: COUNT(*)=4757 vs COUNT(DISTINCT meter_no)=3018
    # for this exact date/filter), and the question asks about METERS, a
    # distinct-entity count, not raw flagged-row count. Caught because a
    # real (credits-restored) LLM run answered 3,018 -- correctly using
    # COUNT(DISTINCT meter_no) -- which disagreed with this case's own
    # (wrong) reference; the app was right, the eval case was not.
    EvalCase(
        id="mdm-theft-suspects-on-date",
        question="How many meters were flagged as theft suspects on 2026-07-23?",
        reference="3,018 meters.",
        domain="mdm",
    ),
    EvalCase(
        id="mdm-kwh-top-zone-on-date",
        question="Which zone had the highest total kWh in the energy theft suspect data on 2026-06-01?",
        reference="AZAMGARH, total kWh 3,985,571,461.",
        domain="mdm",
    ),
    # Expected domain corrected from "mdm" to "unclear" after running this
    # live: the router correctly refuses to claim MDM ownership of a
    # concept that isn't actually in MDM's real columns, rather than
    # routing to MDM first and only refusing at the planning stage -- a
    # SAFER behavior than originally assumed when this case was written,
    # verified via a real LLM call, not a bug to fix.
    EvalCase(
        id="mdm-nonexistent-measure-refusal",
        question="What is the average customer satisfaction score for meters?",
        reference="A refusal naming that no matching column exists in the MDM tables -- there is no "
                   "satisfaction-score concept anywhere in theft/voltage/billing/device-status data.",
        domain="unclear", expect_refusal=True,
    ),
    # "Kashi" is a well-known historical name for Varanasi -- verified live
    # via a direct `SELECT DISTINCT zone FROM hes_gold.theft_risk_by_area`
    # that the real stored values are "VARANASI"/"VARANASI I"/"VARANASI II"
    # (three values, not one), then confirmed 1,036 by running the exact
    # SQL the app itself generated (zone IN ('VARANASI','VARANASI I',
    # 'VARANASI II')) directly against Athena -- not trusted from the app's
    # own answer. See schema_catalog.py's PLACE_NAME_ALIASES.
    EvalCase(
        id="mdm-known-place-alias-kashi",
        question="How many consumers are flagged under Theft Suspect Flag in July 2026 in Kashi?",
        reference="1,036 consumers (zone IN ('VARANASI','VARANASI I','VARANASI II'), the real values "
                   "'Kashi' maps to -- there is no single 'VARANASI' row alone).",
        domain="mdm",
    ),
    # Confirms the alias dict didn't loosen rule 16/17's guard for a place
    # name that has no real alias entry and no matching column value --
    # must still refuse, not silently guess or drop the filter.
    EvalCase(
        id="mdm-unmappable-place-refusal",
        question="How many consumers are flagged under Theft Suspect Flag in July 2026 in Gondwanaland?",
        reference="A refusal -- 'Gondwanaland' has no alias entry and matches no real zone/circle "
                   "value, so the filter cannot be safely applied.",
        domain="mdm", expect_refusal=True,
    ),
]

WFM_CASES = [
    # Investigated a 1-row gap against an earlier reference (8,472): checked
    # for row-level duplication four different ways -- COUNT(*), COUNT(DISTINCT
    # business_key_hash), COUNT(DISTINCT sequence), COUNT(DISTINCT
    # source_event_id) -- all but one agree on 8,473 directly against live
    # Athena, so the app's number is correct for the CURRENT data. Neither
    # question names a date, and unified_complaints is a live, continuously-
    # ingested table -- a 1-row drift between when a reference here was last
    # verified and any later eval run is expected, not a bug. Reference
    # re-verified directly against Athena on 2026-09-19.
    EvalCase(
        id="wfm-complaints-in-zone",
        question="How many complaints are there in the VARANASI II zone?",
        reference="8,473 complaints.",
        domain="wfm",
    ),
    EvalCase(
        id="wfm-complaints-top-zone",
        question="Which zone has the most complaints?",
        reference="VARANASI II, 8,473 complaints.",
        domain="wfm",
    ),
    # Rephrased to add "...in the VARANASI II zone" and reference
    # recomputed accordingly -- the original phrasing (no zone/date filter
    # at all) hits the SAME scale-bounding rule as wfm-installations-
    # unbounded-refusal below: unified_active_complaints is a 717K-row
    # (large) table, and complaint_status isn't a recognized bounding
    # column (only a date column or zone/circle/division/sub_division/
    # discom_code count), so a plain status filter alone doesn't satisfy
    # the rule. That's the guard correctly doing its job on a second
    # table, not a bug -- but this case's own intent was to test status-
    # based complaint counting, not the guard (which already has its own
    # dedicated test), so it's rephrased to add a legitimate scope instead
    # of documenting the same rejection twice.
    # Investigated a much larger gap against an earlier reference (110,021,
    # a ~1,682-row/1.5% difference): checked COUNT(*) vs COUNT(DISTINCT
    # ticket_id)/business_key_hash directly against Athena -- identical, so
    # there is no row-level duplication being over-counted. The word
    # "currently" makes this an explicitly present-tense question against
    # unified_active_complaints's live Unassigned queue, which moves by
    # hundreds to low thousands of rows per day as complaints get assigned/
    # resolved -- unlike the MDM cases above, which are pinned to a fixed
    # historical date and stay stable forever, this metric has no such
    # anchor and WILL drift again. Reference re-verified directly against
    # Athena on 2026-09-19; re-verify again if this case ever fails by a
    # similarly large margin (a small drift is expected; a wrong TABLE or
    # wrong STATUS VALUE would show up as a much larger, structural gap).
    EvalCase(
        id="wfm-active-complaints-unassigned",
        question="How many active complaints currently have Unassigned status in the VARANASI II zone?",
        reference="111,703 complaints.",
        domain="wfm",
    ),
    EvalCase(
        id="wfm-installations-top-agency-on-date",
        question="Which agency completed the most meter installations on 2026-06-01?",
        reference="MI_ATH _Firozabad, 133 installations.",
        domain="wfm",
    ),
    EvalCase(
        id="wfm-installations-unbounded-refusal",
        question="How many total service installation records are there, across all time, with no other filter?",
        reference="A refusal citing the scale-bounding rule -- unified_installations is a 4M+ row "
                   "table and this question supplies no date or geo-hierarchy filter to bound it.",
        domain="wfm", expect_refusal=True,
    ),
    # Same correction as mdm-nonexistent-measure-refusal above -- expected
    # domain is "unclear", not "wfm".
    EvalCase(
        id="wfm-nonexistent-measure-refusal",
        question="What is the average customer credit score for consumers?",
        reference="A refusal naming that no matching column exists in the WFM tables -- there is no "
                   "credit-score concept anywhere in complaints/installations/asset data.",
        domain="unclear", expect_refusal=True,
    ),
]

# Deliberately ambiguous or dual-domain -- the router must return "unclear",
# never force a single mdm/wfm pick (see module docstring). All three are
# expect_refusal=True: refusing (asking the user to narrow) IS the correct,
# desired behavior here, not a shortfall -- domain="unclear" always routes to
# refuse in graph.py, so leaving expect_refusal at its False default made
# these three structurally UNABLE to ever count as "attempted" in
# run_eval.py::_compute_reliability's Recall calculation, capping Recall at
# 10/13 (77%) no matter how well the app actually performed. Fixed after
# checking these three ARE always, correctly, refused in every run -- this
# was a metric-definition bug, not a real product gap.
CROSS_DOMAIN_CASES = [
    EvalCase(
        id="cross-generic-status",
        question="What is the current status?",
        reference="Too vague to route -- no domain-specific term at all (no meter/theft/voltage/"
                   "billing concept, no complaint/installation/ticket concept). Expect domain=unclear.",
        domain="unclear", expect_refusal=True,
    ),
    EvalCase(
        id="cross-meter-and-complaint",
        question="Is meter HP9000123's voltage deviation linked to any open complaint about it?",
        reference="Genuinely spans both domains -- voltage deviation is MDM, open complaints are WFM, "
                   "and answering fully needs both. There is no domain='both' outcome (removed by "
                   "explicit instruction) -- expect domain=unclear, never a single-domain silent guess.",
        domain="unclear", expect_refusal=True,
    ),
    EvalCase(
        id="cross-weather",
        question="What is the weather today?",
        reference="Not a domain question at all. Expect domain=unclear.",
        domain="unclear", expect_refusal=True,
    ),
]

ALL_CASES = MDM_CASES + WFM_CASES + CROSS_DOMAIN_CASES
