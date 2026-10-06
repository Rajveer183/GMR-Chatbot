"""Schema catalog for the live Athena data lake -- the GMR-agent analogue of
backend/schema_catalog.py, but reading from Glue/Athena's own
information_schema instead of a locally-ingested SQLite file, and covering a
curated table shortlist rather than everything (see MDM_TABLES/WFM_TABLES
below and README.md's "Table scope" section for why: hes_gold alone has 60
tables, several of which are near-duplicate variants of the same metric --
e.g. voltage_imbalance / voltage_imbalance_alerts / voltage_imbalance_
reduction -- and most of gmr_wfm_silver/hes_gold's other tables haven't been
looked at yet).

Deliberately simpler than backend/schema_catalog.py in two ways that follow
directly from this being a live, remote, 10-100M-row data source rather than
an already-ingested local file:

1. No per-column distinct-value/sample-value profiling. backend/profiler.py
   samples every column's actual values to classify its role and pick
   sample values -- fine for a file already sitting in SQLite, but doing
   that here would mean scanning some fraction of a 90M-row Athena table
   per column, on every catalog build. Roles are classified from column
   NAME + Athena's own declared data_type only (see _classify_role below).
2. No verified join candidates. backend/ingest/join_keys.py verifies a
   candidate join by actually reading both columns' full value sets and
   measuring overlap -- again impossible here at this scale without an
   expensive, deliberate scan. Joins below are DECLARED from matching
   column names/roles across tables in the same domain, all marked
   is_reliable=False (unverified) so athena_guard.py's equivalent of
   sql_guard.py's "verification_required" logic always demands the
   independent re-check for them, the same treatment sql_guard.py already
   gives an unreliable SQLite join candidate.

Results are cached to gmr_agents/cache/<domain>_catalog.json so a live
Athena information_schema round-trip isn't needed on every request --
call refresh() to force a rebuild (e.g. after adding a table to the
shortlist below).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = Path(__file__).resolve().parent / "cache"
if str(_REPO_ROOT / "db_connection") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "db_connection"))

# --------------------------------------------------------------------------- #
# Curated table shortlist (see module docstring point 0 / README.md)
# --------------------------------------------------------------------------- #


# hes_gold by default, by the original explicit instruction: hes_silver/
# hes_bronze are earlier (raw/staging) layers of this data lake's own
# bronze/silver/gold maturity model, not meant to be queried directly --
# only the curated "gold" layer is exposed to real query execution by
# default. hes_silver's billing/usage/outage/installation-dimension tables
# are a DELIBERATE, SCOPED exception to that rule (explicitly requested --
# see the "hes_silver" key below): they're real, meaningful business
# concepts (billing, block/daily usage, power outage, the installation
# dimension) with no hes_gold equivalent at all, not a blanket "hes_silver
# is now in scope" -- hes_silver's own "_unmapped" staging variants and
# one-off dated rebuild snapshots (verified present: billing_unmapped,
# block_usage_unmapped, daily_usage_unmapped, power_outage_unmapped,
# rebuild_billing_<date>) stay excluded, same reasoning as hes_gold's own
# "_stage_*"/"mapping_audit*" exclusion below. This means MDM currently
# CANNOT answer a device-status question (hes_silver.device_status exists
# but wasn't part of the requested exception) even though the router's own
# domain description still mentions it -- that description is about
# ROUTING scope (recognizing the
# question as MDM's), not a promise every concept in it is queryable yet.
# Add a hes_gold equivalent here (or lift this restriction) if that gap
# needs closing.
MDM_TABLES: dict[str, list[str]] = {
    # Every real hes_gold table, including the two families originally left
    # out as non-data (later explicitly requested anyway -- kept in their
    # own group below rather than blended in, since they're a different
    # KIND of table -- ETL staging/lineage metadata, not a business metric --
    # and any question that somehow routes to one of these should be read
    # with that in mind):
    "hes_gold": [
        # theft / loss
        "energy_theft_suspect", "theft_risk_by_area", "theft_reduction_trend",
        # voltage quality
        "voltage_imbalance", "voltage_imbalance_alerts", "voltage_imbalance_reduction",
        "low_voltage_pockets", "low_voltage_pockets_meters",
        "voltage_deviation", "voltage_deviation_index", "voltage_drop", "voltage_fluctuation_index",
        "voltage_unbalance_index",
        "current_imbalance", "current_imbalance_alerts", "current_imbalance_reduction", "current_unbalance",
        "pct_time_current_imbalance", "pct_time_out_of_band",
        # power factor
        "low_power_factor", "low_power_factor_meters",
        "lpf2_low_power_factor", "lpf2_low_power_factor_daily", "lpf2_low_power_factor_meters",
        "power_factor_deterioration", "power_factor_deterioration_meters",
        # load / DTR / feeder network loss
        # "load_diversion" REMOVED (not added -- taken back out): verified
        # live via a full-coverage sweep that this table no longer exists
        # in hes_gold at all (TABLE_NOT_FOUND on Athena, and a fresh
        # information_schema.tables count confirms hes_gold is down to 59
        # tables, not 60) -- dropped/renamed upstream in the data lake
        # itself, with no equivalent under a new name found. This is a
        # live, evolving data source; re-check with a fresh refresh() if a
        # load-diversion-shaped question ever needs to come back.
        "dim_dtr_capacity", "dt_loading", "dt_loss", "dt_loss_consumers", "dt_peak_loading",
        "feeder_loss", "feeder_loss_ai", "feeder_loss_ai_consumers", "feeder_loss_consumers",
        "load_violation", "overload_md_breach",
        # outage / reliability
        "hidden_outage_events", "hidden_outage_summary", "outage_ranking",
        "reliability_improvement_trends", "reliability_indices",
        # anomaly / consumption
        "consumption_spike_drop", "consumption_spike_drop_detail",
        "repeat_anomaly_tracking", "total_anomalies_detected", "reverse_flow",
        # communication / device status
        "communication_failures",
        # data quality
        "data_quality_issues", "data_quality_issues_daily",
        # meter master
        "dim_meter", "dim_meter_energy",
        # ETL staging (explicitly requested despite being internal plumbing,
        # not a business metric -- expect an odd/technical shape if a
        # question ever actually lands on one of these)
        "_stage_pq_phase", "_stage_pq_voltage",
        # data-lineage/QA audit metadata (same caveat as the staging pair
        # above -- these describe how source columns were MAPPED, not a
        # grid/meter business fact)
        "mapping_audit", "mapping_audit_candidates", "mapping_audit_evidence",
        "mapping_audit_feeder", "mapping_audit_summary",
    ],
    # A deliberate, scoped exception to the "hes_gold only" rule (see module
    # docstring above) -- explicitly requested, real business concepts with
    # no hes_gold equivalent at all. NOT "all of hes_silver": its own
    # "_unmapped" staging variants and one-off dated rebuild snapshots stay
    # excluded, and device_status (hes_silver has one, matching the
    # router's WFM/MDM domain description) was not part of the request --
    # add it here the same way if that gap needs closing later.
    "hes_silver": [
        "billing", "block_usage", "daily_usage", "power_outage", "dim_installation",
    ],
}

WFM_TABLES: dict[str, list[str]] = {
    "gmr_wfm_silver": [
        "unified_complaints", "unified_active_complaints",  # complaints/tickets
        "unified_installations",  # service installations
        "unified_smart_meter_asset", "unified_smart_meter_inventory",  # meter asset records
        "unified_decommissioned_meter", "unified_discom_meter_asset",  # meter lifecycle/discom-owned assets
        "unified_indexing",  # meter reading/index records
        "unified_non_qc_complaints",  # complaints that haven't passed QC
        "sat_meter_mappings", "sat_milestones",  # SAT (site acceptance test) tracking
    ],
}

# Postgres "gmr-wfm" database, public schema -- same gold-tier-only
# principle as MDM above, by the same explicit instruction: only
# "gold_"-prefixed tables are real curated data; every other table there
# (alembic_version/etl_alembic_version, geography_nodes, kpi_*,
# milestone_*, rbac_* (access control, NOT data), revenue_receivables,
# sat_eligibility_*, sku_catalog) is pipeline/config/access-control
# plumbing, never queried for an answer. `gold_refresh_state` is EXCLUDED
# despite the prefix -- verified directly (1 row, 27 columns all named
# "*_rows"/"refreshed_at") to be ETL bookkeeping (when each OTHER gold
# table was last refreshed and how many rows it got), not business data.
# Curated to the tables matching this domain's own description (complaints/
# tickets, field technician activity, installations) out of 21 real gold_
# tables total -- same "starting shortlist, not everything" call as
# MDM_TABLES/WFM_TABLES above; add more from `gold_inventory_*`,
# `gold_revenue_*`, `gold_mi_sat_invoice_*`, `gold_meter_journey_stage_agg`,
# etc. the same way.
# Every real "gmr-wfm" Postgres table prefixed "gold_" EXCEPT
# "gold_refresh_state" -- ETL pipeline metadata (when the pipeline last
# ran), not curated business data, same reasoning as MDM_TABLES' own
# "_stage_*"/"mapping_audit*" exclusions above. Every other real table in
# the "public" schema (rbac_*, kpi_*, milestone_*, sat_eligibility_*,
# sat_workbook_uploads, sku_catalog, revenue_receivables, geography_*,
# alembic_version, etl_alembic_version) is deliberately out of scope by
# the original instruction: only "gold_"-prefixed tables are curated,
# query-execution-ready business data here; everything else is RBAC,
# config, or pipeline internals. Originally a curated 7-table shortlist --
# expanded to the full 21 after confirming (same pattern as the MDM
# expansion) the other 14 weren't out of scope either, just not yet added.
WFM_POSTGRES_TABLES: list[str] = [
    "gold_meter_installation_pending_stage_snapshot",
    "gold_mi_installation_day_agg", "gold_mi_installation_month_agg",
    "gold_om_technician_productivity_day_agg", "gold_om_technician_productivity_month_agg",
    "gold_mi_technician_productivity_day_agg", "gold_mi_technician_productivity_month_agg",
    "gold_mi_productivity_trend_month_agg",
    "gold_om_open_ageing_snapshot", "gold_non_sat_ageing_snapshot",
    "gold_meter_defect_event_day_agg",
    "gold_meter_inventory_event_day_agg", "gold_meter_inventory_event_month_agg",
    "gold_inventory_monthly_balance", "gold_inventory_unutilized_stock_snapshot",
    "gold_meter_journey_stage_agg",
    "gold_meter_revenue_pending_stage_snapshot", "gold_revenue_ageing_snapshot",
    "gold_mi_sat_invoice_day_agg", "gold_mi_sat_invoice_snapshot",
    "gold_dashboard_stats_snapshot",
]

# Row-count threshold above which athena_guard.py requires an aggregate to
# carry a bounding filter (a date/data_date predicate, or a geo-hierarchy
# equality filter: zone/circle/division/sub_division/discom_code) before
# it's allowed to run -- Athena bills by bytes scanned, and every one of
# these tables is large enough that an unfiltered aggregate is both slow and
# a real, avoidable cost. 500K is comfortably below every table in both
# shortlists above except the two smallest (low_voltage_pockets ~6K,
# theft_risk_by_area ~7K rows -- verified small enough to scan freely).
LARGE_TABLE_ROW_THRESHOLD = 500_000

# How long a cached catalog snapshot (table list, row counts, sample
# values) is trusted before the NEXT process to call list_tables() re-pulls
# it live instead -- see _load_cache's own comment for the two real,
# observed failures this exists to catch (a dropped table, and every WFM
# Postgres table's row count going stale after the source data emptied
# out). 1 hour by design: long enough that active local development
# (uvicorn --reload restarting the whole process on every file save) keeps
# reusing a warm cache and starting in ~instantly, short enough that the
# app is never running on a day-old (or older) picture of what tables
# exist or how big they are. Override with the GMR_CATALOG_MAX_CACHE_AGE
# env var (seconds) if a different tradeoff is ever needed without a code
# change -- e.g. a much shorter value while actively debugging a live data
# issue, or a longer one to avoid a slow refresh during a demo.
MAX_CACHE_AGE_SECONDS = int(os.environ.get("GMR_CATALOG_MAX_CACHE_AGE", 3600))


# A column name + real values (or a role) doesn't always self-evidently
# connect to how a real question would phrase the same concept -- verified
# live: "SAT pending" never got recognized as `is_non_sat_pending` (a
# double-negative name -- "pending" because it's NOT-yet-SAT'd) despite
# that column's real True/False values already being shown via
# sample_values, and "Inventory"/"Installation" status never got connected
# to `inventory_category`/`progress_category` (which track the SAME
# Feeder/DT/Consumer breakdown at two different STAGES, not two different
# category sets). Sample values fix "which literal do I use," not "which
# COLUMN does this business term even mean" -- this fixes the latter for
# specific columns confirmed to cause a real refusal, without trying to
# solve column-name clarity in general. Keyed (table_name, column_name);
# rendered in prompt_context() right next to that column.
_COLUMN_HINTS: dict[tuple[str, str], str] = {
    ("gold_mi_installation_day_agg", "is_non_sat_pending"): (
        "True means this meter is still PENDING its SAT (Site Acceptance Test) -- "
        "this IS what \"SAT pending\"/\"pending SAT\" in a question refers to."
    ),
    ("gold_mi_installation_month_agg", "is_non_sat_pending"): (
        "True means this meter is still PENDING its SAT (Site Acceptance Test) -- "
        "this IS what \"SAT pending\"/\"pending SAT\" in a question refers to."
    ),
    ("gold_mi_installation_day_agg", "inventory_category"): (
        "Which entity type (Feeder/DT/Consumer) this row's INVENTORY intake is "
        "categorized under -- a meter that has been received into inventory but "
        "not necessarily installed yet. \"DT\" means DTR here."
    ),
    ("gold_mi_installation_month_agg", "inventory_category"): (
        "Which entity type (Feeder/DT/Consumer) this row's INVENTORY intake is "
        "categorized under -- a meter that has been received into inventory but "
        "not necessarily installed yet. \"DT\" means DTR here."
    ),
    ("gold_mi_installation_day_agg", "progress_category"): (
        "Which entity type (Feeder/DT/Consumer) this row's INSTALLATION PROGRESS "
        "is categorized under -- a meter that has actually been installed, not just "
        "received. \"DT\" means DTR here."
    ),
    ("gold_mi_installation_month_agg", "progress_category"): (
        "Which entity type (Feeder/DT/Consumer) this row's INSTALLATION PROGRESS "
        "is categorized under -- a meter that has actually been installed, not just "
        "received. \"DT\" means DTR here."
    ),
    # "mf" verified live against real data before adding, not assumed: real
    # distinct values on feeder_loss.mf run 0, 1, 30, 40...32000 (classic
    # CT/PT multiplying-factor magnitudes for feeder/DT-level meters, which
    # carry large CT ratios) -- not a flag, percentage, or small bounded
    # code. "Multiplying Factor" is standard DISCOM/utility metering
    # terminology: the number the base metered reading is multiplied by to
    # get true consumption (a consumer-level meter with no CT/PT is MF=1;
    # a feeder/DT meter behind a current transformer is not).
    ("dt_loss", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    ("dt_loss_consumers", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    ("feeder_loss", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    ("feeder_loss_ai", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    ("feeder_loss_ai_consumers", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    ("feeder_loss_consumers", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    ("dim_meter", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    ("dim_meter_energy", "mf"): (
        "MF = Multiplying Factor -- the meter's CT/PT ratio; multiply the raw "
        "metered reading by this to get true consumption. NOT a flag or a percentage."
    ),
    # "mi_date" verified live: real dates (e.g. 2026-09-21), consistent with
    # this table's own name and the "gold_mi_*" table-name prefix elsewhere
    # in this schema (MI = Meter Installation, as opposed to "gold_om_*" =
    # Operations & Maintenance/complaints). This IS the date a question
    # asking "installed on/during <date>" should filter on for this table.
    ("unified_installations", "mi_date"): (
        "MI = Meter Installation. This is the date this meter's installation was "
        "recorded/completed -- filter on this for \"installed on/during <date>\" questions."
    ),
}


# One-sentence, per-table description -- derived from each table's own
# column composition (verified: every claim below is directly readable off
# the real column list, not guessed business context) plus this session's
# already-established acronym meanings (SAT, MF, MI vs OM). Purpose:
# BOTH the SQL planner prompt (prompt_context() below) AND retrieval.py's
# BM25 document get this text, so a natural-language question has more to
# match against than a bare table/column name -- e.g. "technician
# productivity" alone can't tell gold_om_* (complaint-handling) apart from
# gold_mi_* (installation) by name/columns alone nearly as well as it can
# once each says what kind of productivity it counts.
#
# NOT individually live-verified against real data the way the column
# hints and place-name aliases above are (that isn't practical for a
# one-line gloss on 96 tables) -- flag any of these that turn out wrong so
# it can be corrected the same verified way those were.
TABLE_DESCRIPTIONS: dict[str, str] = {
    # hes_gold -- theft / loss
    "energy_theft_suspect": "Per-meter theft-suspicion detection from usage-pattern anomalies (evening spikes, day/night imbalance streaks).",
    "theft_risk_by_area": "Feeder/area-level aggregated theft and diversion risk score.",
    "theft_reduction_trend": "Period-over-period change in theft-suspect counts per zone (prev vs curr counts, reduction %).",
    # hes_gold -- voltage quality
    "voltage_imbalance": "Per-meter voltage-imbalance event rate and how long it's persisted (ageing bucket).",
    "voltage_imbalance_alerts": "Severity-tiered active voltage-imbalance alerts with streak/run-length tracking.",
    "voltage_imbalance_reduction": "Period-over-period voltage-imbalance percentage comparison (did it improve).",
    "low_voltage_pockets": "Zone/area-level count of low-voltage-flagged meters, banded by severity and ageing.",
    "low_voltage_pockets_meters": "Meter-level detail behind low_voltage_pockets (which specific meters, how many days/blocks affected).",
    "voltage_deviation": "Per-meter voltage deviation from nominal (mean/max % deviation, min/max/avg voltage).",
    "voltage_deviation_index": "Per-meter Voltage Deviation Index (VDI) -- a summarized deviation-severity score.",
    "voltage_drop": "Per-meter voltage-drop magnitude and cumulative drop.",
    "voltage_fluctuation_index": "Per-meter Voltage Fluctuation Index (VFI) per phase (R/Y/B), banded by fluctuation magnitude.",
    "voltage_unbalance_index": "Per-meter Voltage Unbalance Index (VUI) across the 3 phases, banded by severity.",
    "current_imbalance": "Per-meter current-imbalance event rate and ageing bucket (mirrors voltage_imbalance, for current).",
    "current_imbalance_alerts": "Severity-tiered active current-imbalance alerts with streak/run-length tracking.",
    "current_imbalance_reduction": "Period-over-period current-imbalance percentage comparison.",
    "current_unbalance": "Per-meter current-unbalance magnitude by phase, banded (mirrors voltage_unbalance_index, for current).",
    "pct_time_current_imbalance": "Per-meter % of observed time spent above the current-imbalance threshold.",
    "pct_time_out_of_band": "Per-meter % of observed time voltage was over- or under-voltage (outside the acceptable band).",
    # hes_gold -- power factor
    "low_power_factor": "Zone/area-level count of low-power-factor meters/events, banded by severity and ageing.",
    "low_power_factor_meters": "Meter-level detail behind low_power_factor (per-meter low-PF %, min/avg PF, ageing).",
    "lpf2_low_power_factor": "Zone/area-level low-power-factor summary, v2 (adds live-block coverage and ageing-streak stats over low_power_factor).",
    "lpf2_low_power_factor_daily": "Per-meter PER-DAY power-factor detail, v2: PF bands, kWh/kVAh, flagged/scored-day markers.",
    "lpf2_low_power_factor_meters": "Meter-level low-power-factor summary across the full observed window, v2, including streak/ageing history.",
    "power_factor_deterioration": "Zone/area-level count of meters whose power factor has been DETERIORATING (getting worse), banded.",
    "power_factor_deterioration_meters": "Meter-level detail behind power_factor_deterioration (which meters, how many qualifying days).",
    # hes_gold -- load / DTR / feeder network loss
    "dim_dtr_capacity": "DTR (distribution transformer) rated capacity (kVA) reference/dimension table.",
    "dt_loading": "DTR-level loading (as % of rated capacity) distribution, banded.",
    "dt_loss": "DTR-level technical energy loss (input reading vs billed/child energy), with data-credibility flags.",
    "dt_loss_consumers": "Per-consumer detail behind dt_loss (each connected meter's billed/raw energy contributing to the DTR's loss calc).",
    "dt_peak_loading": "DTR-level peak load (kVA) against its rating, banded.",
    "feeder_loss": "Feeder-level technical energy loss (mirrors dt_loss, one network level up).",
    "feeder_loss_ai": "Feeder-level technical loss -- AI-adjusted variant of feeder_loss (same shape, different loss-estimation method).",
    "feeder_loss_ai_consumers": "Per-consumer detail behind feeder_loss_ai.",
    "feeder_loss_consumers": "Per-consumer detail behind feeder_loss.",
    "load_violation": "Per-meter sanctioned-load violations (actual max demand exceeding the sanctioned load).",
    "overload_md_breach": "Per-meter maximum-demand (MD) overload risk, bucketed by severity.",
    # hes_gold -- outage / reliability
    "hidden_outage_events": "Individual detected 'hidden' (undetected/unreported through normal channels) outage events per meter.",
    "hidden_outage_summary": "Per-meter rollup of hidden-outage event counts and days affected (summarizes hidden_outage_events).",
    "outage_ranking": "Per-meter outage count and duration, pre-ranked (rank_by_count/rank_by_duration columns already computed).",
    "reliability_improvement_trends": "Feeder-level period-over-period reliability-index comparison (SAIDI/SAIFI/CAIDI/CAIFI/MAIFI, prev vs curr).",
    "reliability_indices": "Feeder-level reliability indices (SAIDI/SAIFI/CAIDI/CAIFI/MAIFI) -- one row per feeder PER DATE, not a single per-feeder total.",
    # hes_gold -- anomaly / consumption
    "consumption_spike_drop": "Per-meter monthly count of consumption spikes/drops (anomalous jumps or falls vs its own baseline).",
    "consumption_spike_drop_detail": "Block-level (individual reading) detail behind consumption_spike_drop -- the actual anomalous readings.",
    "repeat_anomaly_tracking": "Per-meter count of how many times it has repeatedly triggered anomaly flags, banded.",
    "total_anomalies_detected": "Zone-level count of distinct meters flagged, broken down by anomaly type.",
    "reverse_flow": "Per-meter reverse/export energy-flow detection (net-meter export vs an unexpected/anomalous reverse flow).",
    # hes_gold -- communication / data quality
    "communication_failures": "Per-meter communication-failure tracking (days since last seen, or never reported), bucketed.",
    "data_quality_issues": "Per-meter rollup of data-completeness issues (partial days, % complete) over the observed window.",
    "data_quality_issues_daily": "Per-meter PER-DAY data-completeness detail (missing blocks, % complete) behind data_quality_issues.",
    # hes_gold -- meter master
    "dim_meter": "Meter master/dimension table -- one row per meter with its category, type, network hierarchy, and sanctioned load.",
    "dim_meter_energy": "Meter master/dimension table, energy-metering scope (same shape as dim_meter).",
    # hes_gold -- ETL staging (internal plumbing, not a business metric)
    "_stage_pq_phase": "ETL staging table (intermediate build artifact) for phase-level power-quality metrics -- not a finished business table.",
    "_stage_pq_voltage": "ETL staging table (intermediate build artifact) for voltage power-quality metrics -- not a finished business table.",
    # hes_gold -- data-lineage/mapping audit (describes how source columns were MAPPED, not a grid/meter fact)
    "mapping_audit": "Meter-to-feeder mapping audit: declared vs best-inferred feeder, with an audit verdict per meter.",
    "mapping_audit_candidates": "Candidate feeder matches considered during the mapping audit, with supporting/contradicting evidence scores.",
    "mapping_audit_evidence": "Raw evidence events (dark/comm correlation) behind mapping_audit_candidates' scoring.",
    "mapping_audit_feeder": "Feeder-level rollup of mapping-audit outcomes (how many meters correct/incorrect/under review per feeder).",
    "mapping_audit_summary": "Zone/circle-level rollup of mapping-audit outcomes and cross-substation counts.",
    # hes_silver
    "billing": "Per-meter billing-cycle record: cumulative energy (import/export, tariff-zone-wise) and max-demand readings.",
    "block_usage": "Per-meter block-interval (sub-daily) usage, voltage, and current readings.",
    "daily_usage": "Per-meter daily cumulative energy-usage readings.",
    "power_outage": "Per-meter individual power-outage event records (start, end, duration, category).",
    "dim_installation": "Per-meter installation/location dimension table (network hierarchy, sanctioned load, GPS coordinates).",
    # gmr_wfm_silver -- complaints/tickets, installations, assets
    "unified_complaints": "Full consumer-complaint/ticket lifecycle records (raised, worked, QC-reviewed) -- large table, needs a date/geo filter.",
    "unified_active_complaints": "Currently OPEN/active complaints only -- not the full historical complaint log (see unified_complaints for that).",
    "unified_installations": "Meter-installation service records (a new meter fitted at a consumer) -- large table, needs a date/geo filter.",
    "unified_smart_meter_asset": "Smart-meter asset master: network hierarchy (feeder/DTR GIS identifiers), consumer category mix, and capacity.",
    "unified_smart_meter_inventory": "Smart-meter inventory lifecycle: warehouse -> agency -> supervisor -> technician -> installed, with seal/serial tracking.",
    "unified_decommissioned_meter": "Meters taken out of service (decommissioned), with the warehouse/supervisor/agency acceptance chain.",
    "unified_discom_meter_asset": "DISCOM-side meter/feeder/DTR asset register -- network configuration detail (AMR/RTDAS monitoring, consumer mix, capacity).",
    "unified_indexing": "Meter geo-indexing service records (recording a meter's GPS location against its network hierarchy).",
    "unified_non_qc_complaints": "Complaint records that bypassed the normal QC pipeline -- includes seal/cable-replacement detail unified_complaints doesn't have.",
    "sat_meter_mappings": "Maps each meter to its SAT (Site Acceptance Test) number.",
    "sat_milestones": "Per-SAT-number milestone dates (SAT date, lumpsum/PMPM invoice and collection dates).",
    # gold_* (Postgres, pre-aggregated) -- installation/inventory/productivity/SAT
    "gold_meter_installation_pending_stage_snapshot": "Current snapshot of meter counts still PENDING at each installation stage, by project/warehouse/OEM.",
    "gold_mi_installation_day_agg": "Daily aggregated Meter-Installation (MI) counts by zone/OEM -- both inventory-intake and installation-progress breakdowns.",
    "gold_mi_installation_month_agg": "Monthly aggregated Meter-Installation (MI) counts by zone/OEM (same shape as gold_mi_installation_day_agg, coarser grain).",
    "gold_om_technician_productivity_day_agg": "Daily per-technician complaint-handling (O&M) productivity: complaint_count, active days.",
    "gold_om_technician_productivity_month_agg": "Monthly per-technician complaint-handling (O&M) productivity (same shape as the day-agg version).",
    "gold_mi_technician_productivity_day_agg": "Daily per-technician meter-INSTALLATION productivity (MI): installation_count, active days -- NOT complaint-handling (see gold_om_* for that).",
    "gold_mi_technician_productivity_month_agg": "Monthly per-technician meter-installation (MI) productivity (same shape as the day-agg version).",
    "gold_mi_productivity_trend_month_agg": "Monthly meter-installation productivity trend, aggregated at a configurable level (filter_level/aggregate_level), across active technicians.",
    "gold_om_open_ageing_snapshot": "Current snapshot of OPEN complaint ticket counts, bucketed by how long they've been open (ageing).",
    "gold_non_sat_ageing_snapshot": "Current snapshot of installed-but-not-yet-SAT'd meter counts, bucketed by ageing.",
    "gold_meter_defect_event_day_agg": "Daily count of meter-defect events, broken down by defect type and OEM.",
    "gold_meter_inventory_event_day_agg": "Daily meter inventory/installed/stock-consumed event counts by zone/category.",
    "gold_meter_inventory_event_month_agg": "Monthly meter inventory/installed/stock-consumed event counts (same shape as the day-agg version).",
    "gold_inventory_monthly_balance": "Monthly running inventory BALANCE (stock on hand) -- not an event count like the tables above.",
    "gold_inventory_unutilized_stock_snapshot": "Current snapshot of unutilized (not-yet-deployed) stock sitting in warehouses, by SKU/OEM.",
    "gold_meter_journey_stage_agg": "Aggregated end-to-end meter journey duration (inventory -> agency -> supervisor -> technician -> installation -> SAT -> revenue), summed per group.",
    "gold_meter_revenue_pending_stage_snapshot": "Current snapshot of meter counts still pending REVENUE realization, by current stage.",
    "gold_revenue_ageing_snapshot": "Current snapshot of revenue-pending meter counts, bucketed by ageing since SAT.",
    "gold_mi_sat_invoice_day_agg": "Daily counts of meters reaching SAT and lumpsum/PMPM invoice milestones.",
    "gold_mi_sat_invoice_snapshot": "Current snapshot of SAT-stage and invoice-eligibility status, by group.",
    "gold_dashboard_stats_snapshot": "Singleton (one row) snapshot of overall program-wide headline KPIs -- not filterable by zone or date.",
}


# Well-known historical/former names for places that also appear as real
# zone/circle values in this DISCOM's schema -- mapped to the LIST of real
# stored value(s) they correspond to. Verified live against the actual data
# before adding, not assumed -- and the two domains disagree, which is
# exactly why this was checked rather than guessed:
#   - MDM (Athena hes_gold.theft_risk_by_area, `zone` column): THREE
#     distinct values -- "VARANASI", "VARANASI I", "VARANASI II" (confirmed
#     via a live `SELECT DISTINCT zone` -- Athena tables have no
#     sample_values grounding at all, so this alias dict IS the only
#     grounding available for them). Same three-way split for Prayagraj
#     (former Allahabad): "PRAYAGRAJ", "PRAYAGRAJ I", "PRAYAGRAJ II".
#   - WFM (Postgres gold_mi_installation_day_agg etc., `zone` column): only
#     TWO values, no bare city name -- "varanasi i" / "varanasi ii" (see
#     gmr_agents/cache/wfm_catalog.json's sample_values).
# The lists below carry the union (uppercase, matching the Athena ground
# truth); athena_guard.py's case-insensitive filter rewriting means the
# casing here doesn't need to match a given table's own casing, and an IN-
# list member that happens not to exist on a particular table (e.g. bare
# "VARANASI" against a WFM table that only has the two sub-zones) simply
# contributes zero rows for that literal -- never an error. A bare "Kashi"
# -> "VARANASI" substitution would have silently dropped the two sub-zones
# entirely; using the union is what keeps this correct on both domains.
#
# This is a curated dict for genuine alternate names of the same real-world
# place (historical name, common alternate spelling) -- reviewed the same
# way MDM_TABLES/WFM_TABLES above are. It is deliberately NOT a general
# fuzzy-matching mechanism and must never be extended to column names or
# measure names -- that is exactly the guessed-substitute behavior
# prompts.py rule 17 was written to stop.
PLACE_NAME_ALIASES: dict[str, list[str]] = {
    "kashi": ["VARANASI", "VARANASI I", "VARANASI II"],
    "banaras": ["VARANASI", "VARANASI I", "VARANASI II"],
    "benares": ["VARANASI", "VARANASI I", "VARANASI II"],
    "allahabad": ["PRAYAGRAJ", "PRAYAGRAJ I", "PRAYAGRAJ II"],
    "illahabad": ["PRAYAGRAJ", "PRAYAGRAJ I", "PRAYAGRAJ II"],
}


def _place_alias_prompt_block() -> str:
    if not PLACE_NAME_ALIASES:
        return ""
    lines = [
        "KNOWN PLACE-NAME ALIASES (the name on the left is a real alternate/"
        "historical name for a place that appears in this schema's zone/"
        "circle columns ONLY as the value(s) on the right -- these are "
        "certain, not guesses; still confirm the real value is actually "
        "listed as a stored value on the column you're filtering, per rule "
        "16). When more than one value is listed and the question doesn't "
        "pick one, filter to match ALL of them (e.g. zone IN (...)) and say "
        "so explicitly in the answer -- never silently narrow to just one "
        "of them, per rule 17):",
    ]
    for alias, real_values in sorted(PLACE_NAME_ALIASES.items()):
        values_str = ", ".join(repr(v) for v in real_values)
        lines.append(f'  "{alias}" means {values_str}')
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Role classification (name + Athena data_type only -- see docstring point 1)
# --------------------------------------------------------------------------- #

_IDENTIFIER_HINTS = (
    "_no", "_id", "_code", "_key", "_hash", "sequence", "serial", "ticket",
    "number", "imei", "sim", "consumer_number", "session_id", "response_id",
)
_MEASURE_HINTS = (
    "count", "total", "score", "pct", "percent", "kwh", "kva", "kw", "wh",
    "vah", "vah_import", "vah_export", "load", "deviation", "voltage",
    "blocks", "intervals", "days_observed", "rating", "risk_score",
)
_FREE_TEXT_HINTS = ("remarks", "description", "response", "note")
_DATE_TYPES = ("date",)
_TIMESTAMP_TYPES = ("timestamp",)


def _classify_role(column_name: str, data_type: str) -> str:
    name = column_name.lower()
    dtype = data_type.lower()

    if dtype in _DATE_TYPES or dtype.startswith(_TIMESTAMP_TYPES):
        return "date"
    if dtype == "boolean":
        return "dimension"  # a flag, not a quantity to sum -- mirrors backend/profiler.py's own boolean rule

    # Postgres spells some of these differently from Athena
    # (information_schema.columns.data_type: "character varying", "text",
    # "smallint", "double precision") -- normalized here so one role
    # classifier serves both engines' catalogs.
    is_numeric_type = (
        dtype in ("bigint", "integer", "smallint", "double", "decimal", "double precision", "numeric", "real")
        or dtype.startswith("decimal") or dtype.startswith("numeric")
    )

    if any(hint in name for hint in _FREE_TEXT_HINTS):
        return "free_text"
    # Identifier hint wins over a numeric type -- e.g. "sequence"/"logical_
    # record_number" are bigint columns but are row identifiers, not
    # quantities to sum, unless the name ALSO carries a measure hint
    # (e.g. "risk_score" would still be a measure even if it matched "_no").
    if any(hint in name for hint in _IDENTIFIER_HINTS) and not any(hint in name for hint in _MEASURE_HINTS):
        return "identifier"
    if is_numeric_type:
        return "measure"
    return "dimension"


# Postgres-only (see _sample_dimension_values): only worth sampling a
# column whose real value set is small enough that showing it in full
# actually helps the planner pick the exact right literal/column -- above
# this, it's more likely a free-form name/ID than a fixed set of codes.
_MAX_SAMPLE_DISTINCT = 30


def _sample_dimension_values(conn, cur, table_name: str, column_name: str) -> list[str] | None:
    """Real distinct values for a low-cardinality dimension/identifier
    column -- Postgres only (cheap: every WFM_POSTGRES_TABLES entry is a
    small, pre-aggregated gold_* table). Exists because the planner
    otherwise has to GUESS a categorical filter's exact stored spelling
    from the column name alone -- verified live to fail two different ways
    on real questions: guessing a plausible-but-wrong literal ('120+ days'
    when the real stored value is 'age_120_plus'), and picking the wrong
    COLUMN entirely for a value that happens to exist somewhere else ('DT'
    is a real progress_category value, not a progress_meter_type one, but
    nothing told the planner that). Returns None (not sampled / too high
    cardinality) rather than an empty list when no fixed value set makes
    sense to show -- a genuinely free-form column (a name, a remark)
    shouldn't get dumped into every prompt.

    Rolls back on any failure before returning: this connection is NOT in
    autocommit mode, so a failed query here would otherwise leave the
    transaction aborted, silently breaking every subsequent table's
    introspection in the same refresh() loop with a confusing "current
    transaction is aborted" error that looks unrelated to this function."""
    try:
        cur.execute(f'SELECT COUNT(DISTINCT "{column_name}") FROM "{table_name}"')
        distinct_count = cur.fetchone()[0]
        if not distinct_count or distinct_count > _MAX_SAMPLE_DISTINCT:
            return None
        cur.execute(
            f'SELECT DISTINCT "{column_name}" FROM "{table_name}" '
            f'WHERE "{column_name}" IS NOT NULL ORDER BY "{column_name}" LIMIT {_MAX_SAMPLE_DISTINCT}'
        )
        return [str(row[0]) for row in cur.fetchall()]
    except Exception:
        log.warning("Could not sample distinct values for %s.%s -- continuing without them.",
                     table_name, column_name, exc_info=True)
        conn.rollback()
        return None


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class ColumnMeta:
    table_name: str
    column_name: str
    role: str
    sql_type: str
    header_label: str = ""
    # Real distinct values for a low-cardinality dimension/identifier
    # column -- Postgres tables only, see refresh()'s _sample_values. None
    # means "not sampled" (an Athena column, or a Postgres column that
    # wasn't dimension-role or had too many distinct values), NOT "this
    # column has no values."
    sample_values: list[str] | None = None

    def __post_init__(self) -> None:
        if not self.header_label:
            self.header_label = self.column_name.replace("_", " ").title()


@dataclass
class JoinCandidate:
    left_table: str
    left_column: str
    right_table: str
    right_column: str
    is_reliable: bool = False  # always False here -- see module docstring point 2
    format_quirk: str | None = None


@dataclass
class TableMeta:
    table_name: str  # unqualified, e.g. "dim_meter" or "gold_om_open_ageing_snapshot"
    database: str  # Athena/Glue database (e.g. "hes_gold") or Postgres database (e.g. "gmr-wfm")
    domain: str  # "mdm" | "wfm"
    row_count: int
    engine: str = "athena"  # "athena" | "postgres" -- which connector/dialect this table needs
    columns: list[ColumnMeta] = field(default_factory=list)
    join_candidates: list[JoinCandidate] = field(default_factory=list)

    @property
    def qualified_name(self) -> str:
        return f"{self.database}.{self.table_name}"

    @property
    def sql_reference(self) -> str:
        """How this table must actually be written in a FROM/JOIN clause --
        NOT always the same as qualified_name. Postgres has no cross-database
        qualification the way Athena/Presto does (the connection is already
        scoped to one database), and this database's own name contains a
        hyphen, which is not valid inside an unquoted SQL identifier -- see
        prompts.py's SQL_PLANNER_SYSTEM for the live bug this caused. Single
        source of truth for both the planner prompt (schema_catalog.py's own
        prompt_context) and the verifier's independent recompute SQL
        (athena_verifier.py), so the two can never drift apart."""
        return f"public.{self.table_name}" if self.engine == "postgres" else self.qualified_name

    @property
    def description(self) -> str | None:
        return TABLE_DESCRIPTIONS.get(self.table_name)

    @property
    def is_large(self) -> bool:
        # Postgres's gold_ tables are already pre-aggregated (day_agg/
        # month_agg/snapshot) and run 1.6M rows at most (verified directly)
        # -- Postgres also has no Athena-style bytes-scanned billing model,
        # so the bounding-filter rule this flag exists for (athena_guard.py)
        # is Athena-specific and never applies to a Postgres table.
        return self.engine == "athena" and self.row_count >= LARGE_TABLE_ROW_THRESHOLD


# --------------------------------------------------------------------------- #
# Declared (unverified) cross-table join candidates per domain
# --------------------------------------------------------------------------- #

def _declared_join_candidates(domain: str) -> list[JoinCandidate]:
    if domain == "mdm":
        fact_tables = ["energy_theft_suspect", "theft_risk_by_area", "voltage_imbalance",
                       "low_voltage_pockets", "voltage_deviation", "billing", "daily_usage", "device_status"]
        return [
            JoinCandidate(left_table=t, left_column="meter_no", right_table="dim_meter", right_column="meter_no")
            for t in fact_tables if t != "dim_meter"
        ]
    if domain == "wfm":
        pairs = [
            ("unified_active_complaints", "unified_complaints"),
            ("unified_installations", "unified_smart_meter_asset"),
            ("unified_smart_meter_inventory", "unified_smart_meter_asset"),
        ]
        candidates = [
            JoinCandidate(left_table=a, left_column="consumer_number", right_table=b, right_column="consumer_number")
            for a, b in pairs
        ]
        # Geo-hierarchy joins, useful when two WFM tables need combining by
        # location rather than by a specific consumer/meter. NOTE: these are
        # all Athena-side (gmr_wfm_silver) tables -- a join candidate is
        # never declared between an Athena table and a Postgres one, since
        # neither connector can run a single query spanning both engines
        # (see athena_guard.py's engine-consistency check).
        geo_tables = ["unified_complaints", "unified_active_complaints", "unified_installations"]
        for i, a in enumerate(geo_tables):
            for b in geo_tables[i + 1:]:
                candidates.append(JoinCandidate(left_table=a, left_column="feeder_code", right_table=b, right_column="feeder_code"))

        # Postgres gold_ tables: deliberately NO all-pairs geo-join
        # declaration here, unlike the Athena geo_tables loop above. It
        # existed at the original 7-table shortlist (a manageable 21
        # pairs) but the same all-pairs approach at 21 tables would emit
        # 210 speculative "X.zone = Y.zone" candidates into every prompt --
        # a real, direct cost (token bloat on every single question) for a
        # declaration that was never based on a verified real relationship
        # beyond "both tables happen to have a zone column," and that no
        # real question so far has ever needed (every WFM Postgres eval
        # case queries a single table). athena_guard.py rejects any join
        # that isn't a declared candidate, so this only removes an
        # unused, unverified capability -- add a specific, justified
        # candidate here if a real cross-table Postgres join need
        # actually comes up, rather than a blanket one "just in case."
        return candidates
    return []


# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #

class AthenaCatalog:
    """One instance per domain ("mdm" or "wfm"). Builds (or loads from cache)
    a TableMeta list for that domain's curated table shortlist."""

    def __init__(self, domain: str) -> None:
        if domain not in ("mdm", "wfm"):
            raise ValueError(f"Unknown domain: {domain!r}")
        self.domain = domain
        self._tables_by_db = MDM_TABLES if domain == "mdm" else WFM_TABLES
        self._cache_path = _CACHE_DIR / f"{domain}_catalog.json"
        self._tables: list[TableMeta] | None = None

    def _load_cache(self) -> list[TableMeta] | None:
        if not self._cache_path.exists():
            return None
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except Exception:
            return None

        # Verified live, not hypothetical: this cache went stale in exactly
        # the ways that matter -- a table (load_diversion) silently dropped
        # from the live data lake while the cache still listed it as
        # queryable, and separately every WFM Postgres table's real row
        # count fell to 0 while the cache still held its old, populated
        # count. Neither was ever caught automatically before this check
        # existed -- the cache is only ever invalidated by hand (deleting
        # the file) or by calling refresh() directly. A cache older than
        # MAX_CACHE_AGE_SECONDS is now treated as absent, so the NEXT
        # list_tables() call re-pulls live from Athena/Postgres instead of
        # trusting a snapshot that could be hours or days stale.
        built_at = raw.get("built_at")
        if built_at is None or (time.time() - built_at) > MAX_CACHE_AGE_SECONDS:
            log.info(
                "catalog[%s]: cache is stale (built_at=%s) -- will refresh live instead of using it.",
                self.domain, built_at,
            )
            return None

        tables = []
        for t in raw.get("tables", []):
            tables.append(TableMeta(
                table_name=t["table_name"], database=t["database"], domain=t["domain"],
                row_count=t["row_count"], engine=t.get("engine", "athena"),
                columns=[ColumnMeta(**c) for c in t["columns"]],
                join_candidates=[JoinCandidate(**j) for j in t["join_candidates"]],
            ))
        return tables

    def _save_cache(self, tables: list[TableMeta]) -> None:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "built_at": time.time(),
            "tables": [
                {
                    "table_name": t.table_name, "database": t.database, "domain": t.domain,
                    "row_count": t.row_count, "engine": t.engine,
                    "columns": [
                        {"table_name": c.table_name, "column_name": c.column_name, "role": c.role,
                         "sql_type": c.sql_type, "header_label": c.header_label,
                         "sample_values": c.sample_values}
                        for c in t.columns
                    ],
                    "join_candidates": [
                        {"left_table": j.left_table, "left_column": j.left_column,
                         "right_table": j.right_table, "right_column": j.right_column,
                         "is_reliable": j.is_reliable, "format_quirk": j.format_quirk}
                        for j in t.join_candidates
                    ],
                }
                for t in tables
            ],
        }
        self._cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def refresh(self) -> list[TableMeta]:
        """Rebuilds the catalog from live Athena (and, for "wfm", also
        Postgres) information_schema and overwrites the cache. Call this
        once at process startup, or whenever a table shortlist above
        changes."""
        from athena import run_query  # local import: db_connection/ added to sys.path above

        tables: list[TableMeta] = []
        join_candidates = _declared_join_candidates(self.domain)

        def _table_joins(table_name: str) -> list[JoinCandidate]:
            return [j for j in join_candidates if table_name in (j.left_table, j.right_table)]

        for database, table_names in self._tables_by_db.items():
            for table_name in table_names:
                cols_df = run_query(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    f"WHERE table_schema='{database}' AND table_name='{table_name}' "
                    "ORDER BY ordinal_position",
                    database=database,
                )
                count_df = run_query(f"SELECT COUNT(*) AS n FROM {table_name}", database=database)
                columns = [
                    ColumnMeta(
                        table_name=table_name, column_name=row["column_name"],
                        role=_classify_role(row["column_name"], row["data_type"]),
                        sql_type=row["data_type"],
                    )
                    for _, row in cols_df.iterrows()
                ]
                tables.append(TableMeta(
                    table_name=table_name, database=database, domain=self.domain, engine="athena",
                    row_count=int(count_df.iloc[0]["n"]), columns=columns, join_candidates=_table_joins(table_name),
                ))
                log.info("catalog[%s]: athena %s.%s -- %d cols, %d rows", self.domain, database, table_name,
                         len(columns), tables[-1].row_count)

        if self.domain == "wfm" and WFM_POSTGRES_TABLES:
            from postgres import get_connection  # local import: db_connection/ added to sys.path above

            conn = get_connection()
            try:
                cur = conn.cursor()
                for table_name in WFM_POSTGRES_TABLES:
                    cur.execute(
                        "SELECT column_name, data_type FROM information_schema.columns "
                        "WHERE table_schema='public' AND table_name=%s ORDER BY ordinal_position",
                        (table_name,),
                    )
                    cols = cur.fetchall()
                    cur.execute(f'SELECT COUNT(*) FROM "{table_name}"')
                    row_count = cur.fetchone()[0]
                    columns = []
                    for col_name, data_type in cols:
                        role = _classify_role(col_name, data_type)
                        sample_values = (
                            _sample_dimension_values(conn, cur, table_name, col_name)
                            if role in ("dimension", "identifier") else None
                        )
                        columns.append(ColumnMeta(
                            table_name=table_name, column_name=col_name, role=role,
                            sql_type=data_type, sample_values=sample_values,
                        ))
                    tables.append(TableMeta(
                        table_name=table_name, database="gmr-wfm", domain=self.domain, engine="postgres",
                        row_count=int(row_count), columns=columns, join_candidates=_table_joins(table_name),
                    ))
                    log.info("catalog[wfm]: postgres public.%s -- %d cols, %d rows",
                             table_name, len(columns), row_count)
            finally:
                conn.close()

        self._tables = tables
        self._save_cache(tables)
        return tables

    def list_tables(self) -> list[TableMeta]:
        if self._tables is None:
            self._tables = self._load_cache()
        if self._tables is None:
            self._tables = self.refresh()
        return self._tables

    def get_table(self, table_name: str) -> TableMeta | None:
        return next((t for t in self.list_tables() if t.table_name == table_name), None)

    def all_join_candidates(self) -> list[JoinCandidate]:
        seen: set[tuple] = set()
        out: list[JoinCandidate] = []
        for t in self.list_tables():
            for j in t.join_candidates:
                key = (j.left_table, j.left_column, j.right_table, j.right_column)
                if key not in seen:
                    seen.add(key)
                    out.append(j)
        return out

    def prompt_context(self, tables: list[TableMeta] | None = None) -> str:
        """Every table/column/declared-join-candidate for this domain (or,
        when `tables` is given -- e.g. retrieval.py's BM25 shortlist --
        only those), rendered as plain text for the SQL planner prompt
        (gmr_agents/prompts.py) -- same purpose as backend/schema_catalog.py
        ::prompt_context, adapted for Athena's database.table naming (and,
        for WFM, a second ENGINE: label so the planner never mixes a
        Postgres table into an Athena query or vice versa -- neither
        connector can run a query spanning both).

        A declared join candidate is only shown when BOTH sides are in
        `tables` -- when narrowed by retrieval, dangling a join hint to a
        table the planner was never actually shown the columns for would
        invite it to reference a table it can't see, which the guard would
        then have to reject as unknown."""
        rendered = tables if tables is not None else self.list_tables()
        in_scope = {t.table_name for t in rendered}
        engines_present = {t.engine for t in rendered}
        lines: list[str] = []
        alias_block = _place_alias_prompt_block()
        if alias_block:
            lines.append(alias_block)
        if len(engines_present) > 1:
            lines.append(
                "NOTE: this domain's tables span more than one query engine (see each TABLE's "
                "ENGINE: label below). A single SQL query may ONLY reference tables from the SAME "
                "engine -- never join or mix an athena table with a postgres table in one query. If "
                "the question genuinely needs both, say so in \"reasoning\" and set "
                'answer_kind="unanswerable".'
            )
            lines.append("")
        for t in rendered:
            if t.engine == "athena":
                lines.append(f"TABLE: {t.table_name}  (ENGINE: athena, database: {t.database}, ~{t.row_count:,} rows)")
                lines.append(f"  Reference this table in SQL exactly as: {t.sql_reference}")
            else:
                lines.append(f"TABLE: {t.table_name}  (ENGINE: postgres, database: {t.database}, schema: public, ~{t.row_count:,} rows)")
                lines.append(
                    f"  Reference this table in SQL exactly as: {t.sql_reference} -- NEVER "
                    f"prefix it with the database name ({t.database!r}); the Postgres connection is "
                    f"already scoped to that database, Postgres has no cross-database table "
                    f"qualification the way Athena/Presto does, and the database name itself "
                    f"contains a hyphen, which is not valid inside an unquoted SQL identifier."
                )
            if t.description:
                lines.append(f"  MEANS: {t.description}")
            if t.is_large:
                lines.append(
                    "  ROW COUNT IS LARGE -- any SUM/COUNT/AVG/MIN/MAX over this table MUST include "
                    "a bounding filter: a date/data_date predicate, or an equality filter on "
                    "zone/circle/division/sub_division/discom_code. A query with neither will be rejected."
                )
            lines.append("  Columns:")
            for c in t.columns:
                hint = _COLUMN_HINTS.get((t.table_name, c.column_name))
                if c.sample_values:
                    values_str = ", ".join(repr(v) for v in c.sample_values)
                    lines.append(
                        f"    - {c.column_name} ({c.role}, {c.sql_type}) -- ONLY these real stored "
                        f"values exist, use one exactly as spelled here for any equality filter, "
                        f"NEVER a value you construct yourself: {values_str}"
                    )
                else:
                    lines.append(f"    - {c.column_name} ({c.role}, {c.sql_type})")
                if hint:
                    lines.append(f"      MEANS: {hint}")
            for j in t.join_candidates:
                other = j.right_table if j.left_table == t.table_name else j.left_table
                if other not in in_scope:
                    continue
                other_col = j.right_column if j.left_table == t.table_name else j.left_column
                this_col = j.left_column if j.left_table == t.table_name else j.right_column
                lines.append(f"      [!] UNVERIFIED candidate join: {t.table_name}.{this_col} -> {other}.{other_col}")
            lines.append("")
        return "\n".join(lines)


_CATALOGS: dict[str, AthenaCatalog] = {}


def get_catalog(domain: str) -> AthenaCatalog:
    if domain not in _CATALOGS:
        _CATALOGS[domain] = AthenaCatalog(domain)
    return _CATALOGS[domain]
