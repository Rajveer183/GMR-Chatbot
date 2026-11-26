"""26 Nov 2026: fixes for the 25 Nov MDM+WFM combo questions.

Combo 1 'In July 2026, how many SAT-cleared meters had an average power factor below 0.8 in MDM?' kept the Low PF
card's flag (severity + ageing_days >= 3): 116,554 for 144,708. Combo 2 'For meters installed in July 2026, how many
sent daily usage data in MDM within 7 days of installation? Zone-wise.' was refused: the O&M-ticket checks fired on an
installations join. Live reference (26 Nov): 79,873 installed, 60,744 checkable, 47,566 sent (78.31%).
"""
from gmr_agents.agents.sql_writer import cross_domain as XD
from gmr_agents.checks import entity_check as EC

PF_Q = "How many SAT-cleared meters had an average power factor below 0.8 in July 2026?"
PF_BAD = ("WITH m AS (SELECT DISTINCT meter_no FROM hes_gold.lpf2_low_power_factor_meters WHERE data_date = DATE "
          "'2026-07-01' AND avg_pf < 0.8 AND severity NOT IN ('Normal', 'NoData') AND ageing_days >= 3), s AS (SELECT "
          "DISTINCT meter_serial_number FROM gmr_wfm_silver.sat_meter_mappings) SELECT COUNT(m.meter_no) AS n FROM m "
          "JOIN s ON s.meter_serial_number = m.meter_no")
PF_GOOD = ("WITH s AS (SELECT DISTINCT meter_serial_number FROM gmr_wfm_silver.sat_meter_mappings) SELECT COUNT(DISTINCT "
           "m.meter_no) AS n FROM hes_gold.lpf2_low_power_factor_meters m JOIN s ON s.meter_serial_number = m.meter_no "
           "WHERE m.data_date = DATE '2026-07-01' AND m.avg_pf < 0.8 AND m.severity <> 'NoData'")

INSTALL_Q = ("For meters installed in July 2026, how many sent daily usage data in MDM within 7 days of installation, "
             "zone-wise?")
INSTALL_GOOD = """WITH i AS (SELECT UPPER(TRIM(new_meter_serial_number)) AS meter_no, MIN(mi_date) AS d, MAX(UPPER(TRIM(zone))) AS zone
  FROM gmr_wfm_silver.unified_installations WHERE mi_date BETWEEN DATE '2026-07-01' AND DATE '2026-07-31'
  AND TRIM(COALESCE(new_meter_serial_number, '')) <> '' AND UPPER(TRIM(report_category)) IN ('CONSUMER', 'DTR', 'FEEDER') GROUP BY 1),
u AS (SELECT meter_no, data_date FROM hes_silver.daily_usage WHERE data_date BETWEEN DATE '2026-07-01' AND DATE '2026-08-07' GROUP BY 1, 2),
days AS (SELECT data_date FROM u GROUP BY data_date HAVING COUNT(*) >= 2000000),
c AS (SELECT i.meter_no, i.zone, EXISTS (SELECT 1 FROM days WHERE days.data_date BETWEEN i.d AND i.d + INTERVAL '7' DAY) AS checkable FROM i),
hit AS (SELECT DISTINCT i.meter_no FROM i JOIN u ON u.meter_no = i.meter_no AND u.data_date BETWEEN i.d AND i.d + INTERVAL '7' DAY)
SELECT CASE WHEN GROUPING(c.zone) = 1 THEN 'Total' WHEN c.zone IS NULL OR c.zone = '' THEN 'Unmapped' ELSE c.zone END AS zone_name,
  COUNT(*) AS installed, COUNT_IF(c.checkable) AS checkable, COUNT_IF(c.checkable AND h.meter_no IS NOT NULL) AS sent_within_7_days
FROM c LEFT JOIN hit h ON h.meter_no = c.meter_no GROUP BY ROLLUP (c.zone) ORDER BY GROUPING(c.zone) DESC, installed DESC"""


def _pf_threshold_problem(problems):
    return [p for p in problems if "its own PF threshold" in p]


def test_stated_pf_threshold_rejects_card_flag():
    assert _pf_threshold_problem(EC._card_problems_nov10(PF_Q, [PF_BAD]))
    assert not _pf_threshold_problem(EC._card_problems_nov10(PF_Q, [PF_GOOD]))
    # Asking for the card's flagged meters keeps the card rule.
    assert not _pf_threshold_problem(EC._card_problems_nov10(
        "How many low PF meters have average power factor below 0.8?", [PF_BAD]))


def test_installs_vs_daily_usage_not_held_to_ticket_rules():
    problems = EC._meter_reading_problems(INSTALL_Q, [INSTALL_GOOD])
    assert problems == [], problems
    # Without a days check the installs-specific gap rule fires -- never the tickets wording.
    no_days = INSTALL_GOOD.replace("days AS (SELECT data_date FROM u GROUP BY data_date HAVING COUNT(*) >= 2000000),",
                                   "days AS (SELECT DATE '2026-07-14' AS d),")
    problems = EC._meter_reading_problems(INSTALL_Q, [no_days])
    assert any("install date" in p for p in problems) and not any("ticket" in p for p in problems)


def test_ticket_join_still_checked():
    sql = ("WITH t AS (SELECT DISTINCT UPPER(TRIM(old_meter_serial_number)) AS meter_no, CAST(complaint_created_date AS "
           "date) AS d FROM gmr_wfm_silver.unified_active_complaints), u AS (SELECT meter_no, data_date, COUNT(*) AS "
           "blocks FROM hes_silver.block_usage WHERE data_date BETWEEN DATE '2026-07-01' AND DATE '2026-07-31' GROUP BY "
           "1, 2) SELECT COUNT(*) FROM t LEFT JOIN u ON u.meter_no = t.meter_no AND u.data_date = t.d")
    assert any("ticket days" in p for p in EC._meter_reading_problems("tickets vs block data", [sql]))


def test_plan_hint_sends_only_the_needed_recipe():
    install = XD.plan_hint(INSTALL_Q)
    assert "first readings" in install and "O&M tickets checked" not in install and "SAT status" not in install
    pf = XD.plan_hint(PF_Q)
    assert "SAT status" in pf and "first readings" not in pf
    assert len(install) < len(XD.PLAN_HINT) and len(pf) < len(XD.PLAN_HINT)
    # Nothing specific matched: the full hint.
    assert XD.plan_hint("zones with more stock vs feeder loss") == XD.PLAN_HINT


def test_widen_installs_vs_readings_brings_both_tables():
    t = {"domain": "mdm", "kind": "data", "topics": ["mdm_meter_readings"], "tables": ["daily_usage"]}
    w = XD.widen(INSTALL_Q, t, "wfm")
    assert "unified_installations" in w["tables"] and "daily_usage" in w["tables"]


def test_corrected_sql_passes_every_check():
    assert EC.check(PF_Q, [PF_GOOD]) == []
    # COALESCE(new_meter_serial_number, '') in a WHERE is a filter, not a ROLLUP label.
    assert EC.check(INSTALL_Q, [INSTALL_GOOD]) == []
