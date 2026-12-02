"""P1-1 metric-aware benchmark grading (eval/benchmark/metrics.py via grade.grade_item) -- offline: no LLM, no DB.

The SAT composition used is the business-approved rule in business_rules.yaml (R16):
installed_not_sat = eligible_pending_sat + not_yet_due."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "benchmark"))

import grade as G  # noqa: E402
import metrics as M  # noqa: E402

COMPS = M.compositions()
KNOWN = M.metric_ids(COMPS)

# e63 'How many installed meters have not yet cleared SAT?' re-run on 2 Dec (P0-1 figures)
COLS63 = ["total_mi", "installed_not_sat_total", "of_which_eligible_pending_sat", "of_which_not_yet_due"]
ROW63 = {"total_mi": 4456474, "installed_not_sat_total": 589691, "of_which_eligible_pending_sat": 263249,
         "of_which_not_yet_due": 326442}
REF63 = ([ROW63], COLS63)
SQL63 = ("SELECT ... AS installed_not_sat_total FROM public.gold_mi_sat_invoice_snapshot s "
         "JOIN public.gold_non_sat_ageing_snapshot n ON true")
TILES_OK = ["Total Mi: 4,456,474", "Installed Not Sat Total: 589,691", "Of Which Eligible Pending Sat: 263,249",
            "Of Which Not Yet Due: 326,442"]
GOOD = ("A total of 589,691 meters are pending SAT. This comprises 263,249 eligible meters pending SAT and "
        "326,442 meters not yet due for SAT.")


def _item(q="How many meters are pending SAT?", verified=True, **expect):
    truth = {"sql": SQL63, "status": "verified"} if verified else {"status": "none"}
    return {"id": "t", "category": "sat_supply", "tier": "simple", "q": q, "truth": truth, "expect": dict(expect)}


def _rec(summary, kpis=TILES_OK, q="How many meters are pending SAT?", **kw):
    rec = {"kind": "data", "refused": False, "termination": "COMPLETED", "steps": [], "sql": SQL63,
           "question": q, "summary": summary, "at": "2026-12-02T16:10:11"}
    if kpis is not None:
        rec["kpis"] = kpis
    rec.update(kw)
    return rec


def _grade(item, rec, live=REF63, ref=REF63, same_day=True):
    d = G.grade_item(item, rec, live=live, ref=ref if item["truth"].get("sql") else None, same_day=same_day)
    return {k: d[k]["result"] for k in M.METRIC_DIMENSIONS}, d


# --------------------------------------------------------------------------- the 10 required cases

def test_1_correct_whole_and_label():
    r, _ = _grade(_item(), _rec(GOOD))
    assert r == {"metric_identity": "pass", "metric_label": "pass", "metric_value": "pass", "tile_consistency": "pass",
                 "component_labels": "pass", "composition": "pass", "grouping": "n/a", "unsupported": "pass"}


def test_2_correct_eligible_component_and_label():
    q = "How many eligible meters are pending SAT?"
    r, _ = _grade(_item(q), _rec("263,249 eligible meters are pending SAT.", kpis=["Eligible Pending SAT: 263,249"], q=q))
    assert (r["metric_identity"], r["metric_label"], r["metric_value"], r["tile_consistency"]) == \
           ("pass", "pass", "pass", "pass")
    assert r["component_labels"] == "n/a" and r["composition"] == "n/a"


def test_3_eligible_value_labelled_as_installed_not_sat():
    r, d = _grade(_item(), _rec("263,249 meters are pending SAT.", kpis=None))
    assert r["metric_identity"] == "pass"       # it does name the asked metric ...
    assert r["metric_label"] == "fail"          # ... but the figure under that name is the eligible part
    assert "eligible_pending_sat" in d["metric_label"]["why"]
    assert r["metric_value"] == "fail"          # the whole (589,691) is never stated under its name


def test_4_correct_total_wrong_component_labels():
    summary = "589,691 meters are pending SAT: 326,442 eligible meters pending SAT and 263,249 meters not yet due."
    r, d = _grade(_item(), _rec(summary, kpis=None))
    assert (r["metric_identity"], r["metric_label"], r["metric_value"]) == ("pass", "pass", "pass")
    assert r["component_labels"] == "fail"
    assert r["composition"] == "pass"           # the sum still holds -- independent dimension


def test_5_correct_narrative_wrong_tile():
    tiles = ["Installed Not SAT: 263,249", "Eligible Pending SAT: 263,249", "Not Yet Due: 326,442"]
    r, d = _grade(_item(), _rec(GOOD, kpis=tiles))
    assert r["tile_consistency"] == "fail"
    assert r["metric_label"] == "fail" and "tile 'Installed Not SAT'" in d["metric_label"]["why"]
    assert r["metric_identity"] == "pass" and r["metric_value"] == "pass"


def test_6_correct_tile_wrong_narrative():
    r, d = _grade(_item(), _rec("263,249 meters are pending SAT.", kpis=TILES_OK))
    assert r["tile_consistency"] == "fail"
    assert r["metric_label"] == "fail" and "narrative" in d["metric_label"]["why"]


def test_7_whole_and_components_with_wrong_arithmetic():
    summary = "589,691 meters are pending SAT: 263,249 eligible pending SAT and 300,000 not yet due."
    r, d = _grade(_item(), _rec(summary, kpis=None))
    assert r["composition"] == "fail"
    assert r["metric_label"] == "pass" and r["metric_value"] == "pass"
    assert r["unsupported"] == "fail"           # 300,000 is in no result


def test_8_missing_kpi_tiles_never_pass():
    assert _grade(_item(), _rec(GOOD, kpis=None))[0]["tile_consistency"] == "unverified"  # not logged
    assert _grade(_item(), _rec(GOOD, kpis=[]))[0]["tile_consistency"] == "unverified"    # no tiles shown
    r, _ = _grade(_item(), _rec(GOOD, kpis=["Total Mi: 4,456,474"]))                     # no composition tile
    assert r["tile_consistency"] == "unverified"
    assert r["metric_label"] == "pass"          # the narrative is still graded


def test_9_multiple_metrics_not_first_or_largest():
    # part first, a larger non-composition figure (total MI) present; the whole is stated later
    summary = ("Of 4,456,474 installed meters, 263,249 eligible meters are pending SAT and 326,442 are not yet due; "
               "in all 589,691 meters are pending SAT.")
    r, _ = _grade(_item(), _rec(summary, kpis=None))
    assert (r["metric_identity"], r["metric_label"], r["metric_value"], r["component_labels"], r["composition"]) == \
           ("pass", "pass", "pass", "pass", "pass")
    figs = M.labelled_figures(summary, KNOWN)
    assert [f["metric"] for f in figs] == [None, "eligible_pending_sat", "not_yet_due", "installed_not_sat"]


def test_10_no_verified_ground_truth():
    item = _item(verified=False)
    r, d = _grade(item, _rec(GOOD))
    assert r["metric_value"] == "unverified"    # value correctness needs a verified reference
    assert r["metric_label"] == "pass" and "answer's own result" in d["metric_label"]["why"]
    assert r["grouping"] == "unverified"
    # and nothing at all to check labels against
    r, _ = _grade(item, _rec(GOOD, kpis=None), live=None)
    assert r["metric_label"] == "unverified" and r["unsupported"] == "unverified"
    assert r["metric_identity"] == "unverified"  # nothing shows the composition applies: never passed
    # with an explicit expected metric the words alone are gradable
    r, _ = _grade(_item(verified=False, metric="installed_not_sat"), _rec(GOOD, kpis=None), live=None)
    assert r["metric_identity"] == "pass" and r["composition"] == "pass" and r["metric_label"] == "unverified"


# --------------------------------------------------------------------------- P0-1 live records (2 Dec 16:10)

def test_p01_q1_pending_sat_record():
    rec = _rec("A total of 589,691 meters are pending SAT. This comprises 263,249 eligible meters pending SAT and "
               "326,442 meters not yet due for SAT.", kpis=TILES_OK)
    r, _ = _grade(_item(), rec)
    assert all(v in ("pass", "n/a") for v in r.values()), r


def test_p01_q2_agra_hinglish_record():
    q = "Agra mein SAT kitna pending hai"
    rows = ([{"installed_not_sat": 205671, "eligible_pending_sat": 96372, "not_yet_due": 109299}],
            ["installed_not_sat", "eligible_pending_sat", "not_yet_due"])
    rec = _rec("Agra mein total 2,05,671 meters abhi tak SAT pending hain. Isme se 96,372 eligible meters hain jo SAT "
               "ke liye due hain, aur 1,09,299 meters cutoff ke baad install hue hain (not yet due).",
               kpis=["Installed Not SAT: 205,671", "Eligible Pending SAT: 96,372", "Not Yet Due: 109,299"], q=q)
    r, _ = _grade(_item(q, verified=False), rec, live=rows)
    assert (r["metric_identity"], r["metric_label"], r["component_labels"], r["tile_consistency"],
            r["composition"], r["unsupported"]) == ("pass",) * 6
    assert r["metric_value"] == "unverified"    # no verified Agra-only reference exists


def test_p01_tile_labels_map_to_declared_metrics():
    # Q1 and Q2 used different tile wordings for the same metrics; both resolve by column name
    assert [t["metric"] for t in M.parse_tiles(TILES_OK, KNOWN)] == \
           [None, "installed_not_sat", "eligible_pending_sat", "not_yet_due"]
    assert [t["metric"] for t in M.parse_tiles(["Installed Not SAT: 205,671", "Eligible Pending SAT: 96,372",
                                                "Not Yet Due: 109,299"], KNOWN)] == \
           ["installed_not_sat", "eligible_pending_sat", "not_yet_due"]


def test_p01_feeder_loss_tiles_vs_reference_columns():
    ref = ([{"data_month": "2026-07-01", "feeders": 7154, "input_mu": 1904.25, "output_mu": 377.7,
             "energy_gap_mu": 1169.57, "average_loss_pct": 61.42, "credible_feeders": 92, "credible_pct": 1.29}],
           ["data_month", "feeders", "input_mu", "output_mu", "energy_gap_mu", "average_loss_pct", "credible_feeders",
            "credible_pct"])
    tiles = ["Average Loss %: 61.42", "Energy Gap MU: 1,169.57", "Input MU: 1,904.25", "Output MU: 377.70",
             "Credible %: 1.29"]
    item = {"id": "t", "category": "outage_energy", "tier": "simple", "q": "feeder loss",
            "truth": {"sql": "SELECT 1", "status": "verified"}, "expect": {}}
    rec = _rec("In July 2026 the feeder energy gap was 61.42%.", kpis=tiles, q="feeder loss", sql="SELECT 1")
    d = G.grade_item(item, rec, live=ref, ref=ref)
    assert d["metric_identity"]["result"] == "n/a"
    assert d["metric_label"]["result"] == "pass"
    swapped = ["Input MU: 377.70", "Output MU: 1,904.25"]
    d = G.grade_item(item, _rec("x", kpis=swapped, q="feeder loss", sql="SELECT 1"), live=ref, ref=ref)
    assert d["metric_label"]["result"] == "fail" and "is output_mu" in d["metric_label"]["why"]


# --------------------------------------------------------------------------- gating and parsing

def test_question_metric_follows_the_composition_rule():
    qm = lambda q: M.question_metric(q, KNOWN)  # noqa: E731
    assert qm("How many meters are pending SAT?") == "installed_not_sat"
    assert qm("How many installed meters have not yet cleared SAT?") == "installed_not_sat"
    assert qm("Agra mein SAT kitna pending hai") == "installed_not_sat"
    assert qm("How many eligible meters are pending SAT?") == "eligible_pending_sat"
    assert qm("Kashi mein kitne eligible meter ka SAT abhi baaki hai?") == "eligible_pending_sat"
    assert qm("Which project has the most non-SAT meters?") is None       # not settled by the rules
    assert qm("What is Agra's SAT % against eligible MI?") is None         # eligible MI = SAT-rate denominator
    assert qm("How many smart meters have been installed so far?") is None


def test_out_of_scope_without_composition_columns():
    # 'pending SAT for 120+ days' = the ageing card; it holds no composition column -> nothing graded on identity
    q = "How many meters have been pending SAT for more than 120 days?"
    rows = ([{"category": "Consumer", "non_sat_120_plus_days": 1200}], ["category", "non_sat_120_plus_days"])
    r, _ = _grade(_item(q), _rec("1,200 meters are pending SAT for more than 120 days.", kpis=[], q=q),
                  live=rows, ref=rows)
    assert {r[k] for k in ("metric_identity", "metric_label", "metric_value", "tile_consistency",
                           "component_labels", "composition")} == {"n/a"}


def test_label_value_form_and_durations():
    figs = M.labelled_figures("Installed not SAT: 589,691, eligible pending SAT: 263,249; oldest 120 days", KNOWN)
    assert [(round(f["value"]), f["metric"]) for f in figs] == [(589691, "installed_not_sat"),
                                                                (263249, "eligible_pending_sat")]


def test_stale_answer_keeps_word_dimensions():
    r, _ = _grade(_item(), _rec(GOOD), same_day=False)
    assert r["metric_identity"] == "pass" and r["composition"] == "pass" and r["tile_consistency"] == "pass"
    assert r["metric_label"] == "stale" and r["metric_value"] == "stale" and r["unsupported"] == "stale"


def test_identity_fails_when_only_a_part_is_named():
    r, _ = _grade(_item(), _rec("263,249 eligible meters are pending SAT.", kpis=None))
    assert r["metric_identity"] == "fail"


def test_grouping_pass_and_fail():
    ref = ([{"project": "Total", "n": 3}, {"project": "AGRA", "n": 1}, {"project": "KASHI", "n": 2}], ["project", "n"])
    assert M.grade_grouping(([{"p": "agra", "n": 1}, {"p": "kashi", "n": 2}], ["p", "n"]), ref)[0] == "pass"
    assert M.grade_grouping(([{"zone": "Z1", "n": 3}, {"zone": "Z2", "n": 1}], ["zone", "n"]), ref)[0] == "fail"
    assert M.grade_grouping(([{"n": 3}], ["n"]), ([{"n": 3}], ["n"]))[0] == "n/a"


# --------------------------------------------------------------------------- logged answers (7-day audit, verbatim)

def test_logged_r16_zone_mislabel_is_caught():
    # ed9e6ed4, 2 Dec 15:05: per-zone eligible-pending figures given as the 'SAT pending count'
    q = "What is the SAT pending count by zone?"
    live = ([{"zone": "PRAYAGRAJ II", "installed_not_sat": 120000, "eligible_pending_sat": 51129, "not_yet_due": 68871},
             {"zone": "MIRZAPUR", "installed_not_sat": 80000, "eligible_pending_sat": 37861, "not_yet_due": 42139}],
            ["zone", "installed_not_sat", "eligible_pending_sat", "not_yet_due"])
    rec = _rec("SAT pending count by zone: PRAYAGRAJ II 51,129; MIRZAPUR 37,861.", kpis=None, q=q)
    r, d = _grade(_item(q, verified=False), rec, live=live)
    assert r["metric_label"] == "fail" and "eligible_pending_sat" in d["metric_label"]["why"]


def test_logged_whole_missing_is_identity_fail():
    # 3944911e, 2 Dec 11:44: asked the whole, given only the parts (+ eligible MI)
    q = "Agra mein SAT kitna pending hai?"
    rec = _rec("Agra mein eligible pending SAT 96,372 meters hain, jabki 109,298 meters not yet due hain "
               "(total eligible MI: 1,576,125).", kpis=None, q=q)
    live = ([{"eligible_pending_sat": 96372, "not_yet_due": 109298, "eligible_mi": 1576125}],
            ["eligible_pending_sat", "not_yet_due", "eligible_mi"])
    assert _grade(_item(q, verified=False), rec, live=live)[0]["metric_identity"] == "fail"


def test_logged_whole_in_unknown_words_is_unverified():
    # 31b73bc5, 2 Dec 12:45: the whole is there, named 'not yet in a SAT batch' (wording the definitions also
    # use for the eligible part) -> not provable either way
    rec = _rec("There are 589,691 meters not yet in a SAT batch; of these, 263,249 are eligible pending SAT and "
               "326,442 are not yet due.", kpis=None)
    r, d = _grade(_item(), rec)
    assert r["metric_identity"] == "unverified" and "589,691" in d["metric_identity"]["why"]


def test_logged_per_zone_wholes_without_parts_are_not_checked():
    # e09ba45a, 26 Nov: Kashi total decomposed; zone wholes listed without their parts
    s = ("There are 191,669 installed meters in Kashi pending SAT, comprising 75,069 eligible pending meters and "
         "116,600 not yet due. Varanasi II has the highest count of installed meters pending SAT at 74,156, followed "
         "by Azamgarh at 72,562 and Varanasi I at 44,951.")
    r, _ = _grade(_item(verified=False), _rec(s, kpis=None), live=REF63, same_day=False)
    assert r["composition"] == "pass"


def test_logged_negative_part_fails_composition():
    # 978950fe, 1 Dec: row fan-out SQL -- the sum holds but a part is negative
    s = ("Across all projects, there are 307,407,050 installed not SAT, comprising 1,393,807,959 eligible pending SAT "
         "and -1,086,400,909 not yet due.")
    r, d = _grade(_item(verified=False), _rec(s, kpis=None), live=REF63, same_day=False)
    assert r["composition"] == "fail" and "negative" in d["composition"]["why"]


def test_top_k_share_is_supported():
    # 99a99f50: 'top 3 zones comprising 48.1%' -- given to the writer by analyst.py
    live = ([{"zone": "Total", "n": 1000}, {"zone": "A", "n": 194}, {"zone": "B", "n": 144}, {"zone": "C", "n": 143},
             {"zone": "D", "n": 519}], ["zone", "n"])
    rec = _rec("A accounts for 19.4%, with the top 3 zones comprising 48.1% of the total.", kpis=None, q="n by zone")
    assert M.grade_unsupported(rec, [live], [])[0] == "pass"


def test_non_data_and_infra_answers():
    clar = _rec("Which meters do you mean?", steps=[{"step": "clarify"}], kind="chitchat", sql=None)
    d = G.grade_item(_item(intent="clarify"), clar)
    assert {d[k]["result"] for k in M.METRIC_DIMENSIONS} == {"n/a"}
    down = _rec("", termination="LLM_UNAVAILABLE")
    d = G.grade_item(_item(), down)
    assert {d[k]["result"] for k in M.METRIC_DIMENSIONS} == {"excluded"}
