"""4 Dec follow-up intelligence: conversation state, follow-up types, result memory, dropped-filter check.

Offline (no LLM, no database). Sections follow the suite categories:
A entity continuation, B pronouns, C filter preservation, D filter replacement, E drill-down / roll-up,
F time comparison, G multi-turn, H topic switch, I ambiguous references, J expired session, K Hindi / Hinglish,
L result-memory reuse, M SQL regeneration required, N cross-session isolation, O unsupported references.
"""
import pandas as pd
import pytest

from gmr_agents import main as M
from gmr_agents.agents.router import triage
from gmr_agents.agents.sql_writer import planner
from gmr_agents.checks import followup_filters as FF
from gmr_agents.execution import hierarchy
from gmr_agents.presentation import result_memory as RM
from gmr_agents.resolvers import conversation_state as CS
from shared.session_store import SessionStore

PLACES = {"prayagraj ii": "zone", "mirzapur": "zone", "etah": "zone", "aligarh": "zone", "agra": "zone",
          "varanasi i": "zone", "edc sonbhadra": "circle"}


@pytest.fixture(autouse=True)
def _places(monkeypatch):
    monkeypatch.setattr(hierarchy, "place_names", lambda: dict(PLACES))


def turn(q, resolved=None, sql=None, domain="wfm", topics=("sat",), result=None, summary="ok", **ctx):
    c = {"domain": domain, "topics": list(topics), "sql": sql, **ctx}
    if result is not None:
        ranks = M._rank_values(pd.DataFrame(result))
        c.update(ranks=ranks, complete=M._complete_result(sql or "SELECT 1", ranks))
    return {"question": q, "resolved_question": resolved or q, "summary": summary,
            "context": {k: v for k, v in c.items() if v is not None}}


def kind(msg, prior):
    return CS.classify(msg, prior, PLACES)["type"]


SAT_BY_PROJECT = turn("Show eligible pending SAT meters by project",
                      sql="SELECT project, SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot "
                          "GROUP BY ROLLUP (project) LIMIT 10000",
                      result={"project": ["Total", "TRIVENI", "KASHI", "AGRA"],
                              "eligible_pending_sat": [320576, 124985, 99219, 96372]})
SAT_BY_ZONE = turn("Break it down by zone", "Break down Triveni's eligible pending SAT meters by zone",
                   sql="SELECT zone, SUM(meter_count) AS n FROM public.gold_non_sat_ageing_snapshot "
                       "WHERE LOWER(project) = 'triveni' GROUP BY zone")
KASHI_INSTALLS = turn("How many meters were installed in Kashi last month?", topics=("mi",),
                      sql="SELECT COUNT(*) FROM public.gold_mi_installation WHERE LOWER(project) = 'kashi' "
                          "AND installed_date >= DATE '2026-11-01' AND installed_date < DATE '2026-12-01'")


# --- A entity continuation -----------------------------------------------------------------------------------------
def test_a_place_continuation_is_refine_with_provenance():
    assert kind("What about Agra?", [KASHI_INSTALLS]) == "REFINE"
    state = CS.active_state([KASHI_INSTALLS], PLACES)
    assert state["topic"] == "mi" and state["places"][0]["value"] == "kashi" and state["places"][0]["source"] == "user"
    assert state["period"] == {"relative_period": ["last month"]}


def test_a_resolved_place_is_marked_resolved_not_user():
    t = turn("What about Agra?", "How many meters were installed in Agra last month?", topics=("mi",))
    places = CS.active_state([KASHI_INSTALLS, t], PLACES)["places"]
    assert {p["value"]: p["source"] for p in places} == {"agra": "user"}
    t2 = turn("Zone wise batao", "Agra installations last month zone-wise", topics=("mi",))
    assert CS.active_state([KASHI_INSTALLS, t, t2], PLACES)["places"][0]["source"] == "resolved"


# --- B pronouns ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("msg,expected", [
    ("Break it down by zone", "DRILL_DOWN"),
    ("Which one is highest?", "CONTINUE"),
    ("Show its open complaints by zone", "DRILL_DOWN"),
    ("What about outages on that feeder?", "RELATED"),
    ("Compare both", "COMPARISON"),
    ("What is the reason?", "CONTINUE"),
])
def test_b_pronoun_followups(msg, expected):
    prior = [turn("How many O&M complaints are open in each project?", topics=("om",), sql="SELECT 1"),
             turn("Which project has the most?", "Which project has the most open O&M complaints?", topics=("om",))]
    if "feeder" in msg:
        prior = [turn("Which feeders in Kashi have the highest feeder loss %?", domain="mdm", topics=("loss",))]
    assert kind(msg, prior) == expected


# --- C filter preservation -------------------------------------------------------------------------------------------
def test_c_refine_keeps_previous_breakdown():
    new = ("SELECT SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot WHERE LOWER(project) = 'triveni' "
           "AND age_key IN ('age_91_120', 'age_120_plus')")
    probs = FF.dropped(SAT_BY_ZONE["context"]["sql"], new, "REFINE", "Show only the ones pending more than 90 days")
    assert len(probs) == 1 and "breakdown by zone" in probs[0]


def test_c_continue_keeps_place_filter():
    prev = "SELECT COUNT(*) FROM public.gold_burnt WHERE LOWER(project) = 'kashi' AND d = CURRENT_DATE"
    new = "SELECT COUNT(*) FROM public.gold_burnt WHERE d = CURRENT_DATE - INTERVAL '3' MONTH"
    probs = FF.dropped(prev, new, "CONTINUE", "And three months ago?")
    assert probs and "project" in probs[0]


def test_c_kept_filters_pass():
    new = ("SELECT zone, SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot WHERE LOWER(project) = 'triveni' "
           "AND age_key IN ('age_91_120') GROUP BY zone")
    assert FF.dropped(SAT_BY_ZONE["context"]["sql"], new, "REFINE", "Show only the ones pending more than 90 days") == []


# --- D filter replacement --------------------------------------------------------------------------------------------
def test_d_replaced_place_period_or_kind_is_not_dropped():
    prev = ("SELECT COUNT(*) FROM public.gold_mi_installation WHERE LOWER(zone) = 'varanasi i' "
            "AND installed_date >= DATE '2026-06-01' AND meter_type = 'DT'")
    new = "SELECT COUNT(*) FROM public.gold_mi_installation WHERE LOWER(project) = 'agra'"
    assert FF.dropped(prev, new, "REFINE", "what about Agra")[0].startswith("this is a follow-up")  # period, type lost
    assert FF.dropped(prev, new.replace("'agra'", "'agra' AND installed_date >= DATE '2026-11-01' AND meter_type = '1P'"),
                      "REFINE", "only single phase in Agra in November") == []
    assert FF.dropped(prev, "SELECT COUNT(*) FROM public.gold_mi_installation", "REFINE", "across all projects") == []


def test_d_complete_question_and_other_table_are_not_checked():
    prev = "SELECT x FROM public.t1 WHERE LOWER(zone) = 'etah'"
    assert FF.dropped(prev, "SELECT x FROM public.t1", "DRILL_DOWN", "supply utilization zone wise in kashi") == []
    assert FF.dropped(prev, "SELECT x FROM public.t2", "REFINE", "only DT") == []
    assert FF.dropped(prev, "SELECT x FROM public.t1", "NEW_TOPIC", "only DT") == []
    assert FF.dropped(prev, "SELECT x FROM public.t1", "CONTINUE", "Why is that?") == []


# --- E drill-down / roll-up ------------------------------------------------------------------------------------------
def test_e_drill_and_roll_up_types():
    assert kind("Break it down by circle", [SAT_BY_PROJECT]) == "DRILL_DOWN"
    assert kind("Show the total instead", [SAT_BY_ZONE]) == "ROLL_UP"
    assert kind("project wise", [SAT_BY_ZONE]) == "ROLL_UP"  # coarser level than the zone breakdown
    assert kind("Give me more details", [SAT_BY_PROJECT]) == "DRILL_DOWN"


def test_e_planner_has_an_instruction_per_adapt_type():
    assert set(planner._ADAPT) == {"ROLL_UP", "COMPARISON", "TREND"}
    assert "drop the breakdown" in planner._ADAPT["ROLL_UP"] and "every filter" in planner._ADAPT["ROLL_UP"]


def test_e_roll_up_keeps_threshold_filter():
    prev = ("SELECT zone, SUM(n) FROM public.gold_non_sat_ageing_snapshot WHERE LOWER(project) = 'triveni' "
            "AND age_key IN ('age_91_120') GROUP BY zone")
    new = "SELECT SUM(n) FROM public.gold_non_sat_ageing_snapshot WHERE LOWER(project) = 'triveni'"
    probs = FF.dropped(prev, new, "ROLL_UP", "Show the total instead")
    assert probs and "age_key" in probs[0] and len(probs) == 1  # no 'keep the breakdown' on a roll-up


# --- F time comparison -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("msg,expected", [("Compare with last month", "COMPARISON"),
                                          ("Pichle month se compare karo", "COMPARISON"),
                                          ("Show the trend over the last 3 months", "TREND"),
                                          ("month wise", "TREND")])
def test_f_time_followups(msg, expected):
    assert kind(msg, [KASHI_INSTALLS]) == expected


# --- G multi-turn ----------------------------------------------------------------------------------------------------
def test_g_six_turn_chain():
    msgs = [("How many O&M complaints are open in each project?", "NEW_TOPIC"), ("Which project has the most?", "CONTINUE"),
            ("Show its open complaints by zone", "DRILL_DOWN"), ("Only those older than 30 days", "REFINE"),
            ("Compare with last month", "COMPARISON"), ("What is the reason?", "CONTINUE")]
    prior = []
    for msg, expected in msgs:
        assert kind(msg, prior) == expected, msg
        prior.append(turn(msg, f"{msg} (open O&M complaints)", topics=("om",)))
    assert CS.active_state(prior, PLACES)["turn"] == 6


# --- H topic switch --------------------------------------------------------------------------------------------------
def test_h_new_topic_resets():
    prior = [turn("Which feeders in Kashi have the highest feeder loss %?", domain="mdm", topics=("loss",))]
    assert kind("Tell me about meter installations in Triveni", prior) == "NEW_TOPIC"
    assert kind("What is the DI to agency average time for kashi?",
                [turn("What is the average installation to SAT time for HTCT meters?")]) == "NEW_TOPIC"


def test_h_previous_topic_tracked():
    prior = [turn("SAT pending by zone", topics=("sat",)), turn("Feeder loss in Kashi", domain="mdm", topics=("loss",))]
    state = CS.active_state(prior, PLACES)
    assert state["topic"] == "loss" and state["previous_topic"] == "sat"
    # a turn logged with no topics (routed / code-answered) -- log replay 4 Dec hit IndexError here
    assert "previous_topic" not in CS.active_state([turn("x", topics=()), turn("y", topics=())], PLACES)


# --- I ambiguous references ------------------------------------------------------------------------------------------
def test_i_ties_are_named_and_unclear_column_falls_back():
    tied = turn("Open tickets by zone", sql="SELECT zone, COUNT(*) AS open_tickets FROM t GROUP BY zone",
                result={"zone": ["ETAH", "ALIGARH", "AGRA"], "open_tickets": [50, 50, 10]})
    got = RM.answer("Which one is highest?", [tied], PLACES)
    assert got["picked"] == ["ETAH", "ALIGARH"] and "tied" in got["summary"]
    two = turn("Installs by zone", sql="SELECT zone, a, b FROM t GROUP BY zone",
               result={"zone": ["ETAH", "ALIGARH"], "this_month_installed": [1, 2], "last_month_installed": [3, 1]})
    assert RM.answer("Sabse zyada kis zone mein hai?", [two], PLACES) is None  # this month or last? -> pipeline


# --- J expired / missing session -------------------------------------------------------------------------------------
@pytest.mark.parametrize("msg", ["Break it down by circle", "Isme pending kitne hain?", "Compare it with last month",
                                 "इसमें कितने pending हैं?", "What about that zone?"])
def test_j_reference_with_no_history_asks_back(msg):
    assert kind(msg, []) == "CLARIFICATION"
    assert kind(msg, [turn("weather?", domain=None, summary="I can only help with ...")]) == "CLARIFICATION"


@pytest.mark.parametrize("msg", ["What is the SAT % this month?", "Show pending SAT by zone",
                                 "Which zone has the highest installations this month?", "How many meters were installed yesterday?",
                                 "What is mapping accuracy?", "Kashi mein kitne meter lage?",
                                 # replay 4 Dec: a reference inside a complete question is not a follow-up
                                 "How many consumers are confirmed on their declared feeder?",
                                 "AL1595117 check about this", "substation of this meter WATER WORKS",
                                 "Compare AL1157377 with all feeders of its substation for July"])
def test_j_complete_first_questions_are_never_clarified(msg):
    assert kind(msg, []) == "NEW_TOPIC"


def test_j_pending_clarification_is_kept_in_state():
    prior = [KASHI_INSTALLS, turn("show it", domain=None, summary="Which figure do you mean?")]
    assert CS.active_state(prior, PLACES)["pending_clarification"] == "Which figure do you mean?"


# --- K Hindi / Hinglish ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("msg,expected", [("Aur Agra ka kya?", "REFINE"), ("Zone wise batao", "DRILL_DOWN"),
                                          ("Sabse zyada kis circle mein hai?", "CONTINUE"),
                                          ("Isme pending kitne hain?", "REFINE"), ("Dono ko compare karo", "COMPARISON")])
def test_k_hinglish(msg, expected):
    assert kind(msg, [KASHI_INSTALLS]) == expected


def test_k_normalize_maps_cues_only():
    assert CS.normalize("Sabse zyada kis zone mein hai?") == "highest which zone mein hai?"
    assert CS.normalize("Agra or Kashi") == "Agra or Kashi"  # English 'or' is not Hinglish 'aur'


def test_k_hinglish_filler_is_not_a_measure(monkeypatch):
    calls = []

    def fake(state, prior):
        calls.append(state["question"])
        return {**base, "question": "Which zone in Agra had the most meter installations last month?"}

    base = {"kind": "data", "question": "Which zone has the most load violations in Agra?", "followup": False,
            "domain": "mdm", "topics": ["mdm_load"], "tables": [], "examples": []}
    monkeypatch.setattr(triage, "_triage", fake)
    prior = [turn("Zone wise batao", "Agra meter installations last month zone-wise", topics=("mi",))]
    triage_out = dict(base)
    assert triage.fix_measure({"question": "Sabse zyada kis zone mein hai?", "trace": [], "trace_id": "t"}, triage_out, prior)
    assert "installations" in triage_out["question"] and calls


# --- L result-memory reuse -------------------------------------------------------------------------------------------
def test_l_highest_from_stored_result():
    got = RM.answer("Which one is highest?", [SAT_BY_PROJECT], PLACES)
    assert got["picked"] == ["TRIVENI"] and "124,985" in got["summary"] and "KASHI at 99,219" in got["summary"]
    assert "from the previous answer" in got["summary"]
    assert got["context"]["singled_out"] == "TRIVENI" and got["context"]["sql"] == SAT_BY_PROJECT["context"]["sql"]
    assert RM.answer("Which one is lowest?", [SAT_BY_PROJECT], PLACES)["picked"] == ["AGRA"]
    assert RM.answer("top 2?", [SAT_BY_PROJECT], PLACES)["picked"] == ["TRIVENI", "KASHI"]
    assert RM.answer("Sabse kam kis project mein hai?", [SAT_BY_PROJECT], PLACES)["picked"] == ["AGRA"]


def test_l_unmapped_bucket_left_out_but_shown():
    t = turn("What is the mapping accuracy project-wise?", domain="mdm",
             sql="SELECT project, accuracy_pct FROM hes_gold.mapping_audit_summary",
             result={"project": ["Agra", "Kashi", "Triveni", "No hierarchy"], "mapping_accuracy_pct": [49.0, 24.4, 35.1, 0.0]})
    got = RM.answer("Which one is lowest?", [t], PLACES)
    assert got["picked"] == ["Kashi"] and "No hierarchy: 0%" in got["summary"] and "mapping accuracy %" in got["summary"]


def test_l_memory_turn_is_continued_by_the_next_followup():
    got = RM.answer("Which one is highest?", [SAT_BY_PROJECT], PLACES)
    mem_turn = {"question": "Which one is highest?", "resolved_question": got["resolved_question"],
                "summary": got["summary"], "context": got["context"]}
    assert kind("Break it down by zone", [SAT_BY_PROJECT, mem_turn]) == "DRILL_DOWN"
    assert CS.active_state([SAT_BY_PROJECT, mem_turn], PLACES)["places"][-1] == {
        "value": "TRIVENI", "level": "project", "turn": 2, "source": "answer"}


# --- M SQL regeneration required -------------------------------------------------------------------------------------
@pytest.mark.parametrize("msg", ["Which one is highest last month?", "Which one is highest in Agra?",
                                 "Which zone is highest?", "Which one has the most installations?",
                                 "Which one is the best?", "Which one is worst?", "Why is Triveni highest?",
                                 "Which one is highest by zone?"])
def test_m_new_period_place_level_measure_or_judgement_goes_to_pipeline(msg):
    assert RM.answer(msg, [SAT_BY_PROJECT], PLACES) is None


def test_m_cut_or_filtered_result_is_not_complete():
    ranks = {"label": "zone", "values": {"n": {"a": 1, "b": 2, "c": 3}}}
    assert M._complete_result("SELECT zone, n FROM t ORDER BY n DESC LIMIT 3", ranks) is False
    assert M._complete_result("SELECT zone, n FROM t ORDER BY n DESC LIMIT 10", ranks) is True
    assert M._complete_result("SELECT zone, n FROM t GROUP BY zone HAVING n > 5", ranks) is False
    assert M._complete_result("SELECT * FROM (SELECT zone, n, ROW_NUMBER() OVER () AS rn FROM t) WHERE rn <= 3", ranks) is False
    cut = turn("Top 3 zones", sql="SELECT zone, n FROM t ORDER BY n DESC LIMIT 3",
               result={"zone": ["a", "b", "c"], "n": [3, 2, 1]})
    assert RM.answer("Which one is lowest?", [cut], PLACES) is None


def test_m_only_the_turn_just_answered_is_used():
    assert RM.answer("Which one is highest?", [SAT_BY_PROJECT, KASHI_INSTALLS], PLACES) is None


# --- N cross-session isolation ---------------------------------------------------------------------------------------
def test_n_sessions_do_not_share_state(tmp_path):
    store = SessionStore(str(tmp_path / "s.json"))
    a, b = store.create_session("A")["session_id"], store.create_session("B")["session_id"]
    store.append_message(a, role="user", content="Show eligible pending SAT meters by project")
    store.append_message(a, role="assistant", content="Triveni ...", context=SAT_BY_PROJECT["context"],
                         response={"debug": {}})
    assert CS.active_state(store.recent_turns(a, 8), PLACES)["topic"] == "sat"
    assert store.recent_turns(b, 8) == [] and CS.active_state(store.recent_turns(b, 8), PLACES) == {}
    assert kind("Which one is highest?", store.recent_turns(b, 8)) == "CLARIFICATION"  # nothing to point at in B
    assert RM.answer("Which one is highest?", store.recent_turns(b, 8), PLACES) is None
    assert RM.answer("Which one is highest?", store.recent_turns(a, 8), PLACES)["picked"] == ["TRIVENI"]


# --- O unsupported / incorrect references ----------------------------------------------------------------------------
def test_o_unsupported_references_fall_back():
    no_ranks = turn("How many meters were installed yesterday?", sql="SELECT COUNT(*) FROM t")
    assert RM.answer("Which one is highest?", [no_ranks], PLACES) is None
    assert RM.answer("What about the weather there?", [SAT_BY_PROJECT], PLACES) is None
    assert RM.answer("Which one is highest?", [], PLACES) is None
    assert FF.dropped("", "SELECT 1", "REFINE", "only DT") == []


# --- live 4 Dec: the row a memory answer singled out is what 'it' means next ---------------------------------------
def test_memory_turn_stores_only_the_row_it_named():
    got = RM.answer("Which one is highest?", [SAT_BY_PROJECT], PLACES)
    assert got["context"]["keys"] == ["TRIVENI"] and got["context"]["kpis"] == ["highest eligible pending SAT: TRIVENI 124,985"]
    assert got["context"]["ranks"] == SAT_BY_PROJECT["context"]["ranks"]  # 'and the lowest?' still answerable


def test_singled_out_row_is_carried_onto_a_reference():
    got = RM.answer("Which one is highest?", [SAT_BY_PROJECT], PLACES)
    mem = {"question": "Which one is highest?", "resolved_question": got["resolved_question"], "summary": got["summary"],
           "context": got["context"]}
    t = {"kind": "data", "question": "eligible pending SAT meters by zone"}
    assert triage.carry_singled_out({"question": "Break it down by zone", "trace": [], "trace_id": "t"}, t, [SAT_BY_PROJECT, mem])
    assert "for Triveni, the project the previous answer singled out" in t["question"]
    kept = {"kind": "data", "question": "Triveni's eligible pending SAT by zone"}
    assert not triage.carry_singled_out({"question": "Break it down by zone", "trace": [], "trace_id": "t"}, kept, [mem])
    other = {"kind": "data", "question": "Agra's SAT by zone"}
    assert not triage.carry_singled_out({"question": "What about Agra by zone?", "trace": [], "trace_id": "t"}, other, [mem])
    assert not triage.carry_singled_out({"question": "Break it down by zone", "trace": [], "trace_id": "t"},
                                        {"kind": "data", "question": "x"}, [SAT_BY_PROJECT])  # no memory turn
