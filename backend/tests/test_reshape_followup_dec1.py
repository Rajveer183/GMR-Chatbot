"""Style / format follow-ups (1 Dec): 'Explain in simple words.' / 'Yes or no.' re-write the previous answer."""

from types import SimpleNamespace

from gmr_agents.presentation import reshape as rs

PREV = {"summary": "Meter installations in Kashi fell last month, dropping from 45,327 in October to 30,463 in "
                   "November, a decline of 14,864 meters (32.79%).",
        "insights": ["SAT pending rose in MI-heavy zones."], "tables": [{"rows": [{"month": "Oct", "n": 45327}]}],
        "charts": [{"id": "c"}], "debug": {"trace_id": "T1", "sql": "select 1"}}
Q = "Did installations in Kashi go up last month compared to the month before?"


def _llm(text):
    return lambda prompt: SimpleNamespace(data={"summary": text}, model="fake")


def test_requests_recognised():
    assert rs.request("Explain in simple words.") == {"tone": "simple", "fmt": None}
    assert rs.request("Yes or no.") == {"tone": None, "fmt": {"yes_no": True}}
    assert rs.request("simple words mein samjhao") == {"tone": "simple", "fmt": None}
    assert rs.request("haan ya na mein batao")["fmt"] == {"yes_no": True}
    assert rs.request("just answer yes or no please")["fmt"] == {"yes_no": True}
    assert rs.request("give me 3 important points")["fmt"] == {"bullets": 3}
    assert rs.request("explain it in simple terms")["tone"] == "simple"


def test_new_questions_not_taken():
    for q in ("Explain installations in Kashi in simple words", "Did SAT rise in Agra? yes or no",
              "How many meters were installed in Agra last month?", "no", "simple", "3 bullets on PF in Varanasi"):
        assert rs.request(q) is None, q


def test_yes_no_rewrite():
    out = rs.reshape(PREV, Q, {"tone": None, "fmt": {"yes_no": True}},
                     llm=_llm("No. Installations fell from 45,327 in October to 30,463 in November."))
    assert out["summary"].startswith("No.") and out["insights"] == []
    assert out["tables"] == PREV["tables"] and out["charts"] == PREV["charts"]
    assert out["debug"]["trace_id"] == "T1"


def test_rewrite_rejected_on_new_figure_or_missing_yes_no():
    assert rs.reshape(PREV, Q, {"tone": None, "fmt": {"yes_no": True}}, llm=_llm("No, down 33%.")) is None
    assert rs.reshape(PREV, Q, {"tone": None, "fmt": {"yes_no": True}}, llm=_llm("Installations fell.")) is None
    assert rs.reshape({"summary": "x", "refused": True}, Q, {"tone": "simple", "fmt": None}, llm=_llm("y")) is None


def test_simple_rewrite_spells_out_jargon():
    out = rs.reshape(PREV, Q, {"tone": "simple", "fmt": None},
                     llm=_llm("Kashi put in fewer meters last month: 30,463, down from 45,327. SAT is slower too."))
    assert "Site Acceptance Test" in out["summary"] and "30,463" in out["summary"]


def test_meters_as_length_rejected():
    prev = {"summary": "24,240 meters were installed in Agra last month.", "debug": {"trace_id": "T2"}}
    assert rs.reshape(prev, "How many meters were installed in Agra last month?", {"tone": "simple", "fmt": None},
                      llm=_llm("In Agra, workers installed 24,240 meters of pipe last month.")) is None
    ok = rs.reshape(prev, "How many meters were installed in Agra last month?", {"tone": "simple", "fmt": None},
                    llm=_llm("Last month, 24,240 electricity meters were fitted in Agra."))
    assert ok and "24,240" in ok["summary"]
