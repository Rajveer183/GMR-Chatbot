"""P2-2, 3 Dec: 'blockload'. The glossary entry block_load (30 Nov, source gmr+standard) agrees with table_metadata
block_usage: one row per meter per half-hour (48 a day), Wh / VAh in that half-hour, unlike daily_usage's cumulative
00:00 register. The 'what is blockload' refusal R17 saw was 30 Nov 12:12, before the glossary went live (12:43 the
same wording was answered from it with 0 LLM calls). These tests hold the definition and the data routing."""
from gmr_agents.agents.knowledge import glossary as G
from gmr_agents.agents.router import triage as T
from gmr_agents.catalog.catalog import get_catalog  # noqa: F401


def test_definition_wordings_answer_from_glossary():
    for q in ("What is blockload?", "what is blockload", "What is block load?", "define blockload", "blockload kya hai"):
        m = G.match(q)
        assert m and m.get("term", "").startswith("Block load"), q


def test_definition_matches_table_metadata():
    entry = G.terms()["block_load"]
    text = " ".join(str(entry.get(k) or "") for k in ("definition", "term")).lower()
    assert "half-hour" in text and "48 blocks" in text
    assert "daily usage" in text and "cumulative" in text          # kept apart from daily usage
    assert "billing" not in entry["definition"].lower()             # not a billing figure


def test_data_wordings_are_not_definitions_and_route_to_readings():
    for q in ("Show blockload for meter AL1159584",
              "Show blockload consumption for meter AL1159584 on 14 July 2026",
              "Compare blockload of meters AL1159584 and AL1157377 on 14 July 2026"):
        assert G.match(q) is None, q
        assert T.meter_topic(q) == "mdm_meter_readings", q
