"""Language quality (1 Dec): fluff trimmed, repeated ideas merged, long blocks laid out -- figures unchanged."""

from gmr_agents.checks import concise as c, format_check as fc


def test_fluff_trimmed():
    assert c.trim("Based on the data, Kashi installed 45,322 meters in the month of October.") == \
        "Kashi installed 45,322 meters in October."
    assert c.trim("It is worth noting that this is very high.") == "This is high."
    assert c.trim("In order to clear the backlog, quite a few teams were added.") == \
        "To clear the backlog, quite a few teams were added."
    assert c.trim("Kashi has 75,066 pending out of a total of 1,387,998.") == "Kashi has 75,066 pending out of 1,387,998."
    assert c.trim("  Indented line, really kept.") == "  Indented line, kept."


def test_structure_kept():
    text = "- Basically, Kashi leads.\n**Top zone:** Prayagraj I led.\n| Zone | Count |\n|---|---|\n| Kashi | 45,322 |"
    out = c.trim(text)
    assert out.split("\n")[0] == "- Kashi leads."
    assert out.split("\n")[1:] == text.split("\n")[1:]


def test_repeats_dropped_but_not_different_facts():
    text = ("Kashi installed 45,322 meters in October. That is 45,322 meters installed in Kashi in October.\n"
            "- Kashi zone has 500 meters pending SAT approval.\n"
            "- Agra zone has 500 meters pending SAT approval.")
    out = c.dedupe(text)
    assert out.count("45,322") == 1 and "Agra zone" in out and out.count("\n") == 2
    assert c.dedupe("Installations rose in Agra. Installations fell in Agra.") == \
        "Installations rose in Agra. Installations fell in Agra."
    assert c.dedupe("SAT was done. SAT was not done.") == "SAT was done. SAT was not done."
    assert c.dedupe("Ageing: 91-120 days has 157,979 meters. Total meters pending: 157,979.").endswith("157,979.")


def test_lines_never_dropped():
    text = "Recommended feeder: TOWN-1, dark in 2 of 2 outages.\n1. TOWN-1: dark in 2 of 2 outages.\n2. DHAR: 0 of 2."
    assert c.dedupe(text) == text


def test_figures_never_lost():
    text = "Kashi installed 45,322 meters. Kashi installed 45,322 meters, up 4.1%."
    assert "4.1%" in c.dedupe(text)


def test_insights_repeating_summary_dropped():
    s, ins = c.tighten("Kashi installed 45,322 meters in October.",
                       ["Kashi installed 45,322 meters in October.", "Agra is lagging at 12,001."])
    assert ins == ["Agra is lagging at 12,001."]


def test_layout_breakdown_as_bullets():
    text = ("Kashi has 1,311,840 installed meters, of which 1,230,966 are eligible for SAT and most have cleared it. "
            "PRAYAGRAJ II leads with 663,519 SAT meters, 93.39% of eligible. "
            "MIRZAPUR has 411,502 SAT meters at 91.96% of eligible. "
            "PRAYAGRAJ I has 71,771 at 98.28%.")
    out = c.layout(text)
    lines = out.split("\n")
    assert len(lines) == 4 and lines[0].startswith("Kashi") and all(ln.startswith("• ") for ln in lines[1:])
    assert out.replace("\n• ", " ") == text


def test_layout_prose_one_per_line_and_short_left_alone():
    text = ("MI counts customers the system says belong to a feeder in the mapping audit records. "
            "CI counts how many of those are found in the field indexing register. "
            "The two are about record linkage, not meter installation, so they can differ.")
    assert c.layout(text) == text.replace(". ", ".\n")
    assert c.layout("Kashi installed 45,322 meters. Agra 12,001. Triveni 9,876.") == \
        "Kashi installed 45,322 meters. Agra 12,001. Triveni 9,876."
    assert c.layout("Head.\n• a\n• b") == "Head.\n• a\n• b"


def test_format_asks_points_and_lines():
    assert fc.asked("give me 3 important points related to it") == {"bullets": 3}
    assert fc.asked("3 line mein structure kar do") == {"sentences": 3, "lines": True}
    assert fc.asked("PF dropped 5 points") is None
    out = fc.enforce("Kashi installed 45,322. Agra installed 12,001. Triveni installed 9,876. Rest minor.",
                     {"sentences": 3, "lines": True})
    assert out == "Kashi installed 45,322.\nAgra installed 12,001.\nTriveni installed 9,876."
