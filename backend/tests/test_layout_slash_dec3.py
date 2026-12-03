"""'L1: t1; L2: t2. Zone-wise: A a1 / a2; B b1 / b2.' laid out as headline + one bullet per place (user, 3 Dec)."""

import re

from gmr_agents.checks import concise as c

AGRA = ("Installed Not SAT: 207,207; Eligible Pending SAT: 96,372; Not Yet Due: 110,835. "
        "Zone-wise: ETAH 62,694 / 37,545 / 25,149; FIROZABAD 40,377 / 19,725 / 20,652; "
        "ALIGARH 39,617 / 12,831 / 26,786; MATHURA 37,669 / 13,112 / 24,557; AGRA zone 26,850 / 13,159 / 13,691.")


def test_logged_agra_answer():
    assert c.layout(AGRA) == (
        "Installed not SAT: 207,207 (96,372 eligible pending SAT, 110,835 not yet due).\n"
        "\n"
        "Zone-wise:\n"
        "• ETAH – 62,694 (37,545 eligible pending SAT, 25,149 not yet due).\n"
        "• FIROZABAD – 40,377 (19,725 eligible pending SAT, 20,652 not yet due).\n"
        "• ALIGARH – 39,617 (12,831 eligible pending SAT, 26,786 not yet due).\n"
        "• MATHURA – 37,669 (13,112 eligible pending SAT, 24,557 not yet due).\n"
        "• AGRA zone – 26,850 (13,159 eligible pending SAT, 13,691 not yet due).")


def test_without_lead_in():
    out = c.layout("Installs: 1,000; SAT done: 700. AGRA 600 / 450; KASHI 400 / 250.")
    assert out == "Installs: 1,000; SAT done: 700.\n• AGRA – installs 600, SAT done 450.\n• KASHI – installs 400, SAT done 250."


def test_parts_not_adding_up_are_named():
    out = c.layout("Installed: 1,000; Pending: 290; Done: 700. By zone: AGRA 600 / 100 / 500; KASHI 400 / 140 / 250.")
    assert out.split("\n")[:4] == ["Installed: 1,000; pending: 290; done: 700.", "", "By zone:",
                                   "• AGRA – installed 600, pending 100, done 500."]


def test_narrow_spaces_around_slash():
    out = c.layout("Installs: 1,000; SAT done: 700. AGRA 600 / 450; KASHI 400 / 250.")
    assert "• KASHI – installs 400, SAT done 250." in out


def test_left_alone():
    wrong_count = "Installs: 1,000; SAT done: 700. AGRA 600 / 450 / 3; KASHI 400 / 250."
    assert c.layout(wrong_count) == wrong_count
    one_total = "Installs: 1,000. Zone-wise: AGRA 600 / 450; KASHI 400 / 250."
    assert c.layout(one_total) == one_total
    month = ("Consumer, DT, and feeder meter installations from Jan 2026 to Aug 2026 were: Jan 391,505 / 14,732 / 48, "
             "Feb 331,959 / 10,061 / 29.")
    assert c.layout(month) == month


def test_every_figure_kept():
    figs = lambda s: sorted(re.findall(r"\d[\d,]*", s))
    assert figs(c.layout(AGRA)) == figs(AGRA)


LIVE = ("Installed meters not yet SAT in Agra project total 207,207 (incl. replacements).\n"
        "• 96,372 of these are eligible pending SAT (installed before cutoff) and 110,835 are not yet due.\n"
        "• Zone\u2011wise: ETAH 62,694 (eligible 37,545, not yet due 25,149).\n"
        "• FIROZABAD 40,377 (eligible 19,725, not yet due 20,652).\n"
        "• AGRA zone 26,850 (eligible 13,159, not yet due 13,691).")


def test_bullet_lead_in_on_its_own_line():
    out = c.layout(LIVE).split("\n")
    assert out[2:6] == ["", "Zone\u2011wise:", "• ETAH 62,694 (eligible 37,545, not yet due 25,149).",
                        "• FIROZABAD 40,377 (eligible 19,725, not yet due 20,652)."]
    assert len(out) == 7


def test_bullet_lead_left_alone_without_place_bullets():
    t = "Total 1,000.\n• Note: ETAH 600 is the largest.\nThe rest is spread out."
    assert c.layout(t) == "Total 1,000.\n• Note: ETAH 600 is the largest.\n\nThe rest is spread out."


def test_headline_lead_glued_to_first_item():
    t = ("Top 5 complaint types in open tickets are: METER NOT IN COMMUNICATION – 532,043 tickets.\n"
         "• NEVER COMM – 70,802 tickets.\n• SECOND SIM INSERTION – 11,334 tickets.")
    assert c.layout(t).split("\n")[:3] == ["Top 5 complaint types in open tickets are:",
                                           "• METER NOT IN COMMUNICATION – 532,043 tickets.", "• NEVER COMM – 70,802 tickets."]
