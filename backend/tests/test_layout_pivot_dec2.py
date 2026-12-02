"""Measures listed over the same places read like a zone breakdown (user, 2 Dec): one bullet per place."""

from gmr_agents.checks import concise as c

SAT = ("Installed meters not yet SAT: 589,691 (AGRA 205,671; KASHI 200,838; TRIVENI 183,182). "
       "Eligible pending SAT: 263,249 (AGRA 96,372; KASHI 75,072; TRIVENI 91,805). "
       "Not yet due: 326,442 (AGRA 109,299; KASHI 125,766; TRIVENI 91,377).")


def test_whole_and_parts_one_bullet_per_place():
    assert c.layout(SAT) == (
        "Installed meters not yet SAT: 589,691 (263,249 eligible pending SAT, 326,442 not yet due).\n"
        "• AGRA – 205,671 (96,372 eligible pending SAT, 109,299 not yet due).\n"
        "• KASHI – 200,838 (75,072 eligible pending SAT, 125,766 not yet due).\n"
        "• TRIVENI – 183,182 (91,805 eligible pending SAT, 91,377 not yet due).")


def test_no_whole_every_measure_named():
    assert c.layout("Installs: 1,000 (AGRA 600; KASHI 400). SAT done: 700 (AGRA 450; KASHI 250).") == (
        "Installs: 1,000; SAT done: 700.\n• AGRA – installs 600, SAT done 450.\n• KASHI – installs 400, SAT done 250.")


def test_parts_that_do_not_add_up_are_not_bracketed():
    out = c.layout("Installed: 1,000 (AGRA 600; KASHI 400). Pending: 290 (AGRA 100; KASHI 140). Done: 700 (AGRA 500; KASHI 250).")
    assert out.startswith("Installed: 1,000; pending: 290; done: 700.") and "• AGRA – installed 600, pending 100, done 500." in out


def test_different_places_or_single_measure_left_alone():
    t = "Installs: 1,000 (AGRA 600; KASHI 400). SAT done: 700 (AGRA 450; TRIVENI 250)."
    assert c.layout(t) == t
    assert c.layout("Installs: 1,000 (AGRA 600; KASHI 400).") == "Installs: 1,000 (AGRA 600; KASHI 400)."


def test_every_figure_kept():
    import re
    figs = lambda s: sorted(re.findall(r"\d[\d,]*", s))
    assert figs(c.layout(SAT)) == figs(SAT)


def test_lead_in_split_from_first_place():
    text = ("SAT pending counts by zone: PRAYAGRAJ II – 101,080 (51,129 eligible pending, 49,951 not yet due). "
            "MIRZAPUR – 63,817 (37,861 eligible pending, 25,956 not yet due). "
            "ETAH – 62,326 (37,545 eligible pending, 24,781 not yet due). "
            "AGRA – 26,651 (13,159 eligible pending, 13,492 not yet due).")
    out = c.layout(text).split("\n")
    assert out[0] == "SAT pending counts by zone:"
    assert out[1] == "• PRAYAGRAJ II – 101,080 (51,129 eligible pending, 49,951 not yet due)."
    assert len(out) == 5


def test_headline_with_a_figure_not_split():
    text = ("Total SAT pending is 589,691 across 3 projects, which is a large backlog for the team to clear. "
            "AGRA – 205,671 pending in all of its divisions. KASHI – 200,838 pending in all of its divisions. "
            "TRIVENI – 183,182 pending in all of its divisions.")
    assert c.layout(text).split("\n")[0].startswith("Total SAT pending is 589,691")
