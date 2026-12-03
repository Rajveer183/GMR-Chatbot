"""An inline breakdown ('X by project: AGRA 88.99%, KASHI 87.86%, ...') laid out as lead-in + one bullet per item,
the format the user approved for every answer (3 Dec). Every figure is kept, or nothing changes."""

import re

from gmr_agents.checks import concise as c


def figs(s):
    return sorted(re.findall(r"\d[\d,]*(?:\.\d+)?", s))


def test_colon_list_with_total_moves_total_into_lead():
    out = c.layout("SAT percentage by project: AGRA 88.99%, KASHI 87.86%, TRIVENI 86.53%, Total 87.89%.")
    assert out == ("SAT percentage by project (total 87.89%):\n• AGRA – 88.99%\n• KASHI – 87.86%\n• TRIVENI – 86.53%")


def test_headline_then_list_then_trailing_sentence():
    t = ("Productivity per technician per day in Kashi for August 2026 was 2.5 overall. "
         "By zone: VARANASI I 2.88, VARANASI II 2.84, AZAMGARH 2.08. AZAMGARH lags the other two.")
    assert c.layout(t).split("\n") == [
        "Productivity per technician per day in Kashi for August 2026 was 2.5 overall.", "", "By zone:",
        "• VARANASI I – 2.88", "• VARANASI II – 2.84", "• AZAMGARH – 2.08", "", "AZAMGARH lags the other two."]


def test_bracket_items_and_are_lead():
    out = c.layout("The top 3 complaint types are METER NOT IN COMMUNICATION (581,063), NEVER COMM (50,759), "
                   "and OTP VERIFICATION (11,325).")
    assert out.split("\n") == ["The top 3 complaint types:", "• METER NOT IN COMMUNICATION – 581,063",
                               "• NEVER COMM – 50,759", "• OTP VERIFICATION – 11,325"]


def test_semicolon_items_keep_every_measure():
    t = ("OEM-wise counts are: AEW – 3,073,937 installed, 2,841,200 SAT done; SEIPL – 753,639 installed, "
         "711,630 SAT done; CAP – 421,794 installed, 300,127 SAT done.")
    out = c.layout(t)
    assert "• SEIPL – 753,639 installed, 711,630 SAT done" in out and figs(out) == figs(t)


def test_clause_items_keep_writer_words():
    t = "Project-wise: AGRA has 1,637,409 MI; KASHI has 1,353,997 MI; TRIVENI has 1,278,121 MI."
    assert c.layout(t).split("\n")[1:] == ["• AGRA has 1,637,409 MI", "• KASHI has 1,353,997 MI",
                                           "• TRIVENI has 1,278,121 MI"]


def test_currency_and_years_stay_with_figures():
    out = c.layout("At risk: TRIVENI Rs 8.25 crore, AGRA Rs 7.91 crore, KASHI Rs 6.61 crore.")
    assert "• TRIVENI – Rs 8.25 crore" in out
    out = c.layout("Apr 2026 – 49,974 meters; May 2026 – 20,881 meters; Jun 2026 – 28,159 meters.")
    assert out.split("\n")[0] == "• Apr 2026 – 49,974 meters"


def test_numbered_top_list():
    out = c.layout("Top 3 overloaded DTs: 1) LAL/BSR/DT091 – 199.5% 2) BAL/MTH/DT012 – 199.37% 3) PNG/PL1/DT054 – 199.2%")
    assert out.split("\n") == ["Top 3 overloaded DTs:", "1. LAL/BSR/DT091 – 199.5%", "2. BAL/MTH/DT012 – 199.37%",
                               "3. PNG/PL1/DT054 – 199.2%"]


def test_left_alone():
    for t in ("Installs were 1,000 in AGRA and 400 in KASHI.",                      # two items only
              "ETAH has the highest count at 37,545, followed by FIROZABAD (19,725), AGRA (13,159).",  # prose ranking
              "Total installed meters are 4,302,078 across all projects."):
        assert c.layout(t) == t


def test_name_at_figure():
    out = c.layout("Ranking by SAT %: AGRA at 89.06%, KASHI at 88.01%, TRIVENI at 86.67%.")
    assert out.split("\n")[1:] == ["• AGRA – 89.06%", "• KASHI – 88.01%", "• TRIVENI – 86.67%"]
