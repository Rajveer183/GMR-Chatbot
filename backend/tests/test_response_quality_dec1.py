"""Response quality (1 Dec): format / instruction following, translation faithfulness, readability + tone."""

from gmr_agents.checks import format_check as fc, readability as rd
from gmr_agents.resolvers import language as lang


# ---- format / instruction following --------------------------------------------------------------------------

def test_format_asks_read():
    assert fc.asked("Installations in Kashi last month, answer in 3 bullets") == {"bullets": 3}
    assert fc.asked("SAT status in 3 points mein batao") == {"bullets": 3}
    assert fc.asked("Give me pending SAT in one line") == {"sentences": 1}
    assert fc.asked("explain PF in under 50 words") == {"words": 50}
    assert fc.asked("Did installs rise in Agra? yes or no") == {"yes_no": True}
    assert fc.asked("just the number of open complaints in Kashi") == {"number_only": True}
    assert fc.asked("briefly, how is stock in Triveni") == {"short": True}
    assert fc.asked("summary of SAT in bullet points") == {"bullets": 0}


def test_no_format_ask_means_no_prompt_change():
    for q in ("How many meters were installed in Kashi last month?", "Why did PF drop 5 points in Agra?",
              "Top 10 zones by pending SAT", "Show the 3 worst divisions"):
        assert fc.asked(q) is None, q
        assert fc.prompt_line(fc.asked(q)) == ""


def test_format_violations_and_enforce():
    two = "Kashi installed 45,322 meters. Agra installed 12,001. Triveni installed 9,876."
    spec = {"bullets": 2}
    assert fc.violations(two, spec)
    out = fc.enforce(two, spec)
    assert out == "• Kashi installed 45,322 meters.\n• Agra installed 12,001."
    assert not fc.violations(out, spec)
    assert fc.enforce(two, {"sentences": 1}) == "Kashi installed 45,322 meters."
    assert fc.enforce("Rs 12.34 crore was billed. Then more.", {"sentences": 1}) == "Rs 12.34 crore was billed."
    assert len(fc.enforce(two, {"words": 6}).split()) <= 6
    assert fc.violations("It rose to 4,100.", {"yes_no": True})
    assert not fc.violations("Yes -- it rose to 4,100.", {"yes_no": True})


def test_word_limit_over_50_read():
    assert fc.asked("formal note for the MD on open complaints in Triveni, under 60 words") == {"words": 60}


def test_instruction_part_stays_with_its_question():
    from gmr_agents.resolvers import multi_question as mq
    for msg in ("How many eligible meters are pending SAT in Kashi? Answer in 3 bullets.",
                "How many meters were installed in Agra last month? Explain in simple words.",
                "Did installations in Kashi go up last month compared to the month before? Yes or no."):
        assert mq.split(msg) == ([msg], []), msg
    # two real questions still split
    assert len(mq.split("How many meters were installed yesterday? And what is the SAT % by project?")[0]) == 2


# ---- translation faithfulness --------------------------------------------------------------------------------

def test_negation_lost_is_flagged():
    en = "SAT is not complete for 1,204 meters in NM1."
    assert "negation lost" in lang.translation_problems(en, "NM1 में 1,204 मीटर का SAT पूरा है।", "hi")
    assert not lang.translation_problems(en, "NM1 में 1,204 मीटर का SAT पूरा नहीं हुआ है।", "hi")
    # 'Consumer no. 123' is a number label, not a negation
    assert not lang.translation_problems("Consumer no. 123 has a reading of 45 units today.",
                                         "उपभोक्ता संख्या 123 की आज की रीडिंग 45 यूनिट है।", "hi")


def test_structure_and_cutoff_flagged():
    en = "• Kashi installed 45,322 meters.\n• Agra installed 12,001 meters."
    assert any("bullet" in p for p in lang.translation_problems(en, "• NM1 ने 45,322 और 12,001 मीटर लगाए।", "hi"))
    long_en = "Installations rose from 3,333 to 3,899 in the zone, driven mainly by consumer meters."
    assert "cut off" in lang.translation_problems(long_en, "ज़ोन में इंस्टॉलेशन 3,333 से 3,899 हुए,", "hi")
    assert not lang.translation_problems("Open tickets", "खुले टिकट", "hi", sentence=False)


def test_translate_prompt_has_quality_rules():
    for words in ("negation", "gender / number agreement", "'aap'", "idiom"):
        assert words in lang._TRANSLATE_SYSTEM


# ---- readability + tone ---------------------------------------------------------------------------------------

def test_tone_read():
    assert rd.tone("explain SAT in simple words") == "simple"
    assert rd.tone("write a formal note for the MD on pending SAT") == "formal"
    assert rd.tone("give me the technical methodology for PF") == "technical"
    assert rd.tone("tell me casually how Kashi is doing") == "casual"
    assert rd.tone("How many meters were installed in Kashi?") is None
    assert rd.prompt_line(None) == ""


def test_fk_grade():
    easy = "We put in 45,322 meters. That is more than last month. Agra did well."
    hard = ("Consequently, the cumulative installation trajectory demonstrates considerable heterogeneity "
            "across administrative jurisdictions, necessitating differentiated operational prioritisation.")
    assert rd.fk_grade(easy) < 6 < rd.fk_grade(hard)
    assert rd.fk_grade("Kashi 45,322") is None  # too short
    assert rd.fk_grade("काशी में 45,322 मीटर लगे हैं और आगरा में 12,001 मीटर लगे हैं।") is None  # not English


def test_split_long_keeps_every_word():
    s = ("Kashi installed 45,322 meters in October which is the highest of the three projects this year so far; "
         "Agra followed with 12,001 meters while Triveni installed 9,876 meters across all its zones and circles in the same month.")
    out = rd.split_long(s)
    assert out.count(".") == 2 and ";" not in out
    assert sorted(out.replace(".", "").lower().split()) == sorted(s.replace(";", "").replace(".", "").lower().split())
    assert rd.split_long("Short one; fine.") == "Short one; fine."


def test_explain_jargon_once():
    out, done = rd.explain_jargon("SAT is pending for 1,204 meters; SAT-13 covered 900. PF was low.")
    assert out.startswith("SAT (Site Acceptance Test")
    assert out.count("Site Acceptance Test") == 1 and "SAT-13 covered" in out
    assert "PF (power factor" in out and done == ["SAT", "PF"]
