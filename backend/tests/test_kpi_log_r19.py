"""R19/R23: questions.jsonl keeps the KPI tiles so logged answers can be graded on the figures the user saw."""
from gmr_agents.supervisor.run import kpi_log
from eval.benchmark import grade


def test_kpi_log_formats_tiles():
    kpis = [{"label": "Overall Installed Not SAT", "formatted_value": "589,691", "value": 589691},
            {"label": "Overall Eligible Pending SAT", "value": 263249},
            "not a tile"]
    assert kpi_log(kpis) == ["Overall Installed Not SAT: 589,691", "Overall Eligible Pending SAT: 263249"]


def test_kpi_log_caps_and_handles_none():
    # P1-2: the fixed cap of 6 lost tiles; the cap is now config.LOG_MAX_TILES (default 24)
    from shared import config
    assert kpi_log(None) == []
    assert len(kpi_log([{"label": f"k{i}", "formatted_value": str(i)} for i in range(10)])) == 10
    many = [{"label": f"k{i}", "formatted_value": str(i)} for i in range(config.LOG_MAX_TILES + 5)]
    assert len(kpi_log(many)) == config.LOG_MAX_TILES


def test_grader_reads_logged_tiles():
    # grade.py's text of an answer = summary + logged tiles (so a tile-only figure is gradeable)
    rec = {"summary": "Pending SAT by zone below.", "kpis": kpi_log([{"label": "Overall Installed Not SAT",
                                                                   "formatted_value": "589,691"}])}
    assert "589,691" in grade.answer_text(rec)
