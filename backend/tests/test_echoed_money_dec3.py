"""3 Dec live: 'Installed meters not yet SAT in the Agra project total 207,207 (Rs 207,207).' -- a meter count
repeated in brackets as rupees. Dropped by code; real amounts and different bracketed figures are kept."""
from gmr_agents.checks.number_check import drop_echoed_money


def test_echo_dropped():
    assert drop_echoed_money("total 207,207 (Rs 207,207).") == "total 207,207."
    assert drop_echoed_money("total 207207 (₹ 207,207) meters") == "total 207207 meters"


def test_kept():
    for t in ("Rs 12.34 crore overdue", "505,761.36 (Rs 505.76 lakh)", "1,234 meters (Rs 56 crore billed)",
              "207,207 (13.0%)", "SAT numbers 12345 (Rs 999)"):
        assert drop_echoed_money(t) == t, t
