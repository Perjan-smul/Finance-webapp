import pytest

from app import valuation
from app.portfolio import Profile

SAMPLE = """Date,SP500,Dividend,Earnings,Consumer Price Index,Long Interest Rate,Real Price,Real Dividend,Real Earnings,PE10
1950-01-01,17,1,2,100,2.0,1,1,1,10
1980-01-01,110,5,15,200,10.0,1,1,1,9
2000-01-01,1400,15,50,300,6.5,1,1,1,44
2020-01-01,3200,60,140,390,1.8,1,1,1,30
2024-12-01,6000,70,220,400,4.4,1,1,1,
2025-12-01,6500,75,230,412,4.5,1,1,1,36
"""


def test_parse_and_summary():
    df = valuation.parse_shiller_csv(SAMPLE)
    s = valuation.cape_summary(df, "test")
    assert s["cape"] == 36  # laatste niet-lege waarde
    assert s["as_of"] == "2025-12"
    assert s["expected_real_return_10y"] == pytest.approx(1 / 36)
    assert 0 < s["percentile_since_1950"] <= 1
    # inflatie over 12 maanden: 412/400-1 = 3%; reële rente = 4.5% - 3%
    assert s["real_rate"] == pytest.approx(0.045 - 0.03, abs=1e-6)
    assert s["excess_cape_yield"] == pytest.approx(1 / 36 - 0.015, abs=1e-6)


def test_adjustment_direction_and_horizon():
    expensive = {"cape": 40.0}
    cheap = {"cape": 12.0}
    us = "Verenigde Staten"
    assert valuation.valuation_adjustment(us, 0.07, 10, expensive) < 0
    assert valuation.valuation_adjustment(us, 0.07, 10, cheap) > 0
    # korte horizon: kleinere correctie
    assert abs(valuation.valuation_adjustment(us, 0.07, 2, expensive)) < abs(valuation.valuation_adjustment(us, 0.07, 10, expensive))
    # wereld telt deels, regio zonder data niet
    assert abs(valuation.valuation_adjustment("Wereld", 0.07, 10, expensive)) < abs(valuation.valuation_adjustment(us, 0.07, 10, expensive))
    assert valuation.valuation_adjustment("Europa", 0.07, 10, expensive) == 0.0
    assert valuation.valuation_adjustment(us, 0.07, 10, None) == 0.0


def test_region_override(monkeypatch):
    s = dict(valuation.settings())
    s["cape_overrides"] = {**s["cape_overrides"], "Europa": 15.0}
    monkeypatch.setattr(valuation, "settings", lambda: s)
    assert valuation.valuation_adjustment("Europa", 0.07, 10, {"cape": 40.0}) > 0


def test_portfolio_and_crash_use_valuation():
    from app import crash, market
    from app.portfolio import build_portfolio

    prices, _ = market.get_prices()
    cape = valuation.cape_summary()
    assert cape and cape["source"] == "demo"
    risk = crash.assess(prices, market.get_macro(), None, cape)
    assert any(i["key"] == "valuation" for i in risk["indicators"])

    with_val = build_portfolio(prices, Profile(risk_appetite=60, use_ai_sentiment=False, use_valuation=True), risk)
    without = build_portfolio(prices, Profile(risk_appetite=60, use_ai_sentiment=False, use_valuation=False), risk)
    assert with_val["valuation"] is not None and without["valuation"] is None
    drivers = {p["ticker"]: p["drivers"] for p in with_val["positions"]}
    us = [t for t, d in drivers.items() if t in ("CSPX.AS", "SXRV.DE", "IWDA.AS", "VWRL.AS")]
    for t in us:
        assert drivers[t]["waardering_bijdrage"] != 0
