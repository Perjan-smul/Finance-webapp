import pytest

from app import valuation
from app.portfolio import Profile

import pandas as pd


def _sample_csv(months: int = 900, price=200.0, earnings=10.0, cpi_last_year_growth=0.0, pe10=20.0, missing_recent=0) -> str:
    """Maandelijkse Shiller-achtige CSV: constante winst en CPI geven CAPE = koers / winst."""
    idx = pd.date_range(end="2025-12-01", periods=months, freq="MS")
    lines = ["Date,SP500,Dividend,Earnings,Consumer Price Index,Long Interest Rate,Real Price,Real Dividend,Real Earnings,PE10"]
    for i, d in enumerate(idx):
        months_left = months - 1 - i
        cpi = 100.0 * (1 + cpi_last_year_growth) ** max(0, (12 - months_left) / 12) if months_left < 12 else 100.0
        e = "" if months_left < missing_recent else earnings
        lines.append(f"{d:%Y-%m-%d},{price},1,{e},{cpi},4.5,1,1,1,{pe10}")
    return "\n".join(lines) + "\n"


def test_compute_cape_constant_series():
    df = valuation.parse_shiller_csv(_sample_csv())
    # De eerste 100 maanden is er nog geen 10-jaarsgemiddelde
    assert df["cape"].iloc[:100].isna().all()
    assert df["cape"].dropna().iloc[-1] == pytest.approx(20.0)
    s = valuation.cape_summary(df, "test", index_price=None)
    assert s["cape"] == pytest.approx(20.0)
    assert s["as_of"] == "2025-12"
    assert s["expected_real_return_10y"] == pytest.approx(1 / 20)
    assert s["check_vs_shiller"]["max_abs_diff"] == pytest.approx(0.0, abs=1e-9)


def test_compute_cape_handles_missing_recent_earnings():
    # Recentste maanden zonder winstcijfer: gemiddelde over de beschikbare maanden (zoals Shiller)
    df = valuation.parse_shiller_csv(_sample_csv(missing_recent=3))
    assert df["cape"].iloc[-1] == pytest.approx(20.0)
    assert valuation.cape_summary(df, "test")["earnings_as_of"] == "2025-09"


def test_recent_inflation_lowers_cape_and_real_rate():
    # Prijspeil +10% in het laatste jaar: oude winsten zijn in geld van nu meer waard,
    # maar de koers ligt vast -> CAPE iets lager dan 20; reële rente = 4.5% - 10%
    df = valuation.parse_shiller_csv(_sample_csv(cpi_last_year_growth=0.10))
    s = valuation.cape_summary(df, "test")
    assert s["cape"] < 20
    assert s["real_rate"] == pytest.approx(0.045 - 0.10, abs=1e-6)
    assert s["excess_cape_yield"] == pytest.approx(1 / s["cape"] - s["real_rate"], abs=1e-4)


def test_live_cape_uses_latest_price():
    df = valuation.parse_shiller_csv(_sample_csv())
    s = valuation.cape_summary(df, "test", index_price=(250.0, pd.Timestamp("2025-12-15")))
    assert s["cape_live"] == pytest.approx(25.0)
    assert s["cape"] == pytest.approx(25.0)  # actuele waarde gaat voor
    assert s["cape_monthly"] == pytest.approx(20.0)
    assert s["live_date"] == "2025-12-15"
    # Een koers van vóór de laatste maand wordt genegeerd
    old = valuation.cape_summary(df, "test", index_price=(250.0, pd.Timestamp("2025-06-01")))
    assert old["cape_live"] is None and old["cape"] == pytest.approx(20.0)


def test_stock_adjustment_bounded_and_signed():
    assert valuation.stock_adjustment(15, 30, 10) > 0  # goedkoper dan de markt
    assert valuation.stock_adjustment(100, 30, 10) < 0
    assert abs(valuation.stock_adjustment(2, 30, 10)) <= valuation.settings()["stock_cape_max_adjustment"]
    assert abs(valuation.stock_adjustment(100, 30, 2)) < abs(valuation.stock_adjustment(100, 30, 10))
    assert valuation.stock_adjustment(None, 30, 10) == 0.0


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
