"""Kostenmodel tegen het DEGIRO-tarievenoverzicht (geldig vanaf 29-10-2026)."""

import pytest

from app import costs
from app.portfolio import rebalance
from app.universe import Instrument, load_universe


def _inst(ticker, type_="Aandeel", exchange="Euronext Amsterdam", currency="EUR"):
    return Instrument(ticker, "XX0000000000", ticker, "equity", "Nederland", "x", "core", currency, exchange, type_)


@pytest.mark.parametrize(
    "ticker,expected",
    [
        ("IWDA.AS", 3.00),  # ETF buiten kernselectie: € 2 + € 1 handling
        ("SXRV.DE", 3.00),  # ETF op Xetra: zelfde trackertarief
        ("4GLD.DE", 3.00),  # ETC
        ("ASML.AS", 3.00),  # aandeel Euronext Amsterdam: € 2 + € 1
        ("AAPL", 2.00),  # aandeel NASDAQ: € 1 + € 1
        ("KO", 2.00),  # aandeel NYSE
    ],
)
def test_order_fees_match_tariff(ticker, expected):
    assert costs.fixed_fee(load_universe().get(ticker)) == pytest.approx(expected)


def test_other_exchanges_and_tradegate():
    assert costs.fixed_fee(_inst("X", exchange="Xetra")) == pytest.approx(4.90)  # € 3,90 + € 1
    assert costs.fixed_fee(_inst("X", exchange="Börse Frankfurt")) == pytest.approx(6.00)
    assert costs.fixed_fee(_inst("X", exchange="Tradegate")) == pytest.approx(3.90)  # geen handling
    assert costs.proportional_fee_pct(_inst("X", currency="USD")) == pytest.approx(0.0025)
    assert costs.proportional_fee_pct(_inst("X")) == 0.0


def test_connectivity_standard_and_pension():
    ex = {"Euronext Amsterdam", "Xetra", "NYSE", "NASDAQ"}  # Amsterdam is vrijgesteld
    assert costs.connectivity_per_year(ex, 50_000, "standaard") == pytest.approx(3 * 2.50)
    assert costs.connectivity_per_year(ex, 50_000, "pensioen") == pytest.approx(12 * 3 * 1.00)
    # pensioen: max € 5 per maand
    many = ex | {"Euronext Parijs", "London Stock Exchange", "Swiss Stock Exchange"}
    assert costs.connectivity_per_year(many, 50_000, "pensioen") == pytest.approx(12 * 5.00)
    # en max 0,1% van de waarde per maand
    assert costs.connectivity_per_year(ex, 1_000, "pensioen") == pytest.approx(12 * 1.00)
    assert costs.connectivity_per_year({"Euronext Amsterdam"}, 50_000, "pensioen") == 0.0


def test_pension_minimum_activity():
    assert costs.monthly_min_activity(60_000, "pensioen") == pytest.approx(10.0)  # 0,20%/12
    assert costs.monthly_min_activity(60_000, "standaard") == 0.0
    assert costs.min_activity_topup(25_000, 20.0, "pensioen") == pytest.approx(30.0)  # 50 - 20
    assert costs.min_activity_topup(25_000, 80.0, "pensioen") == 0.0


def test_portfolio_costs_include_account_costs():
    w = {"IWDA.AS": 0.5, "SXRV.DE": 0.3, "AAPL": 0.2}
    std = costs.portfolio_costs(w, 25_000, 10, account_type="standaard")
    pen = costs.portfolio_costs(w, 25_000, 10, account_type="pensioen")
    assert std["annual_connectivity"] == pytest.approx(2 * 2.50)  # Xetra + NASDAQ
    assert pen["annual_connectivity"] == pytest.approx(12 * 2 * 1.00)
    assert pen["min_activity"]["per_year"] == pytest.approx(50.0)
    assert pen["min_activity"]["topup_per_year"] > 0
    assert pen["annual_drag"] > std["annual_drag"]


def test_pension_budget_allows_small_rebalancing_trades():
    import pandas as pd

    idx = pd.bdate_range(end="2025-01-01", periods=5)
    prices = pd.DataFrame({"IWDA.AS": 100.0, "IEAG.AS": 10.0}, index=idx)
    holdings = {"IWDA.AS": 600, "IEAG.AS": 4000}  # € 60.000 + € 40.000
    target = {"IWDA.AS": 0.597, "IEAG.AS": 0.403}  # € 300 verschuiven
    kwargs = dict(cash=0, min_trade_eur=50, max_fixed_cost_pct=0.5)
    # Gewone rekening: € 3 op € 300 = 1% > 0,5% -> te duur, overslaan
    std = rebalance(prices, target, holdings, account_type="standaard", **kwargs)
    assert not std["orders"]
    # Pensioenrekening: de € 3 valt binnen het minimum van ~€ 16,67 per maand dat je toch betaalt
    pen = rebalance(prices, target, holdings, account_type="pensioen", **kwargs)
    assert pen["orders"]
    assert pen["min_activity_month"] == pytest.approx(100_000 * 0.002 / 12, abs=0.01)
    assert 0 < pen["min_activity_used"] <= pen["min_activity_month"]
