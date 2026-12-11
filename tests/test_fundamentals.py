import pandas as pd
import pytest

from app import fundamentals
from app.universe import Instrument


def _entry(start, end, val, form="10-K", filed="2020-01-01", accn="a"):
    return {"start": start, "end": end, "val": val, "form": form, "filed": filed, "accn": accn}


def _facts(entries, shares=None, concept=("us-gaap", "NetIncomeLoss"), unit="USD"):
    facts = {concept[0]: {concept[1]: {"units": {unit: entries}}}}
    if shares is not None:
        facts["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": shares}}}
    return {"facts": facts}


INST = Instrument("TEST", "US0000000000", "Test Corp", "equity", "Verenigde Staten", "x", "core", "USD", "NYSE", "Aandeel", cik="1")


def test_annual_earnings_prefers_latest_filing_and_skips_quarters():
    entries = [
        _entry("2019-01-01", "2019-12-31", 100, filed="2020-02-01"),
        _entry("2019-01-01", "2019-12-31", 90, filed="2021-02-01"),  # herzien cijfer
        _entry("2020-01-01", "2020-12-31", 120, filed="2021-02-01"),
        _entry("2020-10-01", "2020-12-31", 40, form="10-Q"),  # kwartaal
        _entry("2020-07-01", "2020-12-31", 70),  # halfjaar in een 10-K
    ]
    series, unit, concept = fundamentals.annual_earnings(_facts(entries))
    assert unit == "USD" and concept == "us-gaap:NetIncomeLoss"
    assert list(series.values) == [90, 120]


def test_annual_earnings_ifrs_fallback():
    entries = [_entry("2020-01-01", "2020-12-31", 5, form="20-F")]
    series, unit, concept = fundamentals.annual_earnings(_facts(entries, concept=("ifrs-full", "ProfitLossAttributableToOwnersOfParent"), unit="EUR"))
    assert unit == "EUR" and concept.startswith("ifrs-full") and series.iloc[0] == 5


def test_shares_outstanding_sums_classes_of_latest_filing():
    shares = [
        {"end": "2024-01-31", "val": 900, "accn": "old"},
        {"end": "2025-01-31", "val": 600, "accn": "new"},
        {"end": "2025-01-31", "val": 400, "accn": "new"},
    ]
    assert fundamentals.shares_outstanding(_facts([], shares)) == (1000, "2025-01-31")


def _ten_years(val=100.0, last=2024):
    return [_entry(f"{y}-01-01", f"{y}-12-31", val) for y in range(last - 9, last + 1)]


def test_stock_cape_without_inflation(monkeypatch):
    # Prijsindex constant -> CAPE = beurswaarde / gemiddelde winst
    flat = pd.Series(100.0, index=pd.date_range("2000-01-01", "2030-01-01", freq="MS"))
    monkeypatch.setattr(fundamentals, "price_index", lambda cur: flat)
    facts = _facts(_ten_years(100.0), [{"end": "2025-01-31", "val": 10, "accn": "x"}])
    # koers €110 = $121 bij 1,10 USD/EUR; beurswaarde €1100 = $1210 / gem. winst $100 ($90,9 in EUR)
    res = fundamentals.stock_cape(INST, 110.0, {"USD": 1.10}, facts=facts, today=pd.Timestamp("2025-06-01"))
    assert res["cape"] == pytest.approx(12.1)
    assert res["pe"] == pytest.approx(12.1)
    assert res["years"] == 10 and res["real_earnings_growth"] == pytest.approx(0.0)


def test_stock_cape_inflation_raises_old_earnings(monkeypatch):
    rising = pd.Series(
        [100 * 1.03 ** (i / 12) for i in range(312)], index=pd.date_range("2000-01-01", periods=312, freq="MS")
    )
    monkeypatch.setattr(fundamentals, "price_index", lambda cur: rising)
    facts = _facts(_ten_years(100.0), [{"end": "2025-01-31", "val": 10, "accn": "x"}])
    res = fundamentals.stock_cape(INST, 100.0, {"USD": 1.0}, facts=facts, today=pd.Timestamp("2025-01-01"))
    # Reële winsten van vroeger zijn hoger -> CAPE lager dan de gewone K/W
    assert res["cape"] < res["pe"]
    assert res["real_earnings_growth"] < 0  # gelijke nominale winst = reële krimp


def test_stock_cape_loss_making_and_too_short(monkeypatch):
    monkeypatch.setattr(fundamentals, "price_index", lambda cur: None)
    shares = [{"end": "2025-01-31", "val": 10, "accn": "x"}]
    losses = fundamentals.stock_cape(INST, 100.0, {"USD": 1.0}, facts=_facts(_ten_years(-50.0), shares))
    assert losses["cape"] is None and losses["note"]
    short = fundamentals.stock_cape(INST, 100.0, {"USD": 1.0}, facts=_facts(_ten_years()[:3], shares))
    assert short is None
    # Valuta zonder wisselkoers -> geen resultaat
    assert fundamentals.stock_cape(INST, 100.0, {"EUR": 1.0}, facts=_facts(_ten_years(), shares)) is None


def test_inflation_factor_extrapolates_with_assumption():
    idx = pd.Series([100.0, 110.0], index=pd.to_datetime(["2020-01-01", "2021-01-01"]))
    assert fundamentals.inflation_factor(pd.Timestamp("2020-01-01"), idx, today=pd.Timestamp("2021-01-01")) == pytest.approx(1.1)
    later = fundamentals.inflation_factor(pd.Timestamp("2020-01-01"), idx, today=pd.Timestamp("2022-01-01"))
    assert later == pytest.approx(1.1 * 1.02, rel=1e-3)
    assert fundamentals.inflation_factor(pd.Timestamp("2015-01-01"), None, today=pd.Timestamp("2025-01-01")) == pytest.approx(1.02**10, rel=1e-3)


def test_demo_stock_capes_and_api():
    from fastapi.testclient import TestClient

    from app.main import app

    capes = fundamentals.stock_capes()
    assert capes and all(r["cape"] > 0 for r in capes.values())
    v = TestClient(app).get("/api/valuation").json()
    assert v["stocks"] and "adjustment_10y" in v["stocks"][0]
    assert v["check_vs_shiller"]["max_abs_diff"] < 0.01
