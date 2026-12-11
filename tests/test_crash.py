import pytest

from app import analytics, crash, market
from app.portfolio import Profile


@pytest.fixture(scope="module")
def data():
    prices, _ = market.get_prices()
    return prices, market.get_macro()


def test_assess_structure(data):
    prices, macro = data
    r = crash.assess(prices, macro)
    assert 0 <= r["stress"] <= 1
    assert r["label"] in {"Laag", "Verhoogd", "Hoog", "Zeer hoog"}
    keys = {i["key"] for i in r["indicators"]}
    assert {"trend", "volatility", "vix", "credit", "curve", "breadth"} <= keys
    for i in r["indicators"]:
        assert 0 <= i["score"] <= 1 and i["explanation"]


def test_news_risk_raises_score(data):
    prices, macro = data
    calm = crash.assess(prices, macro, news_risk=0.0)
    alarm = crash.assess(prices, macro, news_risk=1.0)
    assert alarm["stress"] > calm["stress"]


def test_works_without_macro(data):
    prices, _ = data
    r = crash.assess(prices, None)
    assert "vix" not in {i["key"] for i in r["indicators"]}


@pytest.mark.parametrize("score", [0.2, 0.55, 0.8])
def test_advice_reduces_risk_when_elevated(data, score):
    prices, macro = data
    risk = crash.assess(prices, macro)
    risk["stress"] = score
    risk["label"], _ = crash.level_for(score)
    a = crash.advice(prices, risk, Profile(risk_appetite=80, amount=30_000, use_ai_sentiment=False))
    if risk["label"] == "Laag":
        assert a["after"]["equity"] == pytest.approx(a["before"]["equity"], abs=0.05)
    else:
        assert a["after"]["equity"] < a["before"]["equity"] - 0.05
        assert a["protection_eur"] > 0
        assert a["after"]["crash_impact"] > a["before"]["crash_impact"]  # minder negatief
    assert a["measures"] and a["reentry_rules"]


def test_advice_on_holdings_is_affordable_and_adds_no_new_stocks(data):
    prices, macro = data
    risk = crash.assess(prices, macro)
    risk["stress"], risk["label"] = 0.7, "Zeer hoog"
    holdings = {"IWDA.AS": 100, "ASML.AS": 20, "NVDA": 40}
    a = crash.advice(prices, risk, Profile(risk_appetite=80, use_ai_sentiment=False), holdings, cash=300)
    sells = sum(o["value_eur"] - o["costs"]["cash"] for o in a["orders"] if o["action"] == "VERKOOP")
    buys = sum(o["value_eur"] + o["costs"]["cash"] for o in a["orders"] if o["action"] == "KOOP")
    assert buys <= sells + 300 + 0.01
    from app.universe import load_universe
    u = load_universe()
    for o in a["orders"]:
        if o["action"] == "KOOP":
            assert u.get(o["ticker"]).type != "Aandeel" or o["ticker"] in holdings
