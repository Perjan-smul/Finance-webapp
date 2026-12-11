import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import ai, config
from app.main import app

client = TestClient(app)

DEGIRO_CSV_NL = """Product,Symbool/ISIN,Aantal,Slotkoers,Lokale waarde,,Waarde in EUR
CASH & CASH FUND & FTX CASH (EUR),,,,EUR,"1.250,50","1.250,50"
ISHARES CORE MSCI WORLD UCITS ETF,IE00B4L5Y983,40,"125,40",EUR,"5.016,00","5.016,00"
ASML HOLDING,NL0010273215,2,"1.168,60",EUR,"2.337,20","2.337,20"
SOME OTHER FUND,LU1234567890,10,"10,00",EUR,"100,00","100,00"
"""


def test_status_and_universe():
    s = client.get("/api/status").json()
    assert s["data_source"] == "demo"
    assert s["ai"]["enabled"] is False
    u = client.get("/api/universe").json()
    assert len(u["instruments"]) > 10


def test_trends():
    t = client.get("/api/trends").json()
    assert {"regime", "instruments", "chart"} <= set(t)
    assert 0 <= t["regime"]["stress"] <= 1


def test_portfolio_endpoint_without_ai():
    r = client.post("/api/portfolio", json={"risk_appetite": 40, "amount": 20000})
    assert r.status_code == 200
    p = r.json()
    assert p["used_ai_sentiment"] is False
    assert p["orders"]["orders"]


def test_explain_without_ai_returns_503():
    r = client.post("/api/portfolio/explain", json={"risk_appetite": 40})
    assert r.status_code == 503


def test_degiro_import():
    r = client.post("/api/degiro/import", files={"file": ("Portfolio.csv", DEGIRO_CSV_NL, "text/csv")})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["cash"] == pytest.approx(1250.50)
    tickers = {h["ticker"]: h["quantity"] for h in data["holdings"]}
    assert tickers == {"IWDA.AS": 40, "ASML.AS": 2}
    assert data["unknown"][0]["isin"] == "LU1234567890"


def test_degiro_import_rejects_unknown_format():
    r = client.post("/api/degiro/import", files={"file": ("x.csv", "a,b\n1,2\n", "text/csv")})
    assert r.status_code == 400


def test_rebalance_endpoint():
    body = {"profile": {"risk_appetite": 50}, "holdings": {"IWDA.AS": 40, "ONBEKEND": 3}, "cash": 1000, "extra_cash": 2000}
    r = client.post("/api/rebalance", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["ignored_holdings"] == ["ONBEKEND"]
    assert data["orders"]


def _fake_response(text, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)])


def test_ai_news_analysis_flow(monkeypatch):
    """Simuleert Claude: controleert dat de structuur wordt gevalideerd en meegenomen in de portefeuille."""
    monkeypatch.setattr(config, "AI_ENABLED", True)
    payload = {
        "market_summary": "Rustige markt.",
        "market_risk": 1.7,  # buiten bereik: moet worden afgekapt
        "market_sentiment": 0.2,
        "themes": [{"theme": "Rente", "impact": "gemengd", "explanation": "ECB wacht af."}],
        "instruments": [{"ticker": "IWDA.AS", "sentiment": 0.5, "confidence": 0.8, "summary": "Positief."}],
    }
    calls = []

    class FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return _fake_response(json.dumps(payload))

    fake = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()), messages=FakeMessages())
    monkeypatch.setattr(ai, "_client", fake)
    ai._cache.clear()

    r = client.post("/api/ai/news-analysis")
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["market_risk"] == 1.0
    assert calls[0]["output_config"]["format"]["type"] == "json_schema"
    assert calls[0]["model"] == config.CLAUDE_MODEL

    p = client.post("/api/portfolio", json={"risk_appetite": 50, "use_ai_sentiment": True}).json()
    assert p["used_ai_sentiment"] is True
    assert any(i["key"] == "news" for i in p["regime"]["indicators"])


def test_ai_refusal_is_reported(monkeypatch):
    monkeypatch.setattr(config, "AI_ENABLED", True)

    class FakeMessages:
        def create(self, **kwargs):
            return _fake_response("", stop_reason="refusal")

    monkeypatch.setattr(ai, "_client", SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()), messages=FakeMessages()))
    ai._cache.clear()
    r = client.post("/api/ai/chat", json={"question": "Hoe staat de markt ervoor?"})
    assert r.status_code == 503
    assert "geweigerd" in r.json()["detail"]


def test_crash_endpoints():
    r = client.get("/api/crash").json()
    assert "indicators" in r and 0 <= r["score"] <= 100
    a = client.post("/api/crash/advice", json={"profile": {"risk_appetite": 70}, "holdings": {"IWDA.AS": 50}, "cash": 100})
    assert a.status_code == 200
    assert a.json()["basis"] == "DEGIRO-portefeuille"
    assert client.post("/api/crash/advice/explain", json={"profile": {"risk_appetite": 70}}).status_code == 503


def test_valuation_endpoint():
    r = client.get("/api/valuation")
    assert r.status_code == 200
    v = r.json()
    assert v["cape"] > 0 and v["history"] and "settings" in v
