"""FastAPI-applicatie: API-endpoints plus de statische frontend."""

from __future__ import annotations

import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import ai, analytics, config, crash, fundamentals, market, news, valuation
from .degiro_import import parse_portfolio_csv
from .portfolio import Profile, build_portfolio, rebalance
from .universe import ASSET_CLASSES, load_universe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="AI Beleggingsassistent voor DEGIRO", version="0.1.0")

STATIC_DIR = config.BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ------------------------------------------------------------------ helpers

def _news_analysis(required: bool = False) -> dict | None:
    """AI-nieuwsanalyse (gecachet). Geeft None als AI niet beschikbaar is en het niet verplicht is."""
    universe = load_universe()
    try:
        items = news.all_news()
        names = {i.ticker: i.name for i in universe.instruments}
        return ai.analyze_news(items, names)
    except ai.AIError as exc:
        if required:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        logging.getLogger(__name__).info("AI-nieuwsanalyse overgeslagen: %s", exc)
        return None


def _regime(prices, analysis: dict | None = None) -> dict:
    """Crashrisico als centrale risicomaat; gebruikt ook de laatste AI-nieuwsanalyse als die er is."""
    analysis = analysis or ai.last_news_analysis()
    return crash.assess(prices, market.get_macro(), analysis["market_risk"] if analysis else None, valuation.cape_summary())


def _proposal(profile: Profile, current_weights: dict[str, float] | None = None) -> tuple[dict, dict | None]:
    prices, source = market.get_prices()
    analysis = _news_analysis() if profile.use_ai_sentiment else None
    sentiment = ai.sentiment_scores(analysis) if analysis else None
    proposal = build_portfolio(prices, profile, _regime(prices, analysis), sentiment, current_weights)
    proposal["data_source"] = source
    proposal["as_of"] = prices.index[-1].strftime("%Y-%m-%d")
    return proposal, analysis


# ------------------------------------------------------------------ routes

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status():
    prices, source = market.get_prices()
    return {
        "ai": ai.ai_status(),
        "data_source": source,
        "demo_mode": config.DEMO_MODE,
        "as_of": prices.index[-1].strftime("%Y-%m-%d"),
        "instruments": len(prices.columns),
    }


@app.get("/api/universe")
def universe_list():
    u = load_universe()
    return {"benchmark": u.benchmark, "asset_classes": ASSET_CLASSES, "instruments": [i.to_dict() for i in u.instruments]}


@app.get("/api/trends")
def trends(refresh: bool = False):
    prices, source = market.get_prices(force_refresh=refresh)
    u = load_universe()
    trend_data = analytics.all_trends(prices)
    rows = []
    for inst in u.instruments:
        if inst.ticker in trend_data:
            rows.append({**inst.to_dict(), **trend_data[inst.ticker]})
    # genormaliseerde koersgrafiek (1 jaar, wekelijks) voor de UI
    last_year = prices.iloc[-config.TRADING_DAYS :]
    chart = {
        t: [round(float(v), 2) for v in (last_year[t] / last_year[t].iloc[0] * 100).iloc[::5]]
        for t in last_year.columns
    }
    return {
        "as_of": prices.index[-1].strftime("%Y-%m-%d"),
        "data_source": source,
        "regime": _regime(prices),
        "instruments": rows,
        "chart": {"dates": [d.strftime("%Y-%m-%d") for d in last_year.index[::5]], "series": chart},
    }


@app.get("/api/valuation")
def get_valuation():
    summary = valuation.cape_summary()
    if summary is None:
        raise HTTPException(503, "CAPE-data niet beschikbaar")
    return {
        **summary,
        "stocks": _stock_capes(summary),
        "settings": {k: v for k, v in valuation.settings().items() if not k.startswith("_")},
    }


def _stock_capes(summary: dict | None) -> list[dict]:
    """CAPE per aandeel, met de correctie op het verwachte rendement bij een horizon van 10 jaar."""
    prices, _ = market.get_prices()
    u = load_universe()
    rows = []
    for ticker, row in fundamentals.stock_capes(prices).items():
        inst = u.get(ticker)
        reference = (valuation.region_cape(inst.region, summary) or summary["cape"]) if summary else None
        rows.append({**row, "reference_cape": reference, "adjustment_10y": valuation.stock_adjustment(row["cape"], reference, 10)})
    return sorted(rows, key=lambda r: (r["cape"] is None, r["cape"] or 0))


@app.get("/api/news")
def get_news(ticker: str | None = None):
    if ticker:
        inst = load_universe().get(ticker)
        if not inst:
            raise HTTPException(404, "Onbekende ticker")
        return {ticker: news.instrument_news(inst)}
    return news.all_news()


@app.post("/api/ai/news-analysis")
def news_analysis():
    return _news_analysis(required=True)


@app.post("/api/portfolio")
def portfolio(profile: Profile):
    proposal, _ = _proposal(profile)
    return proposal


@app.post("/api/portfolio/explain")
def portfolio_explain(profile: Profile):
    proposal, analysis = _proposal(profile)
    try:
        text = ai.explain_portfolio(proposal, analysis)
    except ai.AIError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"explanation": text}


@app.post("/api/degiro/import")
async def degiro_import(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 2_000_000:
        raise HTTPException(413, "Bestand te groot")
    try:
        return parse_portfolio_csv(content)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


class RebalanceRequest(BaseModel):
    profile: Profile
    holdings: dict[str, float] = Field(default_factory=dict, description="ticker -> aantal stukken")
    cash: float = 0.0
    extra_cash: float = 0.0
    min_trade_eur: float = 150.0


@app.post("/api/rebalance")
def rebalance_endpoint(req: RebalanceRequest):
    prices, _ = market.get_prices()
    unknown = [t for t in req.holdings if t not in prices.columns]
    holdings = {t: q for t, q in req.holdings.items() if t in prices.columns}
    values = {t: q * float(prices[t].iloc[-1]) for t, q in holdings.items()}
    total = sum(values.values()) + req.cash + req.extra_cash
    current = {t: v / total for t, v in values.items()} if total > 0 else {}
    profile = req.profile.model_copy(update={"amount": total})
    proposal, _ = _proposal(profile, current or None)
    targets = {p["ticker"]: p["weight"] for p in proposal["positions"]}
    result = rebalance(
        prices, targets, holdings, req.cash, req.extra_cash, req.min_trade_eur, req.profile.max_fixed_cost_pct, req.profile.account_type
    )
    result["ignored_holdings"] = unknown
    result["proposal"] = proposal
    return result


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list)
    profile: Profile | None = None


@app.post("/api/ai/chat")
def ai_chat(req: ChatRequest):
    prices, _ = market.get_prices()
    u = load_universe()
    analysis = _news_analysis()
    trend_data = analytics.all_trends(prices)
    context: dict = {
        "datum": prices.index[-1].strftime("%Y-%m-%d"),
        "marktregime": _regime(prices, analysis),
        "trends": {
            t: {k: trend_data[t][k] for k in ("trend_label", "return_1m", "return_12m", "volatility_1y", "rsi14", "max_drawdown_1y")}
            for t in trend_data
        },
        "producten": {i.ticker: f"{i.name} ({i.asset_class}, {i.sector})" for i in u.instruments},
        "waardering_cape": {k: v for k, v in (valuation.cape_summary() or {}).items() if k != "history"},
        "cape_per_aandeel": {
            t: {k: r[k] for k in ("cape", "pe", "years", "real_earnings_growth")} for t, r in fundamentals.stock_capes(prices).items()
        },
    }
    if analysis:
        context["nieuwsanalyse"] = {k: analysis[k] for k in ("market_summary", "market_risk", "themes", "instruments")}
    if req.profile:
        proposal, _ = _proposal(req.profile)
        context["voorgestelde_portefeuille"] = {p["ticker"]: p["weight"] for p in proposal["positions"]}
        context["profiel"] = proposal["profile_label"]
    try:
        return {"answer": ai.chat(req.question, req.history, context)}
    except ai.AIError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ------------------------------------------------------------------ crashrisico


@app.get("/api/crash")
def crash_risk(refresh: bool = False):
    prices, _ = market.get_prices(force_refresh=refresh)
    return _regime(prices)


class CrashAdviceRequest(BaseModel):
    profile: Profile
    holdings: dict[str, float] = Field(default_factory=dict, description="ticker -> aantal (DEGIRO-import); leeg = voorstel")
    cash: float = 0.0


def _crash_advice(req: CrashAdviceRequest) -> tuple[dict, dict]:
    prices, _ = market.get_prices()
    analysis = _news_analysis() if req.profile.use_ai_sentiment else ai.last_news_analysis()
    sentiment = ai.sentiment_scores(analysis) if analysis and req.profile.use_ai_sentiment else None
    risk = _regime(prices, analysis)
    holdings = {t: q for t, q in req.holdings.items() if t in prices.columns}
    result = crash.advice(prices, risk, req.profile, holdings or None, req.cash, sentiment)
    result["ignored_holdings"] = [t for t in req.holdings if t not in prices.columns]
    return result, risk


@app.post("/api/crash/advice")
def crash_advice(req: CrashAdviceRequest):
    result, risk = _crash_advice(req)
    result["risk"] = risk
    return result


@app.post("/api/crash/advice/explain")
def crash_advice_explain(req: CrashAdviceRequest):
    result, risk = _crash_advice(req)
    try:
        return {"explanation": ai.explain_crash_advice(risk, result, req.profile.model_dump())}
    except ai.AIError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
