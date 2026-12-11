"""Trendindicatoren en risicomaatstaven."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config

TD = config.TRADING_DAYS


def _ret(series: pd.Series, days: int) -> float | None:
    if len(series) <= days:
        return None
    return float(series.iloc[-1] / series.iloc[-days - 1] - 1)


def rsi(series: pd.Series, window: int = 14) -> float:
    delta = series.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] > 0 else np.inf
    return float(100 - 100 / (1 + rs))


def max_drawdown(series: pd.Series) -> float:
    peak = series.cummax()
    return float((series / peak - 1).min())


def trend_metrics(series: pd.Series) -> dict:
    """Trend- en risicokenmerken van één koersreeks."""
    s = series.dropna()
    last = float(s.iloc[-1])
    sma50 = float(s.rolling(50).mean().iloc[-1]) if len(s) >= 50 else None
    sma200 = float(s.rolling(200).mean().iloc[-1]) if len(s) >= 200 else None
    daily = s.pct_change().dropna()
    vol_1y = float(daily.iloc[-TD:].std() * math.sqrt(TD))
    vol_1m = float(daily.iloc[-21:].std() * math.sqrt(TD))

    r1m, r3m, r6m, r12m = (_ret(s, d) for d in (21, 63, 126, 252))
    # 12-1 momentum (laatste maand overslaan; klassieke momentumfactor)
    mom_12_1 = float(s.iloc[-22] / s.iloc[-253] - 1) if len(s) > 253 else r6m

    above50 = sma50 is not None and last > sma50
    above200 = sma200 is not None and last > sma200
    golden = sma50 is not None and sma200 is not None and sma50 > sma200
    score = sum([above50, above200, golden]) + (1 if (r3m or 0) > 0 else 0)
    if score >= 4:
        label = "Sterk opwaarts"
    elif score == 3:
        label = "Opwaarts"
    elif score == 2:
        label = "Zijwaarts"
    elif score == 1:
        label = "Neerwaarts"
    else:
        label = "Sterk neerwaarts"

    return {
        "last": last,
        "return_1m": r1m,
        "return_3m": r3m,
        "return_6m": r6m,
        "return_12m": r12m,
        "momentum_12_1": mom_12_1,
        "sma50": sma50,
        "sma200": sma200,
        "above_sma200": above200,
        "golden_cross": golden,
        "rsi14": rsi(s),
        "volatility_1y": vol_1y,
        "volatility_1m": vol_1m,
        "max_drawdown_1y": max_drawdown(s.iloc[-TD:]),
        "trend_score": score,
        "trend_label": label,
    }


def all_trends(prices: pd.DataFrame) -> dict[str, dict]:
    return {t: trend_metrics(prices[t]) for t in prices.columns}


def market_regime(prices: pd.DataFrame, benchmark: str, news_risk: float | None = None) -> dict:
    """Schat de marktstress in op een schaal van 0 (rustig) tot 1 (crisis).

    Combineert de trend van de benchmark, recente volatiliteit t.o.v. het eigen
    verleden, de huidige drawdown en (optioneel) het AI-nieuwsrisico.
    """
    s = prices[benchmark].dropna()
    daily = s.pct_change().dropna()
    rolling_vol = daily.rolling(21).std().dropna() * math.sqrt(TD)
    vol_now = float(rolling_vol.iloc[-1])
    vol_pct = float((rolling_vol <= vol_now).mean())  # percentiel van huidige vol
    sma200 = s.rolling(200).mean().iloc[-1]
    below_trend = bool(s.iloc[-1] < sma200)
    drawdown = float(s.iloc[-1] / s.iloc[-TD:].max() - 1)

    components = {
        "trend": 1.0 if below_trend else 0.0,
        "volatiliteit": vol_pct,
        "drawdown": min(1.0, abs(drawdown) / 0.20),
    }
    weights = {"trend": 0.35, "volatiliteit": 0.35, "drawdown": 0.30}
    if news_risk is not None:
        components["nieuws"] = float(news_risk)
        weights = {"trend": 0.28, "volatiliteit": 0.28, "drawdown": 0.24, "nieuws": 0.20}
    stress = sum(components[k] * weights[k] for k in components)

    if stress < 0.33:
        label = "Laag"
    elif stress < 0.6:
        label = "Gemiddeld"
    else:
        label = "Hoog"
    return {
        "stress": round(stress, 3),
        "label": label,
        "components": {k: round(v, 3) for k, v in components.items()},
        "benchmark": benchmark,
        "benchmark_volatility": vol_now,
        "benchmark_drawdown": drawdown,
        "benchmark_below_sma200": below_trend,
    }


def portfolio_risk(
    prices: pd.DataFrame,
    weights: dict[str, float],
    benchmark: str | None = None,
    annual_cost: float = 0.0,
    initial_cost: float = 0.0,
) -> dict:
    """Historische risicokenmerken van een portefeuille (dagelijks herbalanceerd, laatste ~3 jaar).

    annual_cost (bv. gewogen TER) wordt dagelijks van het rendement afgetrokken en initial_cost
    (instapkosten als fractie) op dag 1, zodat de backtest netto na kosten is.
    """
    tickers = [t for t, w in weights.items() if w > 0 and t in prices.columns]
    if not tickers:
        return {}
    w = np.array([weights[t] for t in tickers])
    w = w / w.sum()
    rets = prices[tickers].pct_change().dropna()
    port = rets @ w - annual_cost / TD
    growth = (1 + port).cumprod() * (1 - initial_cost)
    years = len(port) / TD
    cagr = float(growth.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0
    gross_growth = (1 + port + annual_cost / TD).cumprod()
    cagr_gross = float(gross_growth.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0
    vol = float(port.std() * math.sqrt(TD))
    var95 = float(-np.percentile(port, 5))
    cvar95 = float(-port[port <= np.percentile(port, 5)].mean())
    downside = port[port < 0].std() * math.sqrt(TD)
    out = {
        "expected_return_hist": cagr,
        "expected_return_hist_gross": cagr_gross,
        "volatility": vol,
        "sharpe": (cagr - config.RISK_FREE_RATE) / vol if vol > 0 else None,
        "sortino": (cagr - config.RISK_FREE_RATE) / downside if downside > 0 else None,
        "max_drawdown": max_drawdown(growth),
        "var_95_daily": var95,
        "cvar_95_daily": cvar95,
        "worst_day": float(port.min()),
        "best_day": float(port.max()),
        "history": [
            {"date": d.strftime("%Y-%m-%d"), "value": round(float(v) * 100, 2)}
            for d, v in growth.iloc[::5].items()
        ],
    }
    if benchmark and benchmark in prices.columns:
        bench = prices[benchmark].pct_change().reindex(port.index).fillna(0)
        var_b = bench.var()
        out["beta"] = float(port.cov(bench) / var_b) if var_b > 0 else None
        bench_growth = (1 + bench).cumprod()
        out["benchmark_history"] = [
            {"date": d.strftime("%Y-%m-%d"), "value": round(float(v) * 100, 2)}
            for d, v in bench_growth.iloc[::5].items()
        ]
    return out


def stress_tests(prices: pd.DataFrame, weights: dict[str, float]) -> list[dict]:
    """Eenvoudige scenario's: wat als elke beleggingscategorie X% daalt/stijgt."""
    from .universe import load_universe

    universe = load_universe()
    scenarios = [
        ("Aandelencrash (-30% aandelen, +3% obligaties, +8% goud)", {"equity": -0.30, "real_estate": -0.25, "bonds": 0.03, "gold": 0.08, "cash": 0.0}),
        ("Correctie (-10% aandelen)", {"equity": -0.10, "real_estate": -0.08, "bonds": 0.01, "gold": 0.02, "cash": 0.0}),
        ("Renteschok (+2% rente: obligaties -8%, aandelen -12%)", {"equity": -0.12, "real_estate": -0.18, "bonds": -0.08, "gold": -0.03, "cash": 0.005}),
        ("Inflatiepiek (aandelen -8%, goud +15%)", {"equity": -0.08, "real_estate": -0.05, "bonds": -0.06, "gold": 0.15, "cash": 0.0}),
        ("Hausse (+20% aandelen)", {"equity": 0.20, "real_estate": 0.12, "bonds": 0.0, "gold": -0.03, "cash": 0.0}),
    ]
    out = []
    for name, shocks in scenarios:
        impact = 0.0
        for t, w in weights.items():
            inst = universe.get(t)
            if inst:
                factor = 1.5 if (inst.type == "Aandeel" and inst.style == "growth" and shocks["equity"] < 0) else 1.0
                impact += w * shocks.get(inst.asset_class, 0.0) * factor
        out.append({"scenario": name, "impact": round(impact, 4)})
    return out
