"""Portefeuilleconstructie op basis van risicoprofiel, trends, marktrisico en (optioneel) AI-sentiment.

Stappen:
1. Strategische mix per beleggingscategorie uit het profiel (defensief <-> offensief, horizon).
2. Tactische bijsturing op basis van marktstress (trend, volatiliteit, drawdown, nieuws).
3. Productselectie en -weging met mean-variance-optimalisatie binnen de categoriegrenzen.
4. Vertaling naar concrete aantallen stukken voor (handmatige) orders bij DEGIRO.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.optimize import minimize

from . import analytics, config
from .universe import ASSET_CLASSES, load_universe


class Profile(BaseModel):
    risk_appetite: int = Field(50, ge=0, le=100, description="0 = zeer defensief, 100 = zeer offensief")
    horizon_years: int = Field(10, ge=1, le=50)
    market_risk_sensitivity: int = Field(50, ge=0, le=100, description="Hoe sterk de portefeuille reageert op marktstress")
    allow_single_stocks: bool = True
    max_position: float = Field(0.25, gt=0.02, le=1.0, description="Maximaal gewicht per product")
    max_single_stock: float = Field(0.08, gt=0.0, le=0.5, description="Maximaal gewicht per individueel aandeel")
    max_single_stocks_total: float | None = Field(
        None, ge=0.0, le=1.0, description="Maximaal totaalgewicht losse aandelen (leeg = afgeleid van profiel)"
    )
    min_position_eur: float = Field(250, ge=0, description="Kleinere posities worden weggelaten (transactiekosten)")
    excluded_sectors: list[str] = Field(default_factory=list)
    excluded_tickers: list[str] = Field(default_factory=list)
    amount: float = Field(10_000, ge=0)
    use_ai_sentiment: bool = True


# Ankerpunten voor de strategische mix (defensief, neutraal, offensief)
ANCHORS = [
    (0.0, {"equity": 0.25, "bonds": 0.50, "real_estate": 0.05, "gold": 0.10, "cash": 0.10}),
    (0.5, {"equity": 0.60, "bonds": 0.25, "real_estate": 0.05, "gold": 0.07, "cash": 0.03}),
    (1.0, {"equity": 0.95, "bonds": 0.00, "real_estate": 0.00, "gold": 0.05, "cash": 0.00}),
]

PRIOR_RETURN = {"equity": 0.07, "real_estate": 0.055, "bonds": 0.03, "gold": 0.04, "cash": 0.025}

PROFILE_LABELS = [
    (20, "Zeer defensief"),
    (40, "Defensief"),
    (60, "Neutraal"),
    (80, "Offensief"),
    (101, "Zeer offensief"),
]


def profile_label(score: float) -> str:
    return next(label for limit, label in PROFILE_LABELS if score < limit)


def effective_risk(profile: Profile) -> float:
    """Risicobereidheid 0..1, gecorrigeerd voor een korte horizon."""
    s = profile.risk_appetite / 100
    if profile.horizon_years < 3:
        s *= 0.6
    elif profile.horizon_years < 5:
        s *= 0.85
    return s


def strategic_mix(s: float) -> dict[str, float]:
    for (x0, m0), (x1, m1) in zip(ANCHORS, ANCHORS[1:]):
        if x0 <= s <= x1:
            t = (s - x0) / (x1 - x0)
            return {k: m0[k] + t * (m1[k] - m0[k]) for k in m0}
    return dict(ANCHORS[-1][1])


def tactical_mix(mix: dict[str, float], stress: float, sensitivity: float) -> tuple[dict[str, float], float]:
    """Verlaag aandelen/vastgoed bij verhoogde marktstress, naar rato van de gevoeligheid."""
    excess = max(0.0, stress - 0.33) / 0.67
    cut_frac = min(0.5, excess * sensitivity * 0.5)
    if cut_frac <= 0:
        return dict(mix), 0.0
    out = dict(mix)
    moved = 0.0
    for cls in ("equity", "real_estate"):
        cut = out[cls] * cut_frac
        out[cls] -= cut
        moved += cut
    out["cash"] += moved * 0.5
    out["bonds"] += moved * 0.3
    out["gold"] += moved * 0.2
    return out, moved


def _candidates(profile: Profile, columns: list[str]):
    universe = load_universe()
    excluded_sectors = {s.lower() for s in profile.excluded_sectors}
    excluded = {t.upper() for t in profile.excluded_tickers}
    out = []
    for inst in universe.instruments:
        if inst.ticker not in columns or inst.ticker.upper() in excluded:
            continue
        if inst.sector.lower() in excluded_sectors:
            continue
        if inst.type == "Aandeel" and not profile.allow_single_stocks:
            continue
        out.append(inst)
    return out


def _covariance(returns: pd.DataFrame) -> np.ndarray:
    sample = returns.cov().values * config.TRADING_DAYS
    diag = np.diag(np.diag(sample))
    return 0.7 * sample + 0.3 * diag  # eenvoudige shrinkage richting diagonaal


def optimize_weights(
    prices: pd.DataFrame,
    profile: Profile,
    class_targets: dict[str, float],
    trends: dict[str, dict],
    sentiment: dict[str, float] | None = None,
    current_weights: dict[str, float] | None = None,
    turnover_penalty: float = 0.08,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict]]:
    """Mean-variance-optimalisatie met categoriebeperkingen. Geeft (gewichten, mu, verklaring) terug."""
    s = effective_risk(profile)
    sentiment = sentiment or {}
    cands = _candidates(profile, list(prices.columns))
    if profile.amount > 0:
        # Eén stuk mag niet duurder zijn dan de maximale positie (geen fracties bij DEGIRO)
        cands = [i for i in cands if float(prices[i.ticker].iloc[-1]) <= profile.amount * profile.max_position]

    # Categorie zonder kandidaten? Schuif het gewicht door naar geldmarkt/obligaties/aandelen.
    targets = {k: v for k, v in class_targets.items() if v > 1e-6}
    available = {i.asset_class for i in cands}
    for cls in list(targets):
        if cls not in available:
            w = targets.pop(cls)
            for fallback in ("cash", "bonds", "equity", "gold"):
                if fallback in available:
                    targets[fallback] = targets.get(fallback, 0) + w
                    break
    cands = [i for i in cands if i.asset_class in targets]
    tickers = [i.ticker for i in cands]
    n = len(tickers)
    if n == 0:
        return {}, {}, {}

    returns = prices[tickers].pct_change().dropna().iloc[-2 * config.TRADING_DAYS :]
    cov = _covariance(returns)

    # Verwacht rendement: prior per categorie + momentum (zwaarder voor offensief) + AI-sentiment
    mom_weight = 0.15 + 0.45 * s
    mu, why = np.zeros(n), {}
    for k, inst in enumerate(cands):
        tr = trends[inst.ticker]
        mom = float(np.clip(tr.get("momentum_12_1") or 0.0, -0.5, 0.5))
        trend_adj = 0.01 * (tr["trend_score"] - 2)  # -2%..+2%
        senti = float(np.clip(sentiment.get(inst.ticker, 0.0), -1, 1))
        prior = PRIOR_RETURN[inst.asset_class]
        # Losse aandelen: extra schattingsonzekerheid -> kleine korting op het verwachte rendement
        stock_haircut = -0.01 if inst.type == "Aandeel" else 0.0
        # Stijlvoorkeur: offensief leunt naar groei, defensief naar defensieve kwaliteit
        style_sign = {"growth": 1.0, "defensive": -1.0}.get(inst.style, 0.0)
        style_tilt = 0.04 * (s - 0.5) * style_sign if inst.asset_class == "equity" else 0.0
        mu[k] = prior + mom_weight * mom * 0.15 + trend_adj + 0.03 * senti + stock_haircut + style_tilt
        why[inst.ticker] = {
            "prior": prior,
            "momentum_bijdrage": mom_weight * mom * 0.15,
            "trend_bijdrage": trend_adj,
            "sentiment_bijdrage": 0.03 * senti,
            "losse_aandelen_correctie": stock_haircut,
            "stijl_bijdrage": style_tilt,
        }

    risk_aversion = 1.5 + 12 * (1 - s) ** 1.5
    concentration_penalty = 0.02 + 0.08 * (1 - s)

    # Bij herbalanceren: afwijken van de huidige portefeuille kost iets (transactiekosten, belasting,
    # en voorkomt dat bijna-identieke ETF's onnodig worden geruild).
    w_cur = np.array([(current_weights or {}).get(t, 0.0) for t in tickers])
    tau = turnover_penalty if current_weights else 0.0

    def objective(w):
        d = w - w_cur
        return -(mu @ w) + 0.5 * risk_aversion * (w @ cov @ w) + concentration_penalty * (w @ w) + tau * (d @ d)

    def grad(w):
        return -mu + risk_aversion * (cov @ w) + 2 * concentration_penalty * w + 2 * tau * (w - w_cur)

    base_bounds = []
    for inst in cands:
        cap = min(profile.max_position, targets[inst.asset_class])
        if inst.type == "Aandeel":
            cap = min(cap, profile.max_single_stock)
        base_bounds.append((0.0, cap))

    stock_idx = [k for k, inst in enumerate(cands) if inst.type == "Aandeel"]
    stocks_total = profile.max_single_stocks_total
    if stocks_total is None:
        stocks_total = 0.10 + 0.25 * s  # defensief max 10%, offensief max 35%
    min_weight = max(0.01, profile.min_position_eur / profile.amount) if profile.amount > 0 else 0.01

    # Losse aandelen die nooit de minimale positiegrootte halen, doen niet mee.
    if profile.max_single_stock < min_weight or stocks_total < min_weight:
        for k in stock_idx:
            base_bounds[k] = (0.0, 0.0)

    # Categorieën met een te klein doelgewicht samenvoegen met de grootste categorie.
    largest = max(targets, key=targets.get)
    for cls in [c for c in targets if c != largest and targets[c] < min_weight]:
        targets[largest] += targets.pop(cls)
        for k, inst in enumerate(cands):
            if inst.asset_class == cls:
                base_bounds[k] = (0.0, 0.0)

    class_idx = {cls: [k for k, inst in enumerate(cands) if inst.asset_class == cls] for cls in targets}

    def class_targets_for(bounds):
        return {cls: min(t, sum(bounds[k][1] for k in class_idx[cls])) for cls, t in targets.items()}

    def solve(bounds):
        tgts = class_targets_for(bounds)
        cons = [
            {"type": "eq", "fun": (lambda w, idx=class_idx[cls], t=t: w[idx].sum() - t)}
            for cls, t in tgts.items()
            if any(bounds[k][1] > 0 for k in class_idx[cls])  # lege categorie: geen (singuliere) constraint
        ]
        active_stocks = [k for k in stock_idx if bounds[k][1] > 0]
        if active_stocks:
            cons.append({"type": "ineq", "fun": lambda w: stocks_total - w[active_stocks].sum()})
        x0 = np.zeros(n)
        for cls, t in tgts.items():
            idx = [k for k in class_idx[cls] if bounds[k][1] > 0]
            for k in idx:
                x0[k] = min(t / len(idx), bounds[k][1])
        res = minimize(objective, x0, jac=grad, bounds=bounds, constraints=cons, method="SLSQP",
                       options={"maxiter": 500, "ftol": 1e-9})
        x = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
        violation = max((abs(c["fun"](x)) if c["type"] == "eq" else max(0.0, -c["fun"](x))) for c in cons) if cons else 0.0
        return x if violation < 1e-4 else x0

    # Herhaald oplossen: te kleine posities uitsluiten en opnieuw optimaliseren
    bounds = list(base_bounds)
    w = solve(bounds)
    for _ in range(8):
        small = sorted((k for k in range(n) if 1e-6 < w[k] < min_weight), key=lambda k: w[k])
        removed = 0
        for k in small[: max(1, len(small) // 2)]:
            cls = cands[k].asset_class
            remaining_cap = sum(bounds[j][1] for j in class_idx[cls] if j != k)
            if remaining_cap + 1e-9 < targets[cls]:
                continue  # zonder deze positie kan de categorie niet meer gevuld worden
            bounds[k] = (0.0, 0.0)
            removed += 1
        if not removed:
            break
        w = solve(bounds)
    w = np.where(w < 0.005, 0.0, w)
    total = w.sum()
    if total > 0:
        w = w / total
    weights = {t: float(x) for t, x in zip(tickers, w) if x > 0}
    return weights, {t: float(m) for t, m in zip(tickers, mu)}, why


def build_orders(weights: dict[str, float], prices: pd.DataFrame, amount: float) -> dict:
    """Vertaal gewichten naar hele stukken (DEGIRO werkt niet met fracties).

    Eerst naar beneden afronden, daarna het restbedrag verdelen over de posities
    die het verst onder hun doelgewicht zitten (zolang een extra stuk past).
    """
    universe = load_universe()
    px = {t: float(prices[t].iloc[-1]) for t in weights}
    qty = {t: math.floor(amount * w / px[t]) if px[t] > 0 else 0 for t, w in weights.items()}
    cash = amount - sum(qty[t] * px[t] for t in weights)
    while True:
        fits = [t for t in weights if px[t] <= cash]
        if not fits:
            break
        # grootste tekort t.o.v. doel, gemeten in euro's
        t = max(fits, key=lambda t: amount * weights[t] - qty[t] * px[t])
        if amount * weights[t] - qty[t] * px[t] < px[t] * 0.5:
            break  # nog een stuk zou de positie te ver boven het doel brengen
        qty[t] += 1
        cash -= px[t]

    orders = []
    for t, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        inst = universe.get(t)
        target_value = amount * w
        orders.append(
            {
                "ticker": t,
                "isin": inst.isin,
                "name": inst.name,
                "exchange": inst.exchange,
                "currency": inst.currency,
                "action": "KOOP",
                "quantity": qty[t],
                "price_eur": round(px[t], 2),
                "value_eur": round(qty[t] * px[t], 2),
                "target_value_eur": round(target_value, 2),
                "note": "Bedrag te klein voor 1 stuk" if qty[t] == 0 and target_value > 0 else "",
            }
        )
    invested = sum(o["value_eur"] for o in orders)
    return {"orders": orders, "invested": round(invested, 2), "cash_left": round(amount - invested, 2)}


def build_portfolio(
    prices: pd.DataFrame,
    profile: Profile,
    regime: dict,
    sentiment: dict[str, float] | None = None,
    current_weights: dict[str, float] | None = None,
) -> dict:
    universe = load_universe()
    trends = analytics.all_trends(prices)
    s = effective_risk(profile)
    mix = strategic_mix(s)
    tactical, moved = tactical_mix(mix, regime["stress"], profile.market_risk_sensitivity / 100)
    weights, mu, why = optimize_weights(prices, profile, tactical, trends, sentiment, current_weights)

    tickers = list(weights)
    w = np.array([weights[t] for t in tickers])
    cov = _covariance(prices[tickers].pct_change().dropna().iloc[-2 * config.TRADING_DAYS :]) if tickers else np.zeros((0, 0))
    exp_ret = float(sum(weights[t] * mu[t] for t in tickers))
    exp_vol = float(math.sqrt(w @ cov @ w)) if tickers else 0.0

    realized = {}
    for t in tickers:
        cls = universe.get(t).asset_class
        realized[cls] = realized.get(cls, 0.0) + weights[t]

    positions = []
    for t in sorted(tickers, key=lambda x: -weights[x]):
        inst = universe.get(t)
        tr = trends[t]
        positions.append(
            {
                **inst.to_dict(),
                "asset_class_label": ASSET_CLASSES[inst.asset_class],
                "weight": round(weights[t], 4),
                "expected_return": round(mu[t], 4),
                "trend_label": tr["trend_label"],
                "return_12m": tr["return_12m"],
                "volatility_1y": tr["volatility_1y"],
                "sentiment": (sentiment or {}).get(t),
                "drivers": why.get(t, {}),
            }
        )

    return {
        "profile": profile.model_dump(),
        "profile_label": profile_label(s * 100),
        "effective_risk": round(s, 3),
        "strategic_mix": {k: round(v, 4) for k, v in mix.items()},
        "tactical_mix": {k: round(v, 4) for k, v in tactical.items()},
        "realized_mix": {k: round(v, 4) for k, v in realized.items()},
        "tactical_shift": round(moved, 4),
        "regime": regime,
        "positions": positions,
        "expected": {
            "return": exp_ret,
            "volatility": exp_vol,
            "sharpe": (exp_ret - config.RISK_FREE_RATE) / exp_vol if exp_vol > 0 else None,
            # Grove 95%-ondergrens voor 1 jaar (normale benadering)
            "bad_year_95": exp_ret - 1.645 * exp_vol,
        },
        "historical": analytics.portfolio_risk(prices, weights, universe.benchmark),
        "stress_tests": analytics.stress_tests(prices, weights),
        "orders": build_orders(weights, prices, profile.amount),
        "used_ai_sentiment": bool(sentiment),
    }


def rebalance(
    prices: pd.DataFrame,
    target_weights: dict[str, float],
    holdings: dict[str, float],
    cash: float,
    extra_cash: float = 0.0,
    min_trade_eur: float = 150.0,
) -> dict:
    """Bereken koop-/verkooporders om van de huidige naar de doelportefeuille te gaan."""
    universe = load_universe()
    current_values = {t: q * float(prices[t].iloc[-1]) for t, q in holdings.items() if t in prices.columns}
    total = sum(current_values.values()) + cash + extra_cash
    orders = []
    for t in sorted(set(target_weights) | set(current_values)):
        inst = universe.get(t)
        price = float(prices[t].iloc[-1])
        cur = current_values.get(t, 0.0)
        tgt = total * target_weights.get(t, 0.0)
        diff = tgt - cur
        if abs(diff) < min_trade_eur:
            continue
        qty = math.floor(abs(diff) / price)
        if qty == 0:
            continue
        orders.append(
            {
                "ticker": t,
                "isin": inst.isin,
                "name": inst.name,
                "exchange": inst.exchange,
                "action": "KOOP" if diff > 0 else "VERKOOP",
                "quantity": qty,
                "price_eur": round(price, 2),
                "value_eur": round(qty * price, 2),
                "current_weight": round(cur / total, 4) if total else 0,
                "target_weight": round(target_weights.get(t, 0.0), 4),
            }
        )
    # Eerst verkopen (vrijmaken van cash), dan kopen
    orders.sort(key=lambda o: (o["action"] != "VERKOOP", -o["value_eur"]))
    sells = sum(o["value_eur"] for o in orders if o["action"] == "VERKOOP")
    buys = sum(o["value_eur"] for o in orders if o["action"] == "KOOP")
    return {
        "total_value": round(total, 2),
        "orders": orders,
        "sell_total": round(sells, 2),
        "buy_total": round(buys, 2),
        "cash_after": round(cash + extra_cash + sells - buys, 2),
        "min_trade_eur": min_trade_eur,
    }
