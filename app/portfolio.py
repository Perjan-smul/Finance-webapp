"""Portefeuilleconstructie op basis van risicoprofiel, trends, marktrisico en (optioneel) AI-sentiment.

Stappen:
1. Strategische mix per beleggingscategorie uit het profiel (defensief <-> offensief, horizon).
2. Tactische bijsturing op basis van marktstress (trend, volatiliteit, drawdown, nieuws).
3. Productselectie en -weging met mean-variance-optimalisatie binnen de categoriegrenzen.
4. Vertaling naar concrete aantallen stukken voor (handmatige) orders bij DEGIRO.
"""

from __future__ import annotations

from typing import Literal

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.optimize import minimize

from . import analytics, config, costs, fundamentals, valuation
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
    max_fixed_cost_pct: float = Field(
        1.0, gt=0, le=10, description="Vaste orderkosten mogen maximaal dit % van een positie/transactie zijn"
    )
    excluded_sectors: list[str] = Field(default_factory=list)
    excluded_tickers: list[str] = Field(default_factory=list)
    amount: float = Field(10_000, ge=0)
    use_ai_sentiment: bool = True
    use_valuation: bool = Field(True, description="Verwacht rendement bijstellen op basis van de CAPE-ratio")
    account_type: Literal["standaard", "pensioen"] = Field(
        "standaard", description="DEGIRO-rekening: standaard (Basic/Active/Trader) of pensioen (vaste kosten verschillen)"
    )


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
    # + waardering (CAPE) + kosten
    mom_weight = 0.15 + 0.45 * s
    cape = valuation.cape_summary() if profile.use_valuation else None
    stock_capes = fundamentals.stock_capes(prices) if profile.use_valuation and profile.allow_single_stocks else {}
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
        # Kosten: lopende kosten (TER) + kopen/verkopen (valuta, spread) uitgesmeerd over de horizon
        cost_drag = -(costs.ter(inst) + costs.amortized_trading_cost(inst, profile.horizon_years))
        # Waardering: een hoge CAPE betekent lagere verwachte langetermijnrendementen
        # (markt-CAPE voor de regio + bij losse aandelen een lichte correctie op de eigen CAPE)
        market_val, stock_val = valuation.instrument_adjustment(inst, prior, profile.horizon_years, cape, stock_capes)
        val_adj = market_val + stock_val
        mu[k] = prior + mom_weight * mom * 0.15 + trend_adj + 0.03 * senti + stock_haircut + style_tilt + cost_drag + val_adj
        why[inst.ticker] = {
            "prior": prior,
            "momentum_bijdrage": mom_weight * mom * 0.15,
            "trend_bijdrage": trend_adj,
            "sentiment_bijdrage": 0.03 * senti,
            "losse_aandelen_correctie": stock_haircut,
            "stijl_bijdrage": style_tilt,
            "kosten_bijdrage": cost_drag,
            "waardering_bijdrage": val_adj,
            "waardering_aandeel_bijdrage": stock_val,
            "cape_aandeel": (stock_capes.get(inst.ticker) or {}).get("cape"),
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
    # Per product: de positie moet groot genoeg zijn dat de vaste orderkosten niet meer dan
    # max_fixed_cost_pct van de positie bedragen (bv. € 3 kosten -> minimaal € 300 bij 1%).
    min_w = np.array([
        max(min_weight, costs.fixed_fee(inst) / (profile.max_fixed_cost_pct / 100) / profile.amount)
        if profile.amount > 0 else min_weight
        for inst in cands
    ])

    # Producten die nooit hun minimale positiegrootte halen, doen niet mee.
    for k in range(n):
        if base_bounds[k][1] < min_w[k] or (k in stock_idx and stocks_total < min_w[k]):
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
        small = sorted((k for k in range(n) if 1e-6 < w[k] < min_w[k]), key=lambda k: w[k] / min_w[k])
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
    """Vertaal gewichten naar hele stukken (DEGIRO werkt niet met fracties), inclusief kosten.

    Per positie worden eerst de orderkosten van het doelbedrag gereserveerd, daarna wordt naar
    beneden afgerond. Het restbedrag gaat naar de posities die het verst onder hun doel zitten,
    zolang een extra stuk (plus kosten) past. Er worden daarbij geen nieuwe posities geopend.
    """
    universe = load_universe()
    insts = {t: universe.get(t) for t in weights}
    px = {t: float(prices[t].iloc[-1]) for t in weights}

    def cash_cost(t: str, q: int) -> float:
        return costs.order_cost(insts[t], q * px[t])["cash"] if q > 0 else 0.0

    def floor_qty(scale: float) -> dict[str, int]:
        out = {}
        for t, w in weights.items():
            target = amount * w * scale
            net = (target - costs.fixed_fee(insts[t], target)) / (1 + costs.proportional_fee_pct(insts[t]))
            out[t] = max(0, math.floor(net / px[t])) if px[t] > 0 else 0
        return out

    def spent_for(q: dict[str, int]) -> float:
        return sum(q[t] * px[t] + cash_cost(t, q[t]) for t in weights)

    # Door naar beneden af te ronden blijft er geld over (vooral bij dure stukken). Schaal de
    # doelbedragen daarom op tot het budget (inclusief kosten) zo goed mogelijk benut wordt.
    lo, hi = 1.0, 1.5
    for _ in range(30):
        mid = (lo + hi) / 2
        if spent_for(floor_qty(mid)) <= amount:
            lo = mid
        else:
            hi = mid
    qty = floor_qty(lo)

    def spent() -> float:
        return spent_for(qty)

    cash = amount - spent()
    while True:
        fits = [t for t in weights if qty[t] > 0 and px[t] * (1 + costs.proportional_fee_pct(insts[t])) <= cash]
        if not fits:
            break
        t = max(fits, key=lambda t: amount * weights[t] - qty[t] * px[t])
        if amount * weights[t] - qty[t] * px[t] < px[t] * 0.5:
            break  # nog een stuk zou de positie te ver boven het doel brengen
        qty[t] += 1
        cash = amount - spent()

    orders = []
    for t, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        inst = insts[t]
        target_value = amount * w
        value = qty[t] * px[t]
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
                "value_eur": round(value, 2),
                "target_value_eur": round(target_value, 2),
                "costs": costs.order_cost(inst, value),
                "note": "Bedrag te klein voor 1 stuk" if qty[t] == 0 and target_value > 0 else "",
            }
        )
    invested = sum(o["value_eur"] for o in orders)
    fees_cash = sum(o["costs"]["cash"] for o in orders)
    return {
        "orders": orders,
        "invested": round(invested, 2),
        "fees": round(fees_cash, 2),
        "spread_costs": round(sum(o["costs"]["spread"] for o in orders), 2),
        "cash_left": round(amount - invested - fees_cash, 2),
    }


def build_portfolio(
    prices: pd.DataFrame,
    profile: Profile,
    regime: dict,
    sentiment: dict[str, float] | None = None,
    current_weights: dict[str, float] | None = None,
    turnover_penalty: float = 0.08,
) -> dict:
    universe = load_universe()
    trends = analytics.all_trends(prices)
    s = effective_risk(profile)
    mix = strategic_mix(s)
    tactical, moved = tactical_mix(mix, regime["stress"], profile.market_risk_sensitivity / 100)
    weights, mu, why = optimize_weights(prices, profile, tactical, trends, sentiment, current_weights, turnover_penalty)

    tickers = list(weights)
    w = np.array([weights[t] for t in tickers])
    cov = _covariance(prices[tickers].pct_change().dropna().iloc[-2 * config.TRADING_DAYS :]) if tickers else np.zeros((0, 0))
    # mu bevat al een kostencorrectie per product; voor de rapportage rekenen we bruto en netto apart
    gross_ret = float(sum(weights[t] * (mu[t] - why[t]["kosten_bijdrage"]) for t in tickers))
    exp_vol = float(math.sqrt(w @ cov @ w)) if tickers else 0.0
    orders = build_orders(weights, prices, profile.amount)
    cost_info = costs.portfolio_costs(weights, profile.amount, profile.horizon_years, orders["orders"], profile.account_type)
    exp_ret = gross_ret - cost_info["annual_drag"]
    h = cost_info["horizon_years"]
    cost_info["horizon_cost_eur"] = round(profile.amount * ((1 + gross_ret) ** h - (1 + exp_ret) ** h), 2)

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
        "costs": cost_info,
        "expected": {
            "return": exp_ret,
            "return_gross": gross_ret,
            "volatility": exp_vol,
            "sharpe": (exp_ret - config.RISK_FREE_RATE) / exp_vol if exp_vol > 0 else None,
            # Grove 95%-ondergrens voor 1 jaar (normale benadering)
            "bad_year_95": exp_ret - 1.645 * exp_vol,
        },
        "historical": analytics.portfolio_risk(
            prices, weights, universe.benchmark,
            annual_cost=cost_info["ter_weighted"], initial_cost=cost_info["entry"]["pct"],
        ),
        "stress_tests": analytics.stress_tests(prices, weights),
        "orders": orders,
        "used_ai_sentiment": bool(sentiment),
        "valuation": {k: v for k, v in (valuation.cape_summary() or {}).items() if k != "history"} if profile.use_valuation else None,
    }


def rebalance(
    prices: pd.DataFrame,
    target_weights: dict[str, float],
    holdings: dict[str, float],
    cash: float,
    extra_cash: float = 0.0,
    min_trade_eur: float = 150.0,
    max_fixed_cost_pct: float = 1.0,
    account_type: str = "standaard",
) -> dict:
    """Bereken koop-/verkooporders om van de huidige naar de doelportefeuille te gaan.

    Transacties waarbij de vaste kosten meer dan max_fixed_cost_pct van het orderbedrag zijn,
    worden overgeslagen: die kosten meer dan ze opleveren. Bij een pensioenrekening tellen
    vaste kosten binnen het maandelijkse minimum (0,0166% van de waarde) niet mee.
    """
    universe = load_universe()
    current_values = {t: q * float(prices[t].iloc[-1]) for t, q in holdings.items() if t in prices.columns}
    total = sum(current_values.values()) + cash + extra_cash
    # Pensioenrekening: je betaalt elke maand sowieso een minimum aan transactiekosten. Orders
    # binnen dat budget kosten dus niets extra en worden niet als 'te duur' overgeslagen.
    free_budget = costs.monthly_min_activity(total, account_type)
    candidates = []
    for t in set(target_weights) | set(current_values):
        cur = current_values.get(t, 0.0)
        tgt = total * target_weights.get(t, 0.0)
        candidates.append((t, cur, tgt, tgt - cur))
    candidates.sort(key=lambda c: -abs(c[3]))  # grootste aanpassingen eerst het gratis budget
    orders = []
    for t, cur, tgt, diff in candidates:
        inst = universe.get(t)
        price = float(prices[t].iloc[-1])
        fee = costs.fixed_fee(inst, abs(diff))
        marginal_fee = max(0.0, fee - free_budget)
        min_trade = max(min_trade_eur, marginal_fee / (max_fixed_cost_pct / 100))
        selling_all = diff < 0 and tgt == 0
        if abs(diff) < min_trade and not (selling_all and cur > 0):
            continue
        if diff > 0:  # bij kopen gaan de kosten van het beschikbare bedrag af
            qty = math.floor((diff - fee) / (price * (1 + costs.proportional_fee_pct(inst))))
        else:
            # verkopen: afronden naar het dichtstbijzijnde hele stuk (bij dure stukken anders vaak 0)
            qty = min(int(round(abs(diff) / price)), int(holdings.get(t, 0)))
        if selling_all:
            qty = int(round(holdings[t]))  # volledige positie verkopen
        if qty <= 0:
            continue
        free_budget = max(0.0, free_budget - fee)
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
                "costs": costs.order_cost(inst, qty * price),
                "current_weight": round(cur / total, 4) if total else 0,
                "target_weight": round(target_weights.get(t, 0.0), 4),
            }
        )
    # Aankopen moeten passen binnen cash + opbrengst verkopen (na kosten). Zo niet: de aankopen
    # met de grootste overschrijding stuk voor stuk verkleinen.
    def fits() -> float:
        sells_net = sum(o["value_eur"] - o["costs"]["cash"] for o in orders if o["action"] == "VERKOOP")
        buys_gross = sum(o["value_eur"] + o["costs"]["cash"] for o in orders if o["action"] == "KOOP")
        return cash + extra_cash + sells_net - buys_gross

    while fits() < 0:
        buys_list = [o for o in orders if o["action"] == "KOOP" and o["quantity"] > 0]
        if not buys_list:
            break
        # verklein de koop die (relatief) het verst boven zijn doel uitkomt
        o = max(buys_list, key=lambda o: (current_values.get(o["ticker"], 0) + o["value_eur"]) / max(total * o["target_weight"], 1))
        o["quantity"] -= 1
        o["value_eur"] = round(o["quantity"] * o["price_eur"], 2)
        o["costs"] = costs.order_cost(universe.get(o["ticker"]), o["value_eur"])
    orders = [o for o in orders if o["quantity"] > 0]

    # Eerst verkopen (vrijmaken van cash), dan kopen
    orders.sort(key=lambda o: (o["action"] != "VERKOOP", -o["value_eur"]))
    sells = sum(o["value_eur"] for o in orders if o["action"] == "VERKOOP")
    buys = sum(o["value_eur"] for o in orders if o["action"] == "KOOP")
    fees = sum(o["costs"]["cash"] for o in orders)
    spread = sum(o["costs"]["spread"] for o in orders)
    monthly_min = costs.monthly_min_activity(total, account_type)
    fixed_fees = sum(o["costs"]["fixed"] for o in orders)
    return {
        "account_type": account_type,
        "min_activity_month": round(monthly_min, 2),
        "min_activity_used": round(min(fixed_fees, monthly_min), 2),
        "total_value": round(total, 2),
        "orders": orders,
        "sell_total": round(sells, 2),
        "buy_total": round(buys, 2),
        "fees": round(fees, 2),
        "spread_costs": round(spread, 2),
        "costs_pct": (fees + spread) / total if total else 0.0,
        "cash_after": round(cash + extra_cash + sells - buys - fees, 2),
        "min_trade_eur": min_trade_eur,
    }
