"""Crashrisico-thermometer en defensief advies.

Geen enkele indicator voorspelt een crash betrouwbaar. Daarom combineert de app een aantal
bekende waarschuwingssignalen (trend, volatiliteit, VIX, marktbreedte, correlaties,
kredietspreads, rentecurve, nieuws) tot één score van 0 tot 100, en vertaalt die naar een
concreet, kostenbewust voorstel om de portefeuille defensiever te maken.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import analytics, config, costs, fundamentals, valuation
from .portfolio import Profile, build_portfolio, rebalance
from .universe import load_universe

TD = config.TRADING_DAYS

LEVELS = [  # (bovengrens score, label, kleur)
    (0.30, "Laag", "groen"),
    (0.50, "Verhoogd", "oranje"),
    (0.65, "Hoog", "rood"),
    (1.01, "Zeer hoog", "rood"),
]

# Hoeveel defensiever per niveau: punten minder risicobereidheid, factor op max. los aandeel
LEVEL_ACTIONS = {
    "Laag": {"appetite_cut": 0, "stock_factor": 1.0},
    "Verhoogd": {"appetite_cut": 10, "stock_factor": 0.75},
    "Hoog": {"appetite_cut": 20, "stock_factor": 0.5},
    "Zeer hoog": {"appetite_cut": 30, "stock_factor": 0.35},
}


def _clip(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _status(score: float) -> str:
    return "groen" if score < 0.33 else "oranje" if score < 0.66 else "rood"


def level_for(score: float) -> tuple[str, str]:
    for limit, label, color in LEVELS:
        if score < limit:
            return label, color
    return LEVELS[-1][1], LEVELS[-1][2]


def assess(
    prices: pd.DataFrame,
    macro: pd.DataFrame | None = None,
    news_risk: float | None = None,
    cape: dict | None = None,
) -> dict:
    """Bereken de crashrisico-score met per indicator een uitleg.

    Het resultaat is ook bruikbaar als 'regime' voor de portefeuilleconstructie (veld 'stress').
    """
    universe = load_universe()
    bench = universe.benchmark
    s = prices[bench].dropna()
    daily = s.pct_change().dropna()
    ind: list[dict] = []

    def add(key, name, score, weight, value, explanation):
        ind.append({"key": key, "name": name, "score": round(_clip(score), 3), "weight": weight,
                    "value": value, "status": _status(_clip(score)), "explanation": explanation})

    # 1. Trend t.o.v. 200-daags gemiddelde
    sma200 = s.rolling(200).mean().iloc[-1]
    sma50 = s.rolling(50).mean().iloc[-1]
    dist = float(s.iloc[-1] / sma200 - 1)
    add("trend", "Trend wereldindex", 0.5 - dist / 0.10, 0.14, f"{dist:+.1%} t.o.v. 200d-gem.",
        "Onder het 200-daags gemiddelde zitten markten vaker in een dalende fase met grotere uitschieters.")

    # 2. Death cross
    gap = float(sma50 / sma200 - 1)
    add("death_cross", "50d vs 200d gemiddelde", 0.5 - gap / 0.04, 0.05, f"{gap:+.1%}",
        "Zakt het 50-daags gemiddelde onder het 200-daagse (death cross), dan is de middellange trend gekeerd.")

    # 3. Gerealiseerde volatiliteit (percentiel)
    rv = daily.rolling(21).std().dropna() * math.sqrt(TD)
    pctl = float((rv <= rv.iloc[-1]).mean())
    add("volatility", "Beweeglijkheid (1 mnd)", pctl, 0.10, f"{rv.iloc[-1]:.0%} p/j (percentiel {pctl:.0%})",
        "Volatiliteit komt in clusters: na onrustige weken volgen vaker grote dagbewegingen.")

    # 4. Daling vanaf de top
    dd = float(s.iloc[-1] / s.iloc[-TD:].max() - 1)
    add("drawdown", "Daling vanaf de top", abs(dd) / 0.20, 0.08, f"{dd:.1%}",
        "Hoe verder de markt al onder de top staat, hoe kwetsbaarder het sentiment.")

    # 5. Kortetermijnmomentum
    r1m = float(s.iloc[-1] / s.iloc[-22] - 1)
    add("momentum", "Rendement afgelopen maand", -r1m / 0.10, 0.07, f"{r1m:+.1%}",
        "Een scherpe daling in korte tijd gaat vaak samen met gedwongen verkopen.")

    # 6. Marktbreedte: aandeel aandelenproducten onder hun 200d-gemiddelde
    eq = [i.ticker for i in universe.instruments if i.asset_class == "equity" and i.ticker in prices.columns]
    below = [t for t in eq if prices[t].iloc[-1] < prices[t].rolling(200).mean().iloc[-1]]
    breadth = len(below) / len(eq) if eq else 0.0
    add("breadth", "Marktbreedte", (breadth - 0.2) / 0.6, 0.10, f"{breadth:.0%} onder 200d-gem.",
        "Als steeds minder aandelen meedoen met de stijging, rust de markt op een smalle basis.")

    # 7. Correlatie-piek: in crises gaan aandelen samen omlaag
    rets = prices[eq].pct_change().dropna()
    if len(eq) > 2 and len(rets) > TD:
        def avg_corr(r):
            c = r.corr().values
            return float(c[np.triu_indices_from(c, 1)].mean())
        c_now, c_year = avg_corr(rets.iloc[-21:]), avg_corr(rets.iloc[-TD:])
        add("correlation", "Samenhang tussen aandelen", (c_now - c_year) / 0.25 + 0.2, 0.08,
            f"{c_now:.2f} nu vs {c_year:.2f} gem.",
            "Stijgende correlaties betekenen dat spreiding binnen aandelen minder beschermt; typisch voor stressfases.")

    macro = macro if macro is not None else pd.DataFrame()

    # 8. VIX
    if "vix" in macro and macro["vix"].notna().any():
        vix = float(macro["vix"].dropna().iloc[-1])
        add("vix", "VIX (angstindex)", (vix - 15) / 20, 0.14, f"{vix:.1f}",
            "De VIX meet de verwachte beweeglijkheid van de S&P 500. Boven 25 is er duidelijk onrust, boven 35 paniek.")

    # 9. Kredietrisico: high-yield vs staatsobligaties
    if {"hy", "ust"} <= set(macro.columns) and macro[["hy", "ust"]].dropna().shape[0] > 200:
        ratio = (macro["hy"] / macro["ust"]).dropna()
        cdist = float(ratio.iloc[-1] / ratio.rolling(200).mean().iloc[-1] - 1)
        add("credit", "Kredietmarkt (high yield vs staat)", 0.4 - cdist / 0.05, 0.12, f"{cdist:+.1%} t.o.v. 200d-gem.",
            "Als beleggers risicovolle bedrijfsobligaties verkopen ten gunste van staatsobligaties, gaat de aandelenmarkt vaak volgen.")

    # 10. Rentecurve
    if {"us10y", "us3m"} <= set(macro.columns) and macro[["us10y", "us3m"]].dropna().shape[0] > 0:
        spread = float(macro["us10y"].dropna().iloc[-1] - macro["us3m"].dropna().iloc[-1])
        curve_score = 0.5 + min(0.5, -spread / 2) if spread < 0 else 0.3 * max(0.0, 1 - spread)
        add("curve", "Rentecurve VS (10j − 3m)", curve_score, 0.05, f"{spread:+.2f}%-punt",
            "Een omgekeerde rentecurve (korte rente hoger dan lange) ging vaak vooraf aan recessies, met 6-24 maanden vertraging.")

    # 11. Waardering (CAPE): traag signaal, daarom een bescheiden gewicht
    if cape:
        pct = cape["percentile_since_1950"]
        add("valuation", "Waardering S&P 500 (CAPE)", (pct - 0.5) / 0.45, 0.06,
            f"{cape['cape']:.1f} ({pct:.0%}-percentiel sinds 1950, mediaan {cape['median_since_1950']:.0f})",
            "Een hoge CAPE zegt weinig over wanneer een daling komt, maar wel dat rendementen over 10 jaar "
            "waarschijnlijk lager zijn en dat dalingen dieper kunnen uitvallen.")

    # 12. Nieuws (AI)
    if news_risk is not None:
        add("news", "Nieuwsrisico (AI)", news_risk, 0.10, f"{news_risk:.0%}",
            "Claude's inschatting van het risico uit het actuele financiële nieuws.")

    total_w = sum(i["weight"] for i in ind)
    score = round(sum(i["score"] * i["weight"] for i in ind) / total_w, 2)  # label en getoond getal consistent
    label, color = level_for(score)
    red = sorted([i for i in ind if i["status"] == "rood"], key=lambda i: -i["score"] * i["weight"])

    return {
        # velden die ook als 'regime' gebruikt worden
        "stress": round(score, 3),
        "valuation": {k: v for k, v in cape.items() if k != "history"} if cape else None,
        "label": label,
        "color": color,
        "components": {i["name"]: i["score"] for i in ind},
        "benchmark": bench,
        "benchmark_volatility": float(rv.iloc[-1]),
        "benchmark_drawdown": dd,
        "benchmark_below_sma200": bool(dist < 0),
        # extra details
        "score": round(score * 100),
        "indicators": ind,
        "warnings": [i["name"] for i in red],
        "as_of": prices.index[-1].strftime("%Y-%m-%d"),
    }


# ------------------------------------------------------------------ advies


def _weights_from_holdings(prices: pd.DataFrame, holdings: dict[str, float], cash: float) -> tuple[dict[str, float], float]:
    values = {t: q * float(prices[t].iloc[-1]) for t, q in holdings.items() if t in prices.columns}
    total = sum(values.values()) + cash
    if total <= 0:
        return {}, 0.0
    w = {t: v / total for t, v in values.items()}
    # cash op de rekening telt als geldmarkt
    if cash > 0:
        w["__CASH__"] = cash / total
    return w, total


def _summary(prices: pd.DataFrame, weights: dict[str, float], amount: float, profile: Profile) -> dict:
    universe = load_universe()
    real = {t: w for t, w in weights.items() if t in prices.columns}
    mix: dict[str, float] = {}
    for t, w in weights.items():
        cls = "cash" if t == "__CASH__" else universe.get(t).asset_class
        mix[cls] = mix.get(cls, 0.0) + w
    hist = analytics.portfolio_risk(prices, real, universe.benchmark) if real else {}
    crash = next(s for s in analytics.stress_tests(prices, real) if s["scenario"].startswith("Aandelencrash")) if real else {"impact": 0.0}
    correction = next(s for s in analytics.stress_tests(prices, real) if s["scenario"].startswith("Correctie")) if real else {"impact": 0.0}
    single = sum(w for t, w in real.items() if universe.get(t).type == "Aandeel")
    return {
        "mix": {k: round(v, 4) for k, v in mix.items()},
        "equity": round(mix.get("equity", 0.0), 4),
        "single_stocks": round(single, 4),
        "volatility": hist.get("volatility"),
        "beta": hist.get("beta"),
        "max_drawdown": hist.get("max_drawdown"),
        "crash_impact": crash["impact"],
        "crash_impact_eur": round(crash["impact"] * amount, 2),
        "correction_impact": correction["impact"],
        "correction_impact_eur": round(correction["impact"] * amount, 2),
    }


def _stop_loss_suggestions(prices: pd.DataFrame, weights: dict[str, float]) -> list[dict]:
    """Indicatieve stop-loss-niveaus voor losse aandelen: ~2x de maandbeweeglijkheid onder de koers."""
    universe = load_universe()
    out = []
    for t, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        inst = universe.get(t) if t in prices.columns else None
        if not inst or inst.type != "Aandeel" or w <= 0:
            continue
        s = prices[t].dropna()
        vol_month = float(s.pct_change().iloc[-63:].std() * math.sqrt(21))
        dist = min(0.30, max(0.08, 2 * vol_month))
        out.append({"ticker": t, "name": inst.name, "price_eur": round(float(s.iloc[-1]), 2),
                    "stop_pct": round(dist, 3), "stop_price_eur": round(float(s.iloc[-1]) * (1 - dist), 2)})
    return out


def advice(
    prices: pd.DataFrame,
    risk: dict,
    profile: Profile,
    holdings: dict[str, float] | None = None,
    cash: float = 0.0,
    sentiment: dict[str, float] | None = None,
) -> dict:
    """Maak een defensief advies op basis van het crashrisico.

    Uitgangspunt is de huidige DEGIRO-portefeuille (als die is ingelezen) of anders het
    normale portefeuillevoorstel bij dit profiel.
    """
    level = risk["label"]
    act = LEVEL_ACTIONS[level]

    # Huidige situatie
    if holdings:
        current, total = _weights_from_holdings(prices, holdings, cash)
        basis = "DEGIRO-portefeuille"
    else:
        total = profile.amount
        neutral_regime = {**risk, "stress": 0.0}  # normaal voorstel, zonder tactische crashcorrectie
        base = build_portfolio(prices, profile, neutral_regime, sentiment)
        current = {p["ticker"]: p["weight"] for p in base["positions"]}
        basis = "normaal voorstel bij je profiel"

    # Defensief doel: lagere risicobereidheid, kleinere losse aandelen en tactische verschuiving
    # op basis van de crashscore. Bestaande posities worden zoveel mogelijk aangehouden, en er
    # komen geen nieuwe losse aandelen bij (die maken de portefeuille niet defensiever).
    universe = load_universe()
    new_stocks = [i.ticker for i in universe.instruments if i.type == "Aandeel" and i.ticker not in current]
    def_profile = profile.model_copy(update={
        "excluded_tickers": list(set(profile.excluded_tickers) | (set(new_stocks) if level != "Laag" else set())),
        "risk_appetite": max(0, profile.risk_appetite - act["appetite_cut"]),
        "max_single_stock": max(0.01, profile.max_single_stock * act["stock_factor"]),
        "max_single_stocks_total": None if level == "Laag" else 0.10 * act["stock_factor"] + 0.25 * act["stock_factor"] * profile.risk_appetite / 100,
        "market_risk_sensitivity": max(profile.market_risk_sensitivity, 50 if level != "Laag" else 0),
        "amount": total,
        # Bestaande brede ETF's niet ruilen voor vergelijkbare ETF's alleen vanwege de positielimiet
        "max_position": max(
            [profile.max_position]
            + [w for t, w in current.items() if t in prices.columns and universe.get(t).type != "Aandeel"]
        ),
    })
    cur_for_opt = {t: w for t, w in current.items() if t in prices.columns}
    # Sterkere omzetboete: alleen aanpassen wat voor de bescherming nodig is (minder orders en kosten)
    defensive = build_portfolio(prices, def_profile, risk, sentiment, current_weights=cur_for_opt or None, turnover_penalty=0.5)
    target = {p["ticker"]: p["weight"] for p in defensive["positions"]}

    before = _summary(prices, current, total, profile)
    after = _summary(prices, target, total, profile)

    # Orders
    if holdings:
        reb = rebalance(prices, target, {t: q for t, q in holdings.items() if t in prices.columns}, cash,
                        min_trade_eur=150, max_fixed_cost_pct=profile.max_fixed_cost_pct, account_type=profile.account_type)
        orders, fees, spread = reb["orders"], reb["fees"], reb["spread_costs"]
    else:
        orders, fees, spread = _diff_orders(prices, current, target, total, profile.max_fixed_cost_pct, profile.account_type)

    exp_before = _expected_return(prices, current, profile)
    exp_after = _expected_return(prices, target, profile)

    measures = _measures(risk, before, after, orders, prices, target, profile, total)

    return {
        "level": level,
        "score": risk["score"],
        "basis": basis,
        "total_value": round(total, 2),
        "before": before,
        "after": after,
        "target_positions": defensive["positions"],
        "orders": orders,
        "costs": {"fees": round(fees, 2), "spread": round(spread, 2), "total": round(fees + spread, 2)},
        # positief = minder verlies in het crashscenario
        "protection_eur": round(after["crash_impact_eur"] - before["crash_impact_eur"], 2),
        "expected_return_before": exp_before,
        "expected_return_after": exp_after,
        "return_giveup_eur_per_year": round((exp_before - exp_after) * total, 2) if exp_before is not None else None,
        "stop_losses": _stop_loss_suggestions(prices, target),
        "measures": measures,
        "reentry_rules": [
            "De wereldindex sluit weer boven zijn 200-daags gemiddelde.",
            "De VIX zakt onder de 20 en de crashscore komt onder de 30.",
            "Bouw dan in 2 à 3 stappen (bijv. maandelijks) terug op naar je normale profiel, zodat je niet alles op één moment doet.",
        ],
    }


def _expected_return(prices: pd.DataFrame, weights: dict[str, float], profile: Profile) -> float | None:
    """Verwacht langetermijnrendement op basis van de categorie-aannames en CAPE, na TER.

    Bewust zonder momentum/sentiment, zodat 'voor' en 'na' eerlijk vergelijkbaar zijn.
    """
    from .portfolio import PRIOR_RETURN

    universe = load_universe()
    cape = valuation.cape_summary() if profile.use_valuation else None
    stock_capes = fundamentals.stock_capes(prices) if profile.use_valuation else {}
    total = 0.0
    for t, w in weights.items():
        if t == "__CASH__":
            total += w * 0.0  # cash op de rekening levert bij DEGIRO doorgaans weinig op
            continue
        inst = universe.get(t)
        prior = PRIOR_RETURN[inst.asset_class]
        val = sum(valuation.instrument_adjustment(inst, prior, profile.horizon_years, cape, stock_capes))
        total += w * (prior + val - costs.ter(inst))
    return total


def _diff_orders(prices, current, target, total, max_fixed_cost_pct, account_type="standaard"):
    universe = load_universe()
    orders, fees, spread = [], 0.0, 0.0
    free_budget = costs.monthly_min_activity(total, account_type)  # pensioenrekening: al betaald
    diffs = {t: (target.get(t, 0.0) - current.get(t, 0.0)) * total for t in set(current) | set(target) if t in prices.columns}
    for t in sorted(diffs, key=lambda k: -abs(diffs[k])):
        inst = universe.get(t)
        diff = diffs[t]
        fee = costs.fixed_fee(inst, abs(diff))
        if abs(diff) < max(150, max(0.0, fee - free_budget) / (max_fixed_cost_pct / 100)):
            continue
        price = float(prices[t].iloc[-1])
        qty = math.floor(abs(diff) / price)
        if qty == 0:
            continue
        c = costs.order_cost(inst, qty * price)
        free_budget = max(0.0, free_budget - fee)
        fees += c["cash"]
        spread += c["spread"]
        orders.append({"ticker": t, "isin": inst.isin, "name": inst.name, "exchange": inst.exchange,
                       "action": "KOOP" if diff > 0 else "VERKOOP", "quantity": qty,
                       "price_eur": round(price, 2), "value_eur": round(qty * price, 2), "costs": c,
                       "current_weight": round(current.get(t, 0.0), 4), "target_weight": round(target.get(t, 0.0), 4)})
    orders.sort(key=lambda o: (o["action"] != "VERKOOP", -o["value_eur"]))
    return orders, fees, spread


def _measures(risk, before, after, orders, prices, target, profile, total) -> list[str]:
    level = risk["label"]
    ind = {i["key"]: i for i in risk["indicators"]}
    m: list[str] = []

    if level == "Laag":
        m.append("Het crashrisico is laag: er is geen reden om nu defensiever te worden. Houd je aan je normale profiel en herbalanceer periodiek.")
        m.append("Gebruik rustige periodes om je plan vast te leggen: bij welke crashscore ga je defensiever, en hoeveel?")
    else:
        m.append(
            f"Verlaag aandelen van {before['equity']:.0%} naar {after['equity']:.0%} van je vermogen; "
            f"het vrijgekomen geld gaat naar kortlopende obligaties, geldmarkt en goud."
        )
        if before["single_stocks"] > after["single_stocks"] + 0.01:
            m.append(
                f"Bouw losse aandelen af van {before['single_stocks']:.0%} naar {after['single_stocks']:.0%}. "
                "Losse aandelen dalen in een crash doorgaans harder dan brede ETF's."
            )
        sells = [o for o in orders if o["action"] == "VERKOOP"]
        if sells:
            names = ", ".join(o["name"] for o in sells[:4])
            m.append(f"Verkoop eerst (gedeeltelijk): {names}. Koop daarna de defensieve posities uit de orderlijst.")
        if level == "Verhoogd":
            m.append("Geen haast: voer de helft van de aanpassing nu uit en de rest pas als de crashscore verder oploopt.")
        else:
            m.append("Voer de aanpassing binnen enkele dagen uit, in 1 à 2 stappen. Wacht niet op een 'beter moment' als de signalen al rood zijn.")

    if "vix" in ind and ind["vix"]["score"] > 0.5:
        m.append("De beweeglijkheid is hoog: gebruik limietorders in plaats van marktorders. Spreads zijn in onrustige markten groter.")
    if abs(risk["benchmark_drawdown"]) > 0.15:
        m.append(
            f"Let op: de markt staat al {abs(risk['benchmark_drawdown']):.0%} onder de top. Wie nu alles verkoopt, zet verliezen vast. "
            f"Met een horizon van {profile.horizon_years} jaar kan aanhouden en herbalanceren verstandiger zijn dan uitstappen."
        )
    if profile.horizon_years >= 10 and level in ("Verhoogd", "Hoog"):
        m.append("Met een lange horizon hoef je niet volledig uit aandelen: een crash herstelt historisch vaak binnen enkele jaren, en markttiming mislukt regelmatig.")
    stop = _stop_loss_suggestions(prices, target)
    if stop and level != "Laag":
        m.append("Overweeg stop-loss-orders op de resterende losse aandelen (zie tabel). Let op: bij een koerssprong (gap) kan de verkoop onder het stop-niveau plaatsvinden.")
    m.append("Houd voldoende cash aan voor de komende 1-2 jaar aan geplande uitgaven, zodat je nooit gedwongen bent te verkopen na een daling.")
    return m
