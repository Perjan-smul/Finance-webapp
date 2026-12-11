"""Kostenmodel: transactiekosten, valutakosten, spread en lopende fondskosten (TER).

- Vaste orderkosten per beurs (bv. € 3 per order op Euronext Amsterdam), lager voor kernselectie-ETF's.
- Valutakosten (AutoFX) bij producten in een andere valuta dan EUR, over de orderwaarde.
- Spread: het verschil tussen bied- en laatkoers. Geen factuurpost, maar je betaalt het wel
  (impliciete kosten); we rekenen de halve spread per transactie.
- TER: jaarlijkse fondskosten, die direct van het rendement afgaan.

Alle tarieven staan in app/data/fees.json en zijn aan te passen.
"""

from __future__ import annotations

import json
from functools import lru_cache

from . import config
from .universe import Instrument, load_universe

FEES_FILE = config.BASE_DIR / "app" / "data" / "fees.json"


@lru_cache(maxsize=1)
def load_fees() -> dict:
    return json.loads(FEES_FILE.read_text(encoding="utf-8"))


def is_core_selection(inst: Instrument) -> bool:
    return inst.isin in set(load_fees()["core_selection"].get("isins", []))


def fixed_fee(inst: Instrument, value_eur: float | None = None) -> float:
    """Vaste kosten van één order in dit product."""
    fees = load_fees()
    core = fees["core_selection"]
    if is_core_selection(inst) and (value_eur is None or value_eur >= core.get("min_order_eur", 0)):
        return float(core["fixed"])
    sched = fees["order_fees"].get(inst.exchange, fees["order_fees"]["default"])
    return float(sched["fixed"])


def proportional_fee_pct(inst: Instrument) -> float:
    """Procentuele kosten die je echt betaalt (commissie-% + valutakosten), als fractie."""
    fees = load_fees()
    if is_core_selection(inst):
        pct = fees["core_selection"].get("pct", 0.0)
    else:
        pct = fees["order_fees"].get(inst.exchange, fees["order_fees"]["default"]).get("pct", 0.0)
    if inst.currency != "EUR":
        pct += fees["fx_fee_pct"]
    return pct / 100


def half_spread_pct(inst: Instrument) -> float:
    spreads = load_fees()["spread_pct"]
    key = "cash" if inst.asset_class == "cash" else inst.type
    return spreads.get(key, spreads.get("ETF", 0.1)) / 100 / 2


def ter(inst: Instrument) -> float:
    """Lopende kosten per jaar als fractie (0 voor losse aandelen)."""
    return (inst.ter or 0.0) / 100


def order_cost(inst: Instrument, value_eur: float) -> dict:
    """Kosten van één transactie (koop of verkoop) met deze waarde."""
    if value_eur <= 0:
        return {"fixed": 0.0, "fx": 0.0, "spread": 0.0, "cash": 0.0, "total": 0.0}
    fixed = fixed_fee(inst, value_eur)
    fx = value_eur * proportional_fee_pct(inst)
    spread = value_eur * half_spread_pct(inst)
    return {
        "fixed": round(fixed, 2),
        "fx": round(fx, 2),
        "spread": round(spread, 2),
        "cash": round(fixed + fx, 2),  # wat er van je rekening afgaat
        "total": round(fixed + fx + spread, 2),
    }


def amortized_trading_cost(inst: Instrument, horizon_years: float) -> float:
    """Procentuele kosten van kopen én later verkopen, uitgesmeerd over de horizon (per jaar)."""
    roundtrip = 2 * (proportional_fee_pct(inst) + half_spread_pct(inst))
    return roundtrip / max(horizon_years, 1)


def portfolio_costs(weights: dict[str, float], amount: float, horizon_years: float, orders: list[dict] | None = None) -> dict:
    """Kostenoverzicht van een portefeuille en het effect op het verwachte rendement."""
    universe = load_universe()
    insts = {t: universe.get(t) for t in weights}

    ter_weighted = sum(w * ter(insts[t]) for t, w in weights.items())

    if orders is not None:
        entry = {
            "fixed": sum(o["costs"]["fixed"] for o in orders),
            "fx": sum(o["costs"]["fx"] for o in orders),
            "spread": sum(o["costs"]["spread"] for o in orders),
        }
    else:
        per = [order_cost(insts[t], amount * w) for t, w in weights.items()]
        entry = {k: sum(c[k] for c in per) for k in ("fixed", "fx", "spread")}
    entry_total = sum(entry.values())

    # Uitstappen aan het eind kost ongeveer hetzelfde als instappen
    exit_total = entry_total

    # Jaarlijks herbalanceren: aanname dat ~de helft van de posities één keer verhandeld wordt,
    # met een transactie van ~15% van de positie.
    rebal = 0.0
    for t, w in weights.items():
        trade = amount * w * 0.15
        if trade > 0:
            rebal += 0.5 * order_cost(insts[t], trade)["total"]

    h = max(horizon_years, 1)
    entry_pct = entry_total / amount if amount > 0 else 0.0
    exit_pct = exit_total / amount if amount > 0 else 0.0
    rebal_pct = rebal / amount if amount > 0 else 0.0
    annual_drag = ter_weighted + (entry_pct + exit_pct) / h + rebal_pct

    connectivity = load_fees().get("annual_connectivity_fee_per_exchange", 0.0) * len({insts[t].exchange for t in weights})
    if amount > 0:
        annual_drag += connectivity / amount

    return {
        "entry": {k: round(v, 2) for k, v in entry.items()} | {"total": round(entry_total, 2), "pct": entry_pct},
        "exit_estimate": round(exit_total, 2),
        "annual_rebalance_estimate": round(rebal, 2),
        "annual_connectivity": round(connectivity, 2),
        "ter_weighted": ter_weighted,
        "ter_eur_per_year": round(ter_weighted * amount, 2),
        "annual_drag": annual_drag,
        "horizon_years": h,
        "source": load_fees().get("source", ""),
    }
