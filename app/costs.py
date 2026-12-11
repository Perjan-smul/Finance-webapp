"""Kostenmodel: transactiekosten, valutakosten, spread, vaste rekeningkosten en lopende fondskosten (TER).

Tarieven uit het DEGIRO-tarievenoverzicht (app/data/fees.json):
- Orderkosten = commissie (per beurs/producttype; € 0 voor kernselectie-ETF's) + € 1 handlingskosten.
- Valutakosten (AutoFX, 0,25%) bij producten in een andere valuta dan EUR, over de orderwaarde.
- Spread: het verschil tussen bied- en laatkoers. Geen factuurpost, maar je betaalt het wel
  (impliciete kosten); we rekenen de halve spread per transactie.
- Aansluitingskosten per buitenlandse beurs (per jaar of per maand, afhankelijk van de rekening).
- Pensioenrekening: minimale activiteitskosten van 0,20% per jaar (0,0166% per maand); echte
  transactiekosten tellen daarvoor mee. Orders binnen dat maandbudget kosten dus niets extra.
- TER: jaarlijkse fondskosten, die direct van het rendement afgaan.
"""

from __future__ import annotations

import json
from functools import lru_cache

from . import config
from .universe import Instrument, load_universe

FEES_FILE = config.BASE_DIR / "app" / "data" / "fees.json"
ACCOUNT_TYPES = ("standaard", "pensioen")


@lru_cache(maxsize=1)
def load_fees() -> dict:
    return json.loads(FEES_FILE.read_text(encoding="utf-8"))


def account(account_type: str = "standaard") -> dict:
    accounts = load_fees()["accounts"]
    return accounts.get(account_type, accounts["standaard"])


def is_core_selection(inst: Instrument) -> bool:
    return inst.isin in set(load_fees()["core_selection"].get("isins", []))


def commission(inst: Instrument) -> float:
    fees = load_fees()
    if inst.type in ("ETF", "ETC", "ETN"):
        if is_core_selection(inst):
            return float(fees["core_selection"]["commission"])
        table = fees["commission"]["tracker"]
    else:
        table = fees["commission"].get(inst.type, fees["commission"]["Aandeel"])
    return float(table.get(inst.exchange, table["default"]))


def handling_fee(inst: Instrument) -> float:
    fees = load_fees()
    for rule in fees.get("handling_exempt", []):
        if rule.get("type") == inst.type and rule.get("exchange") == ("Tradegate" if is_core_selection(inst) else inst.exchange):
            return 0.0
    return float(fees["handling_fee"])


def fixed_fee(inst: Instrument, value_eur: float | None = None) -> float:
    """Vaste kosten van één order in dit product: commissie + handlingskosten."""
    return commission(inst) + handling_fee(inst)


def proportional_fee_pct(inst: Instrument) -> float:
    """Procentuele kosten die je echt betaalt (valutakosten), als fractie."""
    return load_fees()["fx_fee_pct"] / 100 if inst.currency != "EUR" else 0.0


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


def connectivity_per_year(exchanges: set[str], value_eur: float, account_type: str = "standaard") -> float:
    """Aansluitingskosten per jaar voor de beurzen waarop je posities hebt (Amsterdam/Brussel gratis)."""
    exempt = set(load_fees().get("connectivity_exempt_exchanges", []))
    n = len({e for e in exchanges if e not in exempt})
    if n == 0:
        return 0.0
    conf = account(account_type)["connectivity"]
    if "per_exchange_per_month" in conf:
        monthly = n * conf["per_exchange_per_month"]
        monthly = min(monthly, conf.get("max_per_month", monthly), value_eur * conf.get("max_pct_per_month", 100) / 100)
        return 12 * monthly
    per = min(conf["per_exchange_per_year"], value_eur * conf.get("max_pct_per_exchange", 100) / 100)
    return n * per


def monthly_min_activity(value_eur: float, account_type: str = "standaard") -> float:
    """Minimale transactiekosten per maand (pensioenrekening); 0 bij een gewone rekening."""
    return value_eur * account(account_type).get("min_activity_pct_per_year", 0.0) / 100 / 12


def min_activity_topup(value_eur: float, annual_transaction_fees: float, account_type: str = "standaard") -> float:
    """Wat je per jaar extra betaalt omdat je transactiekosten onder het minimum blijven."""
    minimum = value_eur * account(account_type).get("min_activity_pct_per_year", 0.0) / 100
    return max(0.0, minimum - annual_transaction_fees)


def portfolio_costs(
    weights: dict[str, float],
    amount: float,
    horizon_years: float,
    orders: list[dict] | None = None,
    account_type: str = "standaard",
) -> dict:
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
    rebal, rebal_fixed = 0.0, 0.0
    for t, w in weights.items():
        trade = amount * w * 0.15
        if trade > 0:
            c = order_cost(insts[t], trade)
            rebal += 0.5 * c["total"]
            rebal_fixed += 0.5 * c["fixed"]

    acc = account(account_type)
    connectivity = connectivity_per_year({insts[t].exchange for t in weights}, amount, account_type)
    # Pensioenrekening: minimaal 0,20% per jaar aan transactiekosten; herbalanceringsorders tellen mee
    topup = min_activity_topup(amount, rebal_fixed, account_type)

    h = max(horizon_years, 1)
    entry_pct = entry_total / amount if amount > 0 else 0.0
    exit_pct = exit_total / amount if amount > 0 else 0.0
    rebal_pct = rebal / amount if amount > 0 else 0.0
    fixed_pct = (connectivity + topup) / amount if amount > 0 else 0.0
    annual_drag = ter_weighted + (entry_pct + exit_pct) / h + rebal_pct + fixed_pct

    return {
        "entry": {k: round(v, 2) for k, v in entry.items()} | {"total": round(entry_total, 2), "pct": entry_pct},
        "exit_estimate": round(exit_total, 2),
        "annual_rebalance_estimate": round(rebal, 2),
        "annual_connectivity": round(connectivity, 2),
        "account_type": account_type if account_type in ACCOUNT_TYPES else "standaard",
        "account_label": acc["label"],
        "min_activity": {
            "pct_per_year": acc.get("min_activity_pct_per_year", 0.0) / 100,
            "per_year": round(amount * acc.get("min_activity_pct_per_year", 0.0) / 100, 2),
            "per_month": round(monthly_min_activity(amount, account_type), 2),
            "topup_per_year": round(topup, 2),
        },
        "ter_weighted": ter_weighted,
        "ter_eur_per_year": round(ter_weighted * amount, 2),
        "annual_drag": annual_drag,
        "horizon_years": h,
        "source": load_fees().get("source", ""),
    }
