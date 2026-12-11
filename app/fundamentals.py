"""CAPE per aandeel, zelf berekend uit jaarverslagen (SEC EDGAR).

Voor een losse onderneming werkt de CAPE hetzelfde als voor de index:

    CAPE = beurswaarde / gemiddelde inflatiegecorrigeerde nettowinst van de laatste 10 boekjaren

We rekenen met totalen (beurswaarde = koers × huidig aantal aandelen, nettowinst van het
concern) in plaats van met winst per aandeel. Zo hebben aandelensplitsingen geen invloed;
het effect van inkoop van eigen aandelen telt wel mee (zoals bij de index-CAPE).

Bron: de gratis XBRL-API van de SEC (data.sec.gov). Die bevat de jaarcijfers van alle bedrijven
die bij de SEC rapporteren: Amerikaanse bedrijven (10-K) en een deel van de Europese bedrijven
(20-F, zoals ASML en Unilever). Voor bedrijven zonder SEC-notering (bijv. Adyen, Ahold Delhaize)
is er geen gratis gestructureerde bron; die krijgen geen eigen CAPE.

Inflatiecorrectie: Amerikaanse CPI (uit de Shiller-dataset) voor USD-cijfers, Eurostat-HICP
(eurozone) voor EUR-cijfers. Ontbreekt een reeks, dan wordt de vaste inflatie-aanname gebruikt.

Let op bij de interpretatie: een snelgroeiend bedrijf heeft per definitie een hoge CAPE, omdat
de winst van 10 jaar geleden veel lager lag. De app weegt de aandelen-CAPE daarom maar licht mee.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date

import numpy as np
import pandas as pd

from . import config, valuation
from .universe import Instrument, load_universe

log = logging.getLogger(__name__)

SEC_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
HICP_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_midx"
    "?format=JSON&lang=EN&geo=EA&coicop=CP00&unit=I15&sinceTimePeriod=2000-01"
)
FACTS_TTL = 7 * 24 * 3600  # jaarcijfers veranderen hooguit per kwartaal
SUMMARY_TTL = 6 * 3600
YEARS = 10
MIN_YEARS = 5
ANNUAL_FORMS = {"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"}

# Nettowinst toe te rekenen aan aandeelhouders; eerste concept dat bestaat wint.
EARNINGS_CONCEPTS = [
    ("us-gaap", "NetIncomeLoss"),
    ("ifrs-full", "ProfitLossAttributableToOwnersOfParent"),
    ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
    ("us-gaap", "ProfitLoss"),
    ("ifrs-full", "ProfitLoss"),
]

_lock = threading.Lock()
_cache: dict[str, tuple[float, object]] = {}


# ------------------------------------------------------------------ ophalen


def _get_json(url: str, timeout: int = 30) -> dict:
    from urllib.request import Request, urlopen

    # De SEC vraagt om een herkenbare User-Agent; zet SEC_USER_AGENT in .env (bijv. naam + e-mail).
    req = Request(url, headers={"User-Agent": config.SEC_USER_AGENT, "Accept-Encoding": "identity"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _disk_cached(name: str, url: str, ttl: int) -> dict | None:
    """Haalt JSON op met schijfcache; bij een fout wordt een verouderde cache gebruikt."""
    folder = config.CACHE_DIR / "fundamentals"
    path = folder / name
    if path.exists() and time.time() - path.stat().st_mtime < ttl:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    try:
        data = _get_json(url)
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return data
    except Exception as exc:
        log.warning("Ophalen %s mislukt (%s)", url, exc)
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                return None
        return None


def fetch_facts(cik: str) -> dict | None:
    cik = str(cik).zfill(10)
    return _disk_cached(f"CIK{cik}.json", SEC_URL.format(cik=cik), FACTS_TTL)


# ------------------------------------------------------------------ jaarverslagcijfers


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def annual_earnings(facts: dict) -> tuple[pd.Series, str, str] | None:
    """Nettowinst per boekjaar (index = einddatum boekjaar), valuta en gebruikt concept.

    Per boekjaar nemen we het laatst ingediende cijfer, zodat herziene cijfers voorgaan.
    """
    all_facts = facts.get("facts", {})
    for taxonomy, concept in EARNINGS_CONCEPTS:
        node = all_facts.get(taxonomy, {}).get(concept)
        if not node:
            continue
        for unit, entries in node.get("units", {}).items():
            if "/" in unit:
                continue
            best: dict[str, dict] = {}
            for e in entries:
                if e.get("form") not in ANNUAL_FORMS or not e.get("start") or not e.get("end"):
                    continue
                if not 330 <= _days(e["start"], e["end"]) <= 400:
                    continue
                cur = best.get(e["end"])
                if cur is None or e.get("filed", "") > cur.get("filed", ""):
                    best[e["end"]] = e
            if not best:
                continue
            series = pd.Series({pd.Timestamp(k): float(v["val"]) for k, v in best.items()}).sort_index()
            # Twee einddata dicht bij elkaar (gewijzigd boekjaar): houd de laatste.
            keep, last = [], None
            for ts in reversed(series.index):
                if last is None or (last - ts).days > 300:
                    keep.append(ts)
                    last = ts
            return series.loc[sorted(keep)], unit, f"{taxonomy}:{concept}"
    return None


def shares_outstanding(facts: dict) -> tuple[float, str] | None:
    """Laatst gerapporteerd aantal uitstaande aandelen (alle klassen opgeteld)."""
    node = facts.get("facts", {}).get("dei", {}).get("EntityCommonStockSharesOutstanding")
    if not node:
        return None
    entries = [e for e in node.get("units", {}).get("shares", []) if e.get("end") and e.get("val")]
    if not entries:
        return None
    last_end = max(e["end"] for e in entries)
    latest = [e for e in entries if e["end"] == last_end]
    last_filing = max(e.get("accn", "") for e in latest)
    total = sum(float(e["val"]) for e in latest if e.get("accn", "") == last_filing)
    return total, last_end


# ------------------------------------------------------------------ inflatie


def _hicp() -> pd.Series | None:
    if config.DEMO_MODE:
        return None
    data = _disk_cached("hicp_ea.json", HICP_URL, FACTS_TTL)
    try:
        times = data["dimension"]["time"]["category"]["index"]
        inv = {pos: period for period, pos in times.items()}
        values = {pd.Timestamp(inv[int(k)] + "-01"): float(v) for k, v in data["value"].items()}
        return pd.Series(values).sort_index()
    except Exception:
        return None


def price_index(currency: str) -> pd.Series | None:
    """Maandelijkse prijsindex voor het omrekenen van winsten naar geld van nu."""
    key = f"cpi:{currency}"
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < FACTS_TTL:
            return hit[1]  # type: ignore[return-value]
    series = None
    if currency == "USD":
        df, _ = valuation.load_cape()
        series = df["cpi"].dropna() if df is not None else None
    elif currency == "EUR":
        series = _hicp()
    with _lock:
        _cache[key] = (time.time(), series)
    return series


def inflation_factor(when: pd.Timestamp, index: pd.Series | None, today: pd.Timestamp | None = None) -> float:
    """Factor waarmee een bedrag van datum `when` wordt omgerekend naar koopkracht van vandaag."""
    today = today or pd.Timestamp.today().normalize()
    infl = valuation.settings()["inflation_assumption"]
    if index is None or index.empty:
        return float((1 + infl) ** max(0.0, (today - when).days / 365.25))
    last_date, last_val = index.index[-1], float(index.iloc[-1])
    base = index.asof(when)
    if pd.isna(base):  # vóór het begin van de reeks: terugrekenen met de aanname
        base = float(index.iloc[0]) / (1 + infl) ** ((index.index[0] - when).days / 365.25)
    # Na de laatste publicatie: doortrekken met de aanname
    extra = (1 + infl) ** max(0.0, (today - last_date).days / 365.25)
    return float(last_val / base * extra)


# ------------------------------------------------------------------ CAPE per aandeel


def stock_cape(
    inst: Instrument,
    price_eur: float,
    fx: dict[str, float],
    facts: dict | None = None,
    today: pd.Timestamp | None = None,
) -> dict | None:
    """Berekent de CAPE van één aandeel. None als er geen bruikbare jaarcijfers zijn."""
    if facts is None:
        if not inst.cik:
            return None
        facts = fetch_facts(inst.cik)
    if not facts:
        return None
    earned = annual_earnings(facts)
    shares = shares_outstanding(facts)
    if earned is None or shares is None:
        return None
    earnings, currency, concept = earned
    if currency not in fx:
        return None
    earnings = earnings.iloc[-YEARS:]
    if len(earnings) < MIN_YEARS:
        return None

    index = price_index(currency)
    factors = np.array([inflation_factor(ts, index, today) for ts in earnings.index])
    real = earnings.to_numpy() * factors
    avg_real = float(real.mean())

    rate = fx[currency]  # valuta per EUR
    market_cap_eur = price_eur * shares[0]
    avg_real_eur = avg_real / rate
    latest_eur = float(earnings.iloc[-1]) / rate
    cape = market_cap_eur / avg_real_eur if avg_real_eur > 0 else None
    pe = market_cap_eur / latest_eur if latest_eur > 0 else None
    years = len(earnings)
    growth = None
    if real[0] > 0 and real[-1] > 0 and years > 1:
        growth = float((real[-1] / real[0]) ** (1 / (years - 1)) - 1)
    return {
        "ticker": inst.ticker,
        "name": inst.name,
        "region": inst.region,
        "cape": round(cape, 1) if cape else None,
        "pe": round(pe, 1) if pe else None,
        "earnings_yield_10y": (1 / cape) if cape else None,
        "years": years,
        "first_year": earnings.index[0].strftime("%Y-%m"),
        "last_year": earnings.index[-1].strftime("%Y-%m"),
        "reporting_currency": currency,
        "concept": concept,
        "market_cap_eur": round(market_cap_eur),
        "avg_real_earnings_eur": round(avg_real_eur),
        "latest_earnings_eur": round(latest_eur),
        "real_earnings_growth": growth,
        "shares": shares[0],
        "shares_as_of": shares[1],
        "inflation_index": "CPI VS" if currency == "USD" and index is not None else "HICP eurozone" if index is not None else "aanname",
        "note": None if cape else "gemiddelde winst ≤ 0: CAPE niet zinvol",
    }


def _synthetic_facts(inst: Instrument) -> dict:
    """Demo-jaarcijfers zodat de hele rekenweg ook offline werkt."""
    rng = np.random.default_rng(sum(map(ord, inst.ticker)))
    growth = {"growth": 0.18, "defensive": 0.04}.get(inst.style, 0.08)
    cur = "USD" if inst.currency == "USD" else "EUR"
    base = 2e9 * rng.uniform(0.5, 3)
    this_year = pd.Timestamp.today().year
    entries = []
    for i, yr in enumerate(range(this_year - 11, this_year)):
        val = base * (1 + growth) ** i * rng.uniform(0.85, 1.15)
        entries.append({"start": f"{yr}-01-01", "end": f"{yr}-12-31", "val": round(val), "form": "10-K", "filed": f"{yr + 1}-02-15", "accn": f"demo-{yr}"})
    shares = base * 25 / 100  # zodat de koers (~100) een CAPE van ~15-40 geeft
    return {
        "facts": {
            "us-gaap": {"NetIncomeLoss": {"units": {cur: entries}}},
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": f"{this_year}-01-31", "val": shares, "accn": "demo"}]}}},
        }
    }


def stock_capes(prices: pd.DataFrame | None = None) -> dict[str, dict]:
    """CAPE van alle aandelen in het universum met SEC-jaarcijfers (ticker → resultaat)."""
    with _lock:
        hit = _cache.get("stocks")
        if hit and time.time() - hit[0] < SUMMARY_TTL:
            return hit[1]  # type: ignore[return-value]
    if prices is None:
        from . import market

        prices, _ = market.get_prices()
    from . import market

    fx = market.fx_rates()
    out: dict[str, dict] = {}
    for inst in load_universe().instruments:
        if inst.type != "Aandeel" or inst.ticker not in prices.columns:
            continue
        if not inst.cik and not config.DEMO_MODE:
            continue
        price = prices[inst.ticker].dropna()
        if price.empty:
            continue
        facts = _synthetic_facts(inst) if config.DEMO_MODE else None
        try:
            res = stock_cape(inst, float(price.iloc[-1]), fx, facts=facts)
        except Exception as exc:  # robuust tegen onverwachte rapportagevormen
            log.warning("CAPE %s niet berekend (%s)", inst.ticker, exc)
            res = None
        if res:
            out[inst.ticker] = res
    with _lock:
        _cache["stocks"] = (time.time(), out)
    return out
