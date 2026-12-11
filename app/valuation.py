"""Waardering van de aandelenmarkt met de CAPE-ratio (Shiller-PE).

CAPE = koers / gemiddelde inflatiegecorrigeerde winst van de afgelopen 10 jaar. Door het
middelen over een volledige conjunctuurcyclus is hij stabieler dan de gewone koers-winstverhouding.

Wat de CAPE wél en níet zegt:
- Hij voorspelt slecht *wanneer* een daling komt (markten kunnen jaren duur blijven).
- Hij hangt wel duidelijk samen met het gemiddelde rendement over de volgende ~10 jaar:
  een eenvoudige schatting van het reële rendement is de 'CAPE-winstrendement' 1/CAPE.

De app rekent de CAPE zelf uit (zie `compute_cape`) uit de ruwe maandreeksen van Shiller:
S&P 500-koers, 12-maands winst per aandeel en de Amerikaanse CPI. De gepubliceerde PE10-kolom
dient alleen ter controle. Daarnaast is er een 'actuele' CAPE met de laatste dagkoers van de
S&P 500, en per aandeel een CAPE op basis van jaarverslagen (zie `fundamentals.py`).

De app gebruikt de CAPE daarom (1) met een bescheiden gewicht in de crashrisico-score en
(2) om het verwachte langetermijnrendement van (vooral Amerikaanse) aandelen bij te stellen,
zwaarder naarmate je horizon langer is.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

CAPE_URL = os.getenv(
    "CAPE_DATA_URL", "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
)
CAPE_TTL = 24 * 3600
VALUATION_FILE = config.BASE_DIR / "app" / "data" / "valuation.json"

_lock = threading.Lock()
_cache: dict[str, tuple[float, pd.DataFrame | None, str]] = {}


@lru_cache(maxsize=1)
def settings() -> dict:
    return json.loads(VALUATION_FILE.read_text(encoding="utf-8"))


CAPE_WINDOW = 120  # maanden = 10 jaar
CAPE_MIN_PERIODS = 100  # de recentste maanden ontbreekt de winst nog; Shiller middelt dan over wat er is


def real_series(nominal: pd.Series, cpi: pd.Series) -> pd.Series:
    """Nominale bedragen omrekenen naar koopkracht van de laatst bekende CPI-maand."""
    cpi = cpi.reindex(nominal.index)
    return nominal * float(cpi.dropna().iloc[-1]) / cpi


def ten_year_real_earnings(earnings: pd.Series, cpi: pd.Series) -> pd.Series:
    """Gemiddelde reële winst over de 120 maanden *vóór* elke maand (Shillers conventie)."""
    real = real_series(earnings, cpi)
    return real.rolling(CAPE_WINDOW, min_periods=CAPE_MIN_PERIODS).mean().shift(1)


def compute_cape(price: pd.Series, earnings: pd.Series, cpi: pd.Series) -> pd.Series:
    """CAPE = reële koers / gemiddelde reële winst van de voorgaande 10 jaar.

    De keuze voor de basismaand van de CPI valt weg in de deling; het gaat erom dat koers en
    winsten in hetzelfde geld worden uitgedrukt. Reproduceert Shillers PE10 tot op ±0,005.
    """
    return real_series(price, cpi) / ten_year_real_earnings(earnings, cpi)


def parse_shiller_csv(text: str) -> pd.DataFrame:
    """Leest de Shiller-dataset (Date, SP500, Earnings, Consumer Price Index, Long Interest Rate, PE10)
    en rekent de CAPE zelf uit."""
    df = pd.read_csv(io.StringIO(text), parse_dates=["Date"]).set_index("Date").sort_index()
    num = lambda col: pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)
    out = pd.DataFrame(index=df.index)
    out["price"] = num("SP500")
    out["earnings"] = num("Earnings")
    out["cpi"] = num("Consumer Price Index")
    out["long_rate"] = num("Long Interest Rate")  # in %
    out["cape_published"] = num("PE10")
    out["cape"] = compute_cape(out["price"], out["earnings"], out["cpi"])
    return out


def _synthetic() -> pd.DataFrame:
    """Demo-reeks: winst groeit met ruis, de koers volgt een CAPE-pad tussen ~7 en ~45."""
    idx = pd.date_range("1940-01-01", pd.Timestamp.today().normalize(), freq="MS")
    n = len(idx)
    rng = np.random.default_rng(3)
    cpi = 14 * np.exp(np.cumsum(np.full(n, 0.035 / 12)))
    earnings = 1.0 * np.exp(np.cumsum(rng.normal(0.06 / 12, 0.02, n)))
    target = np.clip(17 + np.cumsum(rng.normal(0, 0.45, n)) * 0.6, 7, 45)
    df = pd.DataFrame({"earnings": earnings, "cpi": cpi}, index=idx)
    base = ten_year_real_earnings(df["earnings"], df["cpi"]).bfill()
    df["price"] = target * base * df["cpi"] / df["cpi"].iloc[-1]
    df["long_rate"] = np.clip(4 + np.cumsum(rng.normal(0, 0.12, n)) * 0.3, 0.5, 15)
    df["cape"] = compute_cape(df["price"], df["earnings"], df["cpi"])
    df["cape_published"] = df["cape"].round(2)
    return df[df.index >= "1950-01-01"]


def load_cape(force_refresh: bool = False) -> tuple[pd.DataFrame | None, str]:
    """Maandelijkse CAPE-reeks met bron ('shiller', 'cache', 'demo' of 'geen')."""
    with _lock:
        hit = _cache.get("cape")
        if hit and not force_refresh and time.time() - hit[0] < CAPE_TTL:
            return hit[1], hit[2]

    cache_file = config.CACHE_DIR / "shiller.csv"
    if config.DEMO_MODE:
        df, source = _synthetic(), "demo"
    else:
        try:
            from urllib.request import Request, urlopen

            with urlopen(Request(CAPE_URL, headers={"User-Agent": "finance-webapp"}), timeout=20) as resp:
                text = resp.read().decode("utf-8")
            df, source = parse_shiller_csv(text), "shiller"
            config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(text, encoding="utf-8")
        except Exception as exc:
            log.warning("CAPE-data ophalen mislukt (%s)", exc)
            if cache_file.exists():
                df, source = parse_shiller_csv(cache_file.read_text(encoding="utf-8")), "cache"
            else:
                df, source = None, "geen"
    with _lock:
        _cache["cape"] = (time.time(), df, source)
    return df, source


def latest_index_price() -> tuple[float, pd.Timestamp] | None:
    """Laatste dagslot van de S&P 500 (^GSPC) uit de macrodata; None in demo-modus of zonder data."""
    if config.DEMO_MODE:
        return None
    try:
        from . import market

        spx = market.get_macro().get("sp500")
        if spx is None or spx.dropna().empty:
            return None
        spx = spx.dropna()
        return float(spx.iloc[-1]), spx.index[-1]
    except Exception as exc:  # pragma: no cover - netwerk
        log.warning("Actuele S&P 500-koers niet beschikbaar (%s)", exc)
        return None


def live_cape(df: pd.DataFrame, price: float) -> float | None:
    """CAPE met een actuele koers: deel door het reële 10-jaarsgemiddelde t/m de laatste maand.

    De koers van vandaag is in 'geld van nu'; de winsten worden omgerekend naar de laatst
    gepubliceerde CPI (hooguit een paar maanden oud, verwaarloosbaar verschil).
    """
    real = real_series(df["earnings"], df["cpi"].ffill())
    avg = real.rolling(CAPE_WINDOW, min_periods=CAPE_MIN_PERIODS).mean().dropna()
    if avg.empty or avg.iloc[-1] <= 0:
        return None
    return float(price / avg.iloc[-1])


def cape_summary(
    df: pd.DataFrame | None = None,
    source: str | None = None,
    index_price: tuple[float, pd.Timestamp] | None = None,
) -> dict | None:
    """Kerncijfers: huidige CAPE (zelf berekend), historisch percentiel, impliciet rendement, excess CAPE yield.

    index_price: (koers, datum) van de S&P 500 voor een actuele CAPE; standaard de laatste dagkoers.
    """
    if df is None:
        df, source = load_cape()
    if df is None or df["cape"].dropna().empty:
        return None
    if index_price is None and source != "demo":
        index_price = latest_index_price()
    cape = df["cape"].dropna()
    monthly = float(cape.iloc[-1])
    live = None
    if index_price is not None and index_price[1] >= cape.index[-1]:
        live = live_cape(df, index_price[0])
    current = live if live else monthly
    since1950 = cape[cape.index >= "1950-01-01"]
    pct_all = float((cape <= current).mean())
    pct_1950 = float((since1950 <= current).mean())

    # Controle: wijkt onze berekening af van Shillers gepubliceerde PE10?
    published = df.get("cape_published")
    check = None
    if published is not None:
        both = pd.concat([df["cape"], published], axis=1).dropna()
        if len(both):
            diff = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
            check = {
                "published_latest": round(float(both.iloc[-1, 1]), 2),
                "computed_latest": round(float(both.iloc[-1, 0]), 2),
                "max_abs_diff": round(float(diff.max()), 3),
                "months_compared": int(len(both)),
            }

    # Gebruikte winsten: laatste maand met winstcijfer en het reële 10-jaarsgemiddelde
    earnings = df["earnings"].dropna()
    real_avg = real_series(df["earnings"], df["cpi"].ffill()).rolling(CAPE_WINDOW, min_periods=CAPE_MIN_PERIODS).mean().dropna()

    # Reële lange rente ≈ nominale 10-jaarsrente − inflatie afgelopen 12 maanden
    real_rate = None
    cpi = df["cpi"].dropna()
    rate = df["long_rate"].dropna()
    if len(cpi) > 1 and len(rate):
        year_ago = cpi.index[-1] - pd.DateOffset(months=12)
        base = cpi.asof(year_ago)  # laatste bekende CPI van (uiterlijk) een jaar eerder
        if pd.notna(base) and cpi.index[0] <= year_ago:
            inflation = float(cpi.iloc[-1] / base - 1)
            real_rate = float(rate.iloc[-1]) / 100 - inflation

    earnings_yield = 1 / current
    infl = settings()["inflation_assumption"]
    yearly = since1950.resample("YS").last()
    return {
        "cape": round(current, 2),
        "cape_monthly": round(monthly, 2),
        "cape_live": round(live, 2) if live else None,
        "live_price": round(index_price[0], 2) if live else None,
        "live_date": index_price[1].strftime("%Y-%m-%d") if live else None,
        "as_of": index_price[1].strftime("%Y-%m-%d") if live else cape.index[-1].strftime("%Y-%m"),
        "source": source,
        "method": "zelf berekend: reële koers / gemiddelde reële winst over de voorgaande 10 jaar",
        "earnings_as_of": earnings.index[-1].strftime("%Y-%m") if len(earnings) else None,
        "real_earnings_10y_avg": round(float(real_avg.iloc[-1]), 2) if len(real_avg) else None,
        "check_vs_shiller": check,
        "percentile_all": pct_all,
        "percentile_since_1950": pct_1950,
        "median_since_1950": round(float(since1950.median()), 2),
        "max_since_1950": round(float(since1950.max()), 2),
        "earnings_yield": earnings_yield,
        "expected_real_return_10y": earnings_yield,
        "expected_nominal_return_10y": earnings_yield + infl,
        "real_rate": real_rate,
        "excess_cape_yield": (earnings_yield - real_rate) if real_rate is not None else None,
        "history": [{"date": d.strftime("%Y"), "cape": round(float(v), 1)} for d, v in yearly.dropna().items()],
    }


def region_cape(region: str, summary: dict | None) -> float | None:
    """CAPE voor een regio: handmatige waarde, of (deels) de Amerikaanse CAPE."""
    override = settings()["cape_overrides"].get(region)
    if override:
        return float(override)
    return summary["cape"] if summary and region in settings()["us_share_by_region"] else None


def valuation_adjustment(region: str, prior: float, horizon_years: float, summary: dict | None) -> float:
    """Correctie op het verwachte aandelenrendement op basis van de CAPE (kan negatief zijn).

    Het CAPE-rendement (1/CAPE + inflatie) wordt gemengd met de vaste aanname, met een gewicht
    dat oploopt met de horizon (tot max_cape_weight bij 10+ jaar). Voor regio's met deels
    Amerikaanse blootstelling telt alleen dat deel mee.
    """
    if summary is None:
        return 0.0
    s = settings()
    override = s["cape_overrides"].get(region)
    if override:
        share, cape = 1.0, float(override)
    else:
        share = s["us_share_by_region"].get(region, 0.0)
        cape = summary["cape"]
    if share <= 0 or not cape:
        return 0.0
    cape_return = 1 / cape + s["inflation_assumption"]
    weight = s["max_cape_weight"] * min(1.0, horizon_years / 10)
    return share * weight * (cape_return - prior)


def stock_adjustment(stock_cape: float | None, reference_cape: float | None, horizon_years: float) -> float:
    """Extra correctie voor een los aandeel: CAPE-winstrendement van het aandeel t.o.v. de markt.

    Licht gewogen (stock_cape_weight) en begrensd, omdat de CAPE van één bedrijf veel minder
    zegt dan die van een index: snelle groeiers ogen altijd duur, cyclische bedrijven in een dal goedkoop.
    """
    if not stock_cape or not reference_cape or stock_cape <= 0:
        return 0.0
    s = settings()
    weight = s.get("stock_cape_weight", 0.3) * min(1.0, horizon_years / 10)
    cap = s.get("stock_cape_max_adjustment", 0.03)
    return float(np.clip(weight * (1 / stock_cape - 1 / reference_cape), -cap, cap))


def instrument_adjustment(inst, prior: float, horizon_years: float, summary: dict | None, stock_capes: dict | None = None) -> tuple[float, float]:
    """(marktwaardering, aandeelspecifieke waardering) voor één instrument; 0 voor niet-aandelen."""
    if inst.asset_class != "equity" or summary is None:
        return 0.0, 0.0
    market_part = valuation_adjustment(inst.region, prior, horizon_years, summary)
    stock_part = 0.0
    if inst.type == "Aandeel" and stock_capes and inst.ticker in stock_capes:
        reference = region_cape(inst.region, summary) or summary["cape"]
        stock_part = stock_adjustment(stock_capes[inst.ticker].get("cape"), reference, horizon_years)
    return market_part, stock_part
