"""Waardering van de aandelenmarkt met de CAPE-ratio (Shiller-PE).

CAPE = koers / gemiddelde inflatiegecorrigeerde winst van de afgelopen 10 jaar. Door het
middelen over een volledige conjunctuurcyclus is hij stabieler dan de gewone koers-winstverhouding.

Wat de CAPE wél en níet zegt:
- Hij voorspelt slecht *wanneer* een daling komt (markten kunnen jaren duur blijven).
- Hij hangt wel duidelijk samen met het gemiddelde rendement over de volgende ~10 jaar:
  een eenvoudige schatting van het reële rendement is de 'CAPE-winstrendement' 1/CAPE.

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


def parse_shiller_csv(text: str) -> pd.DataFrame:
    """Leest de Shiller-dataset (kolommen o.a. Date, SP500, Consumer Price Index, Long Interest Rate, PE10)."""
    df = pd.read_csv(io.StringIO(text), parse_dates=["Date"]).set_index("Date").sort_index()
    out = pd.DataFrame(index=df.index)
    out["cape"] = pd.to_numeric(df["PE10"], errors="coerce")
    out["cpi"] = pd.to_numeric(df.get("Consumer Price Index"), errors="coerce")
    out["long_rate"] = pd.to_numeric(df.get("Long Interest Rate"), errors="coerce")  # in %
    return out


def _synthetic() -> pd.DataFrame:
    idx = pd.date_range("1950-01-01", pd.Timestamp.today().normalize(), freq="MS")
    rng = np.random.default_rng(3)
    cape = np.clip(17 + np.cumsum(rng.normal(0, 0.45, len(idx))) * 0.6, 7, 45)
    cpi = 24 * np.exp(np.cumsum(np.full(len(idx), 0.035 / 12)))
    rate = np.clip(4 + np.cumsum(rng.normal(0, 0.12, len(idx))) * 0.3, 0.5, 15)
    return pd.DataFrame({"cape": cape, "cpi": cpi, "long_rate": rate}, index=idx)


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


def cape_summary(df: pd.DataFrame | None = None, source: str | None = None) -> dict | None:
    """Kerncijfers: huidige CAPE, historisch percentiel, impliciet rendement, excess CAPE yield."""
    if df is None:
        df, source = load_cape()
    if df is None or df["cape"].dropna().empty:
        return None
    cape = df["cape"].dropna()
    current = float(cape.iloc[-1])
    since1950 = cape[cape.index >= "1950-01-01"]
    pct_all = float((cape <= current).mean())
    pct_1950 = float((since1950 <= current).mean())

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
        "as_of": cape.index[-1].strftime("%Y-%m"),
        "source": source,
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
