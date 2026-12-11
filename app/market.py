"""Koersdata ophalen (Yahoo Finance via yfinance), omrekenen naar EUR en cachen.

In DEMO_MODE (of als de download mislukt) worden synthetische koersen gegenereerd,
zodat de app altijd bruikbaar blijft.
"""

from __future__ import annotations

import json
import logging
import threading
import time

import numpy as np
import pandas as pd

from . import config
from .universe import load_universe

log = logging.getLogger(__name__)

_lock = threading.Lock()
_cache: dict[str, tuple[float, pd.DataFrame, str]] = {}


def _cache_file():
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return config.CACHE_DIR / "prices_eur.pkl"


def _download(tickers: list[str], period: str) -> pd.DataFrame:
    import yfinance as yf  # lazy import: niet nodig in demo-modus

    data = yf.download(tickers, period=period, auto_adjust=True, progress=False, threads=True)
    if data is None or data.empty:
        raise RuntimeError("Geen koersdata ontvangen van Yahoo Finance")
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    if not isinstance(data.columns, pd.MultiIndex):
        close.columns = tickers
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.sort_index()


def synthetic_prices(tickers: list[str], days: int = 756, seed: int = 7) -> pd.DataFrame:
    """Realistisch ogende koersreeksen (GBM met correlatie) voor demo's en tests."""
    universe = load_universe()
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    params = {
        "equity": (0.08, 0.18),
        "bonds": (0.02, 0.05),
        "real_estate": (0.05, 0.20),
        "gold": (0.06, 0.15),
        "cash": (0.025, 0.003),
    }
    market = rng.normal(0, 1, days)
    out = {}
    for t in tickers:
        inst = universe.get(t)
        mu, vol = params.get(inst.asset_class if inst else "equity", (0.07, 0.2))
        if inst and inst.type == "Aandeel":
            vol *= 1.6
            mu += rng.normal(0.02, 0.06)
        beta = {"equity": 0.85, "real_estate": 0.6, "bonds": -0.1, "gold": 0.05, "cash": 0.0}.get(
            inst.asset_class if inst else "equity", 0.8
        )
        idio = rng.normal(0, 1, days)
        shocks = beta * market + np.sqrt(max(1 - beta**2, 0.05)) * idio
        daily = mu / config.TRADING_DAYS - 0.5 * (vol**2) / config.TRADING_DAYS + vol / np.sqrt(config.TRADING_DAYS) * shocks
        out[t] = 100 * np.exp(np.cumsum(daily))
    return pd.DataFrame(out, index=idx)


def _to_eur(prices: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    universe = load_universe()
    eur = prices.copy()
    for inst in universe.instruments:
        if inst.currency == "EUR" or inst.ticker not in eur.columns:
            continue
        fx_ticker = universe.fx.get(inst.currency)
        if fx_ticker and fx_ticker in fx.columns:
            rate = fx[fx_ticker].reindex(eur.index).ffill().bfill()
            eur[inst.ticker] = eur[inst.ticker] / rate  # bv. USD-koers / (USD per EUR)
    return eur


def get_prices(force_refresh: bool = False) -> tuple[pd.DataFrame, str]:
    """Geeft (dagelijkse slotkoersen in EUR, bron) terug voor het hele universum."""
    universe = load_universe()
    key = "prices"
    with _lock:
        hit = _cache.get(key)
        if hit and not force_refresh and time.time() - hit[0] < config.PRICE_CACHE_TTL:
            return hit[1], hit[2]

        tickers = universe.tickers
        if config.DEMO_MODE:
            prices, source = synthetic_prices(tickers), "demo"
        else:
            try:
                fx_tickers = list(universe.fx.values())
                raw = _download(tickers + fx_tickers, config.PRICE_HISTORY_PERIOD)
                fx = raw[[c for c in fx_tickers if c in raw.columns]]
                prices = _to_eur(raw[[c for c in tickers if c in raw.columns]], fx)
                source = "yahoo"
                prices.to_pickle(_cache_file())
                _store_fx(fx)
            except Exception as exc:  # netwerk, rate-limit, ...
                log.warning("Koersdownload mislukt (%s); val terug op cache of demo-data", exc)
                if _cache_file().exists():
                    prices, source = pd.read_pickle(_cache_file()), "cache"
                else:
                    prices, source = synthetic_prices(tickers), "demo"

        # Verschillende beurzen hebben verschillende handelsdagen; vul gaten op.
        prices = prices.ffill().dropna(how="all")
        prices = prices.loc[:, prices.notna().sum() > 60].bfill()
        _cache[key] = (time.time(), prices, source)
        return prices, source


# ------------------------------------------------------------------ wisselkoersen

DEMO_FX = {"EUR": 1.0, "USD": 1.10}


def _store_fx(fx: pd.DataFrame) -> None:
    universe = load_universe()
    rates = {}
    for cur, ticker in universe.fx.items():
        if ticker in fx.columns and fx[ticker].dropna().size:
            rates[cur] = float(fx[ticker].dropna().iloc[-1])
    if rates:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (config.CACHE_DIR / "fx.json").write_text(json.dumps(rates), encoding="utf-8")


def fx_rates() -> dict[str, float]:
    """Laatste wisselkoersen als 'vreemde valuta per EUR' (bv. {"USD": 1.08})."""
    if config.DEMO_MODE:
        return dict(DEMO_FX)
    get_prices()  # vult de cache als dat nog niet gebeurd is
    f = config.CACHE_DIR / "fx.json"
    if f.exists():
        try:
            return {"EUR": 1.0, **json.loads(f.read_text(encoding="utf-8"))}
        except ValueError:
            pass
    return {"EUR": 1.0}


# ------------------------------------------------------------------ macro-indicatoren voor crashrisico

MACRO_TICKERS = {
    "vix": "^VIX",  # verwachte volatiliteit S&P 500 ("angstindex")
    "us10y": "^TNX",  # 10-jaars Amerikaanse rente (in %)
    "us3m": "^IRX",  # 3-maands Amerikaanse rente (in %)
    "hy": "HYG",  # high-yield bedrijfsobligaties
    "ust": "IEF",  # 7-10 jaars Amerikaanse staatsobligaties
    "sp500": "^GSPC",  # S&P 500-index (in USD), voor de actuele CAPE
}


def _synthetic_macro(index: pd.DatetimeIndex, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(index)
    vix = np.clip(17 + np.cumsum(rng.normal(0, 0.6, n)) * 0.3, 10, 45)
    us10y = 3.0 + np.cumsum(rng.normal(0, 0.03, n))
    us3m = 2.6 + np.cumsum(rng.normal(0, 0.02, n))
    hy = 80 * np.exp(np.cumsum(rng.normal(0.0002, 0.004, n)))
    ust = 95 * np.exp(np.cumsum(rng.normal(0.0001, 0.003, n)))
    sp500 = 5000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    return pd.DataFrame({"vix": vix, "us10y": us10y, "us3m": us3m, "hy": hy, "ust": ust, "sp500": sp500}, index=index)


def get_macro(force_refresh: bool = False) -> pd.DataFrame:
    """Macro-reeksen (kolommen: vix, us10y, us3m, hy, ust, sp500). Kan lege kolommen bevatten."""
    key = "macro"
    with _lock:
        hit = _cache.get(key)
        if hit and not force_refresh and time.time() - hit[0] < config.PRICE_CACHE_TTL:
            return hit[1]
    prices, source = get_prices(force_refresh=force_refresh)
    if source == "demo":
        macro = _synthetic_macro(prices.index)
    else:
        try:
            raw = _download(list(MACRO_TICKERS.values()), config.PRICE_HISTORY_PERIOD)
            inv = {v: k for k, v in MACRO_TICKERS.items()}
            macro = raw.rename(columns=inv)[[k for k in MACRO_TICKERS if k in raw.rename(columns=inv).columns]]
            macro = macro.ffill()
        except Exception as exc:
            log.warning("Macrodata ophalen mislukt (%s); crashrisico zonder macro-indicatoren", exc)
            macro = pd.DataFrame(index=prices.index)
    with _lock:
        _cache[key] = (time.time(), macro, "macro")
    return macro
