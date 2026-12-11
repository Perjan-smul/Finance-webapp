"""Het beleggingsuniversum: welke producten de app mag gebruiken."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache

from . import config

ASSET_CLASSES = {
    "equity": "Aandelen",
    "bonds": "Obligaties",
    "real_estate": "Vastgoed",
    "gold": "Goud",
    "cash": "Geldmarkt",
}


@dataclass(frozen=True)
class Instrument:
    ticker: str
    isin: str
    name: str
    asset_class: str
    region: str
    sector: str
    style: str  # core | growth | defensive
    currency: str
    exchange: str
    type: str
    ter: float | None = None
    cik: str | None = None  # SEC-registratienummer (jaarverslagen via EDGAR), alleen voor aandelen

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Universe:
    instruments: tuple[Instrument, ...]
    benchmark: str
    fx: dict

    @property
    def tickers(self) -> list[str]:
        return [i.ticker for i in self.instruments]

    def get(self, ticker: str) -> Instrument | None:
        return next((i for i in self.instruments if i.ticker == ticker), None)

    def by_isin(self, isin: str) -> Instrument | None:
        isin = isin.strip().upper()
        return next((i for i in self.instruments if i.isin == isin), None)


@lru_cache(maxsize=1)
def load_universe() -> Universe:
    raw = json.loads(config.UNIVERSE_FILE.read_text(encoding="utf-8"))
    instruments = tuple(Instrument(**item) for item in raw["instruments"])
    return Universe(instruments=instruments, benchmark=raw["benchmark"], fx=raw.get("fx", {}))
