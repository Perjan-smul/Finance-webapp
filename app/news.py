"""Nieuws verzamelen uit RSS-feeds (Google News) per product en voor de markt als geheel."""

from __future__ import annotations

import calendar
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote_plus

from . import config
from .universe import Instrument, load_universe

log = logging.getLogger(__name__)

_lock = threading.Lock()
_cache: dict[str, tuple[float, list[dict]]] = {}

MARKET_QUERIES = {
    "nl": ["beurs aandelen", "AEX", "ECB rente", "Wall Street", "inflatie economie"],
    "en": ["stock market", "Federal Reserve", "ECB interest rates", "global economy recession", "inflation"],
}

# Zoektermen die beter werken dan de volledige productnaam
QUERY_OVERRIDES = {
    "IWDA.AS": "MSCI World",
    "VWRL.AS": "wereldwijde aandelenmarkt",
    "CSPX.AS": "S&P 500",
    "CSX5.AS": "Euro Stoxx 50",
    "EMIM.AS": "opkomende markten aandelen",
    "SXRV.DE": "Nasdaq 100",
    "VHYL.AS": "dividendaandelen",
    "IEAG.AS": "obligatiemarkt eurozone",
    "IBGS.AS": "staatsobligaties rente eurozone",
    "IPRP.AS": "Europees vastgoed beurs",
    "4GLD.DE": "goudprijs",
    "XEON.DE": "ECB depositorente",
}


def _feed_url(query: str, lang: str) -> str:
    if lang == "en":
        return f"https://news.google.com/rss/search?q={quote_plus(query)}+when:14d&hl=en-US&gl=US&ceid=US:en"
    return f"https://news.google.com/rss/search?q={quote_plus(query)}+when:14d&hl=nl&gl=NL&ceid=NL:nl"


def _parse_feed(url: str, tag: str, limit: int) -> list[dict]:
    import feedparser

    feed = feedparser.parse(url)
    items = []
    for e in feed.entries[:limit]:
        published = None
        if getattr(e, "published_parsed", None):
            published = datetime.fromtimestamp(calendar.timegm(e.published_parsed), tz=timezone.utc).isoformat()
        source = getattr(getattr(e, "source", None), "title", None) or ""
        title = e.get("title", "")
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        items.append({"title": title, "link": e.get("link"), "source": source, "published": published, "tag": tag})
    return items


def _demo_news(tag: str, name: str) -> list[dict]:
    now = datetime.now(timezone.utc).isoformat()
    return [
        {"title": f"[demo] Analisten positief over {name} na sterke kwartaalcijfers", "link": None, "source": "Demo", "published": now, "tag": tag},
        {"title": f"[demo] Onzekerheid rond rente drukt op {name}", "link": None, "source": "Demo", "published": now, "tag": tag},
    ]


def _cached(key: str, loader) -> list[dict]:
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < config.NEWS_CACHE_TTL:
            return hit[1]
    try:
        items = loader()
    except Exception as exc:
        log.warning("Nieuws ophalen mislukt voor %s: %s", key, exc)
        items = []
    with _lock:
        _cache[key] = (time.time(), items)
    return items


def instrument_news(inst: Instrument, limit: int = 8) -> list[dict]:
    if config.DEMO_MODE:
        return _demo_news(inst.ticker, inst.name)
    query = QUERY_OVERRIDES.get(inst.ticker, inst.name)
    return _cached(f"inst:{inst.ticker}", lambda: _parse_feed(_feed_url(query, config.NEWS_LANGUAGE), inst.ticker, limit))


def market_news(limit_per_query: int = 6) -> list[dict]:
    if config.DEMO_MODE:
        return _demo_news("MARKT", "de beurs")

    def load():
        out, seen = [], set()
        for q in MARKET_QUERIES.get(config.NEWS_LANGUAGE, MARKET_QUERIES["nl"]):
            for item in _parse_feed(_feed_url(q, config.NEWS_LANGUAGE), "MARKT", limit_per_query):
                if item["title"] not in seen:
                    seen.add(item["title"])
                    out.append(item)
        return out

    return _cached("market", load)


def all_news(tickers: list[str] | None = None) -> dict[str, list[dict]]:
    """Nieuws per ticker plus het algemene marktnieuws onder sleutel 'MARKT'."""
    universe = load_universe()
    instruments = [i for i in universe.instruments if tickers is None or i.ticker in tickers]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(instrument_news, instruments))
    out = {inst.ticker: items for inst, items in zip(instruments, results)}
    out["MARKT"] = market_news()
    return out
