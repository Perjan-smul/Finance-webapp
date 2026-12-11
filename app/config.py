"""Centrale configuratie, gelezen uit omgevingsvariabelen (of een .env-bestand)."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Minimalistische .env-lader zodat er geen extra dependency nodig is."""
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "ja"}


# Claude
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
AI_ENABLED = _bool("AI_ENABLED", True)

# Data
DEMO_MODE = _bool("DEMO_MODE", False)  # synthetische koersen/nieuws, handig offline en in tests
PRICE_HISTORY_PERIOD = os.getenv("PRICE_HISTORY_PERIOD", "3y")
PRICE_CACHE_TTL = int(os.getenv("PRICE_CACHE_TTL", "3600"))  # seconden
NEWS_CACHE_TTL = int(os.getenv("NEWS_CACHE_TTL", "900"))
AI_CACHE_TTL = int(os.getenv("AI_CACHE_TTL", "1800"))
NEWS_LANGUAGE = os.getenv("NEWS_LANGUAGE", "nl")  # nl of en
CACHE_DIR = Path(os.getenv("CACHE_DIR", BASE_DIR / ".cache"))
UNIVERSE_FILE = Path(os.getenv("UNIVERSE_FILE", BASE_DIR / "app" / "data" / "universe.json"))

RISK_FREE_RATE = float(os.getenv("RISK_FREE_RATE", "0.025"))  # jaarlijks, EUR
# De SEC (jaarverslagen voor de CAPE per aandeel) vraagt om een User-Agent met contactgegevens.
# Standaard een algemene naam; vul desgewenst zelf iets in als "Naam e-mailadres".
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "finance-webapp research tool")
TRADING_DAYS = 252
