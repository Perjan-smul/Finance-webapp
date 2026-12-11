"""Inlezen van de DEGIRO-export 'Portefeuille' (Portfolio.csv).

DEGIRO heeft geen officiële API voor particulieren; daarom werkt de app met de
CSV-export (Inbox/Activiteit > Portefeuille > Exporteren) in plaats van met je
inloggegevens. Zo blijft je account veilig en plaats je orders zelf.

Typische kopregels:
  NL: Product,Symbool/ISIN,Aantal,Slotkoers,Lokale waarde,,Waarde in EUR
  EN: Product,Symbol/ISIN,Amount,Closing,Local value,,Value in EUR
"""

from __future__ import annotations

import csv
import io
import re

from .universe import load_universe

ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def parse_number(value: str) -> float | None:
    """Ondersteunt '1.234,56', '1,234.56', '1234,5' en '1234.5'."""
    if value is None:
        return None
    v = value.strip().replace(" ", "").replace(" ", "").replace("€", "")
    if not v:
        return None
    if "," in v and "." in v:
        if v.rfind(",") > v.rfind("."):
            v = v.replace(".", "").replace(",", ".")
        else:
            v = v.replace(",", "")
    elif "," in v:
        v = v.replace(",", ".")
    try:
        return float(v)
    except ValueError:
        return None


def _find(headers: list[str], *keywords: str) -> int | None:
    for i, h in enumerate(headers):
        hl = h.lower()
        if any(k in hl for k in keywords):
            return i
    return None


def parse_portfolio_csv(content: bytes | str) -> dict:
    text = content.decode("utf-8-sig", errors="replace") if isinstance(content, bytes) else content
    sample = text[:2048]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    if not rows:
        raise ValueError("Leeg bestand")

    headers = rows[0]
    i_product = _find(headers, "product")
    i_isin = _find(headers, "isin", "symbo")
    i_qty = _find(headers, "aantal", "amount", "quantity")
    i_close = _find(headers, "slotkoers", "closing", "koers", "price")
    i_eur = _find(headers, "waarde in eur", "value in eur")
    if i_isin is None or i_qty is None:
        raise ValueError("Onbekend formaat: kolommen 'Symbool/ISIN' en 'Aantal' niet gevonden. Gebruik de Portefeuille-export van DEGIRO.")

    universe = load_universe()
    holdings, unknown, cash = [], [], 0.0
    for r in rows[1:]:
        get = lambda i: r[i] if i is not None and i < len(r) else ""  # noqa: E731
        product = get(i_product).strip()
        ident = get(i_isin).strip().upper()
        value_eur = parse_number(get(i_eur)) if i_eur is not None else None
        if value_eur is None:  # sommige exports zetten de EUR-waarde in de laatste kolom
            value_eur = parse_number(r[-1]) if r else None

        if "CASH" in product.upper() or (not ident and "EUR" in product.upper()):
            cash += value_eur or 0.0
            continue
        qty = parse_number(get(i_qty))
        if not ident or qty is None:
            continue
        inst = universe.by_isin(ident) if ISIN_RE.match(ident) else universe.get(ident)
        entry = {
            "product": product,
            "isin": ident,
            "quantity": qty,
            "close": parse_number(get(i_close)),
            "value_eur": value_eur,
        }
        if inst:
            holdings.append({**entry, "ticker": inst.ticker, "name": inst.name})
        else:
            unknown.append(entry)

    return {
        "holdings": holdings,
        "unknown": unknown,
        "cash": round(cash, 2),
        "total_value_eur": round(sum(h["value_eur"] or 0 for h in holdings + unknown) + cash, 2),
    }
