# AI Beleggingsassistent voor DEGIRO

Een webapp die met AI (Claude) **nieuws volgt**, **trends analyseert** en **portefeuilles samenstelt** op basis van jouw voorkeur voor **defensief of offensief beleggen** en het actuele **marktrisico**. De app maakt een concrete orderlijst die je zelf in DEGIRO uitvoert.

> ⚠️ Deze app geeft informatie, geen persoonlijk financieel advies. Beleggen brengt risico's met zich mee. Controleer producten, kosten en koersen altijd zelf voordat je een order plaatst.

## Wat doet de app?

| Onderdeel | Wat het doet |
|---|---|
| **Markt** | Crashrisico-score (0–100), de belangrijkste waarschuwingssignalen en de koersontwikkeling van het afgelopen jaar. |
| **Crashrisico** | Thermometer met 10–11 signalen (zie hieronder) en een **defensief advies** voor je eigen DEGIRO-portefeuille: hoeveel aandelen afbouwen, welke orders, wat het kost, hoeveel verlies het scheelt in een crash, stop-loss-niveaus en wanneer je terug kunt naar normaal. Optioneel een AI-advies van Claude. |
| **Portefeuille** | Profiel instellen (defensief ↔ offensief, horizon, reactie op marktrisico, uitsluitingen) → portefeuillevoorstel met verwacht rendement/risico, backtest, stresstests en een **orderlijst in hele stukken** voor DEGIRO (ook als CSV). Optioneel een **AI-uitleg** van Claude. |
| **Trends** | Per product: rendement 1/3/12 maanden, 50/200-daags gemiddelde, golden cross, RSI, volatiliteit, max. daling — sorteerbaar, alles in EUR. |
| **Nieuws & AI** | Actuele koppen per product en voor de markt (Google News RSS). Claude beoordeelt sentiment per product, het algemene marktrisico en de belangrijkste thema's. |
| **DEGIRO & herbalanceren** | Importeer de **Portefeuille-CSV** uit DEGIRO en krijg koop-/verkooporders om naar je profiel te gaan. De app houdt bestaande posities waar mogelijk aan (minder omzet en kosten). |
| **Vraag de AI** | Stel vragen over je portefeuille en de markt; Claude krijgt marktregime, trends, nieuwsanalyse en je voorstel als context. |

### Hoe de portefeuille wordt samengesteld

1. **Strategische mix** uit je profiel: van zeer defensief (±25% aandelen, veel obligaties, goud, geldmarkt) tot zeer offensief (±95% aandelen). Een korte horizon maakt het profiel automatisch voorzichtiger.
2. **Tactische bijsturing**: bij verhoogde marktstress schuift een deel van aandelen/vastgoed naar geldmarkt, obligaties en goud — hoeveel bepaal je zelf met de schuif *Reactie op marktrisico*.
3. **Productkeuze en weging** met mean-variance-optimalisatie binnen de categorieën. Het verwachte rendement combineert een voorzichtige basis per categorie met momentum (zwaarder bij offensief), trend, stijlvoorkeur (offensief → groei, defensief → defensieve kwaliteit) en het AI-sentiment uit het nieuws.
4. **Praktische regels**: maximaal gewicht per product en per los aandeel, een plafond voor losse aandelen in totaal, geen mini-posities (transactiekosten) en geen producten waarvan één stuk al te duur is.

### Crashrisico en defensief advies

De crashrisico-score combineert bekende waarschuwingssignalen tot één getal van 0 tot 100:

| Signaal | Waarom |
|---|---|
| Trend wereldindex (t.o.v. 200-daags gemiddelde) en death cross | Dalende trends gaan vaker samen met grote uitschieters |
| Beweeglijkheid afgelopen maand en VIX ("angstindex") | Onrust komt in clusters |
| Daling vanaf de top en rendement afgelopen maand | Kwetsbaar sentiment, gedwongen verkopen |
| Marktbreedte (hoeveel aandelen onder hun 200d-gemiddelde) | Een smalle markt is fragiel |
| Samenhang (correlatie) tussen aandelen | In crises dalen aandelen samen en beschermt spreiding minder |
| Kredietmarkt (high-yield vs staatsobligaties) | Kredietbeleggers zijn vaak eerder dan aandelenbeleggers |
| Rentecurve VS (10 jaar − 3 maanden) | Een omgekeerde curve ging vaak vooraf aan recessies |
| Waardering S&P 500 (CAPE, Shiller-PE) | Dure markten kunnen dieper vallen; traag signaal, daarom een klein gewicht |
| Nieuwsrisico (Claude, optioneel) | Wat er in het nieuws speelt |

Niveaus: **Laag** (< 30), **Verhoogd** (30–50), **Hoog** (50–65) en **Zeer hoog** (> 65). Ook bij het gewone portefeuillevoorstel schuift de app al automatisch naar obligaties, geldmarkt en goud bij een hogere score, afhankelijk van je instelling *Reactie op marktrisico*.

Het **defensieve advies** werkt op je ingelezen DEGIRO-portefeuille, of op het voorstel bij je profiel. Per niveau verlaagt het de risicobereidheid en het maximum voor losse aandelen. Het houdt bestaande posities zoveel mogelijk aan en koopt geen nieuwe losse aandelen, zodat er alleen wordt aangepast wat nodig is. Je ziet:

- de aandelenweging voor en na, en hoeveel euro minder je verliest in een crashscenario (−30% aandelen);
- de orders met kosten (aankopen passen altijd binnen je cash plus de verkoopopbrengst);
- hoeveel verwacht rendement je per jaar inlevert zolang je defensief staat;
- concrete maatregelen, indicatieve stop-loss-niveaus voor losse aandelen en regels voor de terugkeer naar je normale profiel.

> Crashes zijn niet betrouwbaar te voorspellen. De score is een risicothermometer, geen glazen bol: te vroeg defensief worden kost rendement, en verkopen na een forse daling zet verliezen vast.

### Waardering: CAPE (Shiller-PE)

De **CAPE-ratio** is de koers gedeeld door de gemiddelde, voor inflatie gecorrigeerde winst van de afgelopen 10 jaar. De app **rekent de CAPE zelf uit**:

- **S&P 500 (maandelijks)**: uit de ruwe reeksen koers, 12-maands winst per aandeel en Amerikaanse CPI uit de dataset van Robert Shiller ([datasets/s-and-p-500](https://github.com/datasets/s-and-p-500)). Koers en winsten worden omgerekend naar geld van nu; de CAPE van een maand is de reële koers gedeeld door het gemiddelde van de reële winst over de 120 maanden *daarvoor* (Shillers conventie). Ontbreekt de winst voor de recentste maanden nog, dan wordt gemiddeld over de beschikbare maanden (minimaal 100). Ter controle vergelijkt de app de uitkomst met Shillers gepubliceerde PE10: het verschil is hooguit ~0,02 over ruim 1700 maanden.
- **S&P 500 (actueel)**: dezelfde 10-jaarswinst, maar met de laatste dagkoers van de index (^GSPC). Deze waarde gebruikt de app voor crashrisico en rendementen.
- **Per aandeel**: uit de jaarverslagen bij de SEC (10-K/20-F, via de gratis XBRL-API van data.sec.gov): beurswaarde (koers × uitstaande aandelen) gedeeld door de gemiddelde inflatiegecorrigeerde nettowinst over de laatste 10 boekjaren. Met totalen in plaats van winst per aandeel, zodat aandelensplitsingen niet storen. USD-winsten worden gecorrigeerd met de Amerikaanse CPI, EUR-winsten met de HICP van de eurozone (Eurostat). Alleen bedrijven die bij de SEC rapporteren hebben een eigen CAPE (in het standaarduniversum: Apple, Microsoft, NVIDIA, Coca-Cola, J&J, P&G, ASML en Unilever). Voor andere bedrijven voeg je een `cik` toe in `universe.json` als ze bij de SEC rapporteren.

Op het tabblad Markt staan:

- de huidige CAPE (actueel en maandcijfer, met de controle tegen Shiller), het historische percentiel en de mediaan sinds 1950, plus een grafiek;
- een tabel met de CAPE per aandeel, de gewone K/W, de reële winstgroei en het effect op het verwachte rendement;
- het impliciete rendement over 10 jaar (reëel ≈ 1/CAPE, plus een inflatie-aanname);
- de *excess CAPE yield*: het CAPE-rendement min de reële rente, als maat voor hoe aantrekkelijk aandelen zijn ten opzichte van obligaties.

De CAPE wordt op twee manieren gebruikt:

1. **Verwacht rendement**: voor aandelen met Amerikaanse blootstelling (VS 100%, wereld 70%) wordt de vaste aanname gemengd met het CAPE-rendement. Het gewicht loopt op met je horizon, tot 60% bij 10 jaar of langer. Een dure markt verlaagt zo het verwachte rendement, en de optimizer schuift binnen aandelen iets naar goedkopere regio's. Uit te zetten met *Waardering (CAPE) meewegen*.
   Voor **losse aandelen** komt daar een lichte correctie op de eigen CAPE bij: 30% × (1/CAPE aandeel − 1/CAPE markt), oplopend met de horizon en begrensd op ±3%-punt per jaar. Bewust licht, omdat de CAPE van één bedrijf veel minder zegt dan die van een index: snelle groeiers (NVIDIA, ASML) ogen altijd duur, cyclische bedrijven in een dal goedkoop.
2. **Crashrisico**: als signaal met een bescheiden gewicht. De CAPE is een slechte timer (markten kunnen jaren duur blijven), maar dure markten vallen vaak dieper.

Voor Europa, Nederland en opkomende markten is geen gratis CAPE-bron. Vul daar desgewenst zelf een actuele waarde in onder `cape_overrides` in [`app/data/valuation.json`](app/data/valuation.json); anders rekent de app voor die regio's zonder waarderingscorrectie.

### Kosten

Alle rendementen in de app zijn **netto na kosten**. Het kostenmodel ([`app/costs.py`](app/costs.py)) rekent met:

| Kostensoort | Hoe meegenomen |
|---|---|
| **Orderkosten**: commissie + € 1 handlingskosten. Aandelen Amsterdam/Brussel € 2 + € 1, VS € 1 + € 1, Xetra € 3,90 + € 1; ETF's/ETC's op elke beurs € 2 + € 1, kernselectie-ETF's (via Tradegate) € 0 + € 1 | Op elke order in de orderlijst en herbalancering. Een positie moet zo groot zijn dat de vaste kosten niet meer dan *Max. vaste orderkosten per positie* (standaard 1%) bedragen, dus bij € 3 minimaal € 300. |
| **Valutakosten** (AutoFX) bij producten in dollars | Als % van de orderwaarde. |
| **Spread** (verschil tussen bied- en laatkoers) | Als impliciete kosten: de halve spread per transactie. |
| **Lopende fondskosten (TER)** | Gaan jaarlijks van het verwachte rendement af, en dagelijks van de backtest. |
| **Herbalanceren** en **verkopen aan het eind** | Geschat en uitgesmeerd over je beleggingshorizon. |
| **Aansluitingskosten** per buitenlandse beurs (Amsterdam, Brussel en kernselectie gratis) | Gewone rekening: € 2,50 per beurs per jaar. Pensioenrekening: € 1 per beurs per maand, max. € 5 per maand. Aanname: je betaalt voor elke beurs waarop je een positie hebt. |
| **Minimale activiteitskosten** (alleen pensioenrekening) | 0,20% per jaar (0,0166% per maand) van de waarde; je echte transactiekosten tellen mee. Het deel dat niet door orders wordt gebruikt, telt mee in de kostendruk. Bij herbalanceren worden orders binnen het maandbudget niet als "te duur" overgeslagen, omdat ze niets extra kosten. |

De optimizer houdt hier zelf rekening mee: goedkopere ETF's en producten zonder valutakosten krijgen bij verder gelijke kenmerken de voorkeur, en bij een korte horizon wegen aan- en verkoopkosten zwaarder. Bij herbalanceren worden transacties overgeslagen die meer kosten dan ze opleveren.

Kies in het profiel je **rekeningsoort** (Basic/Active/Trader of Pensioen). De orderkosten zijn gelijk, de vaste kosten verschillen.

De tarieven komen uit de officiële DEGIRO-tarievenoverzichten ([gewone rekening](https://www.degiro.nl/data/pdf/Tarievenoverzicht.pdf), [pensioenrekening](https://www.degiro.nl/data/pdf/Tarievenoverzicht_DEGIRO_Pensioenrekening.pdf)), geldig vanaf 29-10-2026, en staan in [`app/data/fees.json`](app/data/fees.json). Spreads zijn schattingen. De kernselectie-ETF's zitten niet in het tarievenoverzicht: zet de ISIN's van ETF's die je via Tradegate in de kernselectie koopt onder `core_selection.isins`. Controleer ook de TER per product in `universe.json` (voor Xetra-Gold is dat het DEGIRO-bewaarloon van 0,025% per maand + btw).

### Waarom geen automatisch handelen in DEGIRO?

DEGIRO biedt **geen officiële API** voor particulieren. Onofficiële koppelingen vragen om je inloggegevens (en 2FA) en kunnen in strijd zijn met de voorwaarden. Daarom werkt deze app met de **CSV-export** en een **orderlijst** die je zelf plaatst. Je account blijft dus volledig van jou.

## Installatie

Vereist: Python 3.11 of nieuwer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # vul ANTHROPIC_API_KEY in
uvicorn app.main:app --reload
```

Open daarna <http://localhost:8000>.

**AI-sleutel:** maak een API-sleutel aan in de [Claude Console](https://console.anthropic.com) en zet die in `.env` als `ANTHROPIC_API_KEY`. Zonder sleutel werkt alles behalve de AI-functies (nieuwsanalyse, uitleg en vraagbaak). Standaardmodel: `claude-opus-5-5` (instelbaar via `CLAUDE_MODEL`).

**Offline of demo:** met `DEMO_MODE=true` gebruikt de app synthetische koersen en nieuws.

### DEGIRO-portefeuille exporteren

In de DEGIRO-webtrader: **Portefeuille** → **Exporteren** → **CSV**. Upload dat bestand op het tabblad *DEGIRO & herbalanceren*. Producten die niet in het universum staan, laat de app bij herbalanceren met rust.

## Configuratie

| Variabele | Standaard | Betekenis |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | Sleutel voor Claude |
| `CLAUDE_MODEL` | `claude-opus-5-5` | Claude-model |
| `AI_ENABLED` | `true` | AI-functies aan/uit |
| `DEMO_MODE` | `false` | Synthetische data |
| `NEWS_LANGUAGE` | `nl` | `nl` of `en` |
| `RISK_FREE_RATE` | `0.025` | Risicovrije rente voor de Sharpe-ratio |
| `PRICE_HISTORY_PERIOD` | `3y` | Koershistorie |
| `SEC_USER_AGENT` | `finance-webapp research tool` | User-Agent voor de SEC-API (jaarverslagen). De SEC vraagt om contactgegevens; vul desgewenst je eigen naam en e-mailadres in |

### Beleggingsuniversum aanpassen

De producten staan in [`app/data/universe.json`](app/data/universe.json): brede ETF's (MSCI World, All-World, S&P 500, Euro Stoxx 50, opkomende markten, Nasdaq 100, high dividend), obligatie-ETF's, vastgoed, goud, geldmarkt en een aantal NL/VS-aandelen. Voeg producten toe met hun Yahoo Finance-ticker en ISIN. Controleer zelf of een product bij DEGIRO verhandelbaar is (en of het in de kernselectie valt).

## Architectuur

```
app/
  main.py           FastAPI-endpoints + statische frontend
  market.py         Koersen via Yahoo Finance (yfinance), omgerekend naar EUR, plus VIX, rentes en kredietindicatoren
  news.py           Nieuws via Google News RSS (per product + algemeen)
  analytics.py      Trendindicatoren, marktregime, risicomaatstaven, stresstests
  costs.py          Kostenmodel: orderkosten, valutakosten, spread, TER
  crash.py          Crashrisico-score en defensief advies
  valuation.py      CAPE (Shiller-PE): zelf berekenen, actuele CAPE, kerncijfers, rendementscorrectie
  fundamentals.py   CAPE per aandeel uit SEC-jaarverslagen (nettowinst, aandelen, inflatiecorrectie)
  portfolio.py      Profiel → strategische/tactische mix → optimalisatie → orders / herbalancering
  ai.py             Claude: nieuwsanalyse (structured output), portefeuille-uitleg, vraagbaak
  degiro_import.py  Parser voor de DEGIRO Portefeuille-CSV (NL/EN)
  data/universe.json  Producten (ticker, ISIN, TER, ...)
  data/fees.json      Tarieven (orderkosten per beurs, kernselectie, AutoFX, spreads)
  data/valuation.json CAPE-instellingen (regio's, handmatige CAPE per regio, inflatie-aanname)
static/             HTML/CSS/JS-frontend (Chart.js)
tests/              pytest (offline, zonder AI-kosten)
```

API-documentatie (Swagger) staat op <http://localhost:8000/docs> zodra de server draait.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

De tests draaien offline op demo-data; de AI-aanroepen worden gesimuleerd.

## Beperkingen

- Koersen van Yahoo Finance zijn gratis maar onofficieel en soms vertraagd of tijdelijk niet beschikbaar (de app valt dan terug op de cache).
- De CAPE per aandeel gebruikt de laatste 10 *boekjaren* (geen kwartaalcijfers) en de nettowinst zoals gerapporteerd, inclusief eenmalige posten. Bedrijven zonder SEC-rapportage hebben geen eigen CAPE.
- Verwachte rendementen zijn grove schattingen; backtests met de huidige gewichten kijken achteruit en voorspellen niets.
- Belasting (box 3) en dividendbelasting worden niet meegerekend. Transactie-, valuta-, spread- en fondskosten wel, maar op basis van aanpasbare schattingen.
- AI-analyses kunnen fouten bevatten. Gebruik ze als tweede mening, niet als beslissing.
