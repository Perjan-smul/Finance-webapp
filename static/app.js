// Frontend van de AI Beleggingsassistent (vanilla JS + Chart.js)

const $ = (sel) => document.querySelector(sel);
const state = { universe: null, trends: null, proposal: null, holdings: null, cash: 0, chat: [], analysis: null, charts: {} };

const CLASS_LABELS = { equity: "Aandelen", bonds: "Obligaties", real_estate: "Vastgoed", gold: "Goud", cash: "Geldmarkt" };
const CLASS_COLORS = { equity: "#4f8cff", bonds: "#2fbf71", real_estate: "#b07cff", gold: "#f5c542", cash: "#8b93a7" };
const PALETTE = ["#4f8cff", "#2fbf71", "#f5a623", "#ef5350", "#b07cff", "#26c6da", "#f5c542", "#ec407a", "#8d6e63", "#9ccc65"];

// ---------------------------------------------------------------- helpers
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const pct = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(d)}%`);
const signPct = (x, d = 1) => (x === null || x === undefined ? "–" : `<span class="${x >= 0 ? "pos" : "neg"}">${x >= 0 ? "+" : ""}${(x * 100).toFixed(d)}%</span>`);
const eur = (x) => (x === null || x === undefined ? "–" : new Intl.NumberFormat("nl-NL", { style: "currency", currency: "EUR" }).format(x));
const num = (x, d = 2) => (x === null || x === undefined ? "–" : Number(x).toLocaleString("nl-NL", { minimumFractionDigits: d, maximumFractionDigits: d }));
const spinner = (txt) => `<span class="spinner"></span>${esc(txt)}`;

function trendTag(label) {
  const cls = /opwaarts/i.test(label) ? "up" : /neerwaarts/i.test(label) ? "down" : "side";
  return `<span class="tag ${cls}">${esc(label)}</span>`;
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {},
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return data;
}

// Minimale, veilige Markdown-weergave (alles wordt eerst ge-escaped)
function md(text) {
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  for (let line of lines) {
    line = line.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*(?!\s)(.+?)\*/g, "$1<i>$2</i>");
    const h = line.match(/^#{1,4}\s+(.*)/);
    const li = line.match(/^\s*[-*•]\s+(.*)/) || line.match(/^\s*\d+\.\s+(.*)/);
    if (li) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${li[1]}</li>`;
      continue;
    }
    if (inList) { html += "</ul>"; inList = false; }
    if (h) html += `<h3>${h[1]}</h3>`;
    else if (line.trim()) html += `<p>${line}</p>`;
  }
  if (inList) html += "</ul>";
  return html;
}

function chart(id, config) {
  if (state.charts[id]) state.charts[id].destroy();
  if (typeof Chart === "undefined") return; // CDN niet bereikbaar
  Chart.defaults.color = "#8b93a7";
  Chart.defaults.borderColor = "#2a3350";
  state.charts[id] = new Chart(document.getElementById(id), config);
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll("#tabs button").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${btn.dataset.tab}`));
    if (btn.dataset.tab === "nieuws" && !state.newsLoaded) loadNews();
  })
);

// ---------------------------------------------------------------- status & markt
async function loadStatus() {
  try {
    const s = await api("/api/status");
    const src = { yahoo: "Yahoo Finance", cache: "cache (offline)", demo: "DEMO-data" }[s.data_source] || s.data_source;
    const aiTxt = s.ai.enabled ? (s.ai.credentials_in_env ? `AI: ${s.ai.model}` : "AI: geen API-sleutel gevonden") : "AI uit";
    $("#status").innerHTML = `Koersen t/m ${esc(s.as_of)} <span class="pill">${esc(src)}</span><span class="pill">${esc(aiTxt)}</span>`;
  } catch (e) {
    $("#status").innerHTML = `<span class="error">${esc(e.message)}</span>`;
  }
}

function renderRegime(regime) {
  const cls = { groen: "pos", oranje: "", rood: "neg" }[regime.color] ?? "";
  $("#regime-label").innerHTML = `<span class="${cls}">${esc(regime.label)}</span> <span class="muted small">(${(regime.stress * 100).toFixed(0)}/100)</span>`;
  renderCrash(regime);
  $("#regime-detail").textContent = `${regime.benchmark_below_sma200 ? "Index onder" : "Index boven"} 200-daags gemiddelde · vol ${pct(regime.benchmark_volatility, 0)} · ${pct(regime.benchmark_drawdown)} vanaf top`;
  $("#regime-components").innerHTML = Object.entries(regime.components)
    .map(([k, v]) => `<div class="bar"><span>${esc(k)}</span><div class="track"><div class="fill" style="width:${(v * 100).toFixed(0)}%"></div></div><span class="num">${(v * 100).toFixed(0)}</span></div>`)
    .join("");
}

async function loadTrends(refresh = false) {
  const t = await api(`/api/trends${refresh ? "?refresh=true" : ""}`);
  state.trends = t;
  renderRegime(t.regime);
  const bench = t.instruments.find((i) => i.ticker === t.regime.benchmark);
  if (bench) {
    $("#bench-ret").innerHTML = signPct(bench.return_12m);
    $("#bench-detail").innerHTML = `12 mnd · 1 mnd ${signPct(bench.return_1m)} · ${trendTag(bench.trend_label)}`;
  }
  const show = ["IWDA.AS", "CSPX.AS", "CSX5.AS", "EMIM.AS", "IEAG.AS", "4GLD.DE"].filter((x) => t.chart.series[x]);
  chart("market-chart", {
    type: "line",
    data: {
      labels: t.chart.dates,
      datasets: show.map((tk, i) => ({
        label: t.instruments.find((x) => x.ticker === tk)?.name || tk,
        data: t.chart.series[tk], borderColor: PALETTE[i], pointRadius: 0, borderWidth: 1.6, tension: 0.2,
      })),
    },
    options: { interaction: { mode: "index", intersect: false }, scales: { x: { ticks: { maxTicksLimit: 8 } } } },
  });
  renderTrendsTable(t.instruments);
}

function renderTrendsTable(rows) {
  const cols = [
    ["name", "Product"], ["asset_class", "Categorie"], ["last", "Koers €", "num"], ["return_1m", "1 mnd", "num"],
    ["return_3m", "3 mnd", "num"], ["return_12m", "12 mnd", "num"], ["volatility_1y", "Vol 1j", "num"],
    ["max_drawdown_1y", "Max daling 1j", "num"], ["rsi14", "RSI", "num"], ["trend_label", "Trend"],
  ];
  const table = $("#trends-table");
  const render = (data) => {
    table.innerHTML = `<tr>${cols.map(([k, l, c]) => `<th data-k="${k}" class="${c || ""}">${l}</th>`).join("")}</tr>` +
      data.map((r) => `<tr>
        <td><b>${esc(r.name)}</b><br><span class="muted small">${esc(r.ticker)} · ${esc(r.type)} · ${esc(r.exchange)}</span></td>
        <td>${esc(CLASS_LABELS[r.asset_class])}<br><span class="muted small">${esc(r.sector)}</span></td>
        <td class="num">${num(r.last)}</td><td class="num">${signPct(r.return_1m)}</td><td class="num">${signPct(r.return_3m)}</td>
        <td class="num">${signPct(r.return_12m)}</td><td class="num">${pct(r.volatility_1y)}</td><td class="num">${signPct(r.max_drawdown_1y)}</td>
        <td class="num ${r.rsi14 > 70 ? "neg" : r.rsi14 < 30 ? "pos" : ""}">${num(r.rsi14, 0)}</td><td>${trendTag(r.trend_label)}</td></tr>`).join("");
    table.querySelectorAll("th").forEach((th) => th.addEventListener("click", () => {
      const k = th.dataset.k;
      const dir = table.dataset.sort === k ? -1 : 1;
      table.dataset.sort = dir === 1 ? k : "";
      render([...data].sort((a, b) => (a[k] > b[k] ? dir : a[k] < b[k] ? -dir : 0)));
    }));
  };
  render(rows);
}

async function loadValuation() {
  try {
    const v = await api("/api/valuation");
    const kpi = (label, value, sub) => `<div class="cost-item"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub}</div></div>`;
    $("#cape-kpis").innerHTML = [
      kpi("CAPE nu", `<span class="${v.percentile_since_1950 > 0.8 ? "neg" : v.percentile_since_1950 < 0.3 ? "pos" : ""}">${num(v.cape, 1)}</span>`, `${pct(v.percentile_since_1950, 0)}-percentiel sinds 1950 · mediaan ${num(v.median_since_1950, 1)}` + (v.cape_live ? ` · met dagkoers ${esc(v.live_date)}` : "")),
      kpi("Impliciet rendement 10 jr", pct(v.expected_nominal_return_10y), `reëel ${pct(v.expected_real_return_10y)} (1/CAPE) + ${pct(v.settings.inflation_assumption, 0)} inflatie`),
      kpi("Excess CAPE yield", v.excess_cape_yield === null ? "–" : pct(v.excess_cape_yield), "CAPE-rendement min reële rente: hoe aantrekkelijk aandelen zijn t.o.v. obligaties"),
    ].join("");
    const chk = v.check_vs_shiller;
    $("#cape-method").innerHTML =
      (v.cape_live ? `Actueel: S&amp;P 500 ${num(v.live_price, 0)} (${esc(v.live_date)}) ÷ gemiddelde reële winst ${num(v.real_earnings_10y_avg, 1)} = <b>${num(v.cape_live, 1)}</b>. Laatste maandcijfer: ${num(v.cape_monthly, 1)}. ` : `Laatste maandcijfer: ${num(v.cape_monthly, 1)}. `) +
      `Winstcijfers t/m ${esc(v.earnings_as_of || "–")}.` +
      (chk ? ` Controle: onze berekening ${num(chk.computed_latest, 2)} vs. Shillers gepubliceerde PE10 ${num(chk.published_latest, 2)} (max. verschil ${num(chk.max_abs_diff, 3)} over ${chk.months_compared} maanden).` : "");
    renderStockCapes(v.stocks || []);
    const median = v.history.map(() => v.median_since_1950);
    chart("cape-chart", {
      type: "line",
      data: {
        labels: v.history.map((x) => x.date),
        datasets: [
          { label: "CAPE", data: v.history.map((x) => x.cape), borderColor: "#4f8cff", pointRadius: 0, borderWidth: 1.8, tension: 0.2 },
          { label: "Mediaan sinds 1950", data: median, borderColor: "#8b93a7", borderDash: [4, 3], pointRadius: 0, borderWidth: 1.2 },
        ],
      },
      options: { interaction: { mode: "index", intersect: false }, scales: { x: { ticks: { maxTicksLimit: 8 } } } },
    });
  } catch (err) {
    $("#cape-kpis").innerHTML = `<span class="muted">CAPE niet beschikbaar: ${esc(err.message)}</span>`;
  }
}

function renderStockCapes(rows) {
  if (!rows.length) {
    $("#stock-cape-table").innerHTML = `<tr><td class="muted">Geen jaarcijfers beschikbaar (SEC niet bereikbaar?).</td></tr>`;
    return;
  }
  const bn = (x) => (x === null || x === undefined ? "–" : `€${num(x / 1e9, 0)} mld`);
  $("#stock-cape-table").innerHTML =
    `<tr><th>Aandeel</th><th class="num">CAPE</th><th class="num">K/W (laatste jaar)</th><th class="num">Reële winstgroei/jr</th><th class="num">Beurswaarde</th><th class="num">Gem. reële winst</th><th>Boekjaren</th><th class="num">Effect op verwacht rendement*</th></tr>` +
    rows.map((r) => `<tr>
      <td><b>${esc(r.ticker)}</b> <span class="muted">${esc(r.name)}</span></td>
      <td class="num">${r.cape === null ? `<span class="muted" title="${esc(r.note || "")}">n.v.t.</span>` : num(r.cape, 1)}</td>
      <td class="num">${r.pe === null ? "–" : num(r.pe, 1)}</td>
      <td class="num">${r.real_earnings_growth === null ? "–" : pct(r.real_earnings_growth)}</td>
      <td class="num">${bn(r.market_cap_eur)}</td>
      <td class="num">${bn(r.avg_real_earnings_eur)}</td>
      <td class="muted small">${esc(r.first_year.slice(0, 4))}–${esc(r.last_year.slice(0, 4))} (${r.years}) · ${esc(r.reporting_currency)} · ${esc(r.inflation_index)}</td>
      <td class="num ${r.adjustment_10y > 0 ? "pos" : r.adjustment_10y < 0 ? "neg" : ""}">${r.adjustment_10y > 0 ? "+" : ""}${pct(r.adjustment_10y, 2)}</td>
    </tr>`).join("") +
    `<tr><td colspan="8" class="muted small">* bij 10 jaar horizon, t.o.v. markt-CAPE ${num(rows[0].reference_cape, 1)}; bovenop de correctie voor de marktwaardering.</td></tr>`;
}

$("#refresh-prices").addEventListener("click", async (e) => {
  e.target.disabled = true;
  try { await loadTrends(true); await loadStatus(); } catch (err) { alert(err.message); }
  e.target.disabled = false;
});

// ---------------------------------------------------------------- profiel & portefeuille
const APPETITE_LABELS = [[20, "Zeer defensief"], [40, "Defensief"], [60, "Neutraal"], [80, "Offensief"], [101, "Zeer offensief"]];
const form = $("#profile-form");
form.risk_appetite.addEventListener("input", () => ($("#appetite-label").textContent = APPETITE_LABELS.find(([l]) => +form.risk_appetite.value < l)[1]));
form.market_risk_sensitivity.addEventListener("input", () => ($("#sens-label").textContent = form.market_risk_sensitivity.value));

function readProfile() {
  const p = {
    risk_appetite: +form.risk_appetite.value,
    market_risk_sensitivity: +form.market_risk_sensitivity.value,
    horizon_years: +form.horizon_years.value,
    amount: +form.amount.value,
    max_position: +form.max_position.value / 100,
    max_single_stock: +form.max_single_stock.value / 100,
    max_fixed_cost_pct: +form.max_fixed_cost_pct.value,
    allow_single_stocks: form.allow_single_stocks.checked,
    use_ai_sentiment: form.use_ai_sentiment.checked,
    use_valuation: form.use_valuation.checked,
    account_type: form.account_type.value,
    excluded_sectors: [...form.excluded_sectors.selectedOptions].map((o) => o.value),
  };
  localStorage.setItem("profile", JSON.stringify(p));
  return p;
}

function restoreProfile() {
  const p = JSON.parse(localStorage.getItem("profile") || "null");
  if (!p) return;
  form.risk_appetite.value = p.risk_appetite;
  form.market_risk_sensitivity.value = p.market_risk_sensitivity;
  form.horizon_years.value = p.horizon_years;
  form.amount.value = p.amount;
  form.max_position.value = Math.round(p.max_position * 100);
  form.max_single_stock.value = Math.round(p.max_single_stock * 100);
  if (p.max_fixed_cost_pct) form.max_fixed_cost_pct.value = p.max_fixed_cost_pct;
  form.allow_single_stocks.checked = p.allow_single_stocks;
  form.use_ai_sentiment.checked = p.use_ai_sentiment;
  if (p.use_valuation !== undefined) form.use_valuation.checked = p.use_valuation;
  if (p.account_type) form.account_type.value = p.account_type;
  [...form.excluded_sectors.options].forEach((o) => (o.selected = p.excluded_sectors.includes(o.value)));
  form.risk_appetite.dispatchEvent(new Event("input"));
  form.market_risk_sensitivity.dispatchEvent(new Event("input"));
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = form.querySelector("button[type=submit]");
  btn.disabled = true;
  $("#portfolio-empty").hidden = false;
  $("#portfolio-empty").innerHTML = spinner(form.use_ai_sentiment.checked ? "Portefeuille samenstellen (incl. AI-nieuwsanalyse, kan even duren)…" : "Portefeuille samenstellen…");
  try {
    state.proposal = await api("/api/portfolio", { method: "POST", body: JSON.stringify(readProfile()) });
    renderProposal(state.proposal);
  } catch (err) {
    $("#portfolio-empty").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
  btn.disabled = false;
});

function renderProposal(p) {
  $("#portfolio-empty").hidden = true;
  $("#portfolio-result").hidden = false;
  $("#explain-card").hidden = true;
  $("#p-label").textContent = p.profile_label;
  $("#p-shift").textContent = p.tactical_shift > 0.001
    ? `Marktrisico ${p.regime.label.toLowerCase()}: ${pct(p.tactical_shift)} uit aandelen geschoven`
    : `Marktrisico ${p.regime.label.toLowerCase()}: geen tactische aanpassing`;
  $("#p-ret").textContent = pct(p.expected.return);
  $("#p-ret-gross").textContent = `bruto ${pct(p.expected.return_gross)} − kosten ${pct(p.costs.annual_drag, 2)} per jaar` +
    (p.valuation ? ` · incl. CAPE-correctie (CAPE ${num(p.valuation.cape, 1)})` : "");
  $("#p-vol").textContent = pct(p.expected.volatility);
  $("#p-bad").textContent = `Slecht jaar (1 op 20): ${pct(p.expected.bad_year_95)}`;
  $("#p-dd").innerHTML = signPct(p.historical.max_drawdown);
  $("#p-hist").textContent = `grootste daling · rendement ${pct(p.historical.expected_return_hist)}/jr na kosten (bruto ${pct(p.historical.expected_return_hist_gross)}) · beta ${num(p.historical.beta)}`;

  const c = p.costs;
  const item = (label, value, sub) => `<div class="cost-item"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub}</div></div>`;
  $("#costs-summary").innerHTML = [
    item("Eenmalig bij aankoop", eur(c.entry.total), `${pct(c.entry.pct, 2)} · orderkosten ${eur(c.entry.fixed)} · valuta ${eur(c.entry.fx)} · spread ${eur(c.entry.spread)}`),
    item("Lopende fondskosten (TER)", `${pct(c.ter_weighted, 2)} per jaar`, `≈ ${eur(c.ter_eur_per_year)} per jaar, gaat van het rendement af`),
    item("Herbalanceren (schatting)", `${eur(c.annual_rebalance_estimate)} per jaar`, `+ verkoop aan het eind ≈ ${eur(c.exit_estimate)}`),
    item("Vaste rekeningkosten", `${eur(c.annual_connectivity + c.min_activity.topup_per_year)} per jaar`,
      `${esc(c.account_label)} · aansluitingskosten buitenlandse beurzen ${eur(c.annual_connectivity)}` +
      (c.min_activity.pct_per_year > 0 ? ` · minimale activiteitskosten ${pct(c.min_activity.pct_per_year, 2)} = ${eur(c.min_activity.per_year)}/jr, waarvan ${eur(c.min_activity.topup_per_year)} niet door orders gebruikt` : "")),
    item(`Kosteneffect over ${c.horizon_years} jaar`, eur(c.horizon_cost_eur), `minder eindvermogen t.o.v. zonder kosten`),
  ].join("");
  $("#costs-note").textContent = `Totale kostendruk ≈ ${pct(c.annual_drag, 2)} per jaar (TER + aan- en verkoopkosten uitgesmeerd over je horizon + herbalanceren + vaste rekeningkosten). Orderkosten: commissie + € 1 handlingskosten. Tarieven: ${c.source}; aan te passen in app/data/fees.json.` +
    (c.min_activity.pct_per_year > 0 ? ` Pensioenrekening: je betaalt elke maand minimaal ${eur(c.min_activity.per_month)} aan transactiekosten; orders tot dat bedrag kosten dus niets extra.` : "");

  const classes = Object.keys(p.realized_mix);
  chart("mix-chart", {
    type: "doughnut",
    data: { labels: classes.map((c) => CLASS_LABELS[c]), datasets: [{ data: classes.map((c) => +(p.realized_mix[c] * 100).toFixed(1)), backgroundColor: classes.map((c) => CLASS_COLORS[c]), borderWidth: 0 }] },
    options: { plugins: { legend: { position: "right" }, tooltip: { callbacks: { label: (c) => `${c.label}: ${c.raw}%` } } } },
  });
  $("#mix-note").innerHTML = "Strategisch → na marktrisico: " + Object.keys(p.strategic_mix)
    .map((c) => `${CLASS_LABELS[c]} ${pct(p.strategic_mix[c], 0)} → ${pct(p.tactical_mix[c], 0)}`).join(" · ");

  if (p.historical.history) {
    chart("backtest-chart", {
      type: "line",
      data: {
        labels: p.historical.history.map((x) => x.date),
        datasets: [
          { label: "Deze portefeuille", data: p.historical.history.map((x) => x.value), borderColor: "#4f8cff", pointRadius: 0, borderWidth: 2 },
          { label: "MSCI World", data: (p.historical.benchmark_history || []).map((x) => x.value), borderColor: "#8b93a7", pointRadius: 0, borderWidth: 1.4, borderDash: [4, 3] },
        ],
      },
      options: { interaction: { mode: "index", intersect: false }, scales: { x: { ticks: { maxTicksLimit: 6 } } } },
    });
  }

  $("#positions-table").innerHTML = `<tr><th>Product</th><th>Categorie</th><th class="num">Gewicht</th><th>Trend</th><th class="num">12 mnd</th><th class="num">Vol</th><th class="num">AI-sentiment</th></tr>` +
    p.positions.map((x) => `<tr>
      <td><b>${esc(x.name)}</b><br><span class="muted small">${esc(x.ticker)} · ${esc(x.isin)} · ${esc(x.type)}</span></td>
      <td>${esc(x.asset_class_label)}<br><span class="muted small">${esc(x.sector)}</span></td>
      <td class="num"><b>${pct(x.weight)}</b></td><td>${trendTag(x.trend_label)}</td>
      <td class="num">${signPct(x.return_12m)}</td><td class="num">${pct(x.volatility_1y)}</td>
      <td class="num">${x.sentiment === null || x.sentiment === undefined ? "–" : signPct(x.sentiment, 0).replace("%", "")}</td></tr>`).join("");

  const o = p.orders;
  const costTip = (k) => `orderkosten ${eur(k.fixed)} + valuta ${eur(k.fx)} + spread ${eur(k.spread)}`;
  $("#orders-table").innerHTML = `<tr><th>Actie</th><th>Product</th><th>ISIN</th><th>Beurs</th><th class="num">Aantal</th><th class="num">Koers (€)</th><th class="num">Bedrag</th><th class="num">Kosten</th><th></th></tr>` +
    o.orders.map((x) => `<tr><td><span class="tag up">${esc(x.action)}</span></td><td>${esc(x.name)}</td><td>${esc(x.isin)}</td><td>${esc(x.exchange)}</td>
      <td class="num"><b>${x.quantity}</b></td><td class="num">${num(x.price_eur)}</td><td class="num">${eur(x.value_eur)}</td>
      <td class="num" title="${esc(costTip(x.costs))}">${x.quantity ? eur(x.costs.total) : "–"}${x.value_eur && x.costs.total / x.value_eur > 0.01 ? ' <span class="tag down">hoog</span>' : ""}</td>
      <td class="muted small">${esc(x.note)}</td></tr>`).join("");
  $("#orders-summary").innerHTML = `Belegd: <b>${eur(o.invested)}</b> · order- en valutakosten: <b>${eur(o.fees)}</b> · spread (impliciet): ${eur(o.spread_costs)} · resterend als cash: <b>${eur(o.cash_left)}</b>. DEGIRO koopt alleen hele stukken. Koersen zijn indicatief; USD-aandelen worden in dollars verhandeld (valutakosten). Data per ${esc(p.as_of)}.`;

  $("#stress-table").innerHTML = `<tr><th>Scenario</th><th class="num">Effect op portefeuille</th><th class="num">In euro's</th></tr>` +
    p.stress_tests.map((s) => `<tr><td>${esc(s.scenario)}</td><td class="num">${signPct(s.impact)}</td><td class="num">${eur(s.impact * p.profile.amount)}</td></tr>`).join("");
}

$("#orders-csv").addEventListener("click", () => {
  if (!state.proposal) return;
  const rows = [["Actie", "Product", "ISIN", "Ticker", "Beurs", "Aantal", "Koers EUR", "Bedrag EUR", "Geschatte kosten EUR"]]
    .concat(state.proposal.orders.orders.map((o) => [o.action, o.name, o.isin, o.ticker, o.exchange, o.quantity, o.price_eur, o.value_eur, o.costs.total]));
  const csv = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(";")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "orders-degiro.csv";
  a.click();
});

$("#explain-btn").addEventListener("click", async (e) => {
  e.target.disabled = true;
  $("#explain-card").hidden = false;
  $("#portfolio-result").hidden = false;
  $("#explain-text").innerHTML = spinner("Claude analyseert je portefeuille…");
  try {
    const r = await api("/api/portfolio/explain", { method: "POST", body: JSON.stringify(readProfile()) });
    $("#explain-text").innerHTML = md(r.explanation);
  } catch (err) {
    $("#explain-text").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
  e.target.disabled = false;
});

// ---------------------------------------------------------------- nieuws
async function loadNews() {
  state.newsLoaded = true;
  try {
    const n = await api("/api/news");
    state.news = n;
    const sel = $("#news-filter");
    sel.innerHTML = `<option value="">Alles</option><option value="MARKT">Algemeen marktnieuws</option>` +
      state.universe.instruments.map((i) => `<option value="${esc(i.ticker)}">${esc(i.name)}</option>`).join("");
    renderNews();
  } catch (err) {
    $("#news-list").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
}

function renderNews() {
  const f = $("#news-filter").value;
  const names = Object.fromEntries(state.universe.instruments.map((i) => [i.ticker, i.name]));
  const items = Object.entries(state.news).filter(([k]) => !f || k === f).flatMap(([, v]) => v)
    .sort((a, b) => (b.published || "").localeCompare(a.published || ""));
  const seen = new Set();
  $("#news-list").innerHTML = items.filter((i) => !seen.has(i.title) && seen.add(i.title)).slice(0, 150).map((i) => `
    <div class="news-item">
      ${i.link ? `<a href="${esc(i.link)}" target="_blank" rel="noopener noreferrer">${esc(i.title)}</a>` : esc(i.title)}
      <div class="news-meta"><span class="tag">${esc(i.tag === "MARKT" ? "Markt" : names[i.tag] || i.tag)}</span> ${esc(i.source)} · ${i.published ? new Date(i.published).toLocaleString("nl-NL") : ""}</div>
    </div>`).join("") || `<span class="muted">Geen nieuws gevonden.</span>`;
}
$("#news-filter").addEventListener("change", renderNews);

$("#analyze-btn").addEventListener("click", async (e) => {
  e.target.disabled = true;
  $("#analysis").innerHTML = spinner("Claude leest het nieuws… (kan een minuut duren)");
  try {
    const a = await api("/api/ai/news-analysis", { method: "POST" });
    state.analysis = a;
    renderAnalysis(a);
    await loadTrends(); // regime opnieuw tonen
  } catch (err) {
    $("#analysis").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
  e.target.disabled = false;
});

function renderAnalysis(a) {
  const names = Object.fromEntries(state.universe.instruments.map((i) => [i.ticker, i.name]));
  $("#ai-sent").innerHTML = signPct(a.market_sentiment, 0).replace("%", "");
  $("#ai-sent-detail").textContent = `Sentiment −100…+100 · nieuwsrisico ${(a.market_risk * 100).toFixed(0)}/100 · ${a.generated_at}`;
  $("#analysis").classList.remove("muted");
  $("#analysis").innerHTML = `
    <p>${esc(a.market_summary)}</p>
    <p class="muted small">Nieuwsrisico: <b>${(a.market_risk * 100).toFixed(0)}/100</b> · sentiment: <b>${(a.market_sentiment * 100).toFixed(0)}</b> · ${esc(a.generated_at)}</p>
    <h3>Thema's</h3>
    <table>${a.themes.map((t) => `<tr><td><b>${esc(t.theme)}</b></td><td><span class="tag ${t.impact === "positief" ? "up" : t.impact === "negatief" ? "down" : "side"}">${esc(t.impact)}</span></td><td>${esc(t.explanation)}</td></tr>`).join("")}</table>
    <h3 style="margin-top:14px">Per product</h3>
    <table><tr><th>Product</th><th class="num">Sentiment</th><th class="num">Zekerheid</th><th>Toelichting</th></tr>
    ${[...a.instruments].sort((x, y) => y.sentiment - x.sentiment).map((i) => `<tr><td>${esc(names[i.ticker] || i.ticker)}</td><td class="num">${signPct(i.sentiment, 0).replace("%", "")}</td><td class="num">${pct(i.confidence, 0)}</td><td>${esc(i.summary)}</td></tr>`).join("")}</table>`;
}

// ---------------------------------------------------------------- crashrisico
function renderCrash(r) {
  if (!r.indicators) return;
  $("#crash-needle").style.left = `${Math.min(100, Math.max(0, r.score))}%`;
  const cls = { groen: "pos", oranje: "", rood: "neg" }[r.color] ?? "";
  $("#crash-score").innerHTML = `<span class="${cls}">${esc(r.label)}</span> · ${r.score}/100`;
  $("#crash-warnings").textContent = r.warnings.length ? `Rode signalen: ${r.warnings.join(", ")}` : "Geen rode signalen.";
  $("#crash-table").innerHTML = `<tr><th>Signaal</th><th>Waarde</th><th class="num">Score</th><th class="num">Gewicht</th><th>Wat zegt het?</th></tr>` +
    [...r.indicators].sort((a, b) => b.score * b.weight - a.score * a.weight).map((i) => `<tr>
      <td><span class="dot ${esc(i.status)}"></span><b>${esc(i.name)}</b></td><td>${esc(i.value)}</td>
      <td class="num">${(i.score * 100).toFixed(0)}</td><td class="num">${(i.weight * 100).toFixed(0)}%</td>
      <td class="muted small">${esc(i.explanation)}</td></tr>`).join("");
}

function crashRequest() {
  return JSON.stringify({ profile: readProfile(), holdings: state.holdings || {}, cash: state.cash || 0 });
}

$("#crash-advice-btn").addEventListener("click", async (e) => {
  e.target.disabled = true;
  const box = $("#crash-advice");
  box.hidden = false;
  $("#ca-measures").innerHTML = `<li>${spinner("Advies berekenen…")}</li>`;
  try {
    const a = await api("/api/crash/advice", { method: "POST", body: crashRequest() });
    renderCrash(a.risk);
    renderCrashAdvice(a);
  } catch (err) {
    $("#ca-measures").innerHTML = `<li class="error">${esc(err.message)}</li>`;
  }
  e.target.disabled = false;
});

function renderCrashAdvice(a) {
  const b = a.before, f = a.after;
  $("#ca-equity").textContent = `${pct(b.equity, 0)} → ${pct(f.equity, 0)}`;
  $("#ca-equity-sub").textContent = `losse aandelen ${pct(b.single_stocks, 0)} → ${pct(f.single_stocks, 0)} · basis: ${a.basis}`;
  $("#ca-crash").innerHTML = `${eur(b.crash_impact_eur)} → ${eur(f.crash_impact_eur)}`;
  $("#ca-crash-sub").innerHTML = `<span class="pos">${eur(a.protection_eur)} minder verlies</span> op ${eur(a.total_value)}`;
  $("#ca-costs").textContent = eur(a.costs.total);
  $("#ca-costs-sub").textContent = `${a.orders.length} orders · orderkosten ${eur(a.costs.fees)} + spread ${eur(a.costs.spread)}`;
  $("#ca-giveup").textContent = a.return_giveup_eur_per_year === null ? "–" : eur(a.return_giveup_eur_per_year);
  $("#ca-measures").innerHTML = a.measures.map((m) => `<li>${esc(m)}</li>`).join("");
  $("#ca-reentry").innerHTML = a.reentry_rules.map((m) => `<li>${esc(m)}</li>`).join("");
  $("#ca-stops").innerHTML = a.stop_losses.length
    ? `<tr><th>Aandeel</th><th class="num">Koers €</th><th class="num">Stop-loss €</th><th class="num">Afstand</th></tr>` +
      a.stop_losses.map((x) => `<tr><td>${esc(x.name)}</td><td class="num">${num(x.price_eur)}</td><td class="num">${num(x.stop_price_eur)}</td><td class="num">−${pct(x.stop_pct, 0)}</td></tr>`).join("")
    : `<tr><td class="muted">Geen losse aandelen in de defensieve portefeuille.</td></tr>`;
  const classes = [...new Set([...Object.keys(b.mix), ...Object.keys(f.mix)])];
  chart("ca-chart", {
    type: "bar",
    data: {
      labels: ["Huidig", "Defensief"],
      datasets: classes.map((c) => ({ label: CLASS_LABELS[c], data: [+(100 * (b.mix[c] || 0)).toFixed(1), +(100 * (f.mix[c] || 0)).toFixed(1)], backgroundColor: CLASS_COLORS[c] })),
    },
    options: { indexAxis: "y", scales: { x: { stacked: true, max: 100, ticks: { callback: (v) => `${v}%` } }, y: { stacked: true } } },
  });
  $("#ca-orders").innerHTML = `<tr><th>Actie</th><th>Product</th><th>ISIN</th><th class="num">Aantal</th><th class="num">Bedrag</th><th class="num">Kosten</th><th class="num">Nu</th><th class="num">Doel</th></tr>` +
    (a.orders.map((o) => `<tr><td><span class="tag ${o.action === "KOOP" ? "up" : "down"}">${esc(o.action)}</span></td><td>${esc(o.name)}</td><td>${esc(o.isin)}</td><td class="num"><b>${o.quantity}</b></td><td class="num">${eur(o.value_eur)}</td><td class="num">${eur(o.costs.total)}</td><td class="num">${pct(o.current_weight)}</td><td class="num">${pct(o.target_weight)}</td></tr>`).join("") ||
      `<tr><td colspan="8" class="muted">Geen aanpassing nodig.</td></tr>`);
  $("#ca-orders-sum").textContent = "Voer eerst de verkopen uit, daarna de aankopen, met limietorders. Koersen zijn indicatief.";
}

$("#crash-explain-btn").addEventListener("click", async (e) => {
  e.target.disabled = true;
  $("#crash-explain-card").hidden = false;
  $("#crash-explain").innerHTML = spinner("Claude beoordeelt het crashrisico en je portefeuille…");
  try {
    const r = await api("/api/crash/advice/explain", { method: "POST", body: crashRequest() });
    $("#crash-explain").innerHTML = md(r.explanation);
  } catch (err) {
    $("#crash-explain").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
  e.target.disabled = false;
});

// ---------------------------------------------------------------- DEGIRO import & herbalanceren
$("#csv-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  $("#import-result").innerHTML = spinner("Inlezen…");
  try {
    const r = await api("/api/degiro/import", { method: "POST", body: fd });
    state.holdings = Object.fromEntries(r.holdings.map((h) => [h.ticker, h.quantity]));
    state.cash = r.cash;
    $("#import-result").innerHTML = `
      <p>Totale waarde: <b>${eur(r.total_value_eur)}</b> · cash: <b>${eur(r.cash)}</b></p>
      <table><tr><th>Product</th><th>ISIN</th><th class="num">Aantal</th><th class="num">Waarde €</th></tr>
      ${r.holdings.map((h) => `<tr><td>${esc(h.name)}</td><td>${esc(h.isin)}</td><td class="num">${num(h.quantity, 0)}</td><td class="num">${eur(h.value_eur)}</td></tr>`).join("")}
      ${r.unknown.map((h) => `<tr class="muted"><td>${esc(h.product)} <span class="tag side">niet in universum</span></td><td>${esc(h.isin)}</td><td class="num">${num(h.quantity, 0)}</td><td class="num">${eur(h.value_eur)}</td></tr>`).join("")}
      </table>
      ${r.unknown.length ? `<p class="muted small">Producten buiten het universum worden bij herbalanceren met rust gelaten. Voeg ze toe aan <code>app/data/universe.json</code> om ze mee te nemen.</p>` : ""}`;
  } catch (err) {
    $("#import-result").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
});

$("#rebalance-btn").addEventListener("click", async (e) => {
  e.target.disabled = true;
  $("#rebalance-result").innerHTML = spinner("Berekenen…");
  try {
    const r = await api("/api/rebalance", {
      method: "POST",
      body: JSON.stringify({ profile: readProfile(), holdings: state.holdings || {}, cash: state.cash || 0, extra_cash: +$("#extra-cash").value, min_trade_eur: +$("#min-trade").value }),
    });
    $("#rebalance-result").innerHTML = `
      <p>Totaal vermogen (binnen universum + cash): <b>${eur(r.total_value)}</b> · verkopen ${eur(r.sell_total)} · kopen ${eur(r.buy_total)} · cash daarna ${eur(r.cash_after)}</p>
      <p>Kosten van deze herbalancering: <b>${eur(r.fees)}</b> order- en valutakosten + ${eur(r.spread_costs)} spread = <b>${pct(r.costs_pct, 2)}</b> van je vermogen. Transacties waarbij de vaste kosten meer dan ${esc(readProfile().max_fixed_cost_pct)}% van het orderbedrag zijn, zijn overgeslagen.${r.min_activity_month > 0 ? ` Pensioenrekening: deze maand betaal je sowieso ${eur(r.min_activity_month)} aan minimale transactiekosten; deze orders gebruiken daarvan ${eur(r.min_activity_used)}, dus kleine orders binnen dat budget kosten niets extra.` : ""}</p>
      <table><tr><th>Actie</th><th>Product</th><th>ISIN</th><th class="num">Aantal</th><th class="num">Bedrag</th><th class="num">Kosten</th><th class="num">Nu</th><th class="num">Doel</th></tr>
      ${r.orders.map((o) => `<tr><td><span class="tag ${o.action === "KOOP" ? "up" : "down"}">${esc(o.action)}</span></td><td>${esc(o.name)}</td><td>${esc(o.isin)}</td><td class="num"><b>${o.quantity}</b></td><td class="num">${eur(o.value_eur)}</td><td class="num">${eur(o.costs.total)}</td><td class="num">${pct(o.current_weight)}</td><td class="num">${pct(o.target_weight)}</td></tr>`).join("") || `<tr><td colspan="8" class="muted">Geen transacties nodig.</td></tr>`}
      </table>
      <p class="muted small">Tip: voer eerst de verkopen uit, daarna de aankopen. Let bij verkoop op eventuele fiscale gevolgen (box 3) en transactiekosten.</p>`;
  } catch (err) {
    $("#rebalance-result").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
  e.target.disabled = false;
});

// ---------------------------------------------------------------- chat
function renderChat() {
  $("#chat-log").innerHTML = state.chat.map((m) => `<div class="msg ${m.role}">${m.role === "assistant" ? `<div class="md">${md(m.content)}</div>` : esc(m.content)}</div>`).join("");
  $("#chat-log").scrollTop = 1e9;
}

$("#chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#chat-input").value.trim();
  if (!q) return;
  $("#chat-input").value = "";
  const history = [...state.chat];
  state.chat.push({ role: "user", content: q });
  renderChat();
  $("#chat-log").insertAdjacentHTML("beforeend", `<div class="msg assistant" id="pending">${spinner("Denken…")}</div>`);
  try {
    const r = await api("/api/ai/chat", { method: "POST", body: JSON.stringify({ question: q, history, profile: state.proposal ? readProfile() : null }) });
    state.chat.push({ role: "assistant", content: r.answer });
  } catch (err) {
    state.chat.pop();
    $("#chat-input").value = q;
    renderChat();
    $("#chat-log").insertAdjacentHTML("beforeend", `<div class="msg assistant error">${esc(err.message)}</div>`);
    return;
  }
  renderChat();
});

// ---------------------------------------------------------------- start
(async function init() {
  loadStatus();
  state.universe = await api("/api/universe");
  const sectors = [...new Set(state.universe.instruments.map((i) => i.sector))].sort();
  $("#sector-select").innerHTML = sectors.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  restoreProfile();
  loadValuation();
  try { await loadTrends(); } catch (err) { $("#regime-label").innerHTML = `<span class="error">${esc(err.message)}</span>`; }
})();
