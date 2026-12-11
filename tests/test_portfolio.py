import pytest

from app import analytics, market
from app.portfolio import Profile, build_orders, build_portfolio, rebalance, strategic_mix, tactical_mix
from app.universe import load_universe


@pytest.fixture(scope="module")
def prices():
    p, source = market.get_prices()
    assert source == "demo"
    return p


def regime(prices, stress=None):
    r = analytics.market_regime(prices, load_universe().benchmark)
    if stress is not None:
        r["stress"] = stress
    return r


def test_strategic_mix_sums_to_one_and_is_monotonic():
    prev_equity = -1
    for s in [0, 0.25, 0.5, 0.75, 1]:
        mix = strategic_mix(s)
        assert sum(mix.values()) == pytest.approx(1.0)
        assert mix["equity"] > prev_equity
        prev_equity = mix["equity"]


def test_tactical_mix_reduces_equity_under_stress():
    mix = strategic_mix(0.8)
    calm, moved_calm = tactical_mix(mix, stress=0.2, sensitivity=1.0)
    stressed, moved = tactical_mix(mix, stress=0.9, sensitivity=1.0)
    assert moved_calm == 0
    assert stressed["equity"] < mix["equity"]
    assert sum(stressed.values()) == pytest.approx(1.0)
    # gevoeligheid 0: geen aanpassing
    _, moved_zero = tactical_mix(mix, stress=0.9, sensitivity=0.0)
    assert moved_zero == 0


@pytest.mark.parametrize("appetite", [0, 30, 50, 70, 100])
def test_portfolio_respects_constraints(prices, appetite):
    profile = Profile(risk_appetite=appetite, amount=50_000, use_ai_sentiment=False)
    p = build_portfolio(prices, profile, regime(prices))
    weights = {x["ticker"]: x["weight"] for x in p["positions"]}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
    universe = load_universe()
    stocks_total = 0
    for t, w in weights.items():
        assert w <= profile.max_position + 1e-3
        if universe.get(t).type == "Aandeel":
            assert w <= profile.max_single_stock + 1e-3
            stocks_total += w
    assert stocks_total <= 0.10 + 0.25 * appetite / 100 + 1e-3
    assert p["orders"]["cash_left"] >= 0


def test_offensive_has_more_equity_and_risk_than_defensive(prices):
    d = build_portfolio(prices, Profile(risk_appetite=5, use_ai_sentiment=False), regime(prices))
    o = build_portfolio(prices, Profile(risk_appetite=95, use_ai_sentiment=False), regime(prices))
    assert o["realized_mix"].get("equity", 0) > d["realized_mix"].get("equity", 0) + 0.4
    assert o["expected"]["volatility"] > d["expected"]["volatility"]


def test_high_market_stress_lowers_equity(prices):
    profile = Profile(risk_appetite=80, market_risk_sensitivity=100, use_ai_sentiment=False)
    calm = build_portfolio(prices, profile, regime(prices, stress=0.1))
    stressed = build_portfolio(prices, profile, regime(prices, stress=0.95))
    assert stressed["realized_mix"]["equity"] < calm["realized_mix"]["equity"] - 0.1


def test_exclusions(prices):
    profile = Profile(allow_single_stocks=False, excluded_sectors=["Technologie"], use_ai_sentiment=False)
    p = build_portfolio(prices, profile, regime(prices))
    for x in p["positions"]:
        assert x["type"] != "Aandeel"
        assert x["sector"] != "Technologie"


def test_small_amount_has_no_unbuyable_positions(prices):
    p = build_portfolio(prices, Profile(risk_appetite=60, amount=1_500, use_ai_sentiment=False), regime(prices))
    assert all(o["quantity"] > 0 for o in p["orders"]["orders"])


def test_positive_sentiment_increases_weight(prices):
    profile = Profile(risk_appetite=70, use_ai_sentiment=True)
    base = build_portfolio(prices, profile, regime(prices))
    boosted = build_portfolio(prices, profile, regime(prices), sentiment={"EMIM.AS": 1.0})
    w = lambda p: next((x["weight"] for x in p["positions"] if x["ticker"] == "EMIM.AS"), 0.0)  # noqa: E731
    assert w(boosted) >= w(base)


def test_build_orders_whole_shares(prices):
    t = prices.columns[:3]
    weights = {t[0]: 0.5, t[1]: 0.3, t[2]: 0.2}
    o = build_orders(weights, prices, 10_000)
    for order in o["orders"]:
        assert isinstance(order["quantity"], int)
    assert o["invested"] + o["fees"] + o["cash_left"] == pytest.approx(10_000, abs=0.05)
    assert o["fees"] > 0
    assert o["cash_left"] >= 0


def test_rebalance_generates_sells_and_buys(prices):
    a, b = prices.columns[0], prices.columns[1]
    price_a = float(prices[a].iloc[-1])
    holdings = {a: round(10_000 / price_a)}
    r = rebalance(prices, {a: 0.5, b: 0.5}, holdings, cash=0)
    actions = {o["ticker"]: o["action"] for o in r["orders"]}
    assert actions[a] == "VERKOOP"
    assert actions[b] == "KOOP"
    assert r["orders"][0]["action"] == "VERKOOP"  # eerst verkopen


def test_turnover_penalty_keeps_existing_positions(prices):
    profile = Profile(risk_appetite=60, amount=20_000, use_ai_sentiment=False)
    fresh = build_portfolio(prices, profile, regime(prices))
    held = "IWDA.AS"
    fresh_w = next((x["weight"] for x in fresh["positions"] if x["ticker"] == held), 0.0)
    kept = build_portfolio(prices, profile, regime(prices), current_weights={held: 0.6})
    kept_w = next((x["weight"] for x in kept["positions"] if x["ticker"] == held), 0.0)
    assert kept_w > fresh_w


# ---------------------------------------------------------------- kosten

from app import costs  # noqa: E402


def test_order_cost_components():
    u = load_universe()
    eur_etf = u.get("IWDA.AS")
    usd_stock = u.get("AAPL")
    c_eur = costs.order_cost(eur_etf, 1_000)
    c_usd = costs.order_cost(usd_stock, 1_000)
    assert c_eur["fixed"] > 0 and c_eur["fx"] == 0
    assert c_usd["fx"] == pytest.approx(1_000 * costs.load_fees()["fx_fee_pct"] / 100)
    assert c_eur["total"] == pytest.approx(c_eur["fixed"] + c_eur["fx"] + c_eur["spread"], abs=0.02)
    assert costs.order_cost(eur_etf, 0)["total"] == 0


def test_core_selection_is_cheaper(monkeypatch):
    inst = load_universe().get("IWDA.AS")
    normal = costs.fixed_fee(inst, 2_000)
    fees = dict(costs.load_fees())
    fees["core_selection"] = {**fees["core_selection"], "isins": [inst.isin]}
    monkeypatch.setattr(costs, "load_fees", lambda: fees)
    # Kernselectie: € 0 commissie + € 1 handlingskosten (tarievenoverzicht 29-10-2026)
    assert costs.fixed_fee(inst, 2_000) == 1.0 < normal
    assert costs.fixed_fee(inst, 100) == 1.0


def test_net_return_below_gross_and_costs_reported(prices):
    p = build_portfolio(prices, Profile(risk_appetite=60, amount=20_000, use_ai_sentiment=False), regime(prices))
    assert p["expected"]["return"] < p["expected"]["return_gross"]
    c = p["costs"]
    assert c["entry"]["total"] > 0
    assert c["horizon_cost_eur"] > 0
    assert p["historical"]["expected_return_hist"] < p["historical"]["expected_return_hist_gross"]
    total_out = p["orders"]["invested"] + p["orders"]["fees"] + p["orders"]["cash_left"]
    assert total_out == pytest.approx(20_000, abs=0.05)
    assert p["orders"]["cash_left"] >= 0


def test_fixed_costs_limit_small_positions(prices):
    """Met € 3 vaste kosten en max 1% kosten per positie: geen posities onder ~€ 300."""
    profile = Profile(risk_appetite=50, amount=5_000, use_ai_sentiment=False)
    p = build_portfolio(prices, profile, regime(prices))
    for o in p["orders"]["orders"]:
        if o["quantity"] > 0:
            assert o["costs"]["fixed"] / o["target_value_eur"] <= 0.0105


def test_short_horizon_penalizes_trading_costs_more():
    inst = load_universe().get("AAPL")
    assert costs.amortized_trading_cost(inst, 1) > costs.amortized_trading_cost(inst, 10)


def test_rebalance_skips_trades_that_cost_too_much(prices):
    a = prices.columns[0]
    price = float(prices[a].iloc[-1])
    # bijna op doel: verschil is te klein om de vaste kosten waard te zijn
    holdings = {a: round(9_950 / price)}
    r = rebalance(prices, {a: 1.0}, holdings, cash=200, min_trade_eur=0, max_fixed_cost_pct=1.0)
    assert r["orders"] == []
    assert r["cash_after"] >= 0


def test_rebalance_never_spends_more_than_available(prices):
    """Ook als een dure verkoop wegvalt door afronding, moeten de aankopen binnen de cash passen."""
    cols = list(prices.columns)
    holdings = {cols[0]: 50, cols[1]: 30}
    targets = {cols[0]: 0.3, cols[1]: 0.3, cols[2]: 0.2, cols[3]: 0.2}
    for cash in (0, 100, 5_000):
        r = rebalance(prices, targets, holdings, cash=cash, min_trade_eur=0)
        assert r["cash_after"] >= -0.01
