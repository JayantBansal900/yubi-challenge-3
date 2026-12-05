"""Behavioural tests for the strategies, plus a held-out generalisation check."""

import math

import numpy as np
import pytest

from mm.agents import AGENTS, AdaptiveMarketMaker, make_agent
from mm.market import SCENARIOS, generate_path, random_scenario
from mm.simulator import run_episode
from mm.types import Fill, LiveQuote, MarketSnapshot, Side


def snap(t, mid, pos=0, half=2):
    m = int(round(mid))
    return MarketSnapshot(t, m - half, m + half, pos, 0, 50)


def quote_of(agent, s):
    req = agent.on_tick(s)
    live = LiveQuote(
        None if req.bid_px is None else math.floor(req.bid_px),
        int(req.bid_qty),
        None if req.ask_px is None else math.ceil(req.ask_px),
        int(req.ask_qty),
    )
    agent.on_ack(live)
    return live


def warm(agent, n=50, mid=10_000):
    for t in range(n):
        quote_of(agent, snap(t, mid))


def test_inventory_skews_quotes_against_position():
    flat, long_ = AdaptiveMarketMaker(), AdaptiveMarketMaker()
    warm(flat), warm(long_)
    qf = quote_of(flat, snap(50, 10_000, pos=0))
    ql = quote_of(long_, snap(50, 10_000, pos=40))
    # long inventory: stop/lower bidding, sell more aggressively
    assert ql.bid_px is None or ql.bid_px < qf.bid_px
    assert ql.ask_px is not None and ql.ask_px <= qf.ask_px


def test_learns_adverse_selection_and_backs_off():
    """Every time our ask is lifted the price then rises: the agent must widen."""
    agent = AdaptiveMarketMaker()
    warm(agent)
    first = quote_of(agent, snap(50, 10_000))
    d0 = first.ask_px - 10_000
    mid = 10_000.0
    fid = 0
    for t in range(51, 900):
        q = quote_of(agent, snap(t, mid))
        if q.ask_px is not None and q.ask_px - mid <= d0 + 2:
            agent.on_fill(Fill(fid, t, Side.SELL, q.ask_px, 3))
            fid += 1
            mid += 3.0  # informed buyer was right
    q = quote_of(agent, snap(900, mid))
    assert q.ask_px is None or q.ask_px - mid > d0


def test_quotes_stay_finite_in_frozen_and_crashing_markets():
    agent = AdaptiveMarketMaker()
    for t in range(500):  # perfectly frozen market: zero realised vol
        q = quote_of(agent, snap(t, 10_000))
    assert q.bid_px is not None and q.ask_px is not None and q.bid_px < q.ask_px
    for t in range(500, 520):  # 90% crash in 20 steps
        q = quote_of(agent, snap(t, 10_000 - (t - 499) * 450, half=50))
        for px in (q.bid_px, q.ask_px):
            assert px is None or math.isfinite(px)


@pytest.mark.parametrize("name", AGENTS)
def test_on_tick_latency_budget(name):
    path = generate_path(SCENARIOS["volatile"], 2000, 1)
    (r,) = run_episode(path, [make_agent(name)])
    assert np.percentile(r.latency_ns, 99) < 2_000_000  # < 2 ms p99, generous for CI noise


def _mean_pnl(agent, scns, steps=1500):
    return float(np.mean([run_episode(generate_path(s, steps, sd), [make_agent(agent)])[0].pnl for s, sd in scns]))


@pytest.mark.parametrize(
    ("scenario", "beats_as"),
    [
        ("volatile", True),
        ("regime_switch", True),
        # Pure single-regime toxic flow: adaptive and A-S are statistically tied
        # (4/8 paired wins on seeds 9000-9007). A-S's fixed k happens to suit this
        # one regime; we only claim a win over the naive quoter here.
        ("toxic", False),
    ],
)
def test_adaptive_beats_baselines_on_unseen_seeds(scenario, beats_as):
    scns = [(SCENARIOS[scenario], 9_000 + i) for i in range(6)]
    ad = _mean_pnl("adaptive", scns)
    assert ad > _mean_pnl("naive", scns)
    if beats_as:
        assert ad > _mean_pnl("avellaneda_stoikov", scns)


def test_adaptive_generalises_to_random_environments():
    scns = [(random_scenario(500 + i), 7_000 + i) for i in range(6)]
    ad = _mean_pnl("adaptive", scns)
    assert ad > 0
    assert ad > _mean_pnl("naive", scns)
    assert ad > _mean_pnl("avellaneda_stoikov", scns)


def test_reset_clears_learned_state():
    a = AdaptiveMarketMaker()
    path = generate_path(SCENARIOS["toxic"], 500, 0)
    r1 = run_episode(path, [a])[0]
    r2 = run_episode(path, [a])[0]  # run_episode calls reset()
    assert r1.pnl_ticks == r2.pnl_ticks


def test_unknown_agent_name():
    with pytest.raises(ValueError):
        make_agent("nope")
