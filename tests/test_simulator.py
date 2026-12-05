"""System-level invariants: they must hold for ANY strategy, including hostile ones."""

import math
from collections import defaultdict

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mm.agents import AGENTS, make_agent
from mm.market import SCENARIOS, Regime, Scenario, generate_path
from mm.risk import RiskLimits
from mm.simulator import run_episode
from mm.types import LiveQuote, QuoteRequest


class ScriptedAgent:
    """Agent driven by a function of the snapshot; records acks and fills."""

    def __init__(self, fn, name="scripted"):
        self.fn, self.name = fn, name
        self.acks, self.fills = {}, []

    def reset(self):
        self.acks, self.fills, self._t = {}, [], 0

    def on_tick(self, snap):
        self._t = snap.t
        return self.fn(snap)

    def on_ack(self, q: LiveQuote):
        self.acks[self._t] = q

    def on_fill(self, f):
        self.fills.append(f)


HOSTILE = {
    "nan": lambda s: QuoteRequest(math.nan, math.nan, math.inf, 5),
    "crossed": lambda s: QuoteRequest(s.mid + 5, 5, s.mid - 5, 5),
    "through_book": lambda s: QuoteRequest(s.public_ask + 50, 10, s.public_bid - 50, 10),
    "huge_size": lambda s: QuoteRequest(s.mid - 1, 10**9, s.mid + 1, 10**9),
    "negative": lambda s: QuoteRequest(-5, -3, -1, -7),
    "always_buy": lambda s: QuoteRequest(s.public_ask - 1, 10, None, 0),
    "zero_width": lambda s: QuoteRequest(s.mid, 3, s.mid, 3),
}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("hostile", list(HOSTILE))
def test_hostile_agents_cannot_break_invariants(scenario, hostile):
    lim = RiskLimits()
    path = generate_path(SCENARIOS[scenario], 800, 11)
    agent = ScriptedAgent(HOSTILE[hostile], hostile)
    (res,) = run_episode(path, [agent], lim)  # raises InvariantViolation on any breach
    assert res.max_abs_position <= lim.max_position
    assert np.isfinite(res.equity).all()


@pytest.mark.parametrize("name", AGENTS)
def test_episode_is_bit_for_bit_reproducible(name):
    path = generate_path(SCENARIOS["regime_switch"], 1500, 5)
    a = run_episode(path, [make_agent(name)])[0]
    b = run_episode(path, [make_agent(name)])[0]
    assert a.pnl_ticks == b.pnl_ticks
    assert a.fills == b.fills
    assert np.array_equal(a.equity, b.equity)


def test_path_is_not_mutated_by_agents():
    path = generate_path(SCENARIOS["toxic"], 800, 2)
    before = (path.value.copy(), list(path.kind), list(path.size))
    run_episode(path, [make_agent(a) for a in AGENTS])
    assert np.array_equal(before[0], path.value)
    assert before[1] == path.kind and before[2] == path.size


def test_fills_respect_resting_size_and_price():
    path = generate_path(SCENARIOS["toxic"], 1500, 9)
    agent = ScriptedAgent(lambda s: QuoteRequest(s.mid - 0.5, 3, s.mid + 0.5, 3))
    run_episode(path, [agent])
    filled = defaultdict(lambda: [0, 0])
    for f in agent.fills:
        q = agent.acks[f.t]
        if f.side > 0:
            assert f.px == q.bid_px
            filled[f.t][0] += f.qty
        else:
            assert f.px == q.ask_px
            filled[f.t][1] += f.qty
    assert agent.fills, "expected some fills"
    for t, (b, a) in filled.items():
        assert b <= agent.acks[t].bid_qty
        assert a <= agent.acks[t].ask_qty


def test_zero_double_fills_in_arena():
    path = generate_path(SCENARIOS["volatile"], 2000, 4)
    agents = [make_agent(a) for a in AGENTS]
    rec = []
    for ag in agents:
        orig = ag.on_fill

        def spy(f, orig=orig):
            rec.append(f.fill_id)
            orig(f)

        ag.on_fill = spy
    res = run_episode(path, agents)
    assert len(rec) == len(set(rec)) == sum(r.n_fills for r in res)


def test_kill_switch_trips_and_enforces_reduce_only():
    lim = RiskLimits(max_drawdown=2_000.0)
    path = generate_path(SCENARIOS["flash_crash"], 3000, 3)
    agent = ScriptedAgent(HOSTILE["always_buy"], "always_buy")
    (res,) = run_episode(path, [agent], lim)
    assert res.kill_step is not None
    after = [f for f in agent.fills if f.t > res.kill_step]
    assert all(f.side < 0 for f in after), "only inventory-reducing fills after the kill switch"


def test_single_step_episode():
    path = generate_path(SCENARIOS["calm"], 1, 0)
    for r in run_episode(path, [make_agent(a) for a in AGENTS]):
        assert math.isfinite(r.pnl_ticks)


regimes = st.builds(
    Regime,
    sigma=st.floats(0.0, 25.0),
    drift=st.floats(-2.0, 2.0),
    jump_prob=st.floats(0.0, 0.05),
    jump_size=st.floats(0.0, 400.0),
    crash_bias=st.floats(0.0, 1.0),
    lam_noise=st.floats(0.0, 6.0),
    lam_informed=st.floats(0.0, 4.0),
    lam_momentum=st.floats(0.0, 3.0),
    info_horizon=st.integers(1, 60),
    feed_lag=st.integers(0, 15),
    feed_noise=st.floats(0.0, 5.0),
    min_half_spread=st.floats(0.5, 10.0),
    spread_vol_mult=st.floats(0.5, 4.0),
)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(regs=st.lists(regimes, min_size=1, max_size=3), switch=st.floats(0.0, 0.05), seed=st.integers(0, 2**31))
def test_adversarial_environments_never_break_invariants(regs, switch, seed):
    """Property test: random, often extreme, markets; every agent; arena mode."""
    path = generate_path(Scenario("fuzz", tuple(regs), switch), 400, seed)
    res = run_episode(path, [make_agent(a) for a in AGENTS])
    for r in res:
        assert math.isfinite(r.pnl_ticks)
        assert np.isfinite(r.equity).all()
        assert r.max_abs_position <= RiskLimits().max_position
