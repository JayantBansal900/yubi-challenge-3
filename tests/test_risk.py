import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mm.risk import RiskGuard, RiskLimits
from mm.types import QuoteRequest

LIM = RiskLimits(max_position=50, max_order_qty=10, max_drawdown=1000.0, price_band=500)

wild_px = st.one_of(
    st.none(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.floats(min_value=-1e4, max_value=3e4),
    st.integers(-10**12, 10**12),
)
wild_qty = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(-10**9, 10**9),
    st.floats(min_value=-5, max_value=50),
)


def assert_invariants(live, position, pbid, pask, lim=LIM, killed=False):
    mid = 0.5 * (pbid + pask)
    worst_long = position + (live.bid_qty if live.bid_px is not None else 0)
    worst_short = position - (live.ask_qty if live.ask_px is not None else 0)
    assert abs(worst_long) <= lim.max_position  # I1
    assert abs(worst_short) <= lim.max_position
    if live.bid_px is not None:
        assert isinstance(live.bid_px, int) and live.bid_px >= 1  # I4
        assert 1 <= live.bid_qty <= lim.max_order_qty
        assert live.bid_px < pask  # I3
        assert abs(live.bid_px - mid) <= lim.price_band  # I5
    else:
        assert live.bid_qty == 0
    if live.ask_px is not None:
        assert isinstance(live.ask_px, int) and live.ask_px >= 1
        assert 1 <= live.ask_qty <= lim.max_order_qty
        assert live.ask_px > pbid
        assert abs(live.ask_px - mid) <= lim.price_band
    else:
        assert live.ask_qty == 0
    if live.bid_px is not None and live.ask_px is not None:
        assert live.bid_px < live.ask_px  # I2
    if killed:  # I6
        if position >= 0:
            assert live.bid_px is None
            assert live.ask_qty <= max(position, 0)
        if position <= 0:
            assert live.ask_px is None
            assert live.bid_qty <= max(-position, 0)


@given(
    bid=wild_px,
    bq=wild_qty,
    ask=wild_px,
    aq=wild_qty,
    pos=st.integers(-50, 50),
    pbid=st.integers(1, 20_000),
    width=st.integers(1, 400),
    killed=st.booleans(),
)
def test_guard_output_always_satisfies_invariants(bid, bq, ask, aq, pos, pbid, width, killed):
    g = RiskGuard(LIM)
    g.killed = killed
    live = g.sanitize(QuoteRequest(bid, bq, ask, aq), pos, pbid, pbid + width)
    assert_invariants(live, pos, pbid, pbid + width, killed=killed)


def test_rounding_is_conservative():
    live = RiskGuard(LIM).sanitize(QuoteRequest(99.9, 1, 100.1, 1), 0, 95, 105)
    assert (live.bid_px, live.ask_px) == (99, 101)


def test_quote_crossing_public_book_is_clamped_not_executed():
    live = RiskGuard(LIM).sanitize(QuoteRequest(120, 2, 80, 2), 0, 99, 101)
    # bid clamped below the public ask, ask clamped above the public bid -> 100/100
    # which self-crosses, so the whole request is rejected.
    assert live.bid_px is None and live.ask_px is None


def test_self_crossed_request_rejected_and_counted():
    g = RiskGuard(LIM)
    live = g.sanitize(QuoteRequest(100, 1, 100, 1), 0, 90, 110)
    assert live.bid_px is None and live.ask_px is None
    assert g.rejections == 1


def test_sizes_shrink_near_position_limit():
    live = RiskGuard(LIM).sanitize(QuoteRequest(99, 10, 101, 10), 47, 95, 105)
    assert live.bid_qty == 3  # 47 + 3 = 50
    assert live.ask_qty == 10
    live = RiskGuard(LIM).sanitize(QuoteRequest(99, 10, 101, 10), 50, 95, 105)
    assert live.bid_px is None


def test_fat_finger_band():
    live = RiskGuard(LIM).sanitize(QuoteRequest(10_000 - 600, 1, 10_000 + 600, 1), 0, 9_999, 10_001)
    assert live.bid_px is None and live.ask_px is None


def test_kill_switch_latches_on_drawdown_and_is_reduce_only():
    g = RiskGuard(LIM)
    g.update_equity(0, 500.0)
    g.update_equity(1, 0.0)
    assert not g.killed
    g.update_equity(2, -600.0)  # 1100 below peak > 1000
    assert g.killed and g.kill_step == 2
    g.update_equity(3, 10_000.0)  # latched: recovering does not re-arm
    assert g.killed
    live = g.sanitize(QuoteRequest(99, 10, 101, 10), 4, 95, 105)
    assert live.bid_px is None and live.ask_qty == 4
    live = g.sanitize(QuoteRequest(99, 10, 101, 10), -2, 95, 105)
    assert live.ask_px is None and live.bid_qty == 2
    live = g.sanitize(QuoteRequest(99, 10, 101, 10), 0, 95, 105)
    assert live.bid_px is None and live.ask_px is None


def test_non_finite_equity_trips_kill_switch():
    g = RiskGuard(LIM)
    g.update_equity(0, math.nan)
    assert g.killed


@pytest.mark.parametrize("kw", [{"max_position": 0}, {"max_order_qty": -1}, {"max_drawdown": 0}, {"price_band": 0}])
def test_invalid_limits_rejected(kw):
    with pytest.raises(ValueError):
        RiskLimits(**kw)
