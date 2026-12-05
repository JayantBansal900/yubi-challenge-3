import pytest
from hypothesis import given
from hypothesis import strategies as st

from mm.ledger import Ledger, LedgerError
from mm.types import Fill, Side


def test_buy_then_sell_is_exact_integer_accounting():
    led = Ledger()
    led.apply(Fill(0, 0, Side.BUY, 9_999, 3))
    led.apply(Fill(1, 1, Side.SELL, 10_002, 3))
    assert led.position == 0
    assert led.cash == 3 * (10_002 - 9_999)
    assert isinstance(led.cash, int)
    assert led.reconciles()


def test_double_fill_is_rejected():
    led = Ledger()
    f = Fill(7, 0, Side.BUY, 100, 1)
    led.apply(f)
    with pytest.raises(LedgerError, match="double fill"):
        led.apply(f)
    assert led.position == 1  # state unchanged by the rejected fill


@pytest.mark.parametrize(
    "fill",
    [
        Fill(0, 0, Side.BUY, 100, 0),
        Fill(0, 0, Side.BUY, 100, -2),
        Fill(0, 0, Side.BUY, 0, 1),
        Fill(0, 0, Side.BUY, 100.5, 1),  # type: ignore[arg-type]
        Fill(0, 0, Side.BUY, 100, 1.0),  # type: ignore[arg-type]
    ],
)
def test_malformed_fills_are_rejected(fill):
    led = Ledger()
    with pytest.raises(LedgerError):
        led.apply(fill)
    assert led.position == 0 and led.cash == 0


@given(
    st.lists(
        st.tuples(st.sampled_from([Side.BUY, Side.SELL]), st.integers(1, 10**6), st.integers(1, 1000)),
        max_size=200,
    )
)
def test_ledger_always_reconciles(fills):
    led = Ledger()
    pos = cash = 0
    for i, (side, px, qty) in enumerate(fills):
        led.apply(Fill(i, i, side, px, qty))
        pos += int(side) * qty
        cash -= int(side) * px * qty
    assert led.position == pos
    assert led.cash == cash
    assert led.reconciles()
    assert led.equity(123.5) == cash + pos * 123.5
