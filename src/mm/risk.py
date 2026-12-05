"""Pre-trade risk layer. Sits between any agent and the venue.

The guard is the *last line of defence*: it does not trust the strategy. Every
quote an agent emits is sanitised here, so the hard invariants below hold even
for a buggy or malicious strategy (see ``tests/test_risk.py``).

Hard invariants enforced per step:
  I1  |position| <= max_position, even if every resting unit is filled.
  I2  never self-crossed: bid < ask whenever both sides rest.
  I3  never crosses the public book: bid < public_ask and ask > public_bid.
  I4  prices are positive integers on the tick grid, quantities are integers
      in [1, max_order_qty].
  I5  no quote further than ``price_band`` ticks from the public mid
      (fat-finger protection).
  I6  after the drawdown kill switch trips the agent is reduce-only:
      it may only quote the side that shrinks |position|, never past flat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import LiveQuote, QuoteRequest


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_position: int = 50
    max_order_qty: int = 10
    max_drawdown: float = 25_000.0  # ticks x units (250.00 currency at 0.01 tick)
    price_band: int = 500  # ticks from public mid

    def __post_init__(self) -> None:
        if self.max_position <= 0 or self.max_order_qty <= 0:
            raise ValueError("limits must be positive")
        if self.max_drawdown <= 0 or self.price_band <= 0:
            raise ValueError("limits must be positive")


def _clean_qty(q: object, cap: int) -> int:
    try:
        f = float(q)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(f) or f < 1:
        return 0
    return min(int(f), cap)


def _clean_px(p: object) -> float | None:
    if p is None:
        return None
    try:
        f = float(p)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class RiskGuard:
    """Stateful per-participant guard (tracks peak equity for the kill switch)."""

    __slots__ = ("limits", "peak_equity", "killed", "kill_step", "rejections")

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.peak_equity = 0.0
        self.killed = False
        self.kill_step: int | None = None
        self.rejections = 0

    def update_equity(self, t: int, equity: float) -> None:
        """Feed observable mark-to-market equity; latches the kill switch."""
        if not math.isfinite(equity):
            self.killed = True
        else:
            self.peak_equity = max(self.peak_equity, equity)
            if self.peak_equity - equity > self.limits.max_drawdown:
                self.killed = True
        if self.killed and self.kill_step is None:
            self.kill_step = t

    def sanitize(
        self,
        req: QuoteRequest,
        position: int,
        public_bid: int,
        public_ask: int,
    ) -> LiveQuote:
        lim = self.limits
        mid = 0.5 * (public_bid + public_ask)

        bid_px = _clean_px(req.bid_px)
        ask_px = _clean_px(req.ask_px)
        bid_qty = _clean_qty(req.bid_qty, lim.max_order_qty)
        ask_qty = _clean_qty(req.ask_qty, lim.max_order_qty)

        bid: int | None = None
        ask: int | None = None
        if bid_px is not None and bid_qty > 0:
            b = math.floor(bid_px)  # conservative rounding: never pay more than asked
            b = min(b, public_ask - 1)  # I3
            if b >= 1 and abs(b - mid) <= lim.price_band:  # I4, I5
                bid = b
        if ask_px is not None and ask_qty > 0:
            a = math.ceil(ask_px)
            a = max(a, public_bid + 1)  # I3
            if a >= 1 and abs(a - mid) <= lim.price_band:
                ask = a

        # I1: size each side so that a complete fill cannot breach the limit.
        bid_qty = min(bid_qty, lim.max_position - position)
        ask_qty = min(ask_qty, lim.max_position + position)

        # I6: reduce-only after the kill switch.
        if self.killed:
            if position > 0:
                bid_qty = 0
                ask_qty = min(ask_qty, position)
            elif position < 0:
                ask_qty = 0
                bid_qty = min(bid_qty, -position)
            else:
                bid_qty = ask_qty = 0

        if bid is None or bid_qty <= 0:
            bid, bid_qty = None, 0
        if ask is None or ask_qty <= 0:
            ask, ask_qty = None, 0

        # I2: a self-crossed request is rejected outright (exchange semantics).
        if bid is not None and ask is not None and bid >= ask:
            self.rejections += 1
            return LiveQuote(None, 0, None, 0)

        return LiveQuote(bid, bid_qty, ask, ask_qty)
