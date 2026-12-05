"""Core value types shared by the exchange simulator, risk layer and agents.

Convention: every price is expressed in integer *ticks* and every quantity in
integer units. Cash is therefore an exact integer (ticks x units) and the
accounting can never drift through floating-point rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol


class Side(IntEnum):
    """Side from the market maker's point of view (BUY = our bid was hit)."""

    BUY = 1
    SELL = -1


@dataclass(frozen=True, slots=True)
class QuoteRequest:
    """What an agent *asks* to quote. Untrusted: may be NaN, crossed, oversized.

    Prices are in ticks and may be fractional; the risk layer rounds them
    conservatively (bid down, ask up) onto the tick grid.
    A side is absent when its price is ``None`` or its quantity is <= 0.
    """

    bid_px: float | None = None
    bid_qty: float = 0
    ask_px: float | None = None
    ask_qty: float = 0


@dataclass(slots=True)
class LiveQuote:
    """A quote that passed pre-trade risk checks and is resting on the venue."""

    bid_px: int | None
    bid_qty: int
    ask_px: int | None
    ask_qty: int

    @property
    def has_bid(self) -> bool:
        return self.bid_px is not None and self.bid_qty > 0

    @property
    def has_ask(self) -> bool:
        return self.ask_px is not None and self.ask_qty > 0


EMPTY_QUOTE = QuoteRequest()


@dataclass(frozen=True, slots=True)
class Fill:
    """An execution against one of our resting quotes."""

    fill_id: int
    t: int
    side: Side
    px: int
    qty: int


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Everything an agent is allowed to observe at the start of a step.

    The agent never sees the latent fundamental value or the identity of the
    counterparties: only the public book (which lags the fundamental), its own
    inventory and its own cash.
    """

    t: int
    public_bid: int
    public_ask: int
    position: int
    cash: int
    max_position: int

    @property
    def mid(self) -> float:
        return 0.5 * (self.public_bid + self.public_ask)

    @property
    def half_spread(self) -> float:
        return 0.5 * (self.public_ask - self.public_bid)


class Agent(Protocol):
    """Tournament-facing interface. Any strategy only needs these four hooks."""

    name: str

    def reset(self) -> None: ...

    def on_tick(self, snap: MarketSnapshot) -> QuoteRequest: ...

    def on_ack(self, quote: LiveQuote) -> None: ...

    def on_fill(self, fill: Fill) -> None: ...
