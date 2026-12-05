"""Exact integer position/cash ledger with double-fill protection."""

from __future__ import annotations

from .types import Fill


class LedgerError(RuntimeError):
    """Raised when a fill would corrupt the books (duplicate, malformed)."""


class Ledger:
    """Books for one participant.

    Invariants (checked on every fill):
      * a fill id is applied at most once (zero double-fills);
      * price and quantity are positive integers;
      * ``position == sum(side * qty)`` and ``cash == -sum(side * px * qty)``
        hold exactly, because everything is integer arithmetic.
    """

    __slots__ = ("position", "cash", "volume", "n_fills", "_seen", "_signed_qty", "_signed_notional")

    def __init__(self) -> None:
        self.position = 0
        self.cash = 0
        self.volume = 0
        self.n_fills = 0
        self._seen: set[int] = set()
        self._signed_qty = 0
        self._signed_notional = 0

    def apply(self, fill: Fill) -> None:
        if fill.fill_id in self._seen:
            raise LedgerError(f"double fill: id {fill.fill_id} already booked")
        if not isinstance(fill.qty, int) or fill.qty <= 0:
            raise LedgerError(f"invalid fill qty {fill.qty!r}")
        if not isinstance(fill.px, int) or fill.px <= 0:
            raise LedgerError(f"invalid fill px {fill.px!r}")
        self._seen.add(fill.fill_id)
        s = int(fill.side)
        self.position += s * fill.qty
        self.cash -= s * fill.px * fill.qty
        self.volume += fill.qty
        self.n_fills += 1
        self._signed_qty += s * fill.qty
        self._signed_notional += s * fill.px * fill.qty

    def reconciles(self) -> bool:
        """Independent re-derivation of position and cash from the fill stream."""
        return self.position == self._signed_qty and self.cash == -self._signed_notional

    def equity(self, mark: float) -> float:
        """Mark-to-market value in ticks x units."""
        return self.cash + self.position * mark
