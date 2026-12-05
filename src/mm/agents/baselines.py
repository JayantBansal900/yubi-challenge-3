"""Reference strategies the adaptive agent is benchmarked against."""

from __future__ import annotations

import math

from ..estimators import EwmaVol
from ..types import Fill, LiveQuote, MarketSnapshot, QuoteRequest


class NaiveAgent:
    """Symmetric fixed-width quotes around the public mid. No inventory control."""

    name = "naive"

    def __init__(self, half_spread: float = 2.0, size: int = 5) -> None:
        self.half_spread = half_spread
        self.size = size

    def reset(self) -> None:
        pass

    def on_tick(self, snap: MarketSnapshot) -> QuoteRequest:
        m = snap.mid
        return QuoteRequest(m - self.half_spread, self.size, m + self.half_spread, self.size)

    def on_ack(self, quote: LiveQuote) -> None:
        pass

    def on_fill(self, fill: Fill) -> None:
        pass


class AvellanedaStoikovAgent:
    """Avellaneda & Stoikov (2008), stationary-horizon form, online sigma.

    reservation  r = mid - q * gamma * sigma^2 * tau
    half-spread  d = 0.5 * gamma * sigma^2 * tau + (1/gamma) * ln(1 + gamma/k)
    ``k`` (fill-intensity decay) is fixed, which is exactly the weakness the
    adaptive agent addresses: it cannot see adverse selection.
    """

    name = "avellaneda_stoikov"

    def __init__(self, gamma: float = 0.05, k: float = 0.6, tau: float = 10.0, size: int = 5) -> None:
        self.gamma, self.k, self.tau, self.size = gamma, k, tau, size
        self.vol = EwmaVol()

    def reset(self) -> None:
        self.vol = EwmaVol()

    def on_tick(self, snap: MarketSnapshot) -> QuoteRequest:
        sig = self.vol.update(snap.mid)
        g, var = self.gamma, sig * sig
        r = snap.mid - snap.position * g * var * self.tau
        half = 0.5 * g * var * self.tau + math.log1p(g / self.k) / g
        return QuoteRequest(r - half, self.size, r + half, self.size)

    def on_ack(self, quote: LiveQuote) -> None:
        pass

    def on_fill(self, fill: Fill) -> None:
        pass
