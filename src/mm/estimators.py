"""Small online estimators used by the strategies (O(1) per update)."""

from __future__ import annotations

import math


def decay_from_halflife(halflife: float) -> float:
    if halflife <= 0:
        raise ValueError("halflife must be positive")
    return 0.5 ** (1.0 / halflife)


class EwmaVol:
    """EWMA of squared mid changes -> per-step volatility in ticks.

    Floored so that downstream formulas never divide by zero or produce a
    zero-width spread when the market is momentarily frozen.
    """

    __slots__ = ("_lam", "_var", "_last", "floor")

    def __init__(self, halflife: float = 50.0, init_sigma: float = 1.0, floor: float = 0.25) -> None:
        self._lam = decay_from_halflife(halflife)
        self._var = init_sigma * init_sigma
        self._last: float | None = None
        self.floor = floor

    def update(self, mid: float) -> float:
        if self._last is not None and math.isfinite(mid):
            d = mid - self._last
            self._var = self._lam * self._var + (1.0 - self._lam) * d * d
        if math.isfinite(mid):
            self._last = mid
        return self.sigma

    @property
    def sigma(self) -> float:
        return max(math.sqrt(self._var), self.floor)


class OnlineBeta:
    """Exponentially-weighted no-intercept regression  y ~ beta * x.

    Used to learn, from the agent's own observations only, how much of the
    recent public move continues over the next few steps (stale-feed drift).
    The coefficient is shrunk towards zero through a ridge prior and clipped,
    so a few outliers cannot make the fair-value estimate explode.
    """

    __slots__ = ("_lam", "_sxy", "_sxx", "ridge", "clip")

    def __init__(self, halflife: float = 1500.0, ridge: float = 50.0, clip: float = 1.0) -> None:
        self._lam = decay_from_halflife(halflife)
        self._sxy = 0.0
        self._sxx = 0.0
        self.ridge = ridge
        self.clip = clip

    def update(self, x: float, y: float) -> None:
        lam = self._lam
        self._sxy = lam * self._sxy + x * y
        self._sxx = lam * self._sxx + x * x

    @property
    def beta(self) -> float:
        b = self._sxy / (self._sxx + self.ridge)
        return max(-self.clip, min(self.clip, b))
