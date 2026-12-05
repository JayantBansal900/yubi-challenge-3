"""Risk/return statistics for episodes and paired strategy comparisons."""

from __future__ import annotations

import math

import numpy as np


def step_pnl(equity: np.ndarray) -> np.ndarray:
    return np.diff(equity, prepend=0.0)


def sharpe(equity: np.ndarray) -> float:
    """Per-episode Sharpe of step PnL, scaled by sqrt(steps) (episode horizon)."""
    r = step_pnl(equity)
    sd = float(r.std())
    if sd == 0.0 or not math.isfinite(sd):
        return 0.0
    return float(r.mean() / sd * math.sqrt(len(r)))


def max_drawdown(equity: np.ndarray) -> float:
    """Largest peak-to-trough fall of the equity curve (>= 0, same units)."""
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(np.concatenate(([0.0], equity)))
    return float((peak[1:] - equity).max())


def mean_ci(x: list[float] | np.ndarray) -> tuple[float, float]:
    """Mean and 95% normal-approximation half-width."""
    a = np.asarray(x, dtype=float)
    if a.size < 2:
        return float(a.mean()) if a.size else 0.0, 0.0
    return float(a.mean()), float(1.96 * a.std(ddof=1) / math.sqrt(a.size))


def paired_t(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Paired comparison on common random numbers: (mean diff, t-stat, win rate)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.size < 2:
        return float(d.mean()) if d.size else 0.0, 0.0, float((d > 0).mean()) if d.size else 0.0
    sd = d.std(ddof=1)
    t = float(d.mean() / (sd / math.sqrt(d.size))) if sd > 0 else math.copysign(math.inf, d.mean() or 1.0)
    return float(d.mean()), t, float((d > 0).mean())
