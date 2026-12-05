"""Adaptive, adverse-selection-aware market maker.

Idea: a quote at depth ``d`` ticks from our fair value is worth, per step,

    V(d) = E[filled qty | d] * ( E[markout per unit | d] - inventory cost )

where the *markout* of a fill is how much we actually earned once the market
moved ``H`` steps later. Markouts already net out adverse selection: if
informed traders pick off tight quotes, the markout at small ``d`` goes
negative and the agent automatically backs off. Nothing about the
environment's toxicity, spread or volatility is hard-coded - both curves are
learned online, per side, with exponential forgetting so the agent re-adapts
when the regime changes.

Components
  fair value   public mid
               + learned continuation of the recent move (stale-feed drift)
               + Glosten-Milgrom style shift from signed order-flow imbalance
  fill curve   E[qty | side, depth], Bayesian-smoothed towards a prior that
               decays with depth relative to the public spread
  markouts     E[edge | side, depth], prior = pure spread capture
  inventory    Avellaneda-Stoikov marginal cost gamma*sigma^2*tau*(q +/- 1/2)
  decision     per side, the depth with the highest positive value (plus a
               small UCB exploration bonus); if no depth has positive value
               the side is pulled entirely.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..estimators import EwmaVol, OnlineBeta, decay_from_halflife
from ..types import Fill, LiveQuote, MarketSnapshot, QuoteRequest, Side

BID, ASK = 0, 1
FILL, QUOTES, MK_SUM, MK_QTY = 0, 1, 2, 3  # planes of the stacked statistics array


@dataclass(frozen=True, slots=True)
class AdaptiveConfig:
    max_depth: int = 40  # depth buckets 0..D ticks from fair value
    stats_halflife: float = 800.0  # forgetting of fill / markout statistics (steps)
    prior_weight: float = 8.0  # pseudo-observations behind the priors
    prior_rate: float = 0.6  # prior filled qty per quote-step at depth 0
    markout_horizon: int = 20
    gamma: float = 0.05  # risk aversion (inventory cost)
    tau: float = 10.0  # inventory holding horizon, steps
    flow_halflife: float = 30.0
    flow_beta: float = 1.0  # fair-value shift per unit of imbalance, in sigma
    mom_window: int = 10
    mom_horizon: int = 5
    explore: float = 0.05
    base_size: int = 5


class AdaptiveMarketMaker:
    name = "adaptive"

    def __init__(self, cfg: AdaptiveConfig | None = None) -> None:
        self.cfg = cfg or AdaptiveConfig()
        c = self.cfg
        self._lam = decay_from_halflife(c.stats_halflife)
        self._lam_flow = decay_from_halflife(c.flow_halflife)
        n = c.max_depth + 1
        self._depth = np.arange(n, dtype=float)
        # Prior markout = pure spread capture (fill at depth d earns d + 1/2 ticks).
        self._prior_mk = c.prior_weight * (self._depth + 0.5)
        # Tridiagonal [1/4, 1/2, 1/4] smoothing across neighbouring depths
        # (edges keep their own value), applied as one matrix product.
        k = np.zeros((n, n))
        for j in range(n):
            if 0 < j < n - 1:
                k[j - 1, j], k[j, j], k[j + 1, j] = 0.25, 0.5, 0.25
            else:
                k[j, j] = 1.0
        self._kernel = k
        self._prior_cache: dict[float, np.ndarray] = {}
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        c = self.cfg
        # One contiguous (plane, side, depth) array so that decay and smoothing
        # are a single vectorised op per step.
        self.stats = np.zeros((4, 2, c.max_depth + 1))
        self.vol = EwmaVol()
        self.mom = OnlineBeta()
        self.hist: deque[float] = deque(maxlen=c.mom_window + c.mom_horizon + 1)
        self.flow = 0.0
        self.flow_abs = 0.0
        self.pending: deque[tuple[int, int, int, int, int]] = deque()
        self.fair = 0.0
        self.t = 0
        self.last_value = (np.zeros(c.max_depth + 1), np.zeros(c.max_depth + 1))

    def _bucket(self, dist: float) -> int:
        if not math.isfinite(dist):
            return 0
        return int(min(max(math.floor(dist), 0), self.cfg.max_depth))

    # ---------------------------------------------------------------- signals
    def _update_signals(self, mid: float) -> tuple[float, float]:
        c = self.cfg
        sig = self.vol.update(mid)
        h = self.hist
        h.append(mid)
        w, hz = c.mom_window, c.mom_horizon
        if len(h) == h.maxlen:
            # x: move over the window that ended hz steps ago; y: what followed.
            x = h[-1 - hz] - h[0]
            y = h[-1] - h[-1 - hz]
            self.mom.update(x, y)
        drift = 0.0
        if len(h) > w:
            drift = self.mom.beta * (h[-1] - h[-1 - w])
            drift = max(-3.0 * sig, min(3.0 * sig, drift))
        self.flow *= self._lam_flow
        self.flow_abs *= self._lam_flow
        imb = self.flow / (self.flow_abs + 1.0)
        fair = mid + drift + c.flow_beta * imb * sig
        return fair, sig

    def _resolve_markouts(self, t: int, mid: float) -> None:
        p = self.pending
        while p and p[0][0] <= t:
            _, s, b, px, q = p.popleft()
            edge = (mid - px) if s == BID else (px - mid)
            self.stats[MK_SUM, s, b] += q * edge
            self.stats[MK_QTY, s, b] += q

    def _prior_fill(self, half_spread: float) -> np.ndarray:
        """w0 * prior fill rate; decays with depth relative to the public spread."""
        key = round(max(1.0, half_spread), 2)
        p = self._prior_cache.get(key)
        if p is None:
            c = self.cfg
            p = c.prior_weight * c.prior_rate * np.exp(-self._depth / key)
            if len(self._prior_cache) < 4096:
                self._prior_cache[key] = p
        return p

    # --------------------------------------------------------------- decision
    def on_tick(self, snap: MarketSnapshot) -> QuoteRequest:
        c = self.cfg
        mid = snap.mid
        self.t = snap.t
        fair, sig = self._update_signals(mid)
        self.fair = fair
        self._resolve_markouts(snap.t, mid)

        self.stats *= self._lam

        # Both sides are evaluated together on (2, D+1) arrays: ~15 numpy calls
        # per tick instead of ~45 (numpy per-call overhead dominates here).
        w0 = c.prior_weight
        st = self.stats @ self._kernel  # depth smoothing, all planes in one op
        qn = st[QUOTES]
        rate = (st[FILL] + self._prior_fill(snap.half_spread)) / (qn + w0)
        mk = (st[MK_SUM] + self._prior_mk) / (st[MK_QTY] + w0)

        q = snap.position
        inv_unit = c.gamma * sig * sig * c.tau
        inv = np.array(((inv_unit * (q + 0.5),), (inv_unit * (0.5 - q),)))
        exploit = rate * (mk - inv)
        score = np.where(exploit > 0, exploit + (c.explore * sig) / np.sqrt(1.0 + qn), -np.inf)
        best = score.argmax(axis=1)
        self.last_value = (exploit[BID], exploit[ASK])

        imb = self.flow / (self.flow_abs + 1.0)
        size = max(1, round(c.base_size * (1.0 - 0.5 * abs(imb))))

        bid_px = ask_px = None
        db, da = int(best[BID]), int(best[ASK])
        if score[BID, db] != -np.inf:
            bid_px = math.floor(fair - db)
        if score[ASK, da] != -np.inf:
            ask_px = math.ceil(fair + da)
        if bid_px is not None and ask_px is not None and bid_px >= ask_px:
            ask_px = bid_px + 1
        return QuoteRequest(bid_px, size if bid_px is not None else 0, ask_px, size if ask_px is not None else 0)

    # ------------------------------------------------------------- feedback
    def on_ack(self, quote: LiveQuote) -> None:
        if quote.has_bid:
            self.stats[QUOTES, BID, self._bucket(self.fair - quote.bid_px)] += 1.0  # type: ignore[operator]
        if quote.has_ask:
            self.stats[QUOTES, ASK, self._bucket(quote.ask_px - self.fair)] += 1.0  # type: ignore[operator]

    def on_fill(self, fill: Fill) -> None:
        if fill.side == Side.BUY:
            s, b = BID, self._bucket(self.fair - fill.px)
            self.flow -= fill.qty  # takers sold to us
        else:
            s, b = ASK, self._bucket(fill.px - self.fair)
            self.flow += fill.qty  # takers bought from us
        self.flow_abs += fill.qty
        self.stats[FILL, s, b] += fill.qty
        self.pending.append((fill.t + self.cfg.markout_horizon, s, b, fill.px, fill.qty))
