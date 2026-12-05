"""Stochastic market model: latent fundamental, lagging public book, taker flow.

Everything random is drawn *up front* from a seeded generator. Fills are then
a deterministic function of the quotes, so every strategy is evaluated on the
identical price path and the identical arriving order flow (common random
numbers). This makes agent-vs-agent comparisons low-variance and reproducible.

Model (all units in ticks, one step ~ one second):
  V_t        latent fundamental: V_{t+1} = V_t + mu + sigma*z + J  (J = jump)
  ref_t      public reference = V_{t-lag} + feed noise (stale, noisy)
  book_t     public best bid/ask = floor/ceil(ref_t -/+ s_t), s_t = max(s_min, c*sigma)
  takers     noise    - uninformed, random side, price-sensitive (exp. patience)
             informed - see V_{t+h}; trade only when the best quote is mispriced
             momentum - chase the recent public trend in bursts (toxic in trends)
Regimes switch with a Markov chain, so one episode can mix calm, trending,
toxic and crash dynamics the agent has never seen together.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

NOISE, INFORMED, MOMENTUM = 0, 1, 2
TAKER_NAMES = ("noise", "informed", "momentum")


@dataclass(frozen=True, slots=True)
class Regime:
    sigma: float = 1.0  # fundamental vol, ticks / step
    drift: float = 0.0  # ticks / step
    jump_prob: float = 0.0
    jump_size: float = 0.0  # ticks; sign is random unless crash_bias=1
    crash_bias: float = 0.5  # P(jump is downward)
    lam_noise: float = 1.2  # taker arrivals per step
    lam_informed: float = 0.15
    lam_momentum: float = 0.0
    info_horizon: int = 10  # informed traders see V_{t+h}
    feed_lag: int = 2
    feed_noise: float = 0.3
    min_half_spread: float = 2.0
    spread_vol_mult: float = 1.5


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    regimes: tuple[Regime, ...]
    switch_prob: float = 0.0  # per-step prob. of jumping to a random other regime
    v0: float = 10_000.0  # 100.00 at a 0.01 tick


@dataclass(slots=True)
class MarketPath:
    """Pre-drawn randomness for one episode."""

    n_steps: int
    value: np.ndarray  # V_t (float ticks), length n_steps + 1
    public_bid: np.ndarray  # int64
    public_ask: np.ndarray  # int64
    half_spread: np.ndarray  # float, public half spread s_t
    regime_idx: np.ndarray
    # Taker events in CSR layout: events for step t are [start[t], start[t+1])
    start: list[int] = field(default_factory=list)
    kind: list[int] = field(default_factory=list)
    side_hint: list[int] = field(default_factory=list)  # +1 buy, -1 sell (noise only)
    size: list[int] = field(default_factory=list)
    patience: list[float] = field(default_factory=list)  # unit-exponential draws
    tie: list[float] = field(default_factory=list)  # U(0,1) for venue tie-breaks
    info_target: list[float] = field(default_factory=list)  # V_{t+h} for informed
    momentum_signal: np.ndarray | None = None  # per-step trend sign in {-1,0,1}


def _regime_path(scn: Scenario, n: int, rng: np.random.Generator) -> np.ndarray:
    k = len(scn.regimes)
    idx = np.zeros(n, dtype=np.int64)
    if k == 1 or scn.switch_prob <= 0:
        return idx
    u = rng.random(n)
    jumps = rng.integers(1, k, size=n)
    cur = int(rng.integers(0, k))
    for t in range(n):
        if u[t] < scn.switch_prob:
            cur = (cur + int(jumps[t])) % k
        idx[t] = cur
    return idx


def generate_path(scn: Scenario, n_steps: int, seed: int) -> MarketPath:
    """Draw a full episode. Deterministic in (scenario, n_steps, seed)."""
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    rng = np.random.default_rng(seed)
    regs = scn.regimes
    ridx = _regime_path(scn, n_steps, rng)

    def col(attr: str) -> np.ndarray:
        return np.array([getattr(r, attr) for r in regs], dtype=float)[ridx]

    sigma, drift = col("sigma"), col("drift")
    jp, js, cb = col("jump_prob"), col("jump_size"), col("crash_bias")
    lag = col("feed_lag").astype(np.int64)
    fnoise = col("feed_noise")

    z = rng.standard_normal(n_steps)
    jump_on = rng.random(n_steps) < jp
    jump_sign = np.where(rng.random(n_steps) < cb, -1.0, 1.0)
    incr = drift + sigma * z + jump_on * jump_sign * js
    value = np.empty(n_steps + 1)
    value[0] = scn.v0
    np.cumsum(incr, out=value[1:])
    value[1:] += scn.v0
    # Fundamental is a price: keep it strictly positive (floor at 50 ticks).
    np.maximum(value, 50.0, out=value)

    t_idx = np.arange(n_steps)
    lagged = value[np.maximum(t_idx - lag, 0)]
    ref = lagged + fnoise * rng.standard_normal(n_steps)
    half = np.maximum(col("min_half_spread"), col("spread_vol_mult") * sigma)
    pbid = np.floor(ref - half).astype(np.int64)
    pask = np.ceil(ref + half).astype(np.int64)
    pask = np.maximum(pask, pbid + 1)
    pbid = np.maximum(pbid, 1)
    pask = np.maximum(pask, pbid + 1)

    # Momentum signal from the *public* reference (what a chaser can see).
    w = 10
    mom = np.zeros(n_steps, dtype=np.int64)
    if n_steps > w:
        move = ref[w:] - ref[:-w]
        thresh = 2.0 * sigma[w:] * np.sqrt(w)
        mom[w:] = np.where(move > thresh, 1, np.where(move < -thresh, -1, 0))

    n_noise = rng.poisson(col("lam_noise"))
    n_inf = rng.poisson(col("lam_informed"))
    n_mom = rng.poisson(col("lam_momentum"))
    horizon = col("info_horizon").astype(np.int64)

    path = MarketPath(
        n_steps=n_steps,
        value=value,
        public_bid=pbid,
        public_ask=pask,
        half_spread=half,
        regime_idx=ridx,
        momentum_signal=mom,
    )
    total = int(n_noise.sum() + n_inf.sum() + n_mom.sum())
    sides = rng.choice(np.array([-1, 1]), size=total)
    pat = rng.exponential(1.0, size=total)
    ties = rng.random(total)
    sz_noise = rng.integers(1, 4, size=total)
    sz_inf = rng.integers(1, 6, size=total)
    sz_mom = rng.integers(1, 5, size=total)

    start = [0] * (n_steps + 1)
    kind: list[int] = []
    side_hint: list[int] = []
    size: list[int] = []
    info_target: list[float] = []
    nn, ni, nm = n_noise.tolist(), n_inf.tolist(), n_mom.tolist()
    hz = horizon.tolist()
    vlist = value.tolist()
    e = 0
    for t in range(n_steps):
        start[t] = e
        # Fast, informed takers arrive first, then trend chasers, then noise.
        for _ in range(ni[t]):
            kind.append(INFORMED)
            side_hint.append(0)
            size.append(int(sz_inf[e]))
            info_target.append(vlist[min(t + hz[t], n_steps)])
            e += 1
        for _ in range(nm[t]):
            kind.append(MOMENTUM)
            side_hint.append(0)
            size.append(int(sz_mom[e]))
            info_target.append(0.0)
            e += 1
        for _ in range(nn[t]):
            kind.append(NOISE)
            side_hint.append(int(sides[e]))
            size.append(int(sz_noise[e]))
            info_target.append(0.0)
            e += 1
    start[n_steps] = e
    path.start = start
    path.kind = kind
    path.side_hint = side_hint
    path.size = size
    path.patience = pat[:e].tolist()
    path.tie = ties[:e].tolist()
    path.info_target = info_target
    return path


# ---------------------------------------------------------------------------
# Scenario library. None of these values are read by the agent; they only
# shape the environment. The out-of-sample sweep randomises them further.
# ---------------------------------------------------------------------------

CALM = Regime()
VOLATILE = Regime(sigma=3.0, lam_noise=1.5, feed_noise=0.8)
TRENDING = Regime(sigma=1.0, drift=0.12, lam_momentum=0.4)
TRENDING_DOWN = replace(TRENDING, drift=-0.12)
TOXIC = Regime(sigma=1.2, lam_informed=0.8, info_horizon=20, feed_lag=4)
CRASH = Regime(sigma=1.5, jump_prob=0.004, jump_size=60.0, crash_bias=0.8, lam_informed=0.4, feed_lag=3)

SCENARIOS: dict[str, Scenario] = {
    "calm": Scenario("calm", (CALM,)),
    "volatile": Scenario("volatile", (VOLATILE,)),
    "trending": Scenario("trending", (TRENDING, TRENDING_DOWN), switch_prob=0.002),
    "toxic": Scenario("toxic", (TOXIC,)),
    "flash_crash": Scenario("flash_crash", (CRASH,)),
    "regime_switch": Scenario("regime_switch", (CALM, VOLATILE, TRENDING, TOXIC, CRASH), switch_prob=0.003),
}


def random_scenario(seed: int) -> Scenario:
    """Out-of-sample environment: every parameter drawn at random."""
    rng = np.random.default_rng(10_000 + seed)
    regs = []
    for _ in range(int(rng.integers(1, 4))):
        regs.append(
            Regime(
                sigma=float(rng.uniform(0.3, 4.0)),
                drift=float(rng.normal(0.0, 0.08)),
                jump_prob=float(rng.uniform(0.0, 0.005)),
                jump_size=float(rng.uniform(5.0, 80.0)),
                crash_bias=float(rng.uniform(0.2, 0.9)),
                lam_noise=float(rng.uniform(0.4, 2.5)),
                lam_informed=float(rng.uniform(0.0, 1.0)),
                lam_momentum=float(rng.uniform(0.0, 0.6)),
                info_horizon=int(rng.integers(3, 30)),
                feed_lag=int(rng.integers(0, 6)),
                feed_noise=float(rng.uniform(0.0, 1.0)),
                min_half_spread=float(rng.uniform(1.0, 4.0)),
                spread_vol_mult=float(rng.uniform(1.0, 2.5)),
            )
        )
    return Scenario(f"random_{seed}", tuple(regs), switch_prob=float(rng.uniform(0.0, 0.005)))
