**Submission Header:** Problem 3 – Adversarial Market-Making Agent
**Candidate Name:** Jayant
**Institution & Roll Identifier:** VIT | 23BCE7638
**GitHub Repository Link:** https://github.com/JayantBansal900/yubi-challenge-3
**Target Commit Hash:** 1f6c51a1b0877d6c4bc045740b31799ede640437

## 1. Problem Definition
A market maker quotes a bid and an ask and earns the spread from uninformed flow. Its enemy is adverse selection: informed and momentum traders hit stale quotes just before the price moves. The goal is positive risk-adjusted PnL on unseen, adversarial flow without ever breaching safety limits.

## 2. Solution Approach
- `make run` benchmarks the agent across six regimes, 12 randomised environments and a head-to-head arena.
- Each step the agent sees only the public book and its inventory, quotes, and learns from its fills.
- **Trade-off:** online learning over a pre-tuned model generalises to unseen regimes but needs a warm-up.

## 3. User Interface
Terminal scorecard (winners, ties, risk) plus a self-contained `results/report.html` with charts.

## 4. System Architecture & Technical Approach
**Formulation.** Quoting at depth *d* from fair value is worth
`V(d) = E[qty|d]·(E[markout|d] − γσ²τ(q±½))` per step.
The markout (edge measured 20 steps after the fill) nets out adverse selection. The second term is the Avellaneda–Stoikov inventory cost. Each side quotes the argmax over positive *V(d)*, or is pulled.

**Fair value** = public mid + learned trend continuation (online ridge regression) + a Glosten–Milgrom order-flow-imbalance shift.

**Learning.** Fill and markout curves live in one `(4,2,41)` array with exponential forgetting, Bayesian priors, matrix-product smoothing and a small UCB exploration bonus.

**Why.** Integer ticks give exact accounting. Pre-drawn randomness gives paired, low-variance comparisons. Vectorised numpy needs ~15 calls per tick.

**Simulator.** Jump-diffusion fundamental with regime switching, a lagged noisy public book, and noise, informed (who see V₍ₜ₊ₕ₎) and momentum takers.

## 5. Invariants, Concurrency & Edge Conditions
A `RiskGuard` between any strategy and the venue enforces:
- **I1** |position| ≤ 50, even if everything fills.
- **I2** no self-cross.
- **I3** never crosses the public book.
- **I4** integer prices and bounded quantities.
- **I5** fat-finger band.
- **I6** reduce-only after the drawdown kill switch.

The ledger guarantees zero double fills and exact reconciliation. The simulator re-asserts every invariant every step: **2,016,000 checks, 0 violations** per run.

The 115 tests (including Hypothesis property tests) cover hostile agents (NaN, crossed, oversized, negative, always-buy) in every regime; random extreme markets (σ up to 25 ticks, 400-tick jumps, 15-step lag); frozen and crashing markets; double fills; kill-switch reduce-only; and bit-for-bit determinism.

Execution is single-threaded and deterministic.

## 6. Empirical Benchmarks
Setup: 2,000 steps, 8 held-out seeds (development used 0–9), tick 0.01, Python 3.12.10, numpy 2.5.5; bit-identical on Windows and Linux. Mean PnL (bold = highest mean):

| Scenario | Naive | A–S | **Adaptive** |
|---|---|---|---|
| volatile | −7.6 | −48.8 | **17.4** |
| toxic | −15.5 | 11.4 | **17.7** |
| flash crash | −83.9 | −5.0 | **−0.9** |
| regime switch | −27.0 | 0.4 | **11.3** |
| 12 random (OOS) | −72.4 | −23.4 | **19.0** |
| calm | 21.7 | 18.7 | 19.0 |

- Out-of-sample: 12/12 paired wins against both baselines.
- Calm: naive earns slightly more by sitting at the inventory limit (Sharpe 2.0 vs 10.9).
- Clear wins (paired t > 2): toxic, regime switch, OOS. Volatile and flash crash are leads, not proven wins.
- On 8 other toxic seeds, adaptive and A–S tie (4/8 wins); reported, not tuned away.
- Arena: adaptive leads 4 of 6 markets on mean PnL; 2 statistically clear.

Latency: p50 ≈ 30 µs, p99 ≈ 50 µs idle; p99 < 1 ms under load. Docker run: 12 s.

## 7. Trade-Off Analysis & Scalability Limits
- **Learning vs warm-up:** short episodes favour well-calibrated fixed models (the toxic tie).
- **numpy vs compiled code:** per-call overhead dominates; Numba or Rust would remove it at some build cost.
- **At 10× scale:** the single-threaded step loop is the bottleneck. Remediation: one process per instrument, vectorised routing, and a compiled agent behind the same `Agent` protocol.
- **Model risk:** no queue position or latency race; the risk guard is model-independent.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Anthropic Claude Opus 5.5) generated most of the code and tests under my direction. I reviewed and validated every change.

- **Overclaim.** An AI-written test asserted that adaptive beats A–S in the toxic regime and it failed (9.13 vs 9.46). Eight more seeds showed a genuine statistical tie. I corrected the claim instead of cherry-picking seeds.
- **Container bug.** The AI's Dockerfile switched to a non-root user while `make run` bind-mounts `results/`. On Linux, Docker creates that directory as root, so the run would crash. I removed the user switch.
- **Runtime.** The first benchmark took 107 s. Profiling found ~45 numpy calls per tick. Stacking the arrays halved latency with bit-identical results.
