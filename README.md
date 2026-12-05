# Yubi Challenge – Problem 3: Adversarial Market-Making Agent

An automated market maker that quotes two-sided prices, earns the spread, and
defends itself against adverse selection and toxic order flow. It ships with
an exchange simulator that has adversarial takers, a pre-trade risk layer that
enforces hard invariants against *any* strategy, two baseline strategies, and a
reproducible benchmark.

## Run it (one command)

```bash
make run
```

This builds the Docker image (pinned interpreter and lockfile) and runs the full
end-to-end benchmark on held-out sample data. Measured: about 90 s for a cold
build, then about 12 s for the benchmark. A warm build finishes in seconds.

Without `make`, the same thing is:

```bash
docker build -t yubi-mm:1.0.0 . && docker run --rm -t -v "$PWD/results:/app/results" yubi-mm:1.0.0
```

On Windows PowerShell, use `${PWD}` instead of `$PWD`.

## What you get

1. **Terminal scorecard.** It names the agents, shows profit per market with the
   winner of each, a risk table (Sharpe, drawdown, peak position, kill-switch
   trips, latency), the head-to-head arena, and a summary. A win is only claimed
   when the paired t-statistic against the runner-up is above 2. Anything closer
   is printed as a tie.
2. **`results/report.html`**, a self-contained page that opens in any browser
   with no internet needed. It has headline numbers, a profit-by-market chart,
   equity curves for every market with hover read-outs, and the risk and arena
   tables.
3. **`results/benchmark.md` and `results/benchmark.json`**, the full numbers
   including 95% intervals, markouts and paired tests.

The results are bit-identical on Windows and Linux. A copy from the reference
run is committed in `results/`.

| Task | Command |
|---|---|
| Benchmark (Docker) | `make run` |
| Test suite (Docker) | `make test` |
| Benchmark (local Python 3.12) | `pip install --no-deps -r requirements.lock` then `PYTHONPATH=src python -m mm.run` |
| Tests (local) | `python -m pytest` |
| Bigger study | `PYTHONPATH=src python -m mm.run --seeds 30 --steps 5000 --oos 50` |

## Architecture and execution flow

```
             ┌──────────────────────── market.py ─────────────────────────┐
 seed ──────►│ latent fundamental V_t (diffusion + drift + jumps, regimes) │
             │ public book = V_{t-lag} + noise ± s_t   (stale, observable) │
             │ pre-drawn takers: noise · informed(V_{t+h}) · momentum      │
             └───────────────────────────────┬─────────────────────────────┘
                                             │ MarketPath (common random numbers)
 per step t:                                 ▼
 ┌──────────────┐ MarketSnapshot ┌───────────────┐ QuoteRequest ┌────────────┐
 │  simulator   │───────────────►│    Agent      │─────────────►│ RiskGuard  │
 │ (exchange)   │◄───────────────│ on_tick/ack/  │              │ I1–I6      │
 │ routes takers│   Fill         │ on_fill       │◄─ LiveQuote ─┤ (sanitise) │
 │ to best price│                └───────────────┘     (ack)    └─────┬──────┘
 └──────┬───────┘                                                     │
        │ fills                                                       │
        ▼                                                             │
 ┌──────────────┐  equity (mark to public mid) → drawdown kill switch ─┘
 │ Ledger (int) │  invariants asserted every step → InvariantViolation
 └──────────────┘
```

1. `market.generate_path` draws everything random up front from a seed: the
   fundamental price path, regime switches, the lagging public book, and every
   taker that will arrive. Every strategy then faces the identical market.
2. Each step the agent sees only a `MarketSnapshot`: the public bid and ask,
   its own position and its own cash. It never sees the fundamental or who it
   is trading with.
3. The agent's `QuoteRequest` is untrusted. `risk.RiskGuard` turns it into a
   `LiveQuote` that satisfies invariants I1–I6, or pulls it.
4. Takers route to the best price across all agents and the outside book.
   Fills are booked in an exact integer `Ledger` that rejects double fills.
5. After every step the simulator re-asserts every invariant. Any breach raises
   `InvariantViolation`.

## Repository layout

```
src/mm/
  types.py        value types + Agent protocol (the tournament-facing API)
  market.py       stochastic market, adversarial taker model, scenario library
  simulator.py    exchange loop, routing, runtime invariant checks, metrics
  risk.py         pre-trade risk guard (hard invariants I1–I6, kill switch)
  ledger.py       exact integer accounting, double-fill protection
  estimators.py   EWMA volatility, online ridge regression
  metrics.py      Sharpe, drawdown, CIs, paired t-tests
  agents/
    adaptive.py   ★ the submitted strategy
    baselines.py  naive fixed-spread and Avellaneda–Stoikov baselines
  run.py          benchmark entry point (python -m mm.run)
  report.py       terminal scorecard + self-contained HTML report (no dependencies)
tests/            unit, edge-case, property-based and invariant tests
results/          report.html, benchmark.md from the reference run
```

## Plugging into a live tournament

A strategy implements four hooks (`mm.types.Agent`):

```python
reset() -> None
on_tick(snapshot: MarketSnapshot) -> QuoteRequest   # prices in ticks
on_ack(quote: LiveQuote) -> None                    # what actually rests
on_fill(fill: Fill) -> None
```

A tournament adapter only has to translate the venue's market-data and
execution messages into these types. Keep `RiskGuard` in front of the venue so
the invariants keep holding in live trading.

## Invariants

| # | Guarantee | Where enforced | Where tested |
|---|---|---|---|
| I1 | \|position\| ≤ 50, even if every resting unit fills | `risk.py` sizes quotes | `test_risk`, `test_simulator` (hostile agents, property tests) |
| I2 | never self-crossed (bid < ask) | `risk.py` | same |
| I3 | never crosses the public book | `risk.py` clamps | same |
| I4 | integer tick prices ≥ 1, qty in [1, 10] | `risk.py` | same |
| I5 | fat-finger band, ±500 ticks from mid | `risk.py` | `test_fat_finger_band` |
| I6 | reduce-only after the drawdown kill switch trips | `risk.py` + simulator check | `test_kill_switch_*` |
| L1 | zero double fills, and fills never exceed resting size or move the price | `ledger.py`, `simulator.py` | `test_zero_double_fills_in_arena`, `test_fills_respect_resting_size_and_price` |
| L2 | exact accounting: position and cash re-derived from the fill stream | `ledger.py` (integers only) | `test_ledger_always_reconciles` |
| D1 | bit-for-bit reproducible for a given seed | `market.py` (pre-drawn randomness) | `test_episode_is_bit_for_bit_reproducible` |
