# Benchmark results

mm 1.0.0 · Python 3.12.10 · numpy 2.5.5 · AMD64 · 2000 steps/episode · held-out seeds 100–107 · PnL in currency units (tick = 0.01)

## 1. Solo: each agent alone against the outside book

### calm

| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |
|---|---|---|---|---|---|---|---|---|---|
| naive | 21.70 ± 7.83 | 2.00 | 10.45 | 703 | 0.09 | 1.59 | 50 | 0 | 1.1 / 6.1 |
| avellaneda_stoikov | 18.65 ± 1.10 | 12.36 | 0.23 | 882 | 0.10 | 1.05 | 6 | 0 | 2.1 / 14.0 |
| adaptive | 19.03 ± 2.10 | 10.94 | 0.45 | 1010 | 0.10 | 0.94 | 9 | 0 | 39.8 / 290.0 |

- adaptive − naive: Δ=-2.67, paired t=-0.80, win rate=38%
- adaptive − avellaneda_stoikov: Δ=+0.38, paired t=+0.33, win rate=50%

### volatile

| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |
|---|---|---|---|---|---|---|---|---|---|
| naive | -7.59 ± 28.79 | -0.06 | 52.90 | 2342 | 0.14 | 0.00 | 50 | 0 | 2.5 / 6.7 |
| avellaneda_stoikov | -48.78 ± 3.59 | -8.70 | 49.29 | 1390 | 0.15 | -1.68 | 6 | 0 | 5.6 / 13.8 |
| adaptive | 17.35 ± 6.75 | 4.72 | 1.24 | 713 | 0.12 | 1.17 | 8 | 0 | 122.3 / 522.1 |

- adaptive − naive: Δ=+24.93, paired t=+1.63, win rate=75%
- adaptive − avellaneda_stoikov: Δ=+66.13, paired t=+16.42, win rate=100%

### trending

| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |
|---|---|---|---|---|---|---|---|---|---|
| naive | -30.59 ± 28.67 | -1.68 | 47.23 | 713 | 0.12 | 1.49 | 50 | 0 | 2.4 / 5.8 |
| avellaneda_stoikov | 18.54 ± 0.97 | 11.57 | 0.31 | 913 | 0.12 | 1.02 | 6 | 0 | 5.7 / 17.8 |
| adaptive | 21.73 ± 3.39 | 10.44 | 0.65 | 955 | 0.13 | 0.90 | 13 | 0 | 116.9 / 430.4 |

- adaptive − naive: Δ=+52.32, paired t=+3.29, win rate=88%
- adaptive − avellaneda_stoikov: Δ=+3.19, paired t=+1.93, win rate=75%

### toxic

| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |
|---|---|---|---|---|---|---|---|---|---|
| naive | -15.46 ± 8.45 | -0.83 | 24.40 | 986 | 0.46 | -0.89 | 50 | 0 | 2.2 / 7.1 |
| avellaneda_stoikov | 11.41 ± 1.32 | 4.85 | 0.54 | 1041 | 0.35 | 0.52 | 6 | 0 | 4.5 / 14.6 |
| adaptive | 17.67 ± 3.94 | 7.12 | 0.69 | 1066 | 0.34 | 0.76 | 10 | 0 | 107.0 / 849.1 |

- adaptive − naive: Δ=+33.12, paired t=+5.83, win rate=100%
- adaptive − avellaneda_stoikov: Δ=+6.26, paired t=+3.73, win rate=100%

### flash_crash

| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |
|---|---|---|---|---|---|---|---|---|---|
| naive | -83.93 ± 69.77 | -1.22 | 110.05 | 1342 | 0.30 | -1.92 | 50 | 1 | 3.2 / 8.7 |
| avellaneda_stoikov | -5.02 ± 2.15 | -1.29 | 6.82 | 400 | 0.26 | -0.52 | 6 | 0 | 5.7 / 17.2 |
| adaptive | -0.93 ± 3.14 | -0.20 | 6.01 | 481 | 0.27 | -0.20 | 13 | 0 | 116.6 / 427.6 |

- adaptive − naive: Δ=+83.00, paired t=+2.34, win rate=88%
- adaptive − avellaneda_stoikov: Δ=+4.09, paired t=+1.88, win rate=75%

### regime_switch

| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |
|---|---|---|---|---|---|---|---|---|---|
| naive | -26.95 ± 34.67 | -0.40 | 47.46 | 1222 | 0.23 | 0.01 | 50 | 0 | 3.2 / 8.8 |
| avellaneda_stoikov | 0.36 ± 8.65 | 1.24 | 7.90 | 846 | 0.20 | 0.10 | 7 | 0 | 5.7 / 22.3 |
| adaptive | 11.27 ± 2.19 | 4.12 | 2.06 | 814 | 0.19 | 0.65 | 10 | 0 | 122.2 / 467.6 |

- adaptive − naive: Δ=+38.22, paired t=+2.24, win rate=62%
- adaptive − avellaneda_stoikov: Δ=+10.91, paired t=+2.40, win rate=100%

## 2. Out-of-sample: randomised environments

### 12 random environments

| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |
|---|---|---|---|---|---|---|---|---|---|
| naive | -72.37 ± 39.49 | -1.48 | 97.12 | 1991 | 0.29 | -0.98 | 50 | 0 | 3.3 / 8.7 |
| avellaneda_stoikov | -23.44 ± 12.35 | -3.96 | 26.44 | 1063 | 0.26 | -0.94 | 9 | 0 | 5.8 / 18.8 |
| adaptive | 18.95 ± 9.21 | 4.38 | 2.64 | 850 | 0.23 | 1.13 | 13 | 0 | 119.4 / 533.2 |

- adaptive − naive: Δ=+91.32, paired t=+4.82, win rate=100%
- adaptive − avellaneda_stoikov: Δ=+42.39, paired t=+4.77, win rate=100%

## 3. Arena: all agents trade head-to-head in the same market

| scenario | naive | avellaneda_stoikov | adaptive |
|---|---|---|---|
| calm | 3.21 | 7.97 | 9.72 |
| volatile | -23.05 | -16.28 | -2.29 |
| trending | -12.10 | 9.81 | 9.55 |
| toxic | -42.50 | 5.12 | 2.25 |
| flash_crash | -113.09 | -3.20 | -0.20 |
| regime_switch | -28.91 | 0.72 | 1.29 |

Invariant checks executed: 2,016,000 · violations: 0 · wall time 47.1s
