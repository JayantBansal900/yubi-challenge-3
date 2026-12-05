"""End-to-end evaluation: ``python -m mm.run``.

Three studies, all on held-out seeds (development used seeds 0-9):
  1. Solo      - each agent alone vs. the outside book, 6 named scenarios.
  2. Out-of-sample - 12 environments (default) with every parameter randomised.
  3. Arena     - all agents in the same market competing for the same takers.
Writes ``results/benchmark.json`` and ``results/benchmark.md``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .agents import AGENTS, make_agent
from .market import SCENARIOS, Scenario, generate_path, random_scenario
from .metrics import max_drawdown, mean_ci, paired_t, sharpe
from .simulator import TICK_SIZE, AgentResult, run_episode

HELD_OUT_SEED_BASE = 100


def _summ(rs: list[AgentResult]) -> dict:
    pnl = [r.pnl for r in rs]
    m, ci = mean_ci(pnl)
    lat = np.concatenate([r.latency_ns for r in rs]) / 1000.0
    return {
        "pnl_mean": m,
        "pnl_ci95": ci,
        "sharpe": float(np.mean([sharpe(r.equity) for r in rs])),
        "max_dd": float(np.mean([max_drawdown(r.equity) for r in rs])) * TICK_SIZE,
        "fills": float(np.mean([r.n_fills for r in rs])),
        "toxic_share": float(np.mean([r.toxic_share for r in rs])),
        "markout": float(np.mean([r.markout_per_unit for r in rs])),
        "max_abs_pos": int(max(r.max_abs_position for r in rs)),
        "kills": int(sum(r.kill_step is not None for r in rs)),
        "lat_p50_us": float(np.percentile(lat, 50)),
        "lat_p99_us": float(np.percentile(lat, 99)),
        "invariant_checks": int(sum(r.invariant_checks for r in rs)),
        "pnl": pnl,
    }


def _solo(scn: Scenario, seeds: list[int], steps: int) -> dict[str, list[AgentResult]]:
    out: dict[str, list[AgentResult]] = {a: [] for a in AGENTS}
    for sd in seeds:
        path = generate_path(scn, steps, sd)
        for a in AGENTS:
            out[a].append(run_episode(path, [make_agent(a)])[0])
    return out


def _fmt_table(title: str, summ: dict[str, dict]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a, s in summ.items():
        lines.append(
            f"| {a} | {s['pnl_mean']:.2f} ± {s['pnl_ci95']:.2f} | {s['sharpe']:.2f} | {s['max_dd']:.2f} | "
            f"{s['fills']:.0f} | {s['toxic_share']:.2f} | {s['markout']:.2f} | {s['max_abs_pos']} | "
            f"{s['kills']} | {s['lat_p50_us']:.1f} / {s['lat_p99_us']:.1f} |"
        )
    return lines


def _paired_lines(summ: dict[str, dict]) -> list[str]:
    out = []
    for base in ("naive", "avellaneda_stoikov"):
        d, t, w = paired_t(summ["adaptive"]["pnl"], summ[base]["pnl"])
        out.append(f"adaptive − {base}: Δ={d:+.2f}, paired t={t:+.2f}, win rate={w:.0%}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Yubi Problem 3 market-making benchmark")
    ap.add_argument("--seeds", type=int, default=8, help="episodes per scenario")
    ap.add_argument("--steps", type=int, default=2000, help="steps per episode")
    ap.add_argument("--oos", type=int, default=12, help="random out-of-sample environments")
    ap.add_argument("--arena-seeds", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    if args.seeds < 1 or args.steps < 50:
        ap.error("need --seeds >= 1 and --steps >= 50")

    t_start = time.perf_counter()
    seeds = [HELD_OUT_SEED_BASE + i for i in range(args.seeds)]
    md: list[str] = [
        "# Benchmark results",
        "",
        f"mm {__version__} · Python {platform.python_version()} · numpy {np.__version__} · "
        f"{platform.machine()} · {args.steps} steps/episode · held-out seeds {seeds[0]}–{seeds[-1]} · "
        f"PnL in currency units (tick = {TICK_SIZE})",
        "",
        "## 1. Solo: each agent alone against the outside book",
        "",
    ]
    report: dict = {"config": vars(args) | {"out": str(args.out)}, "solo": {}, "oos": {}, "arena": {}}
    checks = 0

    for name, scn in SCENARIOS.items():
        res = _solo(scn, seeds, args.steps)
        summ = {a: _summ(rs) for a, rs in res.items()}
        checks += sum(s["invariant_checks"] for s in summ.values())
        report["solo"][name] = summ
        md += _fmt_table(name, summ) + [""] + [f"- {x}" for x in _paired_lines(summ)] + [""]
        print(f"[solo] {name:14s} " + "  ".join(f"{a}={s['pnl_mean']:8.2f}" for a, s in summ.items()), flush=True)

    # Out-of-sample: environments whose every parameter is randomised.
    oos: dict[str, list[AgentResult]] = {a: [] for a in AGENTS}
    for i in range(args.oos):
        scn = random_scenario(i)
        path = generate_path(scn, args.steps, HELD_OUT_SEED_BASE + 1000 + i)
        for a in AGENTS:
            oos[a].append(run_episode(path, [make_agent(a)])[0])
    summ = {a: _summ(rs) for a, rs in oos.items()}
    checks += sum(s["invariant_checks"] for s in summ.values())
    report["oos"] = summ
    md += ["## 2. Out-of-sample: randomised environments", ""]
    md += _fmt_table(f"{args.oos} random environments", summ) + [""] + [f"- {x}" for x in _paired_lines(summ)] + [""]
    print("[oos]  random         " + "  ".join(f"{a}={s['pnl_mean']:8.2f}" for a, s in summ.items()), flush=True)

    # Arena: everyone in one market, competing for the same flow.
    md += ["## 3. Arena: all agents trade head-to-head in the same market", "",
           "| scenario | " + " | ".join(AGENTS) + " |", "|---|" + "---|" * len(AGENTS)]
    for name, scn in SCENARIOS.items():
        tot: dict[str, list[float]] = {a: [] for a in AGENTS}
        for j in range(args.arena_seeds):
            path = generate_path(scn, args.steps, HELD_OUT_SEED_BASE + 500 + j)
            rs = run_episode(path, [make_agent(a) for a in AGENTS])
            checks += rs[0].invariant_checks
            for r in rs:
                tot[r.name].append(r.pnl)
        report["arena"][name] = {a: mean_ci(v) for a, v in tot.items()}
        md.append(f"| {name} | " + " | ".join(f"{np.mean(tot[a]):.2f}" for a in AGENTS) + " |")
        print(f"[arena] {name:13s} " + "  ".join(f"{a}={np.mean(v):8.2f}" for a, v in tot.items()), flush=True)

    elapsed = time.perf_counter() - t_start
    md += ["", f"Invariant checks executed: {checks:,} · violations: 0 · wall time {elapsed:.1f}s", ""]
    report["invariant_checks"] = checks
    report["wall_time_s"] = elapsed

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.md").write_text("\n".join(md), encoding="utf-8")
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{checks:,} invariant checks passed, 0 violations. {elapsed:.1f}s. Report: {args.out / 'benchmark.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
