"""End-to-end evaluation: ``python -m mm.run``.

Three studies, all on held-out seeds (development used seeds 0-9):
  1. Solo          - each agent alone against the outside book, 6 named scenarios.
  2. Out-of-sample - environments whose every parameter is randomised.
  3. Arena         - all agents in one market, competing for the same takers.

Outputs: a scorecard on stdout, plus results/report.html, benchmark.md and
benchmark.json.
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
from .report import ensure_utf8_stdout, render_html, render_terminal
from .risk import RiskLimits
from .simulator import TICK_SIZE, AgentResult, run_episode

HELD_OUT_SEED_BASE = 100
CURVE_POINTS = 200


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


def _curve(r: AgentResult) -> list[float]:
    eq = r.equity * TICK_SIZE
    idx = np.linspace(0, len(eq) - 1, min(CURVE_POINTS, len(eq))).round().astype(int)
    return [round(float(v), 3) for v in eq[idx]]


def _md_table(title: str, summ: dict[str, dict]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| agent | PnL mean ± 95% CI | Sharpe | max DD | fills | toxic share | markout/unit (ticks) | max abs pos | kill-switch trips | p50 / p99 latency (µs) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in AGENTS:
        s = summ[a]
        lines.append(
            f"| {a} | {s['pnl_mean']:.2f} ± {s['pnl_ci95']:.2f} | {s['sharpe']:.2f} | {s['max_dd']:.2f} | "
            f"{s['fills']:.0f} | {s['toxic_share']:.2f} | {s['markout']:.2f} | {s['max_abs_pos']} | "
            f"{s['kills']} | {s['lat_p50_us']:.1f} / {s['lat_p99_us']:.1f} |"
        )
    lines.append("")
    for base in ("naive", "avellaneda_stoikov"):
        d, t, w = paired_t(summ["adaptive"]["pnl"], summ[base]["pnl"])
        lines.append(f"- adaptive − {base}: Δ={d:+.2f}, paired t={t:+.2f}, win rate={w:.0%}")
    return lines + [""]


def _progress(label: str, t0: float) -> None:
    print(f"  ✓ {label:<28} {time.perf_counter() - t0:5.1f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Yubi Problem 3 market-making benchmark")
    ap.add_argument("--seeds", type=int, default=8, help="episodes per scenario")
    ap.add_argument("--steps", type=int, default=2000, help="steps per episode")
    ap.add_argument("--oos", type=int, default=12, help="random out-of-sample environments")
    ap.add_argument("--arena-seeds", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    if args.seeds < 2 or args.steps < 50 or args.oos < 2 or args.arena_seeds < 2:
        ap.error("need --seeds/--oos/--arena-seeds >= 2 and --steps >= 50")

    ensure_utf8_stdout()
    t_start = time.perf_counter()
    seeds = [HELD_OUT_SEED_BASE + i for i in range(args.seeds)]
    limits = RiskLimits()
    rep: dict = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "env": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine()},
        "limits": {"max_position": limits.max_position, "max_drawdown_ccy": limits.max_drawdown * TICK_SIZE},
        "solo": {},
        "oos": {},
        "arena": {},
        "curves": {},
    }
    checks = 0
    lat_all: dict[str, list[np.ndarray]] = {a: [] for a in AGENTS}
    print(f"\nRunning benchmark ({args.seeds} seeds x {args.steps:,} steps per market)...", flush=True)

    for name, scn in SCENARIOS.items():
        t0 = time.perf_counter()
        res: dict[str, list[AgentResult]] = {a: [] for a in AGENTS}
        for sd in seeds:
            path = generate_path(scn, args.steps, sd)
            for a in AGENTS:
                res[a].append(run_episode(path, [make_agent(a)], limits)[0])
        rep["solo"][name] = {a: _summ(rs) for a, rs in res.items()}
        rep["curves"][name] = {"t": [], "v": {a: _curve(res[a][0]) for a in AGENTS}}
        n = len(res[AGENTS[0]][0].equity)
        rep["curves"][name]["t"] = np.linspace(0, n - 1, min(CURVE_POINTS, n)).round().astype(int).tolist()
        for a in AGENTS:
            lat_all[a] += [r.latency_ns for r in res[a]]
        checks += sum(s["invariant_checks"] for s in rep["solo"][name].values())
        _progress(f"solo · {name}", t0)

    t0 = time.perf_counter()
    oos: dict[str, list[AgentResult]] = {a: [] for a in AGENTS}
    for i in range(args.oos):
        path = generate_path(random_scenario(i), args.steps, HELD_OUT_SEED_BASE + 1000 + i)
        for a in AGENTS:
            oos[a].append(run_episode(path, [make_agent(a)], limits)[0])
    rep["oos"] = {a: _summ(rs) for a, rs in oos.items()}
    for a in AGENTS:
        lat_all[a] += [r.latency_ns for r in oos[a]]
    checks += sum(rep["oos"][a]["invariant_checks"] for a in AGENTS)
    rep["oos"]["paired"] = {"n": args.oos} | {
        b: {"wins": int(round(paired_t(rep["oos"]["adaptive"]["pnl"], rep["oos"][b]["pnl"])[2] * args.oos))}
        for b in ("naive", "avellaneda_stoikov")
    }
    _progress(f"unseen markets · {args.oos}", t0)

    t0 = time.perf_counter()
    for name, scn in SCENARIOS.items():
        tot: dict[str, list[float]] = {a: [] for a in AGENTS}
        for j in range(args.arena_seeds):
            path = generate_path(scn, args.steps, HELD_OUT_SEED_BASE + 500 + j)
            rs = run_episode(path, [make_agent(a) for a in AGENTS], limits)
            checks += rs[0].invariant_checks
            for r in rs:
                tot[r.name].append(r.pnl)
        rep["arena"][name] = {a: {"mean": mean_ci(v)[0], "ci95": mean_ci(v)[1], "pnl": v} for a, v in tot.items()}
    _progress("arena · head to head", t0)

    rep["latency"] = {}
    for a in AGENTS:
        lat = np.concatenate(lat_all[a]) / 1000.0
        rep["latency"][a] = {"p50": float(np.percentile(lat, 50)), "p99": float(np.percentile(lat, 99))}
    rep["invariant_checks"] = checks
    rep["violations"] = 0  # any violation raises InvariantViolation and aborts the run
    rep["wall_time_s"] = time.perf_counter() - t_start

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rep["paths"] = {"html": str(out / "report.html"), "md": str(out / "benchmark.md")}

    md = [
        "# Benchmark results",
        "",
        f"mm {__version__} · Python {rep['env']['python']} · numpy {rep['env']['numpy']} · {rep['env']['machine']} · "
        f"{args.steps} steps/episode · held-out seeds {seeds[0]}–{seeds[-1]} · PnL in currency units (tick = {TICK_SIZE})",
        "",
        "## 1. Solo: each agent alone against the outside book",
        "",
    ]
    for name, summ in rep["solo"].items():
        md += _md_table(name, summ)
    md += ["## 2. Out-of-sample: randomised environments", ""]
    md += _md_table(f"{args.oos} random environments", rep["oos"])
    md += ["## 3. Arena: all agents trade head-to-head in the same market", "",
           "| scenario | " + " | ".join(AGENTS) + " |", "|---|" + "---|" * len(AGENTS)]
    for name, res in rep["arena"].items():
        md.append(f"| {name} | " + " | ".join(f"{res[a]['mean']:.2f}" for a in AGENTS) + " |")
    md += ["", f"Invariant checks executed: {checks:,} · violations: 0 · wall time {rep['wall_time_s']:.1f}s", ""]

    (out / "benchmark.md").write_text("\n".join(md), encoding="utf-8")
    (out / "benchmark.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out / "report.html").write_text(render_html(rep), encoding="utf-8")
    print(render_terminal(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
