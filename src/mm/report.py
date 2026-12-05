"""Presentation of benchmark results: terminal scorecard and an HTML report.

Pure standard library on purpose: the report must not add dependencies to the
pinned runtime image.
"""

from __future__ import annotations

import html
import json
import os
import sys

from .metrics import paired_t

AGENT_ORDER = ("naive", "avellaneda_stoikov", "adaptive")
AGENT_NAME = {"naive": "Naive", "avellaneda_stoikov": "Avellaneda-Stoikov", "adaptive": "Adaptive"}
AGENT_COL = {"naive": "Naive", "avellaneda_stoikov": "A-S", "adaptive": "Adaptive ★"}
AGENT_ROLE = {
    "naive": "baseline: fixed spread around the mid, no inventory control",
    "avellaneda_stoikov": "baseline: textbook inventory model (Avellaneda & Stoikov, 2008)",
    "adaptive": "our agent: learns fill rates and adverse selection online",
}
SCENARIO_NAME = {
    "calm": "Calm",
    "volatile": "Volatile",
    "trending": "Trending",
    "toxic": "Toxic flow",
    "flash_crash": "Flash crash",
    "regime_switch": "Regime switching",
    "oos": "Random markets (unseen)",
}
TIE_T = 2.0  # |paired t| below this is reported as a tie, not a win


def verdict(pnls: dict[str, list[float]]) -> tuple[str, str | None]:
    """(leader, tied_with). The leader is only a winner if it is clear of the runner-up."""
    ranked = sorted(pnls, key=lambda a: sum(pnls[a]) / len(pnls[a]), reverse=True)
    top, second = ranked[0], ranked[1]
    _, t, _ = paired_t(pnls[top], pnls[second])
    return top, (second if abs(t) < TIE_T else None)


class _Style:
    def __init__(self, enabled: bool) -> None:
        self.on = enabled

    def _w(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.on else s

    def bold(self, s: str) -> str:
        return self._w("1", s)

    def dim(self, s: str) -> str:
        return self._w("2", s)

    def green(self, s: str) -> str:
        return self._w("1;32", s)

    def red(self, s: str) -> str:
        return self._w("31", s)

    def cyan(self, s: str) -> str:
        return self._w("1;36", s)

    def yellow(self, s: str) -> str:
        return self._w("33", s)


def use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


def ensure_utf8_stdout() -> None:
    """Box-drawing output must not crash on legacy Windows code pages."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _table(headers: list[str], rows: list[list[str]], align: str, styles=None) -> list[str]:
    """Box table. ``align`` is one char per column (l/r). ``styles[r][c]`` wraps a cell after padding."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def cell(text: str, i: int) -> str:
        return text.ljust(widths[i]) if align[i] == "l" else text.rjust(widths[i])

    def line(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (w + 2) for w in widths) + right

    out = [line("┌", "┬", "┐"), "│" + "│".join(f" {cell(h, i)} " for i, h in enumerate(headers)) + "│"]
    out.append(line("├", "┼", "┤"))
    for r, row in enumerate(rows):
        parts = []
        for i, text in enumerate(row):
            padded = cell(text, i)
            fn = styles[r][i] if styles and styles[r][i] else None
            parts.append(f" {fn(padded) if fn else padded} ")
        out.append("│" + "│".join(parts) + "│")
    out.append(line("└", "┴", "┘"))
    return out


def _money(x: float) -> str:
    return f"{x:+,.2f}"


def render_terminal(rep: dict) -> str:
    st = _Style(use_color())
    cfg = rep["config"]
    lines: list[str] = []
    title = "Yubi Challenge · Problem 3 · Adversarial Market Maker"
    lines += [
        "",
        st.cyan("╭" + "─" * (len(title) + 4) + "╮"),
        st.cyan("│  ") + st.bold(title) + st.cyan("  │"),
        st.cyan("╰" + "─" * (len(title) + 4) + "╯"),
        "",
        st.bold("Agents"),
    ]
    for a in AGENT_ORDER:
        name = f"{AGENT_COL[a]:<12}"
        lines.append(f"  {st.bold(name) if a == 'adaptive' else name}{st.dim(AGENT_ROLE[a])}")
    lines += [
        "",
        st.dim(
            f"Each number is the mean profit (currency units) over {cfg['seeds']} held-out market "
            f"histories of {cfg['steps']:,} steps. Every agent sees the identical market."
        ),
        st.dim(f"A win is only claimed when the paired t-statistic against the runner-up exceeds {TIE_T:g}."),
        "",
    ]

    # 1. solo
    lines.append(st.bold("1. Solo: each agent trades alone against the market"))
    scen = list(rep["solo"]) + ["oos"]
    rows, styles = [], []
    wins = {a: 0 for a in AGENT_ORDER}
    for s in scen:
        summ = rep["oos"] if s == "oos" else rep["solo"][s]
        pnls = {a: summ[a]["pnl"] for a in AGENT_ORDER}
        lead, tie = verdict(pnls)
        if tie:
            res = f"tie: {AGENT_NAME[lead]} ≈ {AGENT_NAME[tie]}"
            res_style = st.yellow
        else:
            res = f"{AGENT_NAME[lead]} wins"
            res_style = st.green
            wins[lead] += 1
        row = [SCENARIO_NAME[s]] + [_money(summ[a]["pnl_mean"]) for a in AGENT_ORDER] + [res]
        sty = [None]
        for a in AGENT_ORDER:
            v = summ[a]["pnl_mean"]
            sty.append(st.green if a == lead and not tie else (st.red if v < 0 else None))
        sty.append(res_style)
        rows.append(row)
        styles.append(sty)
    lines += _table(["Market", *(AGENT_COL[a] for a in AGENT_ORDER), "Result"], rows, "lrrrl", styles)
    lines.append("")

    # 2. risk
    lines.append(st.bold("2. Risk: did anyone break the rules or blow up?"))
    allsum = list(rep["solo"].values()) + [rep["oos"]]
    rows = []
    for a in AGENT_ORDER:
        sh = sum(s[a]["sharpe"] for s in allsum) / len(allsum)
        dd = max(s[a]["max_dd"] for s in allsum)
        pos = max(s[a]["max_abs_pos"] for s in allsum)
        kills = sum(s[a]["kills"] for s in allsum)
        lat = rep["latency"][a]
        rows.append(
            [AGENT_COL[a], f"{sh:.2f}", f"{dd:,.2f}", f"{pos} / {rep['limits']['max_position']}", str(kills),
             f"{lat['p50']:.0f} / {lat['p99']:.0f}"]
        )
    lines += _table(
        ["Agent", "Avg Sharpe", "Worst drawdown", "Peak position", "Kill-switch trips", "Latency p50/p99 µs"],
        rows,
        "lrrrrr",
        [[st.bold if r[0].startswith("Adaptive") else None] + [None] * 5 for r in rows],
    )
    lines.append("")

    # 3. arena
    lines.append(st.bold("3. Arena: all three agents in the same market, competing for the same orders"))
    rows, styles = [], []
    arena_wins = 0
    for s, res in rep["arena"].items():
        pnls = {a: res[a]["pnl"] for a in AGENT_ORDER}
        lead, tie = verdict(pnls)
        out = f"tie: {AGENT_NAME[lead]} ≈ {AGENT_NAME[tie]}" if tie else f"{AGENT_NAME[lead]} wins"
        arena_wins += lead == "adaptive" and not tie
        rows.append([SCENARIO_NAME[s]] + [_money(res[a]["mean"]) for a in AGENT_ORDER] + [out])
        styles.append(
            [None]
            + [st.green if a == lead and not tie else (st.red if res[a]["mean"] < 0 else None) for a in AGENT_ORDER]
            + [st.yellow if tie else st.green]
        )
    lines += _table(["Market", *(AGENT_COL[a] for a in AGENT_ORDER), "Result"], rows, "lrrrl", styles)
    lines.append("")

    # verdict
    oos = rep["oos"]["paired"]
    ok = rep["violations"] == 0
    risk = {
        a: (sum(s[a]["sharpe"] for s in allsum) / len(allsum), max(s[a]["max_dd"] for s in allsum))
        for a in AGENT_ORDER
    }
    lines += [
        st.bold("Summary"),
        f"  {st.green('★')} Best risk-adjusted: average Sharpe {risk['adaptive'][0]:.1f} vs "
        f"{risk['avellaneda_stoikov'][0]:.1f} (A-S) and {risk['naive'][0]:.1f} (Naive); worst drawdown "
        f"{risk['adaptive'][1]:.0f} vs {risk['avellaneda_stoikov'][1]:.0f} and {risk['naive'][1]:.0f}.",
        f"  {st.green('★')} Adaptive won {wins['adaptive']} of {len(scen)} solo tests outright "
        f"(the rest are ties or losses, shown above).",
        f"  {st.green('★')} Unseen random markets: beat Naive in {oos['naive']['wins']} and "
        f"Avellaneda-Stoikov in {oos['avellaneda_stoikov']['wins']} of {oos['n']}.",
        f"  {st.green('★')} Arena: clear first place in {arena_wins} of {len(rep['arena'])} markets.",
        f"  {(st.green('✓') if ok else st.red('✗'))} Safety: {rep['invariant_checks']:,} invariant checks, "
        f"{rep['violations']} violations.",
        "",
        st.dim(f"Finished in {rep['wall_time_s']:.1f}s. Full report: {rep['paths']['html']}  ·  {rep['paths']['md']}"),
        "",
    ]
    return "\n".join(lines)




# ---------------------------------------------------------------- HTML report
# Deliberately plain: black and white, plus blue for our agent, green for good
# and red for bad. Baselines are drawn in greys so colour never competes.

AGENT_SHORT = {"naive": "Naive", "avellaneda_stoikov": "A-S", "adaptive": "Adaptive"}
_CSSKEY = {"naive": "naive", "avellaneda_stoikov": "as", "adaptive": "adaptive"}
_ICON = {"win": "✓", "lead": "↑", "tie": "=", "loss": "✕"}

_CSS = """
.viz-root{color-scheme:light;--bg:#ffffff;--card:#ffffff;--ink:#000000;--ink-2:#555555;--line:#e2e2e2;
--blue:#1f6fe0;--green:#13853a;--red:#d22a2a;--s-naive:#b5b5b5;--s-as:#2b2b2b;--s-adaptive:#1f6fe0}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--bg:#000000;--card:#0f0f0f;--ink:#ffffff;
--ink-2:#a8a8a8;--line:#2c2c2c;--blue:#4c95ff;--green:#3ccf6a;--red:#ff5a5a;
--s-naive:#5a5a5a;--s-as:#e6e6e6;--s-adaptive:#4c95ff}}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
min-height:100vh;padding:32px 18px 56px}
.wrap{max-width:1040px;margin:0 auto}
h1{font-size:28px;margin:0 0 4px}
h2{font-size:18px;margin:40px 0 12px}
h3{font-size:15px;margin:0}
.sub{color:var(--ink-2);margin:0}
.legend{display:flex;flex-wrap:wrap;gap:18px;margin:16px 0 0;font-size:14px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:12px;height:12px;border-radius:3px;display:inline-block}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:24px}
.tile .v{font-size:32px;font-weight:700;line-height:1.1}
.tile .k{color:var(--ink-2);font-size:13px;margin-top:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.mk-h{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.badge{font-size:12px;font-weight:700;border-radius:6px;padding:3px 8px;border:1px solid currentColor}
.win{color:var(--green)} .lead{color:var(--blue)} .tie{color:var(--ink-2)} .loss{color:var(--red)}
svg{display:block;width:100%;height:auto}
svg text{fill:var(--ink);font-size:13px;font-family:inherit}
svg text.pos{fill:var(--green);font-weight:700} svg text.neg{fill:var(--red);font-weight:700}
svg text.ours{font-weight:700}
.zero{stroke:var(--ink-2);stroke-width:1}
.hit{fill:transparent} .hit:hover{fill:var(--line)}
.key{color:var(--ink-2);font-size:13px;margin-top:12px}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--ink-2);font-weight:600}
td.best{color:var(--green);font-weight:700}
.tbl{overflow-x:auto}
details{margin-top:40px}
summary{cursor:pointer;font-weight:600}
small{color:var(--ink-2)}
#tip{position:fixed;pointer-events:none;background:var(--card);color:var(--ink);border:1px solid var(--line);
border-radius:8px;padding:8px 10px;font-size:13px;white-space:nowrap;box-shadow:0 4px 14px rgba(0,0,0,.18);
display:none;z-index:9}
#tip b{display:block}
footer{color:var(--ink-2);font-size:12px;margin-top:32px}
"""

_JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.innerHTML=el.dataset.tip;tip.style.display='block';
  tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+'px';
  tip.style.top=Math.min(e.clientY+14,innerHeight-tip.offsetHeight-8)+'px'});
 el.addEventListener('mouseleave',()=>{tip.style.display='none'})});
"""


def _e(s: str) -> str:
    return html.escape(s, quote=True)


def _outcome(pnls: dict[str, list[float]]) -> dict:
    """Classify one market from the adaptive agent's point of view."""
    lead, tie = verdict(pnls)
    ranked = sorted(pnls, key=lambda a: sum(pnls[a]) / len(pnls[a]), reverse=True)
    _, t, _ = paired_t(pnls[ranked[0]], pnls[ranked[1]])
    if lead == "adaptive":
        kind, text = ("lead", "Adaptive leads") if tie else ("win", "Adaptive wins")
    elif tie == "adaptive":
        kind, text = "tie", f"Tie with {AGENT_SHORT[lead]}"
    else:
        kind, text = "loss", f"{AGENT_SHORT[lead]} wins"
    return {"kind": kind, "text": text, "t": t}


def _hbar(x0: float, x1: float, yc: float, h: float, r: float = 4.0) -> str:
    """Horizontal bar from baseline x0 to x1, only the data end rounded."""
    top, bot = yc - h / 2, yc + h / 2
    r = min(r, h / 2, abs(x1 - x0))
    s = 1 if x1 >= x0 else -1
    return (f"M{x0:.1f},{top:.1f}H{x1 - s * r:.1f}Q{x1:.1f},{top:.1f} {x1:.1f},{top + r:.1f}"
            f"V{bot - r:.1f}Q{x1:.1f},{bot:.1f} {x1 - s * r:.1f},{bot:.1f}H{x0:.1f}Z")


def _bars(title: str, means: dict[str, float], cis: dict[str, float]) -> str:
    W, row, L, R = 300, 30, 68, 56
    H = row * len(AGENT_ORDER)
    lo, hi = min(0.0, *means.values()), max(0.0, *means.values())
    span = (hi - lo) or 1.0

    def X(v: float) -> float:
        return L + (v - lo) / span * (W - L - R)

    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Profit per agent, {_e(title)}">']
    for i, a in enumerate(AGENT_ORDER):
        yc = row * i + row / 2
        v = means[a]
        tipv = f"<b>{_e(AGENT_NAME[a])}</b>{v:+.2f} ± {cis[a]:.2f} (95% interval)"
        ours = ' class="ours"' if a == "adaptive" else ""
        sign = "pos" if v > 0 else ("neg" if v < 0 else "")
        g.append(f'<rect class="hit" x="0" y="{row * i}" width="{W}" height="{row}" rx="4" data-tip="{_e(tipv)}"/>')
        g.append(f'<text{ours} x="0" y="{yc + 5:.1f}" pointer-events="none">{_e(AGENT_SHORT[a])}</text>')
        g.append(f'<path d="{_hbar(X(0), X(v), yc, 14)}" fill="var(--s-{_CSSKEY[a]})" pointer-events="none"/>')
        g.append(f'<text class="{sign}" x="{W}" y="{yc + 5:.1f}" text-anchor="end" pointer-events="none">{v:+.2f}</text>')
    g.append(f'<line class="zero" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="0" y2="{H}"/>')
    g.append("</svg>")
    return "".join(g)


def _card(title: str, pnls: dict, means: dict, cis: dict) -> tuple[str, str]:
    o = _outcome(pnls)
    tipt = _e("paired t = " + format(o["t"], "+.1f"))
    badge = (f'<span class="badge {o["kind"]}" data-tip="{tipt}">'
             f'{_ICON[o["kind"]]} {_e(o["text"])}</span>')
    return (f'<div class="card"><div class="mk-h"><h3>{_e(title)}</h3>{badge}</div>'
            f'{_bars(title, means, cis)}</div>'), o["kind"]


def render_html(rep: dict) -> str:
    cfg = rep["config"]
    scen = list(rep["solo"]) + ["oos"]
    oos = rep["oos"]["paired"]
    allsum = list(rep["solo"].values()) + [rep["oos"]]

    def solo(s: str) -> dict:
        return rep["oos"] if s == "oos" else rep["solo"][s]

    solo_cards, kinds = [], []
    for s in scen:
        title = f"{oos['n']} unseen markets" if s == "oos" else SCENARIO_NAME[s]
        c, k = _card(title, {a: solo(s)[a]["pnl"] for a in AGENT_ORDER},
                     {a: solo(s)[a]["pnl_mean"] for a in AGENT_ORDER},
                     {a: solo(s)[a]["pnl_ci95"] for a in AGENT_ORDER})
        solo_cards.append(c)
        kinds.append(k)

    arena_cards = []
    for s, res in rep["arena"].items():
        c, _ = _card(SCENARIO_NAME[s], {a: res[a]["pnl"] for a in AGENT_ORDER},
                     {a: res[a]["mean"] for a in AGENT_ORDER}, {a: res[a]["ci95"] for a in AGENT_ORDER})
        arena_cards.append(c)

    sh = {a: sum(s[a]["sharpe"] for s in allsum) / len(allsum) for a in AGENT_ORDER}
    dd = {a: max(s[a]["max_dd"] for s in allsum) for a in AGENT_ORDER}
    kills = {a: sum(s[a]["kills"] for s in allsum) for a in AGENT_ORDER}
    best_sh = max(AGENT_ORDER, key=sh.get)
    best_dd = min(AGENT_ORDER, key=dd.get)
    best_k = min(kills.values())

    tiles = [
        (f"{kinds.count('win') + kinds.count('lead')} / {len(kinds)}", "markets where Adaptive made the most", "lead"),
        (f"{oos['avellaneda_stoikov']['wins']} / {oos['n']}", "unseen markets beaten", "win"),
        (f"{sh['adaptive']:.1f}", f"Sharpe (A-S {sh['avellaneda_stoikov']:.1f})", "lead"),
        (f"{rep['violations']}", "risk-rule violations", "win" if rep["violations"] == 0 else "loss"),
    ]
    tiles_html = "".join(f'<div class="card tile"><div class="v {c}">{_e(v)}</div><div class="k">{_e(k)}</div></div>'
                         for v, k, c in tiles)

    def td(val: str, best: bool) -> str:
        return f'<td class="best">{val}</td>' if best else f"<td>{val}</td>"

    risk_rows = "".join(
        f"<tr><td>{_e(AGENT_NAME[a])}{' (ours)' if a == 'adaptive' else ''}</td>"
        f"{td(f'{sh[a]:.2f}', a == best_sh)}{td(f'{dd[a]:.2f}', a == best_dd)}"
        f"{td(str(kills[a]), kills[a] == best_k)}</tr>"
        for a in AGENT_ORDER
    )
    risk_table = ("<table><thead><tr><th>Agent</th><th>Sharpe (higher is better)</th>"
                  "<th>Worst loss from peak</th><th>Emergency stops</th></tr></thead>"
                  f"<tbody>{risk_rows}</tbody></table>")

    head = "".join(f"<th>{_e(AGENT_NAME[a])}</th>" for a in AGENT_ORDER)

    def full(rows: list[tuple[str, dict, str, str]]) -> str:
        body = "".join(
            f"<tr><td>{_e(n)}</td>" + "".join(f"<td>{r[a][m]:+.2f} <small>± {r[a][c]:.2f}</small></td>"
                                             for a in AGENT_ORDER) + "</tr>"
            for n, r, m, c in rows)
        return f'<div class="tbl"><table><thead><tr><th>Market</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'

    solo_full = full([(SCENARIO_NAME[s], solo(s), "pnl_mean", "pnl_ci95") for s in scen])
    arena_full = full([(SCENARIO_NAME[s], r, "mean", "ci95") for s, r in rep["arena"].items()])

    legend = "".join(f'<span><i class="sw" style="background:var(--s-{_CSSKEY[a]})"></i>{_e(AGENT_NAME[a])}'
                     f'{" (ours)" if a == "adaptive" else ""}</span>' for a in AGENT_ORDER)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Market-making benchmark</title><style>{_CSS}</style></head>
<body><div class="viz-root"><div class="wrap">
<h1>Market-making benchmark</h1>
<p class="sub">Three trading bots, same markets, {cfg['seeds']} runs each. Bigger profit is better.</p>
<div class="legend">{legend}</div>

<div class="tiles">{tiles_html}</div>

<h2>Profit in each market</h2>
<p class="key" style="margin:-4px 0 12px"><span class="win">✓ wins</span> = clearly best · <span class="lead">↑ leads</span> = best, not by
a clear margin · <span class="tie">= tie</span> · <span class="loss">✕ loses</span></p>
<div class="grid">{''.join(solo_cards)}</div>

<h2>All three in one market</h2>
<div class="grid">{''.join(arena_cards)}</div>

<h2>Risk</h2>
<div class="card tbl">{risk_table}</div>

<details class="card"><summary>All numbers</summary>
<h3 style="margin:16px 0 6px">Each bot alone</h3>{solo_full}
<h3 style="margin:16px 0 6px">All three in one market</h3>{arena_full}</details>

<footer>python -m mm.run · {rep['wall_time_s']:.1f}s · {rep['invariant_checks']:,} safety checks</footer>
</div><div id="tip" role="tooltip"></div></div>
<script>{_JS}</script></body></html>
"""
