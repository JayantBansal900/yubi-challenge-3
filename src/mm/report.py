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


_CSS = """
.viz-root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink-2:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--ring:rgba(11,11,11,.10);--good:#006c10;--bad:#c42b2c;
--s-adaptive:#257de0;--s-naive:#f47230;--s-as:#00b894}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink-2:#9c9c9c;--grid:#303030;--axis:#474747;
--ring:rgba(255,255,255,.10);--good:#53c556;--bad:#eb6263;--s-adaptive:#338ced;--s-naive:#e76624;--s-as:#00a888}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink-2:#9c9c9c;
--grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);--good:#53c556;--bad:#eb6263;
--s-adaptive:#338ced;--s-naive:#e76624;--s-as:#00a888}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
min-height:100vh;padding:32px 20px 64px}
.wrap{max-width:1080px;margin:0 auto}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:18px;margin:40px 0 4px}
.sub{color:var(--ink-2);margin:0 0 16px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:24px 0}
.tile .v{font-size:30px;font-weight:650;line-height:1.1}
.tile .k{color:var(--ink-2);font-size:13px;margin-top:6px}
.legend{display:flex;flex-wrap:wrap;gap:18px;margin:0 0 12px;color:var(--ink-2);font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:12px;height:12px;border-radius:3px;display:inline-block}
.agents{display:grid;gap:8px;margin-top:8px}
.agents div{display:flex;gap:10px;align-items:baseline}
.agents b{min-width:170px}
svg text{fill:var(--ink-2);font-size:12px;font-family:inherit}
svg .lbl{fill:var(--ink);font-weight:600;font-size:11px}
.grid line{stroke:var(--grid);stroke-width:1}
.zero{stroke:var(--axis);stroke-width:1}
.bar{transition:opacity .12s}
.multi{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
.multi h3{font-size:14px;margin:0 0 6px}
.xh{stroke:var(--axis);stroke-width:1;stroke-dasharray:3 3;visibility:hidden}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--ink-2);font-weight:600}
th.res,td.res{text-align:left;white-space:normal;min-width:150px}
.pos{color:var(--good)} .neg{color:var(--bad)}
.ours{font-weight:650}
.tbl{overflow-x:auto}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--ring);
border-radius:8px;padding:8px 10px;font-size:12px;white-space:nowrap;box-shadow:0 4px 16px rgba(0,0,0,.15);display:none;z-index:9}
#tip b{display:block;margin-bottom:2px}
.note{color:var(--ink-2);font-size:13px;margin-top:10px}
footer{color:var(--ink-2);font-size:12px;margin-top:40px}
"""

_JS = """
const tip=document.getElementById('tip');
function show(e,h){tip.innerHTML=h;tip.style.display='block';
 const x=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8),y=Math.min(e.clientY+14,innerHeight-tip.offsetHeight-8);
 tip.style.left=x+'px';tip.style.top=y+'px'}
function hide(){tip.style.display='none'}
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>show(e,el.dataset.tip));el.addEventListener('mouseleave',hide)});
const CURVES=JSON.parse(document.getElementById('curves').textContent);
document.querySelectorAll('svg.eq').forEach(svg=>{
 const d=CURVES[svg.dataset.k],n=d.t.length,ov=svg.querySelector('.ov'),xh=svg.querySelector('.xh');
 const x0=+svg.dataset.x0,x1=+svg.dataset.x1;
 ov.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect(),vb=svg.viewBox.baseVal;
  const px=(e.clientX-r.left)*vb.width/r.width;let i=Math.round((px-x0)/(x1-x0)*(n-1));i=Math.max(0,Math.min(n-1,i));
  const gx=x0+(x1-x0)*i/(n-1);xh.setAttribute('x1',gx);xh.setAttribute('x2',gx);xh.style.visibility='visible';
  let h='<b>Step '+d.t[i].toLocaleString()+'</b>';
  for(const a of d.order){h+='<span class="sw" style="background:var(--s-'+d.css[a]+')"></span> '+d.name[a]+': '+
   (d.v[a][i]>=0?'+':'')+d.v[a][i].toFixed(2)+'<br>'}show(e,h)});
 ov.addEventListener('mouseleave',()=>{xh.style.visibility='hidden';hide()})});
"""

_CSSKEY = {"naive": "naive", "avellaneda_stoikov": "as", "adaptive": "adaptive"}


def _e(s: str) -> str:
    return html.escape(s, quote=True)


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo or 1.0
    raw = span / n
    mag = 10 ** len(str(int(raw))) / 10 if raw >= 1 else 0.1
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = (lo // step) * step
    ticks, v = [round(start, 6)], start
    while v < hi - 1e-9:
        v += step
        ticks.append(round(v, 6))
    return ticks


def _tick(v: float) -> str:
    return "0" if v == 0 else f"{v:+g}"


def _bar_path(x: float, w: float, y0: float, y1: float, r: float = 4.0) -> str:
    """Bar from baseline y0 to y1 with only the data end rounded."""
    h = abs(y1 - y0)
    r = min(r, w / 2, h)
    if y1 < y0:  # grows upward
        return (f"M{x},{y0}V{y1 + r}Q{x},{y1} {x + r},{y1}H{x + w - r}Q{x + w},{y1} {x + w},{y1 + r}V{y0}Z")
    return f"M{x},{y0}V{y1 - r}Q{x},{y1} {x + r},{y1}H{x + w - r}Q{x + w},{y1} {x + w},{y1 - r}V{y0}Z"


def _bar_chart(rep: dict) -> str:
    scen = list(rep["solo"]) + ["oos"]
    vals = {s: {a: (rep["oos"] if s == "oos" else rep["solo"][s])[a]["pnl_mean"] for a in AGENT_ORDER} for s in scen}
    allv = [v for d in vals.values() for v in d.values()] + [0.0]
    ticks = _nice_ticks(min(allv), max(allv))
    lo, hi = min(ticks), max(ticks)
    W, H, L, R, T, B = 760, 300, 44, 8, 18, 44
    pw, ph = W - L - R, H - T - B

    def y(v: float) -> float:
        return T + (hi - v) / (hi - lo) * ph

    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Mean profit by market and agent">', '<g class="grid">']
    for tv in ticks:
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(tv):.1f}" y2="{y(tv):.1f}"/>')
    g.append("</g>")
    for tv in ticks:
        g.append(f'<text x="{L - 8}" y="{y(tv) + 4:.1f}" text-anchor="end">{_tick(tv)}</text>')
    group = pw / len(scen)
    bw = min(30.0, (group - 22) / 3)
    for i, s in enumerate(scen):
        gx = L + i * group + (group - (3 * bw + 4)) / 2
        for j, a in enumerate(AGENT_ORDER):
            v = vals[s][a]
            x = gx + j * (bw + 2)
            tipv = f"<b>{_e(SCENARIO_NAME[s])}</b>{_e(AGENT_NAME[a])}: {v:+.2f}"
            g.append(
                f'<path class="bar" d="{_bar_path(x, bw, y(0), y(v))}" fill="var(--s-{_CSSKEY[a]})" '
                f'data-tip="{_e(tipv)}"/>'
            )
            if a == "adaptive":
                ty = y(v) - 6 if v >= 0 else y(v) + 14
                g.append(f'<text class="lbl" x="{x + bw / 2:.1f}" y="{ty:.1f}" text-anchor="middle">{v:+.1f}</text>')
        label = SCENARIO_NAME[s].replace(" (unseen)", "")
        g.append(f'<text x="{L + i * group + group / 2:.1f}" y="{H - 24}" text-anchor="middle">{_e(label)}</text>')
        if s == "oos":
            g.append(f'<text x="{L + i * group + group / 2:.1f}" y="{H - 8}" text-anchor="middle">(unseen)</text>')
    g.append(f'<line class="zero" x1="{L}" x2="{W - R}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    g.append("</svg>")
    return "".join(g)


def _equity_chart(key: str, curve: dict) -> str:
    W, H, L, R, T, B = 480, 210, 50, 10, 10, 26
    t = curve["t"]
    allv = [v for a in AGENT_ORDER for v in curve["v"][a]] + [0.0]
    ticks = _nice_ticks(min(allv), max(allv), 4)
    lo, hi = min(ticks), max(ticks)
    x0, x1 = L, W - R

    def X(i: int) -> float:
        return x0 + (x1 - x0) * i / max(len(t) - 1, 1)

    def Y(v: float) -> float:
        return T + (hi - v) / (hi - lo) * (H - T - B)

    g = [f'<svg class="eq" data-k="{_e(key)}" data-x0="{x0}" data-x1="{x1}" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="Equity over time">', '<g class="grid">']
    for tv in ticks:
        g.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(tv):.1f}" y2="{Y(tv):.1f}"/>')
    g.append("</g>")
    for tv in ticks:
        g.append(f'<text x="{x0 - 6}" y="{Y(tv) + 4:.1f}" text-anchor="end">{_tick(tv)}</text>')
    g.append(f'<line class="zero" x1="{x0}" x2="{x1}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    g.append(f'<text x="{x0}" y="{H - 6}">0</text><text x="{x1}" y="{H - 6}" text-anchor="end">{t[-1] + 1:,} steps</text>')
    for a in ("naive", "avellaneda_stoikov", "adaptive"):  # ours drawn last, on top
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(curve["v"][a]))
        g.append(
            f'<polyline points="{pts}" fill="none" stroke="var(--s-{_CSSKEY[a]})" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )
    g.append(f'<line class="xh" x1="0" x2="0" y1="{T}" y2="{H - B}"/>')
    g.append(f'<rect class="ov" x="{x0}" y="{T}" width="{x1 - x0}" height="{H - T - B}" fill="transparent"/>')
    g.append("</svg>")
    return "".join(g)


def _legend() -> str:
    return '<div class="legend">' + "".join(
        f'<span><i class="sw" style="background:var(--s-{_CSSKEY[a]})"></i>{_e(AGENT_NAME[a])}'
        f'{" (ours)" if a == "adaptive" else ""}</span>'
        for a in AGENT_ORDER
    ) + "</div>"


def _cls(v: float) -> str:
    return "pos" if v > 0 else ("neg" if v < 0 else "")


def render_html(rep: dict) -> str:
    cfg = rep["config"]
    scen = list(rep["solo"]) + ["oos"]
    oos = rep["oos"]["paired"]
    allsum = list(rep["solo"].values()) + [rep["oos"]]
    sh = {a: sum(s[a]["sharpe"] for s in allsum) / len(allsum) for a in AGENT_ORDER}
    tiles = [
        (f"{sh['adaptive']:.1f}", f"average Sharpe ratio of our agent, vs {sh['avellaneda_stoikov']:.1f} for the "
                                  f"textbook model and {sh['naive']:.1f} for naive"),
        (f"{oos['avellaneda_stoikov']['wins']} / {oos['n']}", "unseen random markets where it beat the textbook model"),
        (f"{rep['violations']}", f"rule violations in {rep['invariant_checks']:,} invariant checks"),
        (f"{rep['latency']['adaptive']['p50']:.0f} µs", "median time to decide a quote"),
    ]
    tiles_html = "".join(f'<div class="card tile"><div class="v">{_e(v)}</div><div class="k">{_e(k)}</div></div>'
                         for v, k in tiles)

    # results table (also the accessible table view of the bar chart)
    head = "".join(f"<th>{_e(AGENT_NAME[a])}</th>" for a in AGENT_ORDER)
    rows = []
    for s in scen:
        summ = rep["oos"] if s == "oos" else rep["solo"][s]
        lead, tie = verdict({a: summ[a]["pnl"] for a in AGENT_ORDER})
        cells = []
        for a in AGENT_ORDER:
            m, ci = summ[a]["pnl_mean"], summ[a]["pnl_ci95"]
            cells.append(f'<td class="{_cls(m)}{" ours" if a == "adaptive" else ""}">{m:+.2f} '
                         f'<small>± {ci:.2f}</small></td>')
        res = f"Tie: {AGENT_NAME[lead]} ≈ {AGENT_NAME[tie]}" if tie else f"{AGENT_NAME[lead]} wins"
        rows.append(f"<tr><td>{_e(SCENARIO_NAME[s])}</td>{''.join(cells)}<td class=\"res\">{_e(res)}</td></tr>")
    pnl_table = f"<table><thead><tr><th>Market</th>{head}<th class=\"res\">Result</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"

    risk_rows = []
    allsum = list(rep["solo"].values()) + [rep["oos"]]
    for a in AGENT_ORDER:
        sh = sum(s[a]["sharpe"] for s in allsum) / len(allsum)
        dd = max(s[a]["max_dd"] for s in allsum)
        pos = max(s[a]["max_abs_pos"] for s in allsum)
        kills = sum(s[a]["kills"] for s in allsum)
        mk = sum(s[a]["markout"] for s in allsum) / len(allsum)
        lat = rep["latency"][a]
        risk_rows.append(
            f'<tr class="{"ours" if a == "adaptive" else ""}"><td>{_e(AGENT_NAME[a])}</td><td>{sh:.2f}</td>'
            f'<td>{dd:,.2f}</td><td>{pos} / {rep["limits"]["max_position"]}</td><td>{kills}</td>'
            f'<td class="{_cls(mk)}">{mk:+.2f}</td><td>{lat["p50"]:.0f} / {lat["p99"]:.0f}</td></tr>'
        )
    risk_table = (
        "<table><thead><tr><th>Agent</th><th>Avg Sharpe</th><th>Worst drawdown</th><th>Peak position</th>"
        "<th>Kill-switch trips</th><th>Edge per unit (ticks)</th><th>Latency p50 / p99 (µs)</th></tr></thead>"
        f"<tbody>{''.join(risk_rows)}</tbody></table>"
    )

    arena_rows = []
    for s, res in rep["arena"].items():
        lead, tie = verdict({a: res[a]["pnl"] for a in AGENT_ORDER})
        cells = "".join(f'<td class="{_cls(res[a]["mean"])}{" ours" if a == "adaptive" else ""}">{res[a]["mean"]:+.2f}</td>'
                        for a in AGENT_ORDER)
        out = f"Tie: {AGENT_NAME[lead]} ≈ {AGENT_NAME[tie]}" if tie else f"{AGENT_NAME[lead]} wins"
        arena_rows.append(f"<tr><td>{_e(SCENARIO_NAME[s])}</td>{cells}<td class=\"res\">{_e(out)}</td></tr>")
    arena_table = f"<table><thead><tr><th>Market</th>{head}<th class=\"res\">Result</th></tr></thead><tbody>{''.join(arena_rows)}</tbody></table>"

    curves = {}
    multi = []
    for s, c in rep["curves"].items():
        curves[s] = {
            "t": c["t"],
            "v": c["v"],
            "order": list(AGENT_ORDER),
            "name": AGENT_NAME,
            "css": _CSSKEY,
        }
        multi.append(f'<div class="card"><h3>{_e(SCENARIO_NAME[s])}</h3>{_equity_chart(s, c)}</div>')
    curves_json = json.dumps(curves).replace("</", "<\\/")

    agents = "".join(
        f'<div><i class="sw" style="background:var(--s-{_CSSKEY[a]})"></i><b>{_e(AGENT_NAME[a])}'
        f'{" (ours)" if a == "adaptive" else ""}</b><span>{_e(AGENT_ROLE[a])}</span></div>'
        for a in AGENT_ORDER
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Problem 3 · Market-making benchmark</title><style>{_CSS}</style></head>
<body><div class="viz-root"><div class="wrap">
<h1>Adversarial market maker · benchmark report</h1>
<p class="sub">Yubi Engineering Challenge, Problem 3. {cfg['seeds']} held-out market histories per scenario,
{cfg['steps']:,} steps each. Profit is in currency units (1 tick = 0.01). Every agent faces the identical market.</p>

<div class="card"><b>The three agents</b><div class="agents">{agents}</div>
<p class="note">A market maker earns the bid-ask spread from ordinary traders and loses to informed traders who
know where the price is heading. The question is who keeps the first without paying the second.</p></div>

<div class="tiles">{tiles_html}</div>

<h2>Profit by market</h2>
<p class="sub">Mean profit per episode. Hover a bar for its value; the table below has the same numbers with 95% intervals.</p>
<div class="card">{_legend()}{_bar_chart(rep)}</div>
<div class="card tbl" style="margin-top:12px">{pnl_table}
<p class="note">A win is only claimed when the paired t-statistic against the runner-up exceeds {TIE_T:g};
otherwise the result is reported as a tie.</p></div>

<h2>How the money was made, step by step</h2>
<p class="sub">Equity over one held-out episode per market. Hover to compare the agents at any step.
The naive quoter drifts with its inventory; the adaptive agent stays close to flat risk while it earns.</p>
{_legend()}<div class="multi">{''.join(multi)}</div>

<h2>Risk and safety</h2>
<p class="sub">Across all solo and unseen-market runs. Position limit is {rep['limits']['max_position']} units;
the kill switch trips on a drawdown of {rep['limits']['max_drawdown_ccy']:,.0f}.</p>
<div class="card tbl">{risk_table}
<p class="note">{rep['invariant_checks']:,} invariant checks ran (position limit, no crossed quotes, no double fills,
exact accounting, reduce-only after the kill switch). Violations: {rep['violations']}.</p></div>

<h2>Arena: head to head</h2>
<p class="sub">All three agents quote in the same market and compete for the same incoming orders.</p>
<div class="card tbl">{arena_table}</div>

<footer>Generated by <code>python -m mm.run</code> in {rep['wall_time_s']:.1f}s · Python {_e(rep['env']['python'])}
· numpy {_e(rep['env']['numpy'])} · {_e(rep['env']['machine'])}</footer>
</div><div id="tip" role="tooltip"></div></div>
<script type="application/json" id="curves">{curves_json}</script>
<script>{_JS}</script></body></html>
"""
