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
# Layout: one scorecard per market (verdict badge, profit bars, equity
# sparkline), then the arena, then risk, then the full tables for reference.

SCENARIO_BLURB = {
    "calm": "Steady price, mostly uninformed traders.",
    "volatile": "Three times the volatility and a noisy price feed.",
    "trending": "Price drifts one way for long stretches; momentum traders pile in.",
    "toxic": "Informed traders know the price 20 steps ahead; the feed lags 4 steps.",
    "flash_crash": "Rare 60-tick jumps, mostly down, with informed traders front-running them.",
    "regime_switch": "The market flips between all five regimes without warning.",
    "oos": "Every parameter randomised; none of these markets was used in development.",
}
AGENT_SHORT = {"naive": "Naive", "avellaneda_stoikov": "A-S", "adaptive": "Adaptive"}

_CSS = """
.viz-root{color-scheme:light;--page:#f3f4f6;--surface:#ffffff;--ink:#15171c;--ink-2:#5c636e;--ink-3:#868c97;
--line:#e3e5e9;--axis:#aab0ba;--ring:rgba(16,24,40,.09);
--win-bg:#e1f3e4;--win-fg:#0c6421;--lead-bg:#e2edfb;--lead-fg:#1a5aa8;--tie-bg:#eaecef;--tie-fg:#454c57;
--loss-bg:#fbe9e2;--loss-fg:#9e3f17;--s-adaptive:#257de0;--s-naive:#f47230;--s-as:#00b894}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--page:#0e1013;--surface:#171a1f;--ink:#eceef1;
--ink-2:#a3a9b3;--ink-3:#757c87;--line:#2a2e35;--axis:#4c525c;--ring:rgba(255,255,255,.08);
--win-bg:#16301d;--win-fg:#74d68a;--lead-bg:#15294a;--lead-fg:#86baf6;--tie-bg:#262a31;--tie-fg:#bcc2cb;
--loss-bg:#3a2016;--loss-fg:#f2a07c;--s-adaptive:#338ced;--s-naive:#e76624;--s-as:#00a888}}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
min-height:100vh;padding:28px 18px 56px}
.wrap{max-width:1120px;margin:0 auto}
.eyebrow{color:var(--ink-3);font-size:12px;letter-spacing:.04em;text-transform:uppercase}
h1{font-size:28px;margin:2px 0 6px;letter-spacing:-.015em}
h2{font-size:19px;margin:44px 0 2px}
h3{font-size:15px;margin:0}
.sub{color:var(--ink-2);margin:0 0 14px;max-width:760px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:16px 18px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 0}
.chip{display:flex;gap:8px;align-items:center;background:var(--surface);border:1px solid var(--ring);
border-radius:999px;padding:5px 12px 5px 10px;font-size:13px;color:var(--ink-2)}
.chip b{color:var(--ink);font-weight:600}
.sw{width:10px;height:10px;border-radius:3px;display:inline-block;flex:none}
.hero{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,2fr);gap:12px;margin-top:22px}
@media (max-width:900px){.hero{grid-template-columns:minmax(0,1fr)}}
.tally{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:12px 0 6px}
.tally .n{font-size:34px;font-weight:650;line-height:1}
.tally .l{font-size:12px;color:var(--ink-2);margin-top:4px}
.n.win{color:var(--win-fg)} .n.lead{color:var(--lead-fg)} .n.tie{color:var(--tie-fg)} .n.loss{color:var(--loss-fg)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi{background:var(--page);border-radius:10px;padding:12px 14px}
.kpi .v{font-size:24px;font-weight:650;line-height:1.15}
.kpi .k{font-size:12px;color:var(--ink-2);margin-top:4px}
.key{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--ink-2);margin-top:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.wide{grid-column:span 2;display:flex;flex-direction:column;gap:8px}
@media (max-width:700px){.wide{grid-column:auto}}
.mk{display:flex;flex-direction:column;gap:8px}
.mk-h{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.why{color:var(--ink-2);font-size:13px;margin:0;min-height:39px}
.badge{font-size:12px;font-weight:600;border-radius:6px;padding:3px 8px;white-space:nowrap}
.badge.win{background:var(--win-bg);color:var(--win-fg)}
.badge.lead{background:var(--lead-bg);color:var(--lead-fg)}
.badge.tie{background:var(--tie-bg);color:var(--tie-fg)}
.badge.loss{background:var(--loss-bg);color:var(--loss-fg)}
.mk-f{display:flex;justify-content:space-between;color:var(--ink-3);font-size:12px;border-top:1px solid var(--line);
padding-top:8px;margin-top:auto}
.cap{font-size:11px;color:var(--ink-3);margin:2px 0 -4px}
svg{display:block;width:100%;height:auto}
svg text{fill:var(--ink-2);font-size:12px;font-family:inherit}
svg text.ours{fill:var(--ink);font-weight:650}
svg text.val{font-variant-numeric:tabular-nums}
.zero{stroke:var(--axis);stroke-width:1}
.hit{fill:transparent}
.hit:hover{fill:var(--line);fill-opacity:.6}
.xh{stroke:var(--axis);stroke-width:1;stroke-dasharray:3 3;visibility:hidden}
.risk{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
.risk .hd{display:flex;align-items:center;gap:8px;margin-bottom:2px}
.risk .role{color:var(--ink-2);font-size:12px;margin:0 0 8px}
.risk dl{margin:0;display:grid;grid-template-columns:1fr auto;font-size:13px}
.risk dt,.risk dd{margin:0;padding:6px 0;border-top:1px solid var(--line)}
.risk dt{color:var(--ink-2)}
.risk dd{text-align:right;font-variant-numeric:tabular-nums;font-weight:550}
.best{color:var(--win-fg)}
.best::after{content:" ✓";font-weight:700}
.ourtag{font-size:11px;color:var(--lead-fg);background:var(--lead-bg);border-radius:5px;padding:1px 6px;margin-left:auto}
details.card{margin-top:44px}
summary{cursor:pointer;font-weight:600}
details h3{margin:20px 0 6px}
.tbl{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child,th.res,td.res{text-align:left}
th{color:var(--ink-2);font-weight:600}
td.ours{font-weight:650}
small{color:var(--ink-3)}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--ring);
border-radius:8px;padding:8px 10px;font-size:12px;white-space:nowrap;box-shadow:0 6px 20px rgba(0,0,0,.16);
display:none;z-index:9}
#tip b{display:block;margin-bottom:2px}
.note{color:var(--ink-2);font-size:13px;margin:10px 0 0}
footer{color:var(--ink-3);font-size:12px;margin-top:36px}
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
_ICON = {"win": "✓", "lead": "↗", "tie": "=", "loss": "✕"}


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
    return {"kind": kind, "text": text, "t": t, "pair": (ranked[0], ranked[1]), "n": len(pnls[lead])}


def _ours(a: str) -> str:
    return ' class="ours"' if a == "adaptive" else ""


def _badge(o: dict) -> str:
    return f'<span class="badge {o["kind"]}">{_ICON[o["kind"]]} {_e(o["text"])}</span>'


def _hbar(x0: float, x1: float, yc: float, h: float, r: float = 4.0) -> str:
    """Horizontal bar from baseline x0 to x1, only the data end rounded."""
    top, bot = yc - h / 2, yc + h / 2
    r = min(r, h / 2, abs(x1 - x0))
    s = 1 if x1 >= x0 else -1
    return (f"M{x0:.1f},{top:.1f}H{x1 - s * r:.1f}Q{x1:.1f},{top:.1f} {x1:.1f},{top + r:.1f}"
            f"V{bot - r:.1f}Q{x1:.1f},{bot:.1f} {x1 - s * r:.1f},{bot:.1f}H{x0:.1f}Z")


def _bars(title: str, means: dict[str, float], cis: dict[str, float] | None) -> str:
    W, row, L, R = 320, 26, 70, 58
    H = row * len(AGENT_ORDER) + 4
    lo, hi = min(0.0, *means.values()), max(0.0, *means.values())
    span = (hi - lo) or 1.0

    def X(v: float) -> float:
        return L + (v - lo) / span * (W - L - R)

    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Mean profit per agent, {_e(title)}">']
    for i, a in enumerate(AGENT_ORDER):
        yc = 2 + row * i + row / 2
        v = means[a]
        ci = f" ± {cis[a]:.2f}" if cis else ""
        tipv = f"<b>{_e(title)}</b>{_e(AGENT_NAME[a])}: {v:+.2f}{ci}"
        cls = ' class="ours"' if a == "adaptive" else ""
        g.append(f'<rect class="hit" x="0" y="{yc - row / 2:.1f}" width="{W}" height="{row}" rx="4" data-tip="{_e(tipv)}"/>')
        g.append(f'<text{cls} x="0" y="{yc + 4:.1f}" pointer-events="none">{_e(AGENT_SHORT[a])}</text>')
        g.append(f'<path d="{_hbar(X(0), X(v), yc, 12)}" fill="var(--s-{_CSSKEY[a]})" pointer-events="none"/>')
        val_cls = ' class="val ours"' if a == "adaptive" else ' class="val"'
        g.append(f'<text{val_cls} x="{W}" y="{yc + 4:.1f}" text-anchor="end" pointer-events="none">{v:+.2f}</text>')
    g.append(f'<line class="zero" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="0" y2="{H}"/>')
    g.append("</svg>")
    return "".join(g)


def _spark(key: str, curve: dict) -> str:
    W, H, L, R, T, B = 320, 78, 2, 2, 6, 6
    t = curve["t"]
    allv = [v for a in AGENT_ORDER for v in curve["v"][a]] + [0.0]
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1.0
    x0, x1 = L, W - R

    def X(i: int) -> float:
        return x0 + (x1 - x0) * i / max(len(t) - 1, 1)

    def Y(v: float) -> float:
        return T + (hi - v) / span * (H - T - B)

    g = [f'<svg class="eq" data-k="{_e(key)}" data-x0="{x0}" data-x1="{x1}" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="Equity over one episode">',
         f'<line class="zero" x1="{x0}" x2="{x1}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke-dasharray="2 3"/>']
    for a in AGENT_ORDER:  # ours drawn last, on top
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(curve["v"][a]))
        g.append(f'<polyline points="{pts}" fill="none" stroke="var(--s-{_CSSKEY[a]})" stroke-width="2" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')
    g.append(f'<line class="xh" x1="0" x2="0" y1="{T}" y2="{H - B}"/>')
    g.append(f'<rect class="ov" x="{x0}" y="0" width="{x1 - x0}" height="{H}" fill="transparent"/>')
    g.append("</svg>")
    return "".join(g)


def _card(key: str, title: str, pnls: dict, means: dict, cis: dict | None, curve: dict | None) -> tuple[str, str]:
    o = _outcome(pnls)
    a, b = o["pair"]
    body = [f'<article class="card mk"><div class="mk-h"><h3>{_e(title)}</h3>{_badge(o)}</div>',
            f'<p class="why">{_e(SCENARIO_BLURB.get(key, ""))}</p>', _bars(title, means, cis)]
    if curve:
        body.append('<p class="cap">Equity through one episode · hover to compare</p>')
        body.append(_spark(key, curve))
    body.append(f'<div class="mk-f"><span>{_e(AGENT_SHORT[a])} vs {_e(AGENT_SHORT[b])}: paired t = {o["t"]:+.1f}</span>'
                f'<span>{o["n"]} runs</span></div></article>')
    return "".join(body), o["kind"]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}{'es' if word.endswith('s') else 's'}"


def _oos_strip(rep: dict) -> str:
    """Every unseen market as a column of three dots: who made what, market by market."""
    pn = {a: rep["oos"][a]["pnl"] for a in AGENT_ORDER}
    n = len(pn["adaptive"])
    allv = [v for a in AGENT_ORDER for v in pn[a]] + [0.0]
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1.0
    W, H, L, R, T, B = 660, 230, 40, 8, 10, 28
    col = (W - L - R) / n

    def Y(v: float) -> float:
        return T + (hi - v) / span * (H - T - B)

    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Profit in each unseen market, per agent">']
    for v in (lo, 0.0, hi):
        g.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{"0" if v == 0 else f"{v:+.0f}"}</text>')
    g.append(f'<line class="zero" x1="{L}" x2="{W - R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    for i in range(n):
        cx = L + col * i + col / 2
        tipv = f"<b>Unseen market {i + 1}</b>" + "".join(
            f"{_e(AGENT_NAME[a])}: {pn[a][i]:+.2f}<br>" for a in reversed(AGENT_ORDER))
        g.append(f'<rect class="hit" x="{L + col * i:.1f}" y="0" width="{col:.1f}" height="{H - B + 4}" rx="4" '
                 f'data-tip="{_e(tipv)}"/>')
        g.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{Y(min(pn[a][i] for a in AGENT_ORDER)):.1f}" '
                 f'y2="{Y(max(pn[a][i] for a in AGENT_ORDER)):.1f}" stroke="var(--line)" stroke-width="2" '
                 f'pointer-events="none"/>')
        for a in AGENT_ORDER:
            g.append(f'<circle cx="{cx:.1f}" cy="{Y(pn[a][i]):.1f}" r="5" fill="var(--s-{_CSSKEY[a]})" '
                     f'stroke="var(--surface)" stroke-width="2" pointer-events="none"/>')
        g.append(f'<text x="{cx:.1f}" y="{H - 8}" text-anchor="middle">{i + 1}</text>')
    g.append("</svg>")
    return "".join(g)


def _tally(kinds: list[str]) -> str:
    labels = (("win", "wins"), ("lead", "leads"), ("tie", "ties"), ("loss", "losses"))
    return '<div class="tally">' + "".join(
        f'<div><div class="n {k}">{kinds.count(k)}</div><div class="l">{_ICON[k]} {lab}</div></div>' for k, lab in labels
    ) + "</div>"


def render_html(rep: dict) -> str:
    cfg = rep["config"]
    scen = list(rep["solo"]) + ["oos"]
    oos = rep["oos"]["paired"]
    allsum = list(rep["solo"].values()) + [rep["oos"]]

    # ---- market scorecards
    solo_cards, solo_kinds = [], []
    for s in scen:
        summ = rep["oos"] if s == "oos" else rep["solo"][s]
        title = f"{oos['n']} unseen random markets" if s == "oos" else SCENARIO_NAME[s]
        html_, kind = _card(
            s, title,
            {a: summ[a]["pnl"] for a in AGENT_ORDER},
            {a: summ[a]["pnl_mean"] for a in AGENT_ORDER},
            {a: summ[a]["pnl_ci95"] for a in AGENT_ORDER},
            rep["curves"].get(s),
        )
        solo_cards.append(html_)
        solo_kinds.append(kind)

    arena_cards, arena_kinds = [], []
    for s, res in rep["arena"].items():
        html_, kind = _card(
            s, SCENARIO_NAME[s],
            {a: res[a]["pnl"] for a in AGENT_ORDER},
            {a: res[a]["mean"] for a in AGENT_ORDER},
            {a: res[a]["ci95"] for a in AGENT_ORDER},
            None,
        )
        arena_cards.append(html_)
        arena_kinds.append(kind)

    # ---- headline numbers
    sh = {a: sum(s[a]["sharpe"] for s in allsum) / len(allsum) for a in AGENT_ORDER}
    dd = {a: max(s[a]["max_dd"] for s in allsum) for a in AGENT_ORDER}
    kpis = [
        (f"{sh['adaptive']:.1f}", f"average Sharpe (A-S {sh['avellaneda_stoikov']:.1f}, naive {sh['naive']:.1f})"),
        (f"{oos['avellaneda_stoikov']['wins']} / {oos['n']}", "unseen markets where it beat the textbook model"),
        (f"{rep['violations']}", f"risk-rule violations in {rep['invariant_checks']:,} checks"),
        (f"{rep['latency']['adaptive']['p50']:.0f} µs", "median time to decide a quote"),
    ]
    kpi_html = "".join(f'<div class="kpi"><div class="v">{_e(v)}</div><div class="k">{_e(k)}</div></div>'
                       for v, k in kpis)

    # ---- risk cards
    stats = {}
    for a in AGENT_ORDER:
        stats[a] = {
            "sharpe": sh[a],
            "dd": dd[a],
            "pos": max(s[a]["max_abs_pos"] for s in allsum),
            "kills": sum(s[a]["kills"] for s in allsum),
            "mk": sum(s[a]["markout"] for s in allsum) / len(allsum),
        }
    best = {
        "sharpe": max(AGENT_ORDER, key=lambda a: stats[a]["sharpe"]),
        "dd": min(AGENT_ORDER, key=lambda a: stats[a]["dd"]),
        "mk": max(AGENT_ORDER, key=lambda a: stats[a]["mk"]),
    }
    lim = rep["limits"]
    risk_cards = []
    for a in AGENT_ORDER:
        st, lat = stats[a], rep["latency"][a]

        def dd_(k: str, text: str) -> str:
            return f'<dd class="best">{text}</dd>' if best.get(k) == a else f"<dd>{text}</dd>"

        ours = '<span class="ourtag">ours</span>' if a == "adaptive" else ""
        risk_cards.append(
            f'<div class="card"><div class="hd"><i class="sw" style="background:var(--s-{_CSSKEY[a]})"></i>'
            f'<h3>{_e(AGENT_NAME[a])}</h3>{ours}</div><p class="role">{_e(AGENT_ROLE[a])}</p><dl>'
            f'<dt>Average Sharpe</dt>{dd_("sharpe", format(st["sharpe"], ".2f"))}'
            f'<dt>Worst drawdown</dt>{dd_("dd", format(st["dd"], ",.2f"))}'
            f'<dt>Peak position</dt><dd>{st["pos"]} / {lim["max_position"]}</dd>'
            f'<dt>Kill-switch trips</dt><dd>{st["kills"]}</dd>'
            f'<dt>Edge per unit traded (ticks)</dt>{dd_("mk", format(st["mk"], "+.2f"))}'
            f'<dt>Latency p50 / p99</dt><dd>{lat["p50"]:.0f} / {lat["p99"]:.0f} µs</dd></dl></div>'
        )

    # ---- full tables (also the accessible table view of every chart)
    head = "".join(f"<th>{_e(AGENT_NAME[a])}</th>" for a in AGENT_ORDER)

    def table(rows: list[str]) -> str:
        return (f'<div class="tbl"><table><thead><tr><th>Market</th>{head}<th class="res">Result</th></tr></thead>'
                f"<tbody>{''.join(rows)}</tbody></table></div>")

    solo_rows = []
    for s in scen:
        summ = rep["oos"] if s == "oos" else rep["solo"][s]
        o = _outcome({a: summ[a]["pnl"] for a in AGENT_ORDER})
        cells = "".join(f'<td{_ours(a)}>{summ[a]["pnl_mean"]:+.2f} '
                        f'<small>± {summ[a]["pnl_ci95"]:.2f}</small></td>' for a in AGENT_ORDER)
        solo_rows.append(f'<tr><td>{_e(SCENARIO_NAME[s])}</td>{cells}<td class="res">{_e(o["text"])} '
                         f'<small>(t = {o["t"]:+.1f})</small></td></tr>')
    arena_rows = []
    for s, res in rep["arena"].items():
        o = _outcome({a: res[a]["pnl"] for a in AGENT_ORDER})
        cells = "".join(f'<td{_ours(a)}>{res[a]["mean"]:+.2f} '
                        f'<small>± {res[a]["ci95"]:.2f}</small></td>' for a in AGENT_ORDER)
        arena_rows.append(f'<tr><td>{_e(SCENARIO_NAME[s])}</td>{cells}<td class="res">{_e(o["text"])} '
                          f'<small>(t = {o["t"]:+.1f})</small></td></tr>')

    curves = {s: {"t": c["t"], "v": c["v"], "order": list(AGENT_ORDER), "name": AGENT_NAME, "css": _CSSKEY}
              for s, c in rep["curves"].items()}
    curves_json = json.dumps(curves).replace("</", "<\\/")

    chips = "".join(
        f'<span class="chip"><i class="sw" style="background:var(--s-{_CSSKEY[a]})"></i><b>{_e(AGENT_NAME[a])}'
        f'{" (ours)" if a == "adaptive" else ""}</b>{_e(AGENT_ROLE[a].split(": ", 1)[-1])}</span>'
        for a in AGENT_ORDER
    )
    legend = "".join(f'<span><i class="sw" style="background:var(--s-{_CSSKEY[a]})"></i> {_e(AGENT_NAME[a])}</span>'
                     for a in AGENT_ORDER)
    key = (f'<div class="key"><span>{_ICON["win"]} Win: ahead with paired t &gt; {TIE_T:g}</span>'
           f'<span>{_ICON["lead"]} Lead: highest mean, but t ≤ {TIE_T:g}</span>'
           f'<span>{_ICON["tie"]} Tie: another agent is ahead, by less than t = {TIE_T:g}</span>'
           f'<span>{_ICON["loss"]} Loss: another agent is clearly ahead</span></div>')

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Problem 3 · Market-making scorecard</title><style>{_CSS}</style></head>
<body><div class="viz-root"><div class="wrap">
<div class="eyebrow">Yubi Engineering Challenge · Problem 3</div>
<h1>Adversarial market maker: scorecard</h1>
<p class="sub">A market maker earns the bid-ask spread from ordinary traders and loses it to informed traders who
know where the price is going. Three strategies face identical markets: {cfg['seeds']} held-out histories per
market, {cfg['steps']:,} steps each. Profit is in currency units (1 tick = 0.01).</p>
<div class="chips">{chips}</div>

<div class="hero">
<div class="card"><h3>Adaptive agent, {len(solo_kinds)} solo tests</h3>{_tally(solo_kinds)}
<p class="note">Head to head in one shared market: {_plural(arena_kinds.count('win'), 'win')},
{_plural(arena_kinds.count('lead'), 'lead')}, {_plural(arena_kinds.count('tie'), 'tie')} and
{_plural(arena_kinds.count('loss'), 'loss')} across {len(arena_kinds)} markets.</p></div>
<div class="card"><div class="kpis">{kpi_html}</div>{key}</div>
</div>

<h2>Solo: each agent alone in the market</h2>
<p class="sub">Bars show mean profit per episode on this card's own scale; hover a row for the 95% interval.
The line chart replays one episode.</p>
<div class="grid">{''.join(solo_cards)}
<div class="card wide"><h3>The {oos['n']} unseen markets, one by one</h3>
<p class="why">Each column is one random market. Adaptive beat the textbook model in
{oos['avellaneda_stoikov']['wins']} of {oos['n']} and naive in {oos['naive']['wins']} of {oos['n']}.
Hover a column for the numbers.</p><div class="key" style="margin:0">{legend}</div>{_oos_strip(rep)}</div></div>

<h2>Arena: all three in the same market</h2>
<p class="sub">The agents quote side by side and compete for the same incoming orders,
{cfg['arena_seeds']} runs per market.</p>
<div class="grid">{''.join(arena_cards)}</div>

<h2>Risk and safety</h2>
<p class="sub">Across all solo and unseen-market runs. The position limit is {lim['max_position']} units and the kill
switch trips at a drawdown of {lim['max_drawdown_ccy']:,.0f}. ✓ marks the best value.</p>
<div class="risk">{''.join(risk_cards)}</div>
<p class="note">{rep['invariant_checks']:,} invariant checks ran during this benchmark (position limit, no crossed
quotes, no double fills, exact accounting, reduce-only after the kill switch). Violations: {rep['violations']}.</p>

<details class="card"><summary>Full numbers as tables</summary>
<h3>Solo: mean profit ± 95% interval</h3>{table(solo_rows)}
<h3>Arena: mean profit ± 95% interval</h3>{table(arena_rows)}
<p class="note">Markouts, fills and every paired test are in <code>benchmark.md</code> and
<code>benchmark.json</code>.</p></details>

<footer>Generated by <code>python -m mm.run</code> in {rep['wall_time_s']:.1f}s · Python {_e(rep['env']['python'])}
· numpy {_e(rep['env']['numpy'])} · {_e(rep['env']['machine'])}</footer>
</div><div id="tip" role="tooltip"></div></div>
<script type="application/json" id="curves">{curves_json}</script>
<script>{_JS}</script></body></html>
"""
