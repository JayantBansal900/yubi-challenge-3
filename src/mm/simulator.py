"""Discrete-time exchange simulator with runtime invariant enforcement.

One step:
  1. every agent observes a ``MarketSnapshot`` and returns a ``QuoteRequest``;
  2. the per-agent ``RiskGuard`` sanitises it into a ``LiveQuote`` (ack'd back);
  3. the pre-drawn takers for the step arrive and route to the best price
     across all agents and the outside public book (ties broken at random);
  4. fills are booked in the integer ``Ledger`` and reported to the agent;
  5. invariants are asserted; equity is marked to the latent fundamental.

Several agents can share one market ("arena" mode). They then compete for the
same takers, which is how the head-to-head tournament round behaves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .ledger import Ledger
from .market import INFORMED, MOMENTUM, NOISE, MarketPath
from .risk import RiskGuard, RiskLimits
from .types import Agent, Fill, LiveQuote, MarketSnapshot, Side

TICK_SIZE = 0.01  # currency per tick, used only for reporting
MARKOUT_HORIZON = 20
INFORMED_EDGE = 1.0  # ticks an informed taker requires before trading


class InvariantViolation(AssertionError):
    """A hard system invariant was broken. Never expected to fire."""


@dataclass(slots=True)
class AgentResult:
    name: str
    pnl_ticks: float  # after liquidating residual inventory across the spread
    equity: np.ndarray  # mark-to-fundamental equity per step (ticks x units)
    n_fills: int
    volume: int
    max_abs_position: int
    mean_abs_position: float
    toxic_share: float  # share of filled qty that came from informed/momentum takers
    markout_per_unit: float  # avg edge per unit vs fundamental MARKOUT_HORIZON later
    latency_ns: np.ndarray
    kill_step: int | None
    rejections: int
    invariant_checks: int
    fills: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # t, side, px, qty, kind

    @property
    def pnl(self) -> float:
        return self.pnl_ticks * TICK_SIZE


@dataclass(slots=True)
class _Slot:
    agent: Agent
    guard: RiskGuard
    ledger: Ledger
    live: LiveQuote
    rem_bid: int = 0
    rem_ask: int = 0


def _check_quote(q: LiveQuote, pbid: int, pask: int, lim: RiskLimits) -> None:
    if q.bid_px is not None:
        if not isinstance(q.bid_px, int) or not (1 <= q.bid_qty <= lim.max_order_qty):
            raise InvariantViolation(f"malformed bid {q}")
        if q.bid_px >= pask:
            raise InvariantViolation(f"bid {q.bid_px} crosses public ask {pask}")
    if q.ask_px is not None:
        if not isinstance(q.ask_px, int) or not (1 <= q.ask_qty <= lim.max_order_qty):
            raise InvariantViolation(f"malformed ask {q}")
        if q.ask_px <= pbid:
            raise InvariantViolation(f"ask {q.ask_px} crosses public bid {pbid}")
    if q.bid_px is not None and q.ask_px is not None and q.bid_px >= q.ask_px:
        raise InvariantViolation(f"self-crossed quote {q}")


def run_episode(
    path: MarketPath,
    agents: list[Agent],
    limits: RiskLimits | None = None,
) -> list[AgentResult]:
    """Run ``agents`` (sharing one market) over a pre-drawn ``path``."""
    lim = limits or RiskLimits()
    n = path.n_steps
    slots = []
    for a in agents:
        a.reset()
        slots.append(_Slot(a, RiskGuard(lim), Ledger(), LiveQuote(None, 0, None, 0)))
    k = len(slots)
    equity = np.zeros((k, n))
    abs_pos = np.zeros((k, n))
    lat = np.zeros((k, n), dtype=np.int64)
    fills: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(k)]
    checks = 0
    fill_id = 0

    value = path.value.tolist()
    pbid_l = path.public_bid.tolist()
    pask_l = path.public_ask.tolist()
    half_l = path.half_spread.tolist()
    mom_l = path.momentum_signal.tolist() if path.momentum_signal is not None else [0] * n
    start, kind, hint, size = path.start, path.kind, path.side_hint, path.size
    pat, tie, target = path.patience, path.tie, path.info_target
    perf = time.perf_counter_ns

    for t in range(n):
        pbid, pask = pbid_l[t], pask_l[t]
        mid = 0.5 * (pbid + pask)

        # 1-2. quote, sanitise, acknowledge
        for i, s in enumerate(slots):
            led = s.ledger
            snap = MarketSnapshot(t, pbid, pask, led.position, led.cash, lim.max_position)
            t0 = perf()
            req = s.agent.on_tick(snap)
            lat[i, t] = perf() - t0
            live = s.guard.sanitize(req, led.position, pbid, pask)
            _check_quote(live, pbid, pask, lim)
            checks += 1
            s.live = live
            s.rem_bid = live.bid_qty if live.bid_px is not None else 0
            s.rem_ask = live.ask_qty if live.ask_px is not None else 0
            s.agent.on_ack(live)

        pos_before = [s.ledger.position for s in slots]

        # 3-4. takers
        v_t = value[t]
        for e in range(start[t], start[t + 1]):
            kd = kind[e]
            best_ask = pask
            best_bid = pbid
            for s in slots:
                if s.rem_ask > 0 and s.live.ask_px < best_ask:  # type: ignore[operator]
                    best_ask = s.live.ask_px  # type: ignore[assignment]
                if s.rem_bid > 0 and s.live.bid_px > best_bid:  # type: ignore[operator]
                    best_bid = s.live.bid_px  # type: ignore[assignment]

            if kd == INFORMED:
                w = target[e]
                if w - best_ask > INFORMED_EDGE:
                    taker_buys = True
                elif best_bid - w > INFORMED_EDGE:
                    taker_buys = False
                else:
                    continue
            elif kd == MOMENTUM:
                sig = mom_l[t]
                if sig == 0:
                    continue
                taker_buys = sig > 0
            else:  # NOISE: price-sensitive, exponential patience scaled to the spread
                taker_buys = hint[e] > 0
                budget = pat[e] * 2.0 * half_l[t]
                if taker_buys and best_ask - v_t > budget:
                    continue
                if not taker_buys and v_t - best_bid > budget:
                    continue

            # Venue choice: all venues at the best price are equally likely.
            if taker_buys:
                cands = [i for i, s in enumerate(slots) if s.rem_ask > 0 and s.live.ask_px == best_ask]
                outside = best_ask == pask
            else:
                cands = [i for i, s in enumerate(slots) if s.rem_bid > 0 and s.live.bid_px == best_bid]
                outside = best_bid == pbid
            n_venues = len(cands) + (1 if outside else 0)
            if not cands:
                continue
            pick = int(tie[e] * n_venues)
            if pick >= len(cands):
                continue  # routed to the outside book
            i = cands[pick]
            s = slots[i]
            if taker_buys:  # we sell
                qty = min(size[e], s.rem_ask)
                s.rem_ask -= qty
                f = Fill(fill_id, t, Side.SELL, s.live.ask_px, qty)  # type: ignore[arg-type]
            else:
                qty = min(size[e], s.rem_bid)
                s.rem_bid -= qty
                f = Fill(fill_id, t, Side.BUY, s.live.bid_px, qty)  # type: ignore[arg-type]
            fill_id += 1
            if s.rem_ask < 0 or s.rem_bid < 0:
                raise InvariantViolation("filled more than the resting quantity")
            s.ledger.apply(f)
            fills[i].append((t, int(f.side), f.px, f.qty, kd))
            s.agent.on_fill(f)

        # 5. invariants + marks
        v_next = value[t + 1]
        for i, s in enumerate(slots):
            led = s.ledger
            if abs(led.position) > lim.max_position:
                raise InvariantViolation(f"{s.agent.name}: |position| {led.position} > {lim.max_position}")
            if not led.reconciles():
                raise InvariantViolation(f"{s.agent.name}: ledger does not reconcile")
            if s.guard.killed:
                before = pos_before[i]
                if abs(led.position) > abs(before) or led.position * before < 0:
                    raise InvariantViolation(f"{s.agent.name}: reduce-only breached after kill switch")
            checks += 3
            equity[i, t] = led.equity(v_next)
            abs_pos[i, t] = abs(led.position)
            s.guard.update_equity(t, led.equity(mid))

    results = []
    v_end, h_end = value[n], half_l[n - 1]
    for i, s in enumerate(slots):
        led = s.ledger
        pnl = led.cash + led.position * v_end - abs(led.position) * h_end
        tox_qty = sum(q for (_, _, _, q, kd) in fills[i] if kd != NOISE)
        mk = 0.0
        for t_f, sd, px, q, _ in fills[i]:
            mk += q * sd * (value[min(t_f + MARKOUT_HORIZON, n)] - px)
        vol = max(led.volume, 1)
        results.append(
            AgentResult(
                name=s.agent.name,
                pnl_ticks=float(pnl),
                equity=equity[i],
                n_fills=led.n_fills,
                volume=led.volume,
                max_abs_position=int(abs_pos[i].max()) if n else 0,
                mean_abs_position=float(abs_pos[i].mean()) if n else 0.0,
                toxic_share=tox_qty / vol if led.volume else 0.0,
                markout_per_unit=mk / vol if led.volume else 0.0,
                latency_ns=lat[i],
                kill_step=s.guard.kill_step,
                rejections=s.guard.rejections,
                invariant_checks=checks,
                fills=fills[i],
            )
        )
    return results


__all__ = ["run_episode", "AgentResult", "InvariantViolation", "TICK_SIZE", "MOMENTUM", "INFORMED", "NOISE"]
