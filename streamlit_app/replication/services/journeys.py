"""
Journeys of a note: N paths, their outcome, one typical path per outcome
========================================================================

Pure service (no Streamlit) behind « Comment vit la note » in Structurer.

- ``simulate_pool`` draws the pool of ``JOURNEY_POOL_SIZE`` paths on the
  replication engine (``backend.accel.spot_paths``: the Rust kernels, Numba as
  fallback, under the six models), then reads the note's events on every path
  at once with NumPy: knock-in touch, coupons paid at each observation date,
  capital at the stop, outcome. The engine's own stop step and stop level are
  kept, so the reading cannot disagree with the kernels. Path ``p`` uses the
  kernels' per-path seed, so a larger pool only adds paths: the N slider of
  the tab takes a prefix.
- ``OUTCOMES[kind]`` lists the outcomes a note kind can have, in reading
  order, with a short label. Each path falls in exactly one.
- ``typical_index`` picks the typical path of an outcome from the whole pool:
  the path whose total flow is the median of its outcome, the lowest index on
  a tie, so the case shown does not move with N.
- ``ledger`` lists the flows of one path, date by date, from the reference
  event walk of ``services.replay`` on that path.

Every value is in % of the nominal and of the fixing, undiscounted.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses

import numpy as np

from backend.accel import spot_paths
from backend.accel.note_spec import NoteSpec, note_spec_from_product
from backend.core.interfaces import Model
from backend.hedging.backtest import grid_steps, kernel_model
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    NOTE_KIND_CAPITAL_PROTECTED,
    NOTE_KIND_PHOENIX,
    NOTE_KIND_REVERSE_CONVERTIBLE,
)
from backend.utils.constants.time import OBSERVATION_PERIODS
from backend.utils.logging import get_logger
from streamlit_app.replication.services.replay import PathOutcome, _events
from streamlit_app.replication.services.termsheet import TermSheet, effective_frequency

logger = get_logger(__name__)

__all__ = [
    "JOURNEY_DEFAULT_N",
    "JOURNEY_MIN_N",
    "JOURNEY_POOL_SIZE",
    "JOURNEY_SEED",
    "JOURNEY_STEP_N",
    "OUTCOMES",
    "JourneyPool",
    "LedgerRow",
    "ledger",
    "outcome_label",
    "outcome_shares",
    "possible_outcomes",
    "simulate_pool",
    "typical_index",
]

JOURNEY_POOL_SIZE = 2000
JOURNEY_MIN_N = 20
JOURNEY_STEP_N = 20
JOURNEY_DEFAULT_N = 100
JOURNEY_SEED = 11
_DRAW_PER_YEAR = 52  # weekly points for the drawing, observation dates kept

# (key, short label) of each outcome, in reading order, per note kind.
OUTCOMES: dict[str, tuple[tuple[str, str], ...]] = {
    "phoenix": (
        ("called", "Rappel anticipé"),
        ("intact", "Barrière intacte"),
        ("touched_par", "Touchée, capital rendu"),
        ("loss", "Perte en capital"),
    ),
    "reverse_convertible": (
        ("intact", "Barrière intacte"),
        ("touched_par", "Touchée, capital rendu"),
        ("loss_covered", "Perte couverte"),
        ("loss", "Perte en capital"),
    ),
    "capital_protected": (
        ("protected", "Capital protégé"),
        ("participation", "Hausse partagée"),
        ("capped", "Hausse plafonnée"),
    ),
}


def outcome_label(ts: TermSheet, key: str) -> str:
    """Short display label of ``key``, adapted to European maturity barriers."""
    if (
        key == "intact"
        and ts.kind != "capital_protected"
        and ts.barrier_monitoring == "maturity"
    ):
        return "Pair à l’échéance"
    return dict(OUTCOMES[ts.kind])[key]


def possible_outcomes(ts: TermSheet) -> tuple[tuple[int, str, str], ...]:
    """``(index, key, label)`` of outcomes that are structurally possible for ``ts``.

    A European maturity barrier cannot be breached and still redeem at par
    (``touched_par`` is impossible), and an uncapped protected note cannot hit
    ``capped``. Pool indices in ``JourneyPool.outcome`` stay aligned with
    ``OUTCOMES[ts.kind]``.
    """
    out: list[tuple[int, str, str]] = []
    for idx, (key, _raw) in enumerate(OUTCOMES[ts.kind]):
        if (
            key == "touched_par"
            and ts.kind != "capital_protected"
            and ts.barrier_monitoring == "maturity"
        ):
            continue
        if (
            key == "loss_covered"
            and ts.kind == "reverse_convertible"
            and ts.barrier_monitoring == "maturity"
            and ts.coupon_rate * ts.maturity <= 1.0 - ts.ki_barrier + 1e-9
        ):
            continue
        if key == "capped" and ts.kind == "capital_protected" and ts.cap is None:
            continue
        out.append((idx, key, outcome_label(ts, key)))
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class LedgerRow:
    """One flow date of a path: level, what happened, flow and running total."""

    t: float
    level: float  # % of the fixing
    event: str
    coupon: float  # % of nominal
    capital: float  # % of nominal
    cumulated: float  # % of nominal, coupons and capital received so far


@dataclasses.dataclass(frozen=True, eq=False)
class JourneyPool:
    """The pool of paths of one note under one model.

    ``spots`` holds every path on the pricing grid. ``times`` is the drawing
    grid (weekly and every observation date) and ``draw_steps`` its grid
    indices. ``levels`` is the level in % of the fixing on that grid, ``NaN``
    once the note has stopped, ``levels_held`` the same held at its stop
    value. ``received`` is what the investor has received by each drawing
    time (coupons and capital, % of nominal). ``outcome`` is the index in
    ``OUTCOMES[kind]``. ``ki_time`` is ``NaN`` for an untouched path.
    """

    kind: str
    model: str
    maturity: float
    rate: float
    spec: NoteSpec
    spots: np.ndarray
    step_times: np.ndarray
    obs_times: np.ndarray
    times: np.ndarray
    draw_steps: np.ndarray
    levels: np.ndarray
    levels_held: np.ndarray
    received: np.ndarray
    stop_step: np.ndarray
    stop_time: np.ndarray
    ki_time: np.ndarray
    final_level: np.ndarray
    coupons: np.ndarray
    capital: np.ndarray
    total: np.ndarray
    outcome: np.ndarray

    @property
    def size(self) -> int:
        return int(self.outcome.size)

    def path(self, i: int) -> PathOutcome:
        """The reference event walk of path ``i`` (``services.replay``)."""
        return _events(self.spec, self.spots[i], self.rate, self.maturity)


def _read_events(
    spec: NoteSpec, spots: np.ndarray, stop: np.ndarray, called: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Knock-in step (-1 if none), coupons paid at each observation (``(N,
    n_obs)``, currency) and capital paid at the stop (currency), for every path
    at once. Same order as the kernels: coupon, then call, on each date."""
    n_paths, n1 = spots.shape
    n = n1 - 1
    fix = spots[:, 0]
    steps = np.arange(n1)
    alive = steps[np.newaxis, :] <= stop[:, np.newaxis]
    obs = spec.obs_steps.astype(np.int64)
    if spec.kind_id == NOTE_KIND_CAPITAL_PROTECTED:
        ki_step = np.full(n_paths, -1)
    else:
        below = spots <= (spec.ki_barrier * fix)[:, np.newaxis]
        if spec.ki_at_maturity:
            hit = np.zeros_like(below)
            mat_autocall = (
                (spec.kind_id == NOTE_KIND_PHOENIX)
                & (n >= spec.first_call_step)
                & ((spots[:, n] / fix) >= spec.autocall)
            )
            hit[:, n] = below[:, n] & alive[:, n] & ~mat_autocall
        elif spec.ki_every_step:
            hit = below & alive
        else:
            hit = np.zeros_like(below)
            hit[:, obs] = below[:, obs] & alive[:, obs]
        ki_step = np.where(hit.any(axis=1), np.argmax(hit, axis=1), -1)

    amt = spec.coupon_per_obs * spec.notional
    paid = np.zeros((n_paths, obs.size))
    unpaid = np.zeros(n_paths)
    for k, j in enumerate(obs):
        on = j <= stop
        perf = spots[:, j] / fix
        if spec.kind_id == NOTE_KIND_PHOENIX:
            if spec.memory:
                unpaid = np.where(on, unpaid + amt, unpaid)
                pay = on & (perf >= spec.coupon_barrier)
                paid[:, k] = np.where(pay, unpaid, 0.0)
                unpaid = np.where(pay, 0.0, unpaid)
            else:
                paid[:, k] = np.where(on & (perf >= spec.coupon_barrier), amt, 0.0)
        elif spec.kind_id == NOTE_KIND_REVERSE_CONVERTIBLE:
            paid[:, k] = np.where(on, amt, 0.0)

    final = spots[:, n] / fix
    if spec.kind_id == NOTE_KIND_CAPITAL_PROTECTED:
        up = np.minimum(np.maximum(final - 1.0, 0.0), spec.cap - 1.0)
        capital = spec.notional * (spec.protection + spec.participation * up)
    else:
        breached = (ki_step >= 0) & ~called
        capital = np.where(
            breached, spec.notional * np.minimum(final, 1.0), spec.notional
        )
    return ki_step, paid, capital


def _classify(
    ts: TermSheet,
    n: int,
    stop: np.ndarray,
    touched: np.ndarray,
    final: np.ndarray,
    capital: np.ndarray,
    coupons: np.ndarray,
) -> np.ndarray:
    """Index of every path's outcome in ``OUTCOMES[ts.kind]`` (% units)."""
    keys = [k for k, _ in OUTCOMES[ts.kind]]
    full = 100.0 - 1e-9
    if ts.kind == "capital_protected":
        out = np.full(stop.size, keys.index("participation"))
        out[final <= 100.0] = keys.index("protected")
        if ts.cap is not None:
            out[final >= 100.0 * ts.cap] = keys.index("capped")
        return out
    out = np.full(stop.size, keys.index("loss"))
    if ts.kind == "reverse_convertible":
        out[(capital < full) & (capital + coupons >= full)] = keys.index("loss_covered")
    out[touched & (capital >= full)] = keys.index("touched_par")
    out[~touched] = keys.index("intact")
    if ts.kind == "phoenix":
        out[stop < n] = keys.index("called")
    return out


def simulate_pool(
    ts: TermSheet,
    market: SyntheticMarket,
    model: Model,
    model_name: str,
    size: int = JOURNEY_POOL_SIZE,
) -> JourneyPool:
    """Paths ``0 .. size-1`` of the note on the engine, read and classified."""
    T = float(ts.maturity)
    n = grid_steps(T)
    dt = T / n
    spec = note_spec_from_product(ts.build_note(), n, market.rate)
    paths, spots = spot_paths(
        spec,
        kernel_model(model),
        market.spot,
        market.rate,
        market.dividend_yield,
        T,
        n,
        size,
        JOURNEY_SEED,
    )
    stop = np.asarray(paths.stop_step, dtype=np.int64)
    called = np.asarray(paths.called, dtype=bool)
    ki_step, paid, capital_cur = _read_events(spec, spots, stop, called)
    unit = 100.0 / ts.notional
    obs = spec.obs_steps.astype(np.int64)

    weekly = np.round(np.linspace(0, n, max(2, round(_DRAW_PER_YEAR * T)) + 1))
    draw = np.unique(np.concatenate([weekly.astype(np.int64), obs]))
    fix = spots[:, 0]
    held_idx = np.minimum(draw[np.newaxis, :], stop[:, np.newaxis])
    levels_held = 100.0 * np.take_along_axis(spots, held_idx, axis=1) / fix[:, None]
    levels = np.where(draw[np.newaxis, :] <= stop[:, np.newaxis], levels_held, np.nan)
    # Received by each drawing time: coupons of the dates passed, then capital.
    cum_cpn = np.cumsum(paid, axis=1) * unit
    k_obs = np.searchsorted(obs, draw, side="right")  # dates passed by draw[t]
    received = np.where(k_obs > 0, cum_cpn[:, np.maximum(k_obs - 1, 0)], 0.0)
    capital = capital_cur * unit
    received = received + np.where(
        draw[np.newaxis, :] >= stop[:, np.newaxis], capital[:, None], 0.0
    )

    coupons = paid.sum(axis=1) * unit
    final = 100.0 * np.asarray(paths.s_stop) / fix
    touched = ki_step >= 0
    outcome = _classify(ts, n, stop, touched, final, capital, coupons)
    logger.debug("journey pool %s %s: %d paths", ts.kind, model_name, size)
    return JourneyPool(
        kind=ts.kind,
        model=model_name,
        maturity=T,
        rate=market.rate,
        spec=spec,
        spots=spots,
        step_times=np.arange(n + 1) * dt,
        obs_times=obs * dt,
        times=draw * dt,
        draw_steps=draw,
        levels=levels,
        levels_held=levels_held,
        received=received,
        stop_step=stop,
        stop_time=stop * dt,
        ki_time=np.where(touched, ki_step * dt, np.nan),
        final_level=final,
        coupons=coupons,
        capital=capital,
        total=capital + coupons,
        outcome=outcome,
    )


def outcome_shares(pool: JourneyPool, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Share of each outcome on the first ``n`` paths, and its 95 % half-width."""
    k = len(OUTCOMES[pool.kind])
    counts = np.bincount(pool.outcome[:n], minlength=k).astype(np.float64)
    p = counts / n
    return p, 1.96 * np.sqrt(p * (1.0 - p) / n)


def typical_index(pool: JourneyPool, outcome: int) -> int | None:
    """Index of the median-total path of ``outcome`` in the whole pool, or None."""
    idx = np.flatnonzero(pool.outcome == outcome)
    if idx.size == 0:
        return None
    totals = pool.total[idx]
    gap = np.abs(totals - float(np.median(totals)))
    return int(idx[np.flatnonzero(gap == gap.min())[0]])


def _single_coupon(ts: TermSheet) -> float:
    """Coupon of one observation date, in % of nominal."""
    period = OBSERVATION_PERIODS[
        effective_frequency(ts.maturity, ts.observation_frequency)
    ]
    return 100.0 * ts.coupon_rate * period


def ledger(ts: TermSheet, pool: JourneyPool, seed: int) -> tuple[LedgerRow, ...]:
    """Dates of path ``seed`` that matter: each observation, the knock-in touch
    (its own row, at its exact date) and the final payment."""
    out = pool.path(seed)
    n = out.spot.size - 1
    dt = pool.maturity / n
    fix = out.spot[0]
    unit = 100.0 / ts.notional
    single = _single_coupon(ts)
    dated: list[tuple[int, int, str, float, float]] = []  # step, order, event, cpn, cap
    has_final_row = False
    for e in out.events:
        coupon = unit * e.coupon_paid
        capital = 0.0
        early_call = e.called and e.step < n
        if early_call:
            capital = 100.0
            has_final_row = True
            what = "Rappel, nominal remboursé"
            if coupon > 0.0:
                what += " avec le coupon"
        elif coupon > 0.0:
            what = "Coupon payé" + (" avec mémoire" if coupon > single + 1e-9 else "")
        elif e.coupon_missed:
            what = "Coupon manqué"
        else:
            what = "Observation"
        if e.step == out.stop_step and not early_call:
            capital = float(pool.capital[seed])
            has_final_row = True
            what += ", remboursement final"
        dated.append((e.step, 1, what, coupon, capital))
    if out.ki_step is not None:
        if ts.barrier_monitoring == "maturity":
            ki_event = "Barrière KI franchie à l’échéance"
        elif ts.barrier_monitoring == "discrete":
            ki_event = "Barrière KI touchée (observation)"
        else:
            ki_event = "Barrière KI touchée"
        dated.append((out.ki_step, 0, ki_event, 0.0, 0.0))
    if not has_final_row:
        dated.append(
            (out.stop_step, 2, "Remboursement final", 0.0, float(pool.capital[seed]))
        )
    rows: list[LedgerRow] = []
    total = 0.0
    for step, _, what, coupon, capital in sorted(dated, key=lambda d: (d[0], d[1])):
        total += coupon + capital
        rows.append(
            LedgerRow(
                step * dt, 100.0 * out.spot[step] / fix, what, coupon, capital, total
            )
        )
    return tuple(rows)
