"""
Exotic payoffs and mark-to-market values over a whole path matrix
=================================================================

The simulation app's P&L evaluates every exotic leg on every simulated path,
once for the terminal P&L and again at each DTE-slider step. This module does
that in one call per leg instead of one Python call per path.

Three entry points, each taking the ``(n_paths, n_steps + 1)`` path matrix and
per-leg scalars, and returning one value per path:

- :func:`breached` — does a path touch ``x <= down`` or ``x >= up`` inside a
  column window (or on given monitoring columns)?
- :func:`terminal_payoffs` — per-share payoff of a path-dependent leg, read on
  columns ``0..=hi`` (``hi`` is the payoff date).
- :func:`mtm_values` — per-share closed-form value at column ``step`` with
  remaining maturity ``tau`` (Reiner-Rubinstein barrier, Goldman-Sosin-Gatto
  and Conze-Viswanathan lookbacks, Rubinstein chooser, digital,
  asset-or-nothing, power, gap, Black-Scholes on the running geometric mean).

Every discrete decision (monitoring columns, window bounds, choice step,
thresholds) is taken by the caller in Python and passed in, so the Rust and
Numba engines only compare and reduce: NumPy rounds half to even, Rust's
``round`` does not, and the two must never disagree on an index.

Engines: the Rust kernels of ``derivatives_rs`` (rayon over paths, GIL released)
when the wheel is installed, else serial Numba twins that call the same scalar
``@njit`` closed forms as the historical per-path loop. The twins are serial on
purpose: a ``parallel=True`` twin costs ~0.4 s of JIT on the deployment
mirror's first call, and the serial loop already removes the Python overhead.
The path matrix is never copied when it is already C-contiguous float64.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

import numpy as np
from numba import njit

from backend.engines.exotic.asset_or_nothing import asset_or_nothing_price
from backend.engines.exotic.barrier import barrier_option_price
from backend.engines.exotic.binary_barrier import binary_barrier_price
from backend.engines.exotic.chooser import chooser_price
from backend.engines.exotic.digital import digital_price
from backend.engines.exotic.discrete_barrier import discrete_barrier_price
from backend.engines.exotic.double_barrier import double_barrier_price
from backend.engines.exotic.gap import gap_option_price
from backend.engines.exotic.lookback import (
    lookback_fixed_price,
    lookback_floating_price,
)
from backend.engines.exotic.power import power_option_price
from backend.core.interfaces import Instrument
from backend.instruments.exotic_advanced import (
    BinaryBarrierOption,
    DiscreteBarrierOption,
    DoubleBarrierOption,
)
from backend.rust_accel import f64, kernels
from backend.utils.constants.constraints import NUMBA_EPS_MATURITY
from backend.utils.logging import get_logger
from backend.utils.math import bs_price

logger = get_logger(__name__)

# ── Leg codes (shared with ``rust/derivatives_rs/src/path_payoffs.rs``) ─────
KNOCK: Final[int] = 1  # vanilla payoff kept iff (breached == knock-in)
BINARY: Final[int] = 2  # cash/asset binary barrier with optional call/put gate
ASIAN: Final[int] = 3  # geometric average
LOOKBACK_FLOATING: Final[int] = 4
LOOKBACK_FIXED: Final[int] = 5
CHOOSER: Final[int] = 6
DIGITAL: Final[int] = 7
ASSET_OR_NOTHING: Final[int] = 8
POWER: Final[int] = 9
GAP: Final[int] = 10
BARRIER: Final[int] = 11  # Reiner-Rubinstein single barrier (mark-to-market)

# Number of ``params`` each code reads (layout documented on the functions).
_TERMINAL_NPARAMS: Final[dict[int, int]] = {
    KNOCK: 3,
    BINARY: 6,
    ASIAN: 0,
    LOOKBACK_FLOATING: 0,
    LOOKBACK_FIXED: 0,
    CHOOSER: 2,
}
_MTM_NPARAMS: Final[dict[int, int]] = {
    BARRIER: 3,
    LOOKBACK_FLOATING: 0,
    LOOKBACK_FIXED: 0,
    ASIAN: 0,
    CHOOSER: 4,
    DIGITAL: 1,
    ASSET_OR_NOTHING: 0,
    POWER: 1,
    GAP: 1,
}
_EXPIRY_EPS: Final[float] = NUMBA_EPS_MATURITY  # the loop's ``tau < 1e-10``
_NO_MONITOR: Final[np.ndarray] = np.empty(0, dtype=np.int64)


# =============================================================================
# Serial Numba twins (one per code: each compiles only when a leg needs it)
# =============================================================================


@njit(cache=True)
def _hit(
    row: np.ndarray, lo: int, hi: int, mon: np.ndarray, down: float, up: float
) -> bool:
    if mon.size > 0:
        for k in range(mon.size):
            x = row[mon[k]]
            if x <= down or x >= up:
                return True
        return False
    for j in range(lo, hi + 1):
        x = row[j]
        if x <= down or x >= up:
            return True
    return False


@njit(cache=True)
def _breached_nb(paths, lo, hi, mon, down, up):  # pragma: no cover - JIT
    out = np.empty(paths.shape[0], dtype=np.bool_)
    for i in range(paths.shape[0]):
        out[i] = _hit(paths[i], lo, hi, mon, down, up)
    return out


@njit(cache=True)
def _knock_nb(
    paths, hi, lo, w_hi, mon, is_call, k, down, up, is_ki
):  # pragma: no cover
    out = np.empty(paths.shape[0])
    for i in range(paths.shape[0]):
        s = paths[i, hi]
        pay = max(s - k, 0.0) if is_call else max(k - s, 0.0)
        out[i] = pay if _hit(paths[i], lo, w_hi, mon, down, up) == is_ki else 0.0
    return out


@njit(cache=True)
def _binary_nb(
    paths, hi, lo, w_hi, mon, k, down, up, is_in, is_asset, gate, cash
):  # pragma: no cover
    out = np.empty(paths.shape[0])
    for i in range(paths.shape[0]):
        s = paths[i, hi]
        amount = s if is_asset else cash
        if gate == 1 and not s > k:
            amount = 0.0
        elif gate == 2 and not s < k:
            amount = 0.0
        out[i] = amount if _hit(paths[i], lo, w_hi, mon, down, up) == is_in else 0.0
    return out


@njit(cache=True)
def _row_stats(row: np.ndarray, hi: int) -> tuple[float, float, float]:
    """(min, max, mean of log) over ``row[0..=hi]``."""
    mn = row[0]
    mx = row[0]
    acc = 0.0
    for j in range(hi + 1):
        x = row[j]
        mn = min(mn, x)
        mx = max(mx, x)
        acc += math.log(x)
    return mn, mx, acc / (hi + 1)


@njit(cache=True)
def _reduce_terminal_nb(paths, hi, code, is_call, k):  # pragma: no cover - JIT
    out = np.empty(paths.shape[0])
    for i in range(paths.shape[0]):
        mn, mx, mlog = _row_stats(paths[i], hi)
        s = paths[i, hi]
        if code == 3:  # ASIAN
            g = math.exp(mlog)
            out[i] = max(g - k, 0.0) if is_call else max(k - g, 0.0)
        elif code == 4:  # LOOKBACK_FLOATING
            out[i] = max(s - mn, 0.0) if is_call else max(mx - s, 0.0)
        else:  # LOOKBACK_FIXED
            out[i] = max(mx - k, 0.0) if is_call else max(k - mn, 0.0)
    return out


@njit(cache=True)
def _chooser_terminal_nb(paths, hi, k, step_tc, threshold):  # pragma: no cover - JIT
    out = np.empty(paths.shape[0])
    for i in range(paths.shape[0]):
        s = paths[i, hi]
        out[i] = max(s - k, 0.0) if paths[i, step_tc] > threshold else max(k - s, 0.0)
    return out


@njit(cache=True)
def _barrier_mtm_nb(
    paths, step, is_call, k, h, is_up, is_ki, tau, r, q, sig
):  # pragma: no cover
    out = np.empty(paths.shape[0])
    for i in range(paths.shape[0]):
        s = paths[i, step]
        hit = False
        for j in range(step + 1):
            x = paths[i, j]
            if (is_up and x >= h) or (not is_up and x <= h):
                hit = True
                break
        if not is_ki and hit:
            out[i] = 0.0
        elif is_ki and hit:
            if tau > _EXPIRY_EPS:
                out[i] = bs_price(s, k, tau, r, sig, is_call, q)
            else:
                out[i] = max(s - k, 0.0) if is_call else max(k - s, 0.0)
        elif is_ki and tau < _EXPIRY_EPS:
            out[i] = 0.0
        else:
            out[i] = barrier_option_price(
                s, k, h, tau, r, q, sig, is_call, is_ki, is_up
            )
    return out


@njit(cache=True)
def _reduce_mtm_nb(
    paths, step, code, is_call, k, tau, r, q, sig
):  # pragma: no cover - JIT
    out = np.empty(paths.shape[0])
    expired = tau < _EXPIRY_EPS
    for i in range(paths.shape[0]):
        mn, mx, mlog = _row_stats(paths[i], step)
        s = paths[i, step]
        if code == 3:  # ASIAN: Black-Scholes on the running geometric mean
            g = math.exp(mlog)
            if expired:
                out[i] = max(g - k, 0.0) if is_call else max(k - g, 0.0)
            else:
                out[i] = bs_price(g, k, tau, r, sig, is_call, q)
        elif code == 4:  # LOOKBACK_FLOATING
            if expired:
                out[i] = max(s - mn, 0.0) if is_call else max(mx - s, 0.0)
            else:
                out[i] = lookback_floating_price(s, mn, mx, tau, r, q, sig, is_call)
        elif expired:  # LOOKBACK_FIXED
            out[i] = max(mx - k, 0.0) if is_call else max(k - mn, 0.0)
        else:
            out[i] = lookback_fixed_price(s, k, mn, mx, tau, r, q, sig, is_call)
    return out


@njit(cache=True)
def _chooser_mtm_nb(
    paths, step, k, made, choice_step, threshold, tc_rem, tau, r, q, sig
):  # pragma: no cover
    out = np.empty(paths.shape[0])
    for i in range(paths.shape[0]):
        s = paths[i, step]
        if made:
            chose_call = paths[i, choice_step] > threshold
            if tau < _EXPIRY_EPS:
                out[i] = max(s - k, 0.0) if chose_call else max(k - s, 0.0)
            else:
                out[i] = bs_price(s, k, tau, r, sig, chose_call, q)
        else:
            out[i] = chooser_price(s, k, tau, tc_rem, r, q, sig)
    return out


@njit(cache=True)
def _spot_mtm_nb(
    paths, step, code, is_call, k, a, tau, r, q, sig
):  # pragma: no cover - JIT
    """Closed forms that only read the spot at ``step`` (``a`` = payout/n/trigger)."""
    out = np.empty(paths.shape[0])
    expired = tau < _EXPIRY_EPS
    for i in range(paths.shape[0]):
        s = paths[i, step]
        if code == 7:  # DIGITAL
            if expired:
                out[i] = a if ((is_call and s > k) or (not is_call and s < k)) else 0.0
            else:
                out[i] = digital_price(s, k, tau, r, q, sig, is_call, a)
        elif code == 8:  # ASSET_OR_NOTHING
            if expired:
                out[i] = s if ((is_call and s > k) or (not is_call and s < k)) else 0.0
            else:
                out[i] = asset_or_nothing_price(s, k, tau, r, q, sig, is_call)
        elif code == 9:  # POWER
            if expired:
                sn = s**a
                out[i] = max(sn - k, 0.0) if is_call else max(k - sn, 0.0)
            else:
                out[i] = power_option_price(s, k, tau, r, q, sig, is_call, a)
        elif expired:  # GAP (a = trigger)
            if is_call:
                out[i] = (s - k) if s > a else 0.0
            else:
                out[i] = (k - s) if s < a else 0.0
        else:
            out[i] = gap_option_price(s, k, a, tau, r, q, sig, is_call)
    return out


# =============================================================================
# Validation
# =============================================================================


def _matrix(paths: np.ndarray) -> np.ndarray:
    m = f64(paths)
    if m.ndim != 2 or m.shape[1] == 0:
        raise ValueError(f"paths must have shape (n_paths, n_steps+1), got {m.shape}")
    return m


def _column(name: str, value: int, ncol: int) -> int:
    v = int(value)
    if not 0 <= v < ncol:
        raise ValueError(f"{name}={v} outside the path columns [0, {ncol - 1}]")
    return v


def _monitor(monitor: np.ndarray | None, ncol: int) -> np.ndarray:
    if monitor is None:
        return _NO_MONITOR
    mon = np.ascontiguousarray(monitor, dtype=np.int64)
    if mon.ndim != 1 or (mon.size and (mon.min() < 0 or mon.max() >= ncol)):
        raise ValueError("monitor must be a 1-D array of valid column indices")
    return mon


def _params(
    code: int, params: Sequence[float], table: dict[int, int], what: str
) -> np.ndarray:
    if code not in table:
        raise ValueError(f"leg code {code} has no {what} kernel")
    p = np.asarray(params, dtype=np.float64).ravel()
    if p.size != table[code]:
        raise ValueError(f"leg code {code} expects {table[code]} params, got {p.size}")
    return np.ascontiguousarray(p)


# =============================================================================
# Public entry points
# =============================================================================


def breached(
    paths: np.ndarray,
    *,
    lo: int,
    hi: int,
    down: float,
    up: float,
    monitor: np.ndarray | None = None,
) -> np.ndarray:
    """Per path: any ``x <= down`` or ``x >= up`` on columns ``lo..=hi``.

    ``monitor`` (column indices) replaces the window when given. Pass
    ``-inf`` / ``+inf`` to disable one side. Returns a bool array.
    """
    m = _matrix(paths)
    ncol = m.shape[1]
    hi = _column("hi", hi, ncol)
    lo = _column("lo", lo, ncol)
    mon = _monitor(monitor, ncol)
    rs = kernels()
    if rs is not None:
        return np.asarray(rs.path_breached(m, lo, hi, mon, float(down), float(up)))
    return np.asarray(_breached_nb(m, lo, hi, mon, float(down), float(up)))


def terminal_payoffs(
    paths: np.ndarray,
    code: int,
    is_call: bool,
    strike: float,
    params: Sequence[float] = (),
    *,
    hi: int,
    lo: int = 0,
    w_hi: int | None = None,
    monitor: np.ndarray | None = None,
) -> np.ndarray:
    """Per-share payoff of one path-dependent leg, paid at column ``hi``.

    ``params`` by code:

    - ``KNOCK``: ``(down, up, is_knock_in)`` — breach window ``lo..=w_hi`` (or
      ``monitor``); vanilla payoff kept iff breached == knock-in.
    - ``BINARY``: ``(down, up, is_in, is_asset, gate, cash)`` — gate 0 none,
      1 pays only if ``S_T > K``, 2 only if ``S_T < K``.
    - ``ASIAN``, ``LOOKBACK_FLOATING``, ``LOOKBACK_FIXED``: none (columns ``0..=hi``).
    - ``CHOOSER``: ``(step_tc, threshold)`` — call iff ``S[step_tc] > threshold``.
    """
    m = _matrix(paths)
    ncol = m.shape[1]
    p = _params(int(code), params, _TERMINAL_NPARAMS, "terminal")
    hi = _column("hi", hi, ncol)
    lo = _column("lo", lo, ncol)
    w_hi = hi if w_hi is None else _column("w_hi", w_hi, ncol)
    mon = _monitor(monitor, ncol)
    if code == CHOOSER:
        _column("step_tc", int(p[0]), ncol)
    k = float(strike)
    rs = kernels()
    if rs is not None:
        return np.asarray(
            rs.path_terminal_payoffs(
                m, int(code), bool(is_call), k, p, hi, lo, w_hi, mon
            )
        )
    if code == KNOCK:
        return np.asarray(
            _knock_nb(m, hi, lo, w_hi, mon, bool(is_call), k, p[0], p[1], bool(p[2]))
        )
    if code == BINARY:
        return np.asarray(
            _binary_nb(
                m,
                hi,
                lo,
                w_hi,
                mon,
                k,
                p[0],
                p[1],
                bool(p[2]),
                bool(p[3]),
                int(p[4]),
                p[5],
            )
        )
    if code == CHOOSER:
        return np.asarray(_chooser_terminal_nb(m, hi, k, int(p[0]), p[1]))
    return np.asarray(_reduce_terminal_nb(m, hi, int(code), bool(is_call), k))


def mtm_values(
    paths: np.ndarray,
    code: int,
    is_call: bool,
    strike: float,
    params: Sequence[float] = (),
    *,
    step: int,
    tau: float,
    rate: float,
    q: float,
    sigma: float,
) -> np.ndarray:
    """Per-share value of one leg at column ``step``, ``tau`` years before expiry.

    Path history is columns ``0..=step``; ``tau < 1e-10`` means expired.
    ``params`` by code:

    - ``BARRIER``: ``(barrier, is_up, is_knock_in)``.
    - ``CHOOSER``: ``(choice_made, choice_step, threshold, t_c_remaining)``.
    - ``DIGITAL``: ``(payout,)``; ``POWER``: ``(n,)``; ``GAP``: ``(trigger,)``.
    - ``ASIAN``, ``LOOKBACK_FLOATING``, ``LOOKBACK_FIXED``, ``ASSET_OR_NOTHING``: none.
    """
    m = _matrix(paths)
    ncol = m.shape[1]
    p = _params(int(code), params, _MTM_NPARAMS, "mark-to-market")
    step = _column("step", step, ncol)
    if code == CHOOSER:
        _column("choice_step", int(p[1]), ncol)
    k, call = float(strike), bool(is_call)
    tau, rate, q, sigma = float(tau), float(rate), float(q), float(sigma)
    rs = kernels()
    if rs is not None:
        return np.asarray(
            rs.path_mtm_values(m, int(code), call, k, p, step, tau, rate, q, sigma)
        )
    if code == BARRIER:
        return np.asarray(
            _barrier_mtm_nb(
                m, step, call, k, p[0], bool(p[1]), bool(p[2]), tau, rate, q, sigma
            )
        )
    if code == CHOOSER:
        return np.asarray(
            _chooser_mtm_nb(
                m, step, k, bool(p[0]), int(p[1]), p[2], p[3], tau, rate, q, sigma
            )
        )
    if code in (DIGITAL, POWER, GAP, ASSET_OR_NOTHING):
        a = p[0] if p.size else 0.0
        return np.asarray(
            _spot_mtm_nb(m, step, int(code), call, k, a, tau, rate, q, sigma)
        )
    return np.asarray(_reduce_mtm_nb(m, step, int(code), call, k, tau, rate, q, sigma))


# =============================================================================
# Haug barriers: registry closed forms over many spots
# =============================================================================


@njit(cache=True)
def _double_barrier_nb(
    s, k, lo, up, t, r, q, sig, is_call, is_ki, d1, d2
):  # pragma: no cover
    out = np.empty(s.size)
    for i in range(s.size):
        out[i] = double_barrier_price(
            s[i], k, lo, up, t, r, q, sig, is_call, is_ki, d1, d2
        )
    return out


@njit(cache=True)
def _discrete_barrier_nb(
    s, k, h, t, r, q, sig, is_call, is_ki, is_up, m, rebate
):  # pragma: no cover
    out = np.empty(s.size)
    for i in range(s.size):
        out[i] = discrete_barrier_price(
            s[i], k, h, t, r, q, sig, is_call, is_ki, is_up, m, rebate
        )
    return out


@njit(cache=True)
def _binary_barrier_nb(s, x, h, cash, t, r, q, sig, btype):  # pragma: no cover - JIT
    out = np.empty(s.size)
    for i in range(s.size):
        out[i] = binary_barrier_price(s[i], x, h, cash, t, r, q, sig, btype)
    return out


def haug_barrier_prices(
    instrument: Instrument,
    spots: np.ndarray,
    *,
    sigma: float,
    rate: float,
    q: float,
) -> np.ndarray | None:
    """Registry price of a double, discrete or binary barrier at many spots.

    Same scalar kernel and arguments as the registry adapters of
    ``backend/engines/exotic/_advanced_registration.py`` (maturity read from
    the instrument), but one Numba call for all spots: the per-spot Python
    dispatch costs ~3.5 us against ~0.1 us of arithmetic. Returns ``None`` for
    any other instrument (the caller keeps its per-spot closure, e.g. for the
    partial-time barrier whose bivariate-normal kernel dominates its cost).
    """
    s = f64(spots).ravel()
    t, r, q, sig = float(instrument.maturity), float(rate), float(q), float(sigma)
    if type(instrument) is DoubleBarrierOption:
        d1, d2 = instrument.curvature
        return np.asarray(
            _double_barrier_nb(
                s,
                instrument.strike,
                instrument.lower,
                instrument.upper,
                t,
                r,
                q,
                sig,
                instrument.is_call,
                instrument.is_knock_in,
                d1,
                d2,
            )
        )
    if type(instrument) is DiscreteBarrierOption:
        return np.asarray(
            _discrete_barrier_nb(
                s,
                instrument.strike,
                instrument.barrier,
                t,
                r,
                q,
                sig,
                instrument.is_call,
                instrument.is_knock_in,
                instrument.is_up,
                instrument.monitoring_points,
                instrument.rebate,
            )
        )
    if type(instrument) is BinaryBarrierOption:
        return np.asarray(
            _binary_barrier_nb(
                s,
                instrument.strike,
                instrument.barrier,
                instrument.cash,
                t,
                r,
                q,
                sig,
                instrument.binary_type,
            )
        )
    return None


__all__ = [
    "ASIAN",
    "ASSET_OR_NOTHING",
    "BARRIER",
    "BINARY",
    "CHOOSER",
    "DIGITAL",
    "GAP",
    "KNOCK",
    "LOOKBACK_FIXED",
    "LOOKBACK_FLOATING",
    "POWER",
    "breached",
    "haug_barrier_prices",
    "mtm_values",
    "terminal_payoffs",
]
