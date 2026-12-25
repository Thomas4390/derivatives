"""
Vanilla Hedge Optimizer
=======================

Two ways to choose a static book of vanillas against a structured note.

Sign convention
---------------
The desk is **short the note**. A hedge offsets the desk's exposure, so it
reproduces the note: hedge buckets ≈ **+** note buckets, hedge P&L ≈ **+** note
P&L. Quantities ``> 0`` mean **buy**, ``< 0`` mean sell. ``residual_buckets`` is
``target - hedge buckets``, the exposure left on the desk.

Bucket matching (``match_buckets``)
-----------------------------------
``target`` is the note's bucketed vega (any shape, flattened internally), the
rows of ``instrument_buckets`` the instruments' buckets in the same flattened
layout and units. With bucket weights ``w`` (ones, or ``1 / se`` when
``target_se`` is given: generalised least squares, noisy buckets count less,
each SE floored at ``HEDGE_SE_FLOOR_REL`` times the largest so that buckets
with zero SE stay finite) the optimizer minimises

    ||w (A^T q - t)||^2 / ||w t||^2
    + ridge * sum_i (q_i ||w a_i|| / ||w t||)^2
    + cost_weight * (sum_i h_i |q_i| / (HEDGE_COST_VOL_REF ||t||_1))^2

Every term is dimensionless. Scaling the notional (the target) scales the
quantities by the same factor, ridge and cost included. The fit and ridge terms
do not depend on the vega unit either (per vol point or per 1.00). The cost
term does: it reads the buckets as **per 1.00 of vol**, the layout of
``Sensitivities.bucket_vega``, so ``HEDGE_COST_VOL_REF = 0.03`` is three vol
points. The ridge acts on each quantity measured in vega (``q_i`` times its
column norm, relative to the target norm): ``ridge = 1e-3`` costs as much as a
0.1 % increase of the squared relative residual per instrument carrying the
full target vega. It makes the Heston problem well posed (the bucket vectors
there have rank 5 at most, so the naked fit has a continuum of solutions). The
cost term is the half-spread cost of the book divided by ``0.03 ||t||_1``, the
target's P&L when every bucket moves by three vol points against the desk (a
typical one-month move of implied vol),
squared: with ``cost_weight = 1`` a hedge whose cost equals that P&L weighs as
much as leaving the target unhedged. The L1 norm (and not ``|sum t|``, the
parallel vega) keeps the scale meaningful for targets whose buckets cancel, and
the L2 norm would shrink it with the number of buckets (180 under Heston).

Solved by ``scipy.optimize.lsq_linear`` on the scaled quantities split into a
long and a short part, ``x = x+ - x-`` with ``x+, x- >= 0``, so that
``sum h |q|`` is linear and fits one augmented row. The ridge rows act on
``x+`` and ``x-`` separately (equal to the ridge on ``x`` at the optimum,
where one of the two is zero). When the active set exceeds ``max_instruments``,
sparse support selection builds a cardinality-constrained subset by forward
greedy screening (exact 1-D quadratic gain on the split ridge+cost objective,
breaking collinear ties by lowest half-spread per unit vega) followed by
1-exchange swap refinement, keeping the better objective between that subset
and one-shot top-``k`` pruning before refitting.

Bucket matching only addresses vega. ``underlying_qty`` is 0 there: the delta of
the note plus options is neutralised separately with the underlying.

Minimum variance (``min_variance``)
-----------------------------------
Regression of the note's discounted payoff on the instruments' discounted
payoffs over common simulated paths (``backend.accel.book_payoffs``),
optionally with the underlying (``underlying_pv``, the discounted terminal
spot, a zero-strike call in ``book_payoffs``), which gives ``underlying_qty``.
Both sides are centred, columns scaled by their standard deviation, ridge on
the scaled coefficients, same pruning (the underlying is always kept and does
not count towards ``max_instruments``). ``residual_buckets`` is empty.

Universe (``hedge_universe``)
-----------------------------
OTM vanillas of the synthetic surface (puts ``K < spot``, calls ``K >= spot``)
up to the note's maturity, priced by Black-Scholes at the quoted implied vol.
Quotes whose half-spread is at least the mid price are untradeable (bid at or
below zero) and excluded, so every listed instrument has a positive bid.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from backend.market.synthetic import SyntheticMarket
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    HEDGE_COST_VOL_REF,
    HEDGE_COST_WEIGHT,
    HEDGE_MAX_INSTRUMENTS,
    HEDGE_QTY_ZERO_TOL,
    HEDGE_RIDGE,
    HEDGE_SE_FLOOR_REL,
)
from backend.utils.logging import get_logger
from backend.utils.math import bs_price

logger = get_logger(__name__)

__all__ = [
    "HedgeInstrument",
    "HedgePortfolio",
    "hedge_universe",
    "instrument_steps",
    "match_buckets",
    "min_variance",
]

_MATURITY_TOL = 1e-12


@dataclass(frozen=True)
class HedgeInstrument:
    """A listed European vanilla on the underlying.

    Attributes
    ----------
    strike : float
        Absolute strike.
    maturity : float
        Years.
    is_call : bool
        Call or put.
    price : float
        Mid price.
    half_spread : float
        Half bid-ask width, price units. Buying costs ``price + half_spread``.
    """

    strike: float
    maturity: float
    is_call: bool
    price: float
    half_spread: float


@dataclass(frozen=True, eq=False)
class HedgePortfolio:
    """A static hedge (sign convention: module docstring, ``> 0`` = buy).

    Attributes
    ----------
    instruments : tuple[HedgeInstrument, ...]
        Instruments kept after pruning, in universe order.
    quantities : np.ndarray
        One quantity per kept instrument.
    underlying_qty : float
        Units of underlying (0 in bucket matching).
    cost : float
        Set-up cost ``sum half_spread * |q|``.
    residual_buckets : np.ndarray
        ``target - hedge buckets`` in the target's shape, empty in ``"variance"``
        mode.
    mode : str
        ``"buckets"`` or ``"variance"``.
    message : str
        Short French summary for display.
    """

    instruments: tuple[HedgeInstrument, ...]
    quantities: np.ndarray
    underlying_qty: float
    cost: float
    residual_buckets: np.ndarray
    mode: str
    message: str


def hedge_universe(
    market: SyntheticMarket, max_maturity: float
) -> tuple[HedgeInstrument, ...]:
    """Tradeable OTM vanillas of ``market`` expiring at or before ``max_maturity``.

    Row-major over (maturity, strike), the order of ``market.quotes()``.
    Excludes quotes with ``half_spread >= price`` (module docstring).
    """
    if not max_maturity > 0.0:
        raise ValueError(f"max_maturity must be positive, got {max_maturity}")
    out: list[HedgeInstrument] = []
    n_skipped = 0
    for i, T in enumerate(market.maturities):
        if T > max_maturity + _MATURITY_TOL:
            continue
        for j, K in enumerate(market.strikes):
            is_call = bool(K >= market.spot)
            price = bs_price(
                market.spot,
                float(K),
                float(T),
                market.rate,
                float(market.ivs[i, j]),
                is_call,
                market.dividend_yield,
            )
            half = float(market.half_spread[i, j])
            if half >= price:
                n_skipped += 1
                continue
            out.append(HedgeInstrument(float(K), float(T), is_call, float(price), half))
    logger.debug(
        "hedge universe up to T=%.2f: %d instruments, %d untradeable skipped",
        max_maturity,
        len(out),
        n_skipped,
    )
    return tuple(out)


def instrument_steps(
    instruments: Sequence[HedgeInstrument], T: float, n_steps: int
) -> np.ndarray:
    """Expiry step of each instrument on a ``n_steps`` grid over ``[0, T]``.

    The ``hedge_steps`` argument of ``backend.accel.book_payoffs``.
    """
    steps = [round(inst.maturity / T * n_steps) for inst in instruments]
    return np.clip(np.array(steps, dtype=np.int64), 0, n_steps)


# --- bucket matching ---------------------------------------------------------------


def _empty(
    target: np.ndarray, mode: str, message: str, residual: np.ndarray | None = None
) -> HedgePortfolio:
    return HedgePortfolio(
        instruments=(),
        quantities=np.zeros(0),
        underlying_qty=0.0,
        cost=0.0,
        residual_buckets=target.copy() if residual is None else residual,
        mode=mode,
        message=message,
    )


def _check_common(ridge: float, max_instruments: int) -> None:
    if ridge < 0.0 or not np.isfinite(ridge):
        raise ValueError(f"ridge must be >= 0, got {ridge}")
    if max_instruments < 1:
        raise ValueError(f"max_instruments must be >= 1, got {max_instruments}")


def _bucket_weights(target_se: np.ndarray | None, size: int) -> np.ndarray:
    if target_se is None:
        return np.ones(size)
    se = np.abs(np.asarray(target_se, dtype=np.float64).ravel())
    if se.size != size:
        raise ValueError(f"target_se has {se.size} entries, target has {size}")
    top = float(se.max()) if se.size else 0.0
    if not top > 0.0:
        return np.ones(size)
    return np.asarray(1.0 / np.maximum(se, HEDGE_SE_FLOOR_REL * top))


def _solve_split(
    basis: np.ndarray, rhs: np.ndarray, ridge: float, cost_row: np.ndarray
) -> np.ndarray:
    """``min ||B x - u||^2 + ridge ||x||^2 + (g . |x|)^2`` by split bounded LS.

    ``basis`` is ``(n_buckets, n)``, ``cost_row`` the ``g`` of length ``n``
    (already multiplied by ``sqrt(cost_weight)``).
    """
    n = basis.shape[1]
    blocks = [np.hstack([basis, -basis])]
    rhs_parts = [rhs]
    if ridge > 0.0:
        blocks.append(np.sqrt(ridge) * np.eye(2 * n))
        rhs_parts.append(np.zeros(2 * n))
    if np.any(cost_row > 0.0):
        blocks.append(np.concatenate([cost_row, cost_row])[None, :])
        rhs_parts.append(np.zeros(1))
    a_mat = np.vstack(blocks)
    b_vec = np.concatenate(rhs_parts)
    rs = _rust_kernels()
    if rs is not None:
        m = 2 * n
        lb = np.zeros(m, dtype=np.float64)
        ub = np.full(m, np.inf, dtype=np.float64)
        x, *_ = rs.bvls_solve(_f64(a_mat), _f64(b_vec), lb, ub, 1e-12, None, None)
        return np.asarray(x[:n] - x[n:])
    res = lsq_linear(
        a_mat,
        b_vec,
        bounds=(0.0, np.inf),
        method="bvls",
        tol=1e-12,
    )
    return np.asarray(res.x[:n] - res.x[n:])


def _top_indices(x: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest ``|x|`` above the zero tolerance, sorted."""
    mag = np.abs(x)
    top = float(mag.max()) if mag.size else 0.0
    thresh = max(HEDGE_QTY_ZERO_TOL * top, HEDGE_QTY_ZERO_TOL)
    live = (
        np.flatnonzero(mag > thresh) if top > HEDGE_QTY_ZERO_TOL else np.zeros(0, int)
    )
    if live.size > k:
        live = live[np.argsort(mag[live])[::-1][:k]]
    return np.sort(live)


def _eval_split_obj(
    basis: np.ndarray,
    rhs: np.ndarray,
    ridge: float,
    cost_row: np.ndarray,
    idx: np.ndarray,
    x: np.ndarray,
) -> float:
    """Exact dimensionless objective ``||B_S x - u||^2 + ridge ||x||^2 + (g_S . |x|)^2``."""
    if idx.size == 0:
        return float(np.dot(rhs, rhs))
    resid = basis[:, idx] @ x - rhs
    cost_val = float(np.dot(cost_row[idx], np.abs(x)))
    return float(np.dot(resid, resid) + ridge * np.dot(x, x) + cost_val * cost_val)


def _screen_best(
    basis: np.ndarray,
    residual: np.ndarray,
    cur_cost: float,
    cost_row: np.ndarray,
    denom: np.ndarray,
    cost_rank: np.ndarray,
    exclude: np.ndarray,
) -> tuple[int, float]:
    """Candidate column maximizing the 1-D exact decrease of the split objective."""
    proj = np.abs(basis.T @ residual)
    margin = np.maximum(proj - cur_cost * cost_row, 0.0)
    gain = (margin * margin) / denom
    gain[exclude] = -1.0
    best = float(np.max(gain)) if gain.size else -1.0
    if best <= 0.0:
        return -1, 0.0
    ties = np.flatnonzero(gain >= best * (1.0 - 1e-6))
    if ties.size > 1:
        j = int(ties[int(np.argmin(cost_rank[ties]))])
    else:
        j = int(ties[0])
    return j, best


def _prune_support(
    basis: np.ndarray,
    rhs: np.ndarray,
    ridge: float,
    cost_row: np.ndarray,
    cost_per_col: np.ndarray,
    max_instruments: int,
    x_full: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cardinality-constrained support selection on the full usable basis.

    When ``x_full`` already has at most ``max_instruments`` active entries, it
    is the global optimum of the constrained problem (refit on the live subset
    when smaller than the full basis). Otherwise, forward greedy selection with
    1-exchange swap refinement avoids collinearity collapse under L2 ridge at
    small or zero ``cost_weight``, compared against one-shot top-``k`` pruning.
    """
    n = basis.shape[1]
    active_full = _top_indices(x_full, n)
    if active_full.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=np.float64)
    if active_full.size <= max_instruments:
        if active_full.size < n:
            x = _solve_split(basis[:, active_full], rhs, ridge, cost_row[active_full])
            live = _top_indices(x, max_instruments)
            keep = active_full[live]
            if keep.size == 0:
                return np.zeros(0, dtype=int), np.zeros(0, dtype=np.float64)
            if keep.size < active_full.size:
                x = _solve_split(basis[:, keep], rhs, ridge, cost_row[keep])
                return keep, x
            return keep, x[live]
        return active_full, x_full[active_full]

    denom = 1.0 + ridge + cost_row * cost_row
    max_cpc = float(np.max(cost_per_col)) if cost_per_col.size else 0.0
    cost_rank = cost_per_col / max_cpc if max_cpc > 0.0 else np.zeros(n)

    selected: list[int] = []
    in_sel = np.zeros(n, dtype=bool)
    x_cur = np.zeros(0, dtype=np.float64)
    resid = rhs.copy()
    cur_cost = 0.0
    obj_cur = float(np.dot(rhs, rhs))

    for _ in range(max_instruments):
        j, gain = _screen_best(
            basis, resid, cur_cost, cost_row, denom, cost_rank, in_sel
        )
        if j < 0 or gain <= 1e-15 * max(obj_cur, 1.0):
            break
        selected.append(j)
        in_sel[j] = True
        idx = np.array(selected, dtype=int)
        x_new = _solve_split(basis[:, idx], rhs, ridge, cost_row[idx])
        obj_new = _eval_split_obj(basis, rhs, ridge, cost_row, idx, x_new)
        if obj_new >= obj_cur - 1e-14 * max(obj_cur, 1.0):
            selected.pop()
            in_sel[j] = False
            break
        x_cur = x_new
        obj_cur = obj_new
        resid = rhs - basis[:, idx] @ x_cur
        cur_cost = float(np.dot(cost_row[idx], np.abs(x_cur)))

    # Up to two passes of 1-exchange swap refinement to escape greedy myopia.
    for _ in range(2):
        improved = False
        for pos in range(len(selected)):
            old_j = selected[pos]
            rest = [s for k, s in enumerate(selected) if k != pos]
            if rest:
                idx_r = np.array(rest, dtype=int)
                x_r = _solve_split(basis[:, idx_r], rhs, ridge, cost_row[idx_r])
                r_r = rhs - basis[:, idx_r] @ x_r
                c_r = float(np.dot(cost_row[idx_r], np.abs(x_r)))
            else:
                r_r = rhs.copy()
                c_r = 0.0
            excl = in_sel.copy()
            excl[old_j] = False
            j_new, _ = _screen_best(basis, r_r, c_r, cost_row, denom, cost_rank, excl)
            if j_new < 0 or j_new == old_j:
                continue
            cand = sorted([*rest, j_new])
            idx_c = np.array(cand, dtype=int)
            x_c = _solve_split(basis[:, idx_c], rhs, ridge, cost_row[idx_c])
            obj_c = _eval_split_obj(basis, rhs, ridge, cost_row, idx_c, x_c)
            if obj_c < obj_cur - 1e-12 * max(obj_cur, 1.0):
                in_sel[old_j] = False
                in_sel[j_new] = True
                selected = cand
                x_cur = x_c
                obj_cur = obj_c
                improved = True
        if not improved:
            break

    idx_g = np.sort(np.array(selected, dtype=int))
    if idx_g.size:
        x_g = _solve_split(basis[:, idx_g], rhs, ridge, cost_row[idx_g])
        live = _top_indices(x_g, max_instruments)
        idx_g = idx_g[live]
        x_g = (
            _solve_split(basis[:, idx_g], rhs, ridge, cost_row[idx_g])
            if idx_g.size
            else np.zeros(0, dtype=np.float64)
        )
        obj_g = _eval_split_obj(basis, rhs, ridge, cost_row, idx_g, x_g)
    else:
        x_g = np.zeros(0, dtype=np.float64)
        obj_g = float(np.dot(rhs, rhs))

    # Compare against one-shot top-k pruning and keep the strictly better objective.
    tk = _top_indices(x_full, max_instruments)
    if tk.size > 0:
        x_tk = _solve_split(basis[:, tk], rhs, ridge, cost_row[tk])
        tk2 = tk[_top_indices(x_tk, max_instruments)]
        x_tk = (
            _solve_split(basis[:, tk2], rhs, ridge, cost_row[tk2])
            if tk2.size
            else np.zeros(0, dtype=np.float64)
        )
        obj_tk = _eval_split_obj(basis, rhs, ridge, cost_row, tk2, x_tk)
        if obj_tk < obj_g - 1e-12 * max(obj_g, 1.0):
            return tk2, x_tk
    return idx_g, x_g


def match_buckets(
    target: np.ndarray,
    instrument_buckets: np.ndarray,
    instruments: Sequence[HedgeInstrument],
    ridge: float = HEDGE_RIDGE,
    cost_weight: float = HEDGE_COST_WEIGHT,
    max_instruments: int = HEDGE_MAX_INSTRUMENTS,
    target_se: np.ndarray | None = None,
) -> HedgePortfolio:
    """Vanilla book whose buckets match ``target`` (objective: module docstring).

    Parameters
    ----------
    target : np.ndarray
        The note's bucketed vega, any shape (flattened internally).
    instrument_buckets : np.ndarray
        ``(len(instruments), target.size)``, same layout and units as ``target``.
    instruments : Sequence[HedgeInstrument]
        The universe.
    ridge, cost_weight : float
        Penalty weights (>= 0), dimensionless.
    max_instruments : int
        At most this many instruments are kept.
    target_se : np.ndarray, optional
        Standard errors of ``target`` (same size): rows weighted by ``1 / se``.
    """
    _check_common(ridge, max_instruments)
    if cost_weight < 0.0 or not np.isfinite(cost_weight):
        raise ValueError(f"cost_weight must be >= 0, got {cost_weight}")
    tgt = np.asarray(target, dtype=np.float64)
    t = tgt.ravel()
    insts = tuple(instruments)
    a = np.asarray(instrument_buckets, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != len(insts):
        raise ValueError(
            f"instrument_buckets must be (n_instruments, n_buckets), got {a.shape} "
            f"for {len(insts)} instruments"
        )
    if a.shape[1] != t.size:
        raise ValueError(
            f"instrument_buckets has {a.shape[1]} buckets, target has {t.size}"
        )
    if not insts:
        return _empty(tgt, "buckets", "Aucun instrument de couverture disponible.")
    w = _bucket_weights(target_se, t.size)
    tw = w * t
    t_norm_w = float(np.linalg.norm(tw))
    t_norm = float(np.linalg.norm(t))
    t_l1 = float(np.abs(t).sum())
    if not t_norm_w > 0.0:
        return _empty(tgt, "buckets", "Cible nulle : aucune couverture nécessaire.")
    aw = a * w[None, :]
    col = np.linalg.norm(aw, axis=1)
    usable = np.flatnonzero(col > 0.0)
    if usable.size == 0:
        return _empty(
            tgt, "buckets", "Les instruments n'ont aucune vega sur ces buckets."
        )
    half = np.array([i.half_spread for i in insts])
    # x_i = q_i col_i / ||w t||, g_i = h_i |q_i| / (VOL_REF ||t||_1) per unit of x_i.
    g = np.sqrt(cost_weight) * half * t_norm_w / (col * HEDGE_COST_VOL_REF * t_l1)
    u = tw / t_norm_w

    basis_all = (aw[usable] / col[usable, None]).T
    g_u = g[usable]
    cost_per_col = half[usable] / col[usable]

    x_full = _solve_split(basis_all, u, ridge, g_u)
    keep_u, x = _prune_support(
        basis_all, u, ridge, g_u, cost_per_col, max_instruments, x_full
    )
    keep = usable[keep_u]
    if keep.size == 0:
        return _empty(tgt, "buckets", "L'optimiseur ne retient aucune option.")
    q = x * t_norm_w / col[keep]
    residual = (t - q @ a[keep]).reshape(tgt.shape)
    cost = float(np.sum(half[keep] * np.abs(q)))
    ratio = float(np.linalg.norm(residual)) / t_norm
    message = (
        f"{keep.size} option(s), coût de mise en place {cost:.2f}, "
        f"résidu {ratio:.1%} de la norme des buckets de la note."
    )
    logger.debug("match_buckets: %s", message)
    return HedgePortfolio(
        instruments=tuple(insts[i] for i in keep),
        quantities=q,
        underlying_qty=0.0,
        cost=cost,
        residual_buckets=residual,
        mode="buckets",
        message=message,
    )


# --- minimum variance -------------------------------------------------------------


def _ridge_lstsq(z: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    if ridge > 0.0:
        k = z.shape[1]
        z = np.vstack([z, np.sqrt(ridge) * np.eye(k)])
        y = np.concatenate([y, np.zeros(k)])
    return np.asarray(np.linalg.lstsq(z, y, rcond=None)[0])


def min_variance(
    note_pv: np.ndarray,
    hedge_pv: np.ndarray,
    instruments: Sequence[HedgeInstrument],
    ridge: float = HEDGE_RIDGE,
    max_instruments: int = HEDGE_MAX_INSTRUMENTS,
    underlying_pv: np.ndarray | None = None,
) -> HedgePortfolio:
    """Vanilla book minimising the variance of ``note_pv - hedge`` (module docstring).

    Parameters
    ----------
    note_pv : np.ndarray
        ``(n_paths,)`` discounted note payoff.
    hedge_pv : np.ndarray
        ``(n_paths, len(instruments))`` discounted instrument payoffs, same paths.
    instruments : Sequence[HedgeInstrument]
        The universe.
    ridge : float
        Ridge on the coefficients of the standardised regression.
    max_instruments : int
        At most this many options are kept (the underlying is not counted).
    underlying_pv : np.ndarray, optional
        ``(n_paths,)`` discounted underlying, gives ``underlying_qty``.
    """
    _check_common(ridge, max_instruments)
    y = np.asarray(note_pv, dtype=np.float64).ravel()
    insts = tuple(instruments)
    x = np.asarray(hedge_pv, dtype=np.float64)
    if x.shape != (y.size, len(insts)):
        raise ValueError(f"hedge_pv must be ({y.size}, {len(insts)}), got {x.shape}")
    cols = [x]
    has_under = underlying_pv is not None
    if has_under:
        cols.append(np.asarray(underlying_pv, dtype=np.float64).reshape(y.size, 1))
    xx = np.hstack(cols)
    y_std = float(y.std())
    if not y_std > 0.0 or xx.shape[1] == 0:
        msg = (
            "Aucun instrument de couverture disponible."
            if not insts
            else "P&L sans variance."
        )
        return _empty(np.zeros(0), "variance", msg)
    xc = xx - xx.mean(axis=0)
    yc = (y - y.mean()) / (y_std * np.sqrt(y.size))
    s = xc.std(axis=0)
    live = np.flatnonzero(s > 0.0)
    # Unit-norm columns and target: coef = beta * y_std / s.
    z = xc[:, live] / (s[live] * np.sqrt(y.size))
    beta = _ridge_lstsq(z, yc, ridge)
    n_opt = len(insts)
    opt_pos = np.flatnonzero(live < n_opt)
    chosen = opt_pos[_top_indices(beta[opt_pos], max_instruments)]
    under_pos = np.flatnonzero(live >= n_opt)
    sel = np.concatenate([chosen, under_pos]).astype(int)
    beta_sel = _ridge_lstsq(z[:, sel], yc, ridge) if sel.size else np.zeros(0)
    coef = np.zeros(xx.shape[1])
    coef[live[sel]] = beta_sel * y_std / s[live[sel]]
    keep = live[chosen]
    q = coef[keep]
    u_qty = float(coef[n_opt]) if has_under else 0.0
    hedged = y - xx @ coef
    cost = float(sum(insts[i].half_spread * abs(qi) for i, qi in zip(keep, q)))
    red = 1.0 - float(hedged.std()) / y_std
    message = (
        f"{keep.size} option(s){' et le sous-jacent' if has_under else ''}, "
        f"coût de mise en place {cost:.2f}, écart type du P&L "
        f"{y_std:.2f} → {float(hedged.std()):.2f} (réduction de {red:.0%})."
    )
    if not insts:
        message = "Aucune option disponible : sous-jacent seul. " + message
    logger.debug("min_variance: %s", message)
    return HedgePortfolio(
        instruments=tuple(insts[i] for i in keep),
        quantities=q,
        underlying_qty=u_qty,
        cost=cost,
        residual_buckets=np.zeros(0),
        mode="variance",
        message=message,
    )
