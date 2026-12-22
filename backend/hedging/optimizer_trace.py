"""
Trace of the bucket-matching optimizer
======================================

``trace_match_buckets`` returns the iterates of ``optimizer.match_buckets``
for the « Comment l'optimiseur converge » animation of the Couvrir tab.

Method
------
The literal steps of the solver cannot be replayed. ``lsq_linear(...,
method="bvls")`` warm-starts BVLS from the unconstrained least-squares
solution, and its initialisation loop, which ``max_iter`` does not count, does
all the work on the Phenix: with ``max_iter = 1, 2, ...`` SciPy 1.18 returns
the same final ``x`` every time. Those initialisation passes are not
minimisers either (the residual goes past 250 % of the note between them).

The trace therefore runs the same BVLS (SciPy's own ``bvls``, called
positionally) from a cold start ``x = 0``, re-run with ``max_iter = k`` for
k = 1, 2, ...: the Lawson-Hanson active-set path. One instrument enters per
iteration, possibly some leave, and the objective never rises. It reaches the
same optimum as ``match_buckets`` (tests: 1e-10). The pruning frames are then
built with ``optimizer``'s own ``_solve_split`` and ``_top_indices``, so the
last frame equals ``match_buckets`` by construction.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize._lsq.bvls import bvls

from backend.hedging.optimizer import (
    HedgeInstrument,
    _bucket_weights,
    _check_common,
    _solve_split,
    _top_indices,
)
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    HEDGE_COST_VOL_REF,
    HEDGE_COST_WEIGHT,
    HEDGE_MAX_INSTRUMENTS,
    HEDGE_RIDGE,
    HEDGE_TRACE_BVLS_TOL,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["OptimizerStep", "trace_match_buckets"]


@dataclass(frozen=True, eq=False)
class OptimizerStep:
    """One iterate of the optimizer (sign convention: ``optimizer``).

    Attributes
    ----------
    kind : str
        ``"bvls"`` (an active-set iteration) or ``"prune"`` (an élagage solve).
    iteration : int
        1, 2, ... over all frames.
    quantities : np.ndarray
        One quantity per universe instrument, 0 when inactive.
    active : np.ndarray
        Indices of the active instruments (universe order).
    entered, left : tuple[int, ...]
        Instruments that entered or left the active set at this step.
    book_buckets, residual_buckets : np.ndarray
        ``q @ a`` and ``target - q @ a``, in the target's shape.
    fit, ridge_term, cost_term : float
        The three terms of the objective (``optimizer`` module docstring).
    reduction : float
        ``1 - ||residual|| / ||target||`` (unweighted, as in the tab).
    """

    kind: str
    iteration: int
    quantities: np.ndarray
    active: np.ndarray
    entered: tuple[int, ...]
    left: tuple[int, ...]
    book_buckets: np.ndarray
    residual_buckets: np.ndarray
    fit: float
    ridge_term: float
    cost_term: float
    reduction: float

    @property
    def objective(self) -> float:
        """Sum of the three terms."""
        return self.fit + self.ridge_term + self.cost_term


def _augmented(
    basis: np.ndarray, rhs: np.ndarray, ridge: float, cost_row: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The matrix and right-hand side ``optimizer._solve_split`` hands to BVLS."""
    n = basis.shape[1]
    blocks = [np.hstack([basis, -basis])]
    rhs_parts = [rhs]
    if ridge > 0.0:
        blocks.append(np.sqrt(ridge) * np.eye(2 * n))
        rhs_parts.append(np.zeros(2 * n))
    if np.any(cost_row > 0.0):
        blocks.append(np.concatenate([cost_row, cost_row])[None, :])
        rhs_parts.append(np.zeros(1))
    return np.vstack(blocks), np.concatenate(rhs_parts)


def cold_bvls_path(
    basis: np.ndarray, rhs: np.ndarray, ridge: float, cost_row: np.ndarray
) -> list[np.ndarray]:
    """Iterates ``x = x+ - x-`` of BVLS from ``x = 0``, one per ``max_iter``."""
    a_mat, b_vec = _augmented(basis, rhs, ridge, cost_row)
    m = a_mat.shape[1]
    lb, ub = np.zeros(m), np.full(m, np.inf)
    n = m // 2
    rs = _rust_kernels()
    if rs is not None:
        _, trace, *_ = rs.bvls_trace(
            _f64(a_mat), _f64(b_vec), lb, ub, HEDGE_TRACE_BVLS_TOL, None
        )
        return [np.asarray(row[:n] - row[n:]) for row in trace]
    args = (a_mat, b_vec, np.zeros(m), lb, ub, HEDGE_TRACE_BVLS_TOL)
    n_it = int(bvls(*args, None, 0).nit)
    out = []
    for k in range(1, n_it + 1):
        x = bvls(*args, k, 0).x
        out.append(np.asarray(x[:n] - x[n:]))
    return out


def trace_match_buckets(
    target: np.ndarray,
    instrument_buckets: np.ndarray,
    instruments: Sequence[HedgeInstrument],
    ridge: float = HEDGE_RIDGE,
    cost_weight: float = HEDGE_COST_WEIGHT,
    max_instruments: int = HEDGE_MAX_INSTRUMENTS,
    target_se: np.ndarray | None = None,
) -> tuple[OptimizerStep, ...]:
    """Iterates of ``match_buckets`` (same arguments), then its pruning solves.

    Frames identical to their predecessor (the final KKT check) are dropped.
    Empty for a zero target or a universe without vega.
    """
    _check_common(ridge, max_instruments)
    if cost_weight < 0.0 or not np.isfinite(cost_weight):
        raise ValueError(f"cost_weight must be >= 0, got {cost_weight}")
    tgt = np.asarray(target, dtype=np.float64)
    t = tgt.ravel()
    insts = tuple(instruments)
    a = np.asarray(instrument_buckets, dtype=np.float64)
    if not insts or a.shape != (len(insts), t.size):
        return ()
    w = _bucket_weights(target_se, t.size)
    tw = w * t
    t_norm_w = float(np.linalg.norm(tw))
    t_norm = float(np.linalg.norm(t))
    t_l1 = float(np.abs(t).sum())
    if not t_norm_w > 0.0:
        return ()
    aw = a * w[None, :]
    col = np.linalg.norm(aw, axis=1)
    usable = np.flatnonzero(col > 0.0)
    if usable.size == 0:
        return ()
    half = np.array([i.half_spread for i in insts])
    g = np.sqrt(cost_weight) * half * t_norm_w / (col * HEDGE_COST_VOL_REF * t_l1)
    u = tw / t_norm_w

    def basis(idx: np.ndarray) -> np.ndarray:
        return (aw[idx] / col[idx, None]).T

    steps: list[OptimizerStep] = []

    def add(kind: str, idx: np.ndarray, x: np.ndarray) -> None:
        q = np.zeros(len(insts))
        live = idx[_top_indices(x, idx.size)]
        q[idx] = x * t_norm_w / col[idx]
        q[np.setdiff1d(idx, live)] = 0.0
        book = q @ a
        res = t - book
        prev = set(steps[-1].active.tolist()) if steps else set()
        now = set(live.tolist())
        if steps and now == prev and np.allclose(q, steps[-1].quantities, 0, 1e-14):
            return
        steps.append(
            OptimizerStep(
                kind=kind,
                iteration=len(steps) + 1,
                quantities=q,
                active=np.sort(live),
                entered=tuple(sorted(now - prev)),
                left=tuple(sorted(prev - now)),
                book_buckets=book.reshape(tgt.shape),
                residual_buckets=res.reshape(tgt.shape),
                fit=float(np.linalg.norm(w * res) ** 2) / t_norm_w**2,
                ridge_term=ridge * float(np.sum((q * col / t_norm_w) ** 2)),
                cost_term=cost_weight
                * (float(np.sum(half * np.abs(q))) / (HEDGE_COST_VOL_REF * t_l1)) ** 2,
                reduction=1.0 - float(np.linalg.norm(res)) / t_norm,
            )
        )

    for x in cold_bvls_path(basis(usable), u, ridge, g[usable]):
        add("bvls", usable, x)
    # Pruning, exactly as match_buckets.
    x = _solve_split(basis(usable), u, ridge, g[usable])
    keep = usable[_top_indices(x, max_instruments)]
    if keep.size == 0:
        add("prune", np.zeros(0, dtype=int), np.zeros(0))
    elif keep.size < usable.size:
        x = _solve_split(basis(keep), u, ridge, g[keep])
        add("prune", keep, x)
        keep2 = keep[_top_indices(x, max_instruments)]
        if keep2.size == 0:
            add("prune", np.zeros(0, dtype=int), np.zeros(0))
        elif keep2.size < keep.size:
            x = _solve_split(basis(keep2), u, ridge, g[keep2])
            add("prune", keep2, x)
    logger.debug("trace_match_buckets: %d frames", len(steps))
    return tuple(steps)
