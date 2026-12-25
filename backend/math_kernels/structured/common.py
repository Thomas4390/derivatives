"""
Structured Product Numba Kernels — common
=========================================

Shared sentinels, barrier-monitoring and result-aggregation kernels.

Split out of the former monolithic ``structured_kernels.py`` with no
logic change; re-exported flat via ``backend.engines.structured_kernels``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from numba import prange

# =============================================================================
# Barrier-type and fixings-mode sentinels (shared module globals;
# Numba bakes these at compile time wherever a kernel references them)
# =============================================================================

BARRIER_MATURITY = 0
BARRIER_PRINCIPAL_PROTECTED = 1
BARRIER_GEARED_BUFFER = 2
BARRIER_BUFFER = 3
BARRIER_NONE = 4
FIXINGS_LOOKBACK_MIN = 0
FIXINGS_AVERAGE = 1


# =============================================================================
# Barrier Breach Check
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def check_barrier_breach_continuous(
    paths: np.ndarray,
    barrier_level: float,
) -> np.ndarray:
    """
    Check if paths breach a barrier (continuous monitoring).

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    barrier_level : float
        Absolute barrier level.

    Returns
    -------
    np.ndarray
        Boolean array, True if barrier breached, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_steps = paths.shape[1]
    breached = np.zeros(n_paths, dtype=nb.boolean)

    for i in prange(n_paths):
        for j in range(n_steps):
            if paths[i, j] <= barrier_level:
                breached[i] = True
                break

    return breached


# =============================================================================
# Single-pass Result Aggregation
# =============================================================================


@nb.njit(cache=True, fastmath=True)
def aggregate_result_stats(
    pv: np.ndarray,
    bond_floor_pv: np.ndarray,
    option_pv: np.ndarray,
    coupon_pv: np.ndarray,
    notional: float,
    df_terminal: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """
    Compute all result statistics in minimal passes.

    Returns
    -------
    mean_pv, std_err, bond_floor_pct, option_pct, coupon_pct,
    capital_loss_prob, worst_case_return, best_case_return
    """
    n = len(pv)
    inv_n = 1.0 / n

    # Pass 1: sums for mean + decomposition + loss count
    sum_pv = 0.0
    sum_sq = 0.0
    sum_bf = 0.0
    sum_opt = 0.0
    sum_cpn = 0.0
    loss_count = 0

    # Compare nominal (undiscounted) terminal payoff against notional:
    # pv[i] / df_terminal < notional  <=>  pv[i] < notional * df_terminal.
    # A small relative tolerance avoids 1-ULP false positives on 100%-protected notes.
    capital_threshold = (
        notional * df_terminal * (1.0 - 1e-9) if df_terminal > 0.0 else notional
    )

    for i in range(n):
        v = pv[i]
        sum_pv += v
        sum_sq += v * v
        sum_bf += bond_floor_pv[i]
        sum_opt += option_pv[i]
        sum_cpn += coupon_pv[i]
        if v < capital_threshold:
            loss_count += 1

    mean_pv = sum_pv * inv_n
    variance = sum_sq * inv_n - mean_pv * mean_pv
    std_err = math.sqrt(max(variance, 0.0)) / math.sqrt(n)

    bond_floor_pct = (sum_bf * inv_n) / notional * 100.0
    option_pct = (sum_opt * inv_n) / notional * 100.0
    coupon_pct = (sum_cpn * inv_n) / notional * 100.0
    capital_loss_prob = loss_count * inv_n

    # Pass 2: percentiles via O(n) partial selection instead of an O(n log n)
    # full sort — only the 5th and 95th order statistics are needed.
    returns = (pv / notional) - 1.0
    k5 = int(0.05 * n)
    k95 = min(int(0.95 * n), n - 1)
    worst_case = np.partition(returns, k5)[k5]
    best_case = np.partition(returns, k95)[k95]

    return (
        mean_pv,
        std_err,
        bond_floor_pct,
        option_pct,
        coupon_pct,
        capital_loss_prob,
        worst_case,
        best_case,
    )


# =============================================================================
# Generalized Barrier Breach Check
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def check_barrier_breach(
    paths: np.ndarray,
    barrier_fraction: float,
    obs_indices: np.ndarray,
    continuous: bool,
    breach_below: bool,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Check if paths breach a barrier level (generalized).

    Supports both knock-in (breach below) and knock-out (breach above),
    with continuous or discrete monitoring and early exit per path.

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    barrier_fraction : float
        Barrier as fraction of initial spot (e.g., 0.6 for 60%).
    obs_indices : np.ndarray
        Observation date indices (used only if continuous=False).
    continuous : bool
        True = check all time steps, False = check only observation dates.
    breach_below : bool
        True = breach if price <= barrier (knock-in put).
        False = breach if price >= barrier (knock-out call).
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Boolean array, True if barrier breached, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    breached = np.zeros(n_paths, dtype=nb.boolean)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        barrier = barrier_fraction * s0

        if continuous:
            for step in range(paths.shape[1]):
                if breach_below:
                    if paths[i, step] <= barrier:
                        breached[i] = True
                        break
                else:
                    if paths[i, step] >= barrier:
                        breached[i] = True
                        break
        else:
            n_obs = len(obs_indices)
            for j in range(n_obs):
                if breach_below:
                    if paths[i, obs_indices[j]] <= barrier:
                        breached[i] = True
                        break
                else:
                    if paths[i, obs_indices[j]] >= barrier:
                        breached[i] = True
                        break

    return breached

