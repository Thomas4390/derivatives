"""
Structured Product Numba Kernels — coupon
=========================================

Coupon / income path-evaluation kernels.

Split out of the former monolithic ``structured_kernels.py`` with no
logic change; re-exported flat via ``backend.engines.structured_kernels``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations


import numba as nb
from numba import prange
import numpy as np


# =============================================================================
# Capital Protected Note Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_cpn_paths(
    paths: np.ndarray,
    discount_factor_terminal: float,
    notional: float,
    protection_level: float,
    participation: float,
    cap: float,
    has_cap: bool,
    s0_reference: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate Capital Protected Note for all paths.

    Returns
    -------
    pv : np.ndarray
        Total PV per path, shape (n_paths,).
    bond_pv : np.ndarray
        Bond floor PV per path, shape (n_paths,).
    option_pv : np.ndarray
        Option component PV per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    pv = np.zeros(n_paths)
    bond_pv = np.zeros(n_paths)
    option_pv = np.zeros(n_paths)

    bond_floor = protection_level * notional * discount_factor_terminal

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        s_t = paths[i, -1]
        perf = s_t / s0

        upside = max(perf - 1.0, 0.0)
        if has_cap:
            upside = min(upside, cap - 1.0)

        opt = notional * participation * upside * discount_factor_terminal

        bond_pv[i] = bond_floor
        option_pv[i] = opt
        pv[i] = bond_floor + opt

    return pv, bond_pv, option_pv


# =============================================================================
# Reverse Convertible Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_rc_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    discount_factors: np.ndarray,
    obs_dt: np.ndarray,
    notional: float,
    coupon_rate: float,
    ki_barrier: float,
    continuous_monitoring: bool,
    df_terminal: float = -1.0,
    s0_reference: float = -1.0,
    maturity_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate Reverse Convertible for all paths.

    Returns
    -------
    pv : np.ndarray
        Total PV per path, shape (n_paths,).
    coupon_pv : np.ndarray
        Coupon PV per path, shape (n_paths,).
    terminal_pv : np.ndarray
        Terminal redemption PV per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)

    pv = np.zeros(n_paths)
    coupon_pv_arr = np.zeros(n_paths)
    terminal_pv = np.zeros(n_paths)

    # Total coupon PV (same for all paths since fixed)
    total_coupon_pv = 0.0
    for j in range(n_obs):
        total_coupon_pv += coupon_rate * obs_dt[j] * notional * discount_factors[j]

    df_t = df_terminal if df_terminal > 0.0 else discount_factors[n_obs - 1]

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        s_t = paths[i, -1]

        # Check barrier
        breached = False
        if maturity_only:
            breached = s_t <= ki_barrier * s0
        elif continuous_monitoring:
            for step in range(paths.shape[1]):
                if paths[i, step] <= ki_barrier * s0:
                    breached = True
                    break
        else:
            for j in range(n_obs):
                if paths[i, obs_indices[j]] <= ki_barrier * s0:
                    breached = True
                    break

        if breached:
            term = notional * min(s_t / s0, 1.0) * df_t
        else:
            term = notional * df_t

        coupon_pv_arr[i] = total_coupon_pv
        terminal_pv[i] = term
        pv[i] = total_coupon_pv + term

    return pv, coupon_pv_arr, terminal_pv


# =============================================================================
# Conditional Coupon Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_conditional_coupon_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    discount_factors: np.ndarray,
    obs_dt: np.ndarray,
    notional: float,
    coupon_rate: float,
    barrier: float,
    memory: bool,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate conditional coupon for all paths.

    Also covers VariableIncomeCoupon (memory=False, same logic).

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Observation date indices, shape (n_obs,).
    discount_factors : np.ndarray
        Discount factors at observation dates, shape (n_obs,).
    obs_dt : np.ndarray
        Period lengths between observations, shape (n_obs,).
    notional : float
        Product notional.
    coupon_rate : float
        Annualized coupon rate.
    barrier : float
        Performance barrier (e.g., 0.7 = 70% of initial).
    memory : bool
        If True, unpaid coupons accumulate and are paid when barrier is met.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value of coupons per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        unpaid = 0.0
        path_pv = 0.0

        for j in range(n_obs):
            spot_j = paths[i, obs_indices[j]]
            perf = spot_j / s0
            coupon_j = coupon_rate * obs_dt[j] * notional

            if memory:
                unpaid += coupon_j
                if perf >= barrier:
                    path_pv += unpaid * discount_factors[j]
                    unpaid = 0.0
            else:
                if perf >= barrier:
                    path_pv += coupon_j * discount_factors[j]

        pv[i] = path_pv

    return pv


# =============================================================================
# CMI Conditional Coupon Kernel (CPPF/DPPF)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_cmi_coupon_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    discount_factors: np.ndarray,
    obs_dt: np.ndarray,
    notional: float,
    coupon_rate: float,
    barrier: float,
    cppf: float,
    dppf: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate CMI conditional coupon with variable return (CPPF/DPPF).

    At each observation:
    - If above barrier AND no prior misses: fixed + cppf * max(perf-1, 0)
    - If above barrier AND prior misses: fixed + accumulated + dppf * max(perf-barrier, 0)
    - If below barrier: accumulate (memory)

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Observation date indices, shape (n_obs,).
    discount_factors : np.ndarray
        Discount factors at observation dates, shape (n_obs,).
    obs_dt : np.ndarray
        Period lengths between observations, shape (n_obs,).
    notional : float
        Product notional.
    coupon_rate : float
        Annualized fixed coupon rate.
    barrier : float
        Performance barrier.
    cppf : float
        Current Participation Performance Factor.
    dppf : float
        Deferred Participation Performance Factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value of coupons per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        unpaid = 0.0
        unpaid_count = 0
        path_pv = 0.0

        for j in range(n_obs):
            spot_j = paths[i, obs_indices[j]]
            perf = spot_j / s0
            coupon_j = coupon_rate * obs_dt[j] * notional

            if perf >= barrier:
                # Variable return depends on miss history
                if unpaid_count > 0:
                    var_return = dppf * max(perf - barrier, 0.0) * notional
                else:
                    var_return = cppf * max(perf - 1.0, 0.0) * notional
                path_pv += (coupon_j + unpaid + var_return) * discount_factors[j]
                unpaid = 0.0
                unpaid_count = 0
            else:
                unpaid += coupon_j
                unpaid_count += 1

        pv[i] = path_pv

    return pv




@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_range_accrual_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    discount_factors: np.ndarray,
    obs_dt: np.ndarray,
    notional: float,
    coupon_rate: float,
    lower_barrier: float,
    upper_barrier: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate range accrual coupon for all paths.

    Coupon at each observation period is proportional to the fraction of
    simulation days the underlying spent within the range [lower, upper].

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Observation (coupon payment) dates, shape (n_obs,).
    discount_factors : np.ndarray
        Discount factors at observation dates, shape (n_obs,).
    obs_dt : np.ndarray
        Period lengths between observations, shape (n_obs,).
    notional : float
        Product notional.
    coupon_rate : float
        Maximum annualized coupon rate (paid in full if always in range).
    lower_barrier : float
        Lower range barrier as fraction of initial (e.g., 0.80 = 80%).
    upper_barrier : float
        Upper range barrier as fraction of initial (e.g., 1.20 = 120%).
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value of range accrual coupons per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        lo = lower_barrier * s0
        hi = upper_barrier * s0
        path_pv = 0.0

        # For each observation period, count fraction of days in range
        start_step = 0
        for j in range(n_obs):
            end_step = obs_indices[j]
            total_steps = end_step - start_step
            if total_steps <= 0:
                start_step = end_step
                continue

            in_range_count = 0
            for step in range(start_step, end_step):
                if paths[i, step] >= lo and paths[i, step] <= hi:
                    in_range_count += 1

            fraction = in_range_count / total_steps
            coupon_j = coupon_rate * obs_dt[j] * notional * fraction
            path_pv += coupon_j * discount_factors[j]
            start_step = end_step

        pv[i] = path_pv

    return pv
