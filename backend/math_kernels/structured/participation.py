"""
Structured Product Numba Kernels — participation
================================================

Participation-payoff path-evaluation kernels.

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
# Knock-Out Participation Kernel (SharkNote)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_knock_out_participation_paths(
    paths: np.ndarray,
    notional: float,
    participation: float,
    barrier: float,
    rebate: float,
    cap: float,
    has_cap: bool,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate knock-out participation for all paths.

    If upper barrier is touched: pays rebate.
    Otherwise: pays capped upside participation.

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    notional : float
        Product notional.
    participation : float
        Participation rate.
    barrier : float
        Upper knock-out barrier as fraction of initial (e.g., 1.40).
    rebate : float
        Fixed rebate if knocked out (fraction of notional).
    cap : float
        Effective cap on performance (e.g., barrier if no explicit cap).
    has_cap : bool
        Whether a cap applies.
    df_terminal : float
        Terminal discount factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_steps = paths.shape[1]
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        ko_barrier = barrier * s0

        # Check knock-out with early exit
        knocked_out = False
        for step in range(n_steps):
            if paths[i, step] >= ko_barrier:
                knocked_out = True
                break

        s_t = paths[i, -1]
        perf = s_t / s0

        if knocked_out:
            pv[i] = rebate * notional * df_terminal
        else:
            upside = max(perf - 1.0, 0.0)
            if has_cap:
                upside = min(upside, cap - 1.0)
            pv[i] = participation * upside * notional * df_terminal

    return pv


# =============================================================================
# Twin-Win Participation Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_twin_win_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    notional: float,
    participation: float,
    ki_barrier: float,
    continuous: bool,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate twin-win participation for all paths.

    If NOT breached: profit from absolute move (up or down).
    If breached: linear tracker (deliver perf * notional).

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Observation date indices (used if continuous=False).
    notional : float
        Product notional.
    participation : float
        Participation rate.
    ki_barrier : float
        Knock-in barrier as fraction of initial.
    continuous : bool
        True = continuous monitoring, False = discrete.
    df_terminal : float
        Terminal discount factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        barrier = ki_barrier * s0

        # Check barrier breach with early exit
        breached = False
        if continuous:
            for step in range(paths.shape[1]):
                if paths[i, step] <= barrier:
                    breached = True
                    break
        else:
            n_obs = len(obs_indices)
            for j in range(n_obs):
                if paths[i, obs_indices[j]] <= barrier:
                    breached = True
                    break

        s_t = paths[i, -1]
        perf = s_t / s0

        if breached:
            # Breached twin-win becomes a linear tracker (no upside cap)
            pv[i] = perf * notional * df_terminal
        else:
            abs_move = abs(perf - 1.0)
            pv[i] = (1.0 + participation * abs_move) * notional * df_terminal

    return pv


# =============================================================================
# Geared Knock-In Put Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_geared_ki_put_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    notional: float,
    barrier: float,
    gearing: float,
    continuous: bool,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate geared knock-in put for all paths.

    If breached: pays notional * max(1 - gearing * (1 - S_T/S_0), 0).
    Otherwise: pays full notional.

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Observation date indices (used if continuous=False).
    notional : float
        Product notional.
    barrier : float
        Knock-in barrier as fraction of initial.
    gearing : float
        Loss amplification factor.
    continuous : bool
        True = continuous monitoring, False = discrete.
    df_terminal : float
        Terminal discount factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        ki_level = barrier * s0

        # Check barrier breach with early exit
        breached = False
        if continuous:
            for step in range(paths.shape[1]):
                if paths[i, step] <= ki_level:
                    breached = True
                    break
        else:
            n_obs = len(obs_indices)
            for j in range(n_obs):
                if paths[i, obs_indices[j]] <= ki_level:
                    breached = True
                    break

        if breached:
            s_t = paths[i, -1]
            loss_fraction = gearing * (1.0 - s_t / s0)
            pv[i] = notional * max(1.0 - loss_fraction, 0.0) * df_terminal
        else:
            pv[i] = notional * df_terminal

    return pv


# =============================================================================
# Cliquet Participation Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_cliquet_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    discount_factors: np.ndarray,
    notional: float,
    local_cap: float,
    local_floor: float,
    global_cap: float,
    global_floor: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate cliquet (ratchet) participation for all paths.

    Accumulates locally capped/floored periodic returns, then applies
    global cap/floor to the total accumulated return.

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Observation date indices (reset dates), shape (n_obs,).
    discount_factors : np.ndarray
        Discount factors at observation dates, shape (n_obs,).
    notional : float
        Product notional.
    local_cap : float
        Maximum return per period (e.g., 0.05 = 5%).
    local_floor : float
        Minimum return per period (e.g., 0.0 = no negative contributions).
    global_cap : float
        Maximum total accumulated return (e.g., 0.50 = 50%).
    global_floor : float
        Minimum total accumulated return (e.g., 0.0 = principal protected).
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value of cliquet payoff per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)
    pv = np.zeros(n_paths)
    df_terminal = discount_factors[n_obs - 1]

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        accumulated = 0.0

        # First period: from s0 to first obs
        s_prev = s0
        for j in range(n_obs):
            s_curr = paths[i, obs_indices[j]]
            period_return = s_curr / s_prev - 1.0

            # Apply local cap and floor
            clamped = min(max(period_return, local_floor), local_cap)
            accumulated += clamped
            s_prev = s_curr

        # Apply global cap and floor
        total_return = min(max(accumulated, global_floor), global_cap)
        pv[i] = notional * total_return * df_terminal

    return pv


# =============================================================================
# Average (Asian) Participation Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_asian_participation_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    notional: float,
    participation: float,
    cap: float,
    has_cap: bool,
    is_average_strike: bool,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate Asian (average) participation for all paths.

    Supports two modes:
    - Average rate: payoff = participation * max(avg_perf - 1, 0)
    - Average strike: payoff = participation * max(S_T/S_0 - avg_perf, 0)

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Averaging observation dates, shape (n_obs,).
    notional : float
        Product notional.
    participation : float
        Participation rate.
    cap : float
        Maximum return. Only used if has_cap=True.
    has_cap : bool
        Whether to apply a cap.
    is_average_strike : bool
        True = average strike mode, False = average rate mode.
    df_terminal : float
        Terminal discount factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]

        # Compute average performance
        avg_perf = 0.0
        for j in range(n_obs):
            avg_perf += paths[i, obs_indices[j]] / s0
        avg_perf /= n_obs

        if is_average_strike:
            # Average strike: payoff based on terminal vs average
            terminal_perf = paths[i, -1] / s0
            raw_return = max(terminal_perf - avg_perf, 0.0)
        else:
            # Average rate: payoff based on average vs initial
            raw_return = max(avg_perf - 1.0, 0.0)

        if has_cap:
            raw_return = min(raw_return, cap)

        pv[i] = notional * participation * raw_return * df_terminal

    return pv


# =============================================================================
# Lookback Participation Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_lookback_participation_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    notional: float,
    participation: float,
    cap: float,
    has_cap: bool,
    use_max: bool,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Evaluate lookback participation for all paths.

    Two modes:
    - use_max=True: payoff = participation * max(max_perf - 1, 0)
      (best-of timing — investor benefits from the highest price)
    - use_max=False: payoff = participation * max(1 - min_perf, 0)
      (worst-of timing — protection from the lowest price, i.e. floating strike put)

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    obs_indices : np.ndarray
        Observation dates for lookback, shape (n_obs,).
    notional : float
        Product notional.
    participation : float
        Participation rate.
    cap : float
        Maximum return. Only used if has_cap=True.
    has_cap : bool
        Whether to apply a cap.
    use_max : bool
        True = lookback on max (call-like), False = lookback on min (put-like).
    df_terminal : float
        Terminal discount factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    np.ndarray
        Present value per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]

        if use_max:
            extreme_perf = 0.0
            for j in range(n_obs):
                perf = paths[i, obs_indices[j]] / s0
                if perf > extreme_perf:
                    extreme_perf = perf
            raw_return = max(extreme_perf - 1.0, 0.0)
        else:
            extreme_perf = 1e30
            for j in range(n_obs):
                perf = paths[i, obs_indices[j]] / s0
                if perf < extreme_perf:
                    extreme_perf = perf
            raw_return = max(1.0 - extreme_perf, 0.0)

        if has_cap:
            raw_return = min(raw_return, cap)

        pv[i] = notional * participation * raw_return * df_terminal

    return pv


# =============================================================================
# Range Accrual Coupon Kernel
# =============================================================================


