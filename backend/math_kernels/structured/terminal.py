"""
Structured Product Numba Kernels — terminal
===========================================

Terminal & path-dependent payoff kernels.

Split out of the former monolithic ``structured_kernels.py`` with no
logic change; re-exported flat via ``backend.engines.structured_kernels``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations


import numba as nb
from numba import prange
import numpy as np

from backend.math_kernels.structured.common import (
    BARRIER_BUFFER,
    BARRIER_GEARED_BUFFER,
    BARRIER_MATURITY,
    BARRIER_PRINCIPAL_PROTECTED,
    FIXINGS_LOOKBACK_MIN,
)


# =============================================================================
# Terminal Product Kernel (non-autocallable: BTS, BO, FC/FR, PART)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_terminal_product_paths(
    paths: np.ndarray,
    coupon_obs_indices: np.ndarray,
    coupon_amounts: np.ndarray,
    coupon_barriers: np.ndarray,
    discount_factors_coupon: np.ndarray,
    notional: float,
    participation: float,
    barrier_fraction: float,
    barrier_type: int,
    gearing: float,
    bonus_amount: float,
    bonus_trigger_perf: float,
    variable_strike_perf: float,
    has_bonus: bool,
    has_cap: bool,
    cap_perf: float,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Terminal payoff kernel for non-autocallable products.

    Handles protection + optional bonus + optional capped participation + coupons.

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    coupon_obs_indices : np.ndarray
        Step indices for coupon observations, shape (n_coupons,).
    coupon_amounts : np.ndarray
        Dollar coupon per event, shape (n_coupons,).
    coupon_barriers : np.ndarray
        Performance barrier per coupon, shape (n_coupons,).
    discount_factors_coupon : np.ndarray
        Discount factors at coupon dates, shape (n_coupons,).
    notional : float
        Product notional.
    participation : float
        Upside participation rate.
    barrier_fraction : float
        Barrier as fraction of S_0.
    barrier_type : int
        Terminal protection type.
    gearing : float
        Gearing for BARRIER_GEARED_BUFFER.
    bonus_amount : float
        Bonus dollar amount.
    bonus_trigger_perf : float
        Performance level above which bonus is paid.
    variable_strike_perf : float
        Performance level above which variable return starts.
    has_bonus : bool
        Whether product has a bonus feature.
    has_cap : bool
        Whether participation is capped.
    cap_perf : float
        Cap as performance level (e.g., 1.5 for 150%).
    df_terminal : float
        Terminal discount factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    pv : np.ndarray
        Present value per path, shape (n_paths,).
    coupon_pv : np.ndarray
        PV of coupons per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    dtm = paths.shape[1] - 1
    n_coupons = len(coupon_obs_indices)

    pv = np.zeros(n_paths)
    coupon_pv_arr = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        barrier_abs = barrier_fraction * s0
        path_coupon = 0.0

        # Conditional coupons (step==0 means the event falls on time_t;
        # the legacy keeps such events, see sn_interface._extract_future_coupon_arrays).
        for idx in range(n_coupons):
            step = coupon_obs_indices[idx]
            if 0 <= step <= dtm:
                perf = paths[i, step] / s0
                if perf >= coupon_barriers[idx]:
                    path_coupon += coupon_amounts[idx] * discount_factors_coupon[idx]

        # Terminal payoff
        s_t = paths[i, -1]
        perf_t = s_t / s0

        # Protection
        if barrier_type == BARRIER_MATURITY:
            protection = s_t if s_t < barrier_abs else notional
        elif barrier_type == BARRIER_PRINCIPAL_PROTECTED:
            protection = notional
        elif barrier_type == BARRIER_GEARED_BUFFER:
            protection = notional - gearing * max(barrier_abs - s_t, 0.0)
        elif barrier_type == BARRIER_BUFFER:
            protection = notional - max(barrier_abs - s_t, 0.0)
        else:
            protection = notional

        # Bonus + variable return. When the bonus is *not* triggered, mimic the legacy Portfolio's additive cancellation (+bonus_amount * Bond - bonus_amount * DigitalPut) so that the 1-ULP floating-point residual below the protection level matches the expected scores stored in the database.
        if has_bonus:
            if perf_t >= bonus_trigger_perf:
                protection += bonus_amount
                upside = max(perf_t - variable_strike_perf, 0.0)
            else:
                protection = (protection + bonus_amount) - bonus_amount
                upside = 0.0
        else:
            upside = max(perf_t - 1.0, 0.0)

        if has_cap and upside > 0.0:
            upside = min(upside, cap_perf - 1.0)
        variable = participation * upside * notional

        pv[i] = (protection + variable) * df_terminal + path_coupon
        coupon_pv_arr[i] = path_coupon

    return pv, coupon_pv_arr


# =============================================================================
# Low-Point Forward Kernel (MALP)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_lowpoint_forward_paths(
    paths: np.ndarray,
    fixings_indices: np.ndarray,
    notional: float,
    participation: float,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Low-Point Forward payoff: S_0 + pf * S_0 * (S_T / min_obs - 1).

    The reference price is replaced by the minimum over fixings observations.
    The forward is geared by S_0 / min_obs.

    Parameters
    ----------
    fixings_indices : np.ndarray
        Step indices for fixings observations, shape (n_fixings,).
    """
    n_paths = paths.shape[0]
    n_fixings = len(fixings_indices)
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]

        # Find minimum over fixings observations
        min_obs = paths[i, fixings_indices[0]]
        for idx in range(1, n_fixings):
            val = paths[i, fixings_indices[idx]]
            if val < min_obs:
                min_obs = val

        s_t = paths[i, -1]
        # Geared forward: (S_T - min) * (S_0 / min) = S_0 * (S_T/min - 1)
        forward_return = participation * s0 * (s_t / min_obs - 1.0)
        pv[i] = (s0 + forward_return) * df_terminal

    return pv


# =============================================================================
# Daily Barrier Kernel (DailySP)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_daily_barrier_paths(
    paths: np.ndarray,
    notional: float,
    barrier_fraction: float,
    has_cap: bool,
    cap_fraction: float,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Daily-monitored barrier product (DailySP).

    If barrier NOT touched on any day: payoff = min(S_T, cap_level) if capped, else S_T.
    Principal protected via down-and-out put.
    If barrier touched: payoff = S_T (full underlying exposure, no protection).

    Parameters
    ----------
    barrier_fraction : float
        Barrier as fraction of S_0 (e.g., 0.7).
    cap_fraction : float
        Cap as fraction of S_0 (e.g., 1.3). Ignored if has_cap=False.
    """
    n_paths = paths.shape[0]
    n_steps = paths.shape[1]
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        barrier_abs = barrier_fraction * s0
        s_t = paths[i, -1]

        # Check daily barrier with early exit
        knocked_out = False
        for step in range(n_steps):
            if paths[i, step] <= barrier_abs:
                knocked_out = True
                break

        if knocked_out:
            pv[i] = s_t * df_terminal
        else:
            # Protected: payoff = max(S_T, S_0) with optional cap
            protected = max(s_t, s0)
            if has_cap:
                cap_abs = cap_fraction * s0
                protected = min(protected, cap_abs)
            pv[i] = protected * df_terminal

    return pv


# =============================================================================
# Fixings-Based Call Kernel (GT, GTD, PART with average/lookback reference)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_fixings_call_paths(
    paths: np.ndarray,
    fixings_indices: np.ndarray,
    notional: float,
    participation: float,
    fixings_mode: int,
    geared: bool,
    has_cap: bool,
    cap_perf: float,
    df_terminal: float,
    s0_reference: float = -1.0,
    past_reference: float = 0.0,
    n_past_fixings: int = 0,
) -> np.ndarray:
    """
    Principal protection + participation in a call with floating reference price.

    The floating reference combines historically observed fixings (``past_reference`` + ``n_past_fixings``) with simulated future fixings (``fixings_indices`` into ``paths``). AVERAGE mode expects ``past_reference`` to be the historical ``floating_strike`` (mean of past fixings) and weights it by ``n_past_fixings``. LOOKBACK_MIN expects ``past_reference`` to be the running minimum across historical observations; ``n_past_fixings > 0`` then signals that the minimum is already seeded from history.

    If geared=True (GTD): payoff = S_0 + pf * (S_0/ref) * max(S_T - ref, 0)
    If geared=False (GT, PART): payoff = S_0 + pf * max(S_T - ref, 0)
    """
    n_paths = paths.shape[0]
    n_fixings = len(fixings_indices)
    pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]

        if fixings_mode == FIXINGS_LOOKBACK_MIN:
            if n_past_fixings > 0:
                ref = past_reference
                start_idx = 0
            else:
                ref = paths[i, fixings_indices[0]]
                start_idx = 1
            for idx in range(start_idx, n_fixings):
                val = paths[i, fixings_indices[idx]]
                if val < ref:
                    ref = val
        else:  # FIXINGS_AVERAGE
            total = past_reference * n_past_fixings
            for idx in range(n_fixings):
                total += paths[i, fixings_indices[idx]]
            ref = total / (n_past_fixings + n_fixings)

        s_t = paths[i, -1]
        call_value = max(s_t - ref, 0.0)

        if geared:
            call_value *= s0 / ref

        if has_cap:
            max_call = (cap_perf - 1.0) * s0
            call_value = min(call_value, max_call)

        pv[i] = (s0 + participation * call_value) * df_terminal

    return pv
