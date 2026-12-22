"""
Structured Product Numba Kernels — autocall
===========================================

Autocall-family path-evaluation kernels.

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
    BARRIER_NONE,
    BARRIER_PRINCIPAL_PROTECTED,
)


# =============================================================================
# Autocallable Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_autocallable_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    discount_factors: np.ndarray,
    obs_dt: np.ndarray,
    notional: float,
    autocall_trigger: float,
    coupon_rate: float,
    coupon_barrier: float,
    ki_barrier: float,
    memory_coupon: bool,
    continuous_monitoring: bool,
    df_terminal: float = -1.0,
    s0_reference: float = -1.0,
    maturity_only: bool = False,
    first_call_step: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate autocallable product for all paths.

    Returns
    -------
    pv : np.ndarray
        Total present value per path, shape (n_paths,).
    called : np.ndarray
        Boolean array indicating autocalled paths, shape (n_paths,).
    coupon_pv : np.ndarray
        PV of coupons per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)

    pv = np.zeros(n_paths)
    coupon_pv = np.zeros(n_paths)
    called = np.zeros(n_paths, dtype=nb.boolean)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        unpaid = 0.0
        path_pv = 0.0
        path_coupon_pv = 0.0
        is_called = False

        for j in range(n_obs):
            if is_called:
                break

            spot_j = paths[i, obs_indices[j]]
            perf = spot_j / s0
            df = discount_factors[j]
            dt_j = obs_dt[j]

            # Conditional coupon
            coupon_j = coupon_rate * dt_j * notional
            if memory_coupon:
                unpaid += coupon_j
                if perf >= coupon_barrier:
                    path_coupon_pv += unpaid * df
                    path_pv += unpaid * df
                    unpaid = 0.0
            else:
                if perf >= coupon_barrier:
                    path_coupon_pv += coupon_j * df
                    path_pv += coupon_j * df

            # Autocall check
            if obs_indices[j] >= first_call_step and perf >= autocall_trigger:
                path_pv += notional * df
                is_called = True

        # If not autocalled: terminal payoff
        if not is_called:
            s_t = paths[i, -1]
            df_t = df_terminal if df_terminal > 0.0 else discount_factors[n_obs - 1]

            # Check knock-in barrier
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
                # Deliver min(S_T/S_0, 1) * notional
                delivery = min(s_t / s0, 1.0)
                path_pv += notional * delivery * df_t
            else:
                # Return full notional
                path_pv += notional * df_t

        pv[i] = path_pv
        coupon_pv[i] = path_coupon_pv
        called[i] = is_called

    return pv, called, coupon_pv


# =============================================================================
# Snowball Autocallable Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_snowball_paths(
    paths: np.ndarray,
    obs_indices: np.ndarray,
    discount_factors: np.ndarray,
    obs_times: np.ndarray,
    notional: float,
    autocall_trigger: float,
    coupon_rate: float,
    ki_barrier: float,
    continuous_monitoring: bool,
    df_terminal: float = -1.0,
    s0_reference: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate snowball autocallable product for all paths.

    Unlike the standard autocallable, the snowball coupon is unconditional
    and grows with time: coupon_j = rate * t_j * notional.

    Returns
    -------
    pv : np.ndarray
        Total present value per path, shape (n_paths,).
    called : np.ndarray
        Boolean array indicating autocalled paths, shape (n_paths,).
    coupon_pv : np.ndarray
        PV of coupons per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    n_obs = len(obs_indices)
    pv = np.zeros(n_paths)
    coupon_pv = np.zeros(n_paths)
    called = np.zeros(n_paths, dtype=nb.boolean)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        path_pv = 0.0
        path_coupon = 0.0
        is_called = False

        for j in range(n_obs):
            if is_called:
                break
            spot_j = paths[i, obs_indices[j]]
            perf = spot_j / s0
            df = discount_factors[j]

            # Snowball coupon: unconditional, grows with time
            coupon_j = coupon_rate * obs_times[j] * notional
            path_coupon += coupon_j * df
            path_pv += coupon_j * df

            # Autocall check
            if perf >= autocall_trigger:
                path_pv += notional * df
                is_called = True

        if not is_called:
            # Terminal: KI put
            s_t = paths[i, -1]
            df_t = df_terminal if df_terminal > 0.0 else discount_factors[n_obs - 1]

            breached = False
            if continuous_monitoring:
                for step in range(paths.shape[1]):
                    if paths[i, step] <= ki_barrier * s0:
                        breached = True
                        break
            else:
                for j2 in range(n_obs):
                    if paths[i, obs_indices[j2]] <= ki_barrier * s0:
                        breached = True
                        break

            if breached:
                path_pv += notional * min(s_t / s0, 1.0) * df_t
            else:
                path_pv += notional * df_t

        pv[i] = path_pv
        coupon_pv[i] = path_coupon
        called[i] = is_called

    return pv, called, coupon_pv


# =============================================================================
# Generalized Autocallable Kernel (per-observation arrays)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_generalized_ac_paths(
    paths: np.ndarray,
    coupon_obs_indices: np.ndarray,
    coupon_amounts: np.ndarray,
    coupon_barriers: np.ndarray,
    call_obs_indices: np.ndarray,
    call_triggers: np.ndarray,
    call_redemptions: np.ndarray,
    call_baselines: np.ndarray,
    participation_factor: float,
    barrier_fraction: float,
    barrier_type: int,
    gearing: float,
    notional: float,
    discount_factors_coupon: np.ndarray,
    discount_factors_call: np.ndarray,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generalized autocallable kernel with per-observation varying parameters.

    Coupon and call events can occur on different dates with different schedules.
    All thresholds are expressed as performance fractions (S / S_0).
    Terminal protection uses barrier_type (maturity-only check, no path-dependent KI).

    Parameters
    ----------
    paths : np.ndarray
        Price paths, shape (n_paths, n_steps+1).
    coupon_obs_indices : np.ndarray
        Step indices for coupon observations, shape (n_coupons,).
    coupon_amounts : np.ndarray
        Dollar coupon amount per event, shape (n_coupons,).
    coupon_barriers : np.ndarray
        Performance barrier per coupon (e.g., 0.7), shape (n_coupons,).
    call_obs_indices : np.ndarray
        Step indices for call observations, shape (n_calls,).
    call_triggers : np.ndarray
        Performance trigger per call (e.g., 1.0), shape (n_calls,).
    call_redemptions : np.ndarray
        Redemption amount per call (dollar), shape (n_calls,).
    call_baselines : np.ndarray
        Baseline for variable return per call (dollar), shape (n_calls,).
    participation_factor : float
        Participation rate for variable return on call.
    barrier_fraction : float
        Terminal barrier as fraction of S_0 (e.g., 0.7).
    barrier_type : int
        Terminal protection: BARRIER_MATURITY, BARRIER_PRINCIPAL_PROTECTED, etc.
    gearing : float
        Gearing for BARRIER_GEARED_BUFFER.
    notional : float
        Product notional.
    discount_factors_coupon : np.ndarray
        Discount factors at coupon dates, shape (n_coupons,).
    discount_factors_call : np.ndarray
        Discount factors at call dates, shape (n_calls,).
    df_terminal : float
        Terminal discount factor.
    s0_reference : float
        Fixed reference spot. If <= 0, uses paths[i, 0].

    Returns
    -------
    pv : np.ndarray
        Present value per path, shape (n_paths,).
    last_obs_step : np.ndarray
        Step index of last payment per path, shape (n_paths,).
    coupon_pv : np.ndarray
        PV of coupons per path, shape (n_paths,).
    """
    n_paths = paths.shape[0]
    dtm = paths.shape[1] - 1
    n_coupons = len(coupon_obs_indices)
    n_calls = len(call_obs_indices)

    pv = np.zeros(n_paths)
    last_obs_step = np.full(n_paths, -1.0)
    coupon_pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        barrier_abs = barrier_fraction * s0
        alive = True
        path_pv = 0.0
        path_coupon = 0.0
        last_step = -1.0

        # Merge-iterate coupon and call events in chronological order
        coupon_idx = 0
        call_idx = 0

        while (coupon_idx < n_coupons or call_idx < n_calls) and alive:
            coupon_step = (
                coupon_obs_indices[coupon_idx] if coupon_idx < n_coupons else dtm + 1
            )
            call_step = call_obs_indices[call_idx] if call_idx < n_calls else dtm + 1

            if coupon_step <= call_step and coupon_idx < n_coupons:
                step = coupon_step
                # step==0 means the event falls on time_t; the legacy
                # _EventDatesIterator (data_management.py) uses a strict
                # ``time_t > event.event_date`` filter and keeps such
                # events. paths[i, 0] == S_t for all paths so the barrier
                # check triggers uniformly.
                if 0 <= step <= dtm:
                    perf = paths[i, step] / s0
                    if perf >= coupon_barriers[coupon_idx]:
                        amt = (
                            coupon_amounts[coupon_idx]
                            * discount_factors_coupon[coupon_idx]
                        )
                        path_pv += amt
                        path_coupon += amt
                        last_step = step
                coupon_idx += 1
            else:
                step = call_step
                if 0 <= step <= dtm:
                    spot = paths[i, step]
                    perf = spot / s0
                    if perf >= call_triggers[call_idx]:
                        upside = participation_factor * max(
                            spot - call_baselines[call_idx], 0.0
                        )
                        path_pv += (
                            call_redemptions[call_idx] + upside
                        ) * discount_factors_call[call_idx]
                        last_step = step
                        alive = False
                call_idx += 1

        # Terminal payoff for surviving paths
        if alive:
            s_t = paths[i, -1]
            if barrier_type == BARRIER_MATURITY:
                terminal = s_t if s_t < barrier_abs else notional
            elif barrier_type == BARRIER_PRINCIPAL_PROTECTED:
                terminal = notional
            elif barrier_type == BARRIER_GEARED_BUFFER:
                terminal = notional - gearing * max(barrier_abs - s_t, 0.0)
            elif barrier_type == BARRIER_BUFFER:
                terminal = notional - max(barrier_abs - s_t, 0.0)
            else:
                terminal = s_t
            path_pv += terminal * df_terminal
            last_step = dtm

        pv[i] = path_pv
        last_obs_step[i] = last_step
        coupon_pv[i] = path_coupon

    return pv, last_obs_step, coupon_pv


# =============================================================================
# CMI Autocallable Kernel (per-event cppf/dppf arrays)
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_cmi_ac_paths(
    paths: np.ndarray,
    coupon_obs_indices: np.ndarray,
    coupon_amounts: np.ndarray,
    coupon_barriers: np.ndarray,
    coupon_cppf: np.ndarray,
    coupon_dppf: np.ndarray,
    call_obs_indices: np.ndarray,
    call_triggers: np.ndarray,
    call_redemptions: np.ndarray,
    call_baselines: np.ndarray,
    participation_factor: float,
    barrier_fraction: float,
    barrier_type: int,
    gearing: float,
    notional: float,
    discount_factors_coupon: np.ndarray,
    discount_factors_call: np.ndarray,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Autocallable kernel with CMI (Contingent Memory Income) coupons.

    Extends evaluate_generalized_ac_paths with per-event cppf/dppf
    variable return logic. When threshold is met:
      - No prior misses: variable_return = cppf * max(perf - 1, 0) * notional
      - Prior misses:    variable_return = dppf * max(perf - barrier, 0) * notional

    Parameters
    ----------
    coupon_cppf : np.ndarray
        Current Payment Participation Factor per coupon, shape (n_coupons,).
    coupon_dppf : np.ndarray
        Deferred Payment Participation Factor per coupon, shape (n_coupons,).
    """
    n_paths = paths.shape[0]
    dtm = paths.shape[1] - 1
    n_coupons = len(coupon_obs_indices)
    n_calls = len(call_obs_indices)

    pv = np.zeros(n_paths)
    last_obs_step = np.full(n_paths, -1.0)
    coupon_pv = np.zeros(n_paths)

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        barrier_abs = barrier_fraction * s0
        alive = True
        path_pv = 0.0
        path_coupon = 0.0
        last_step = -1.0
        cmi_unpaid = 0.0
        has_missed = False

        coupon_idx = 0
        call_idx = 0

        while (coupon_idx < n_coupons or call_idx < n_calls) and alive:
            coupon_step = (
                coupon_obs_indices[coupon_idx] if coupon_idx < n_coupons else dtm + 1
            )
            call_step = call_obs_indices[call_idx] if call_idx < n_calls else dtm + 1

            if coupon_step <= call_step and coupon_idx < n_coupons:
                step = coupon_step
                if 0 <= step <= dtm:
                    spot_j = paths[i, step]
                    perf = spot_j / s0
                    base_coupon = coupon_amounts[coupon_idx]

                    if perf >= coupon_barriers[coupon_idx]:
                        # Variable return: cppf if no misses, dppf if misses
                        if has_missed:
                            var_ret = max(
                                coupon_dppf[coupon_idx]
                                * (spot_j - coupon_barriers[coupon_idx] * s0),
                                0.0,
                            )
                        else:
                            var_ret = max(coupon_cppf[coupon_idx] * (spot_j - s0), 0.0)

                        payment = (
                            base_coupon + cmi_unpaid + var_ret
                        ) * discount_factors_coupon[coupon_idx]
                        path_pv += payment
                        path_coupon += payment
                        last_step = step
                        cmi_unpaid = 0.0
                        has_missed = False
                    else:
                        cmi_unpaid += base_coupon
                        has_missed = True
                coupon_idx += 1
            else:
                step = call_step
                if 0 <= step <= dtm:
                    spot_j = paths[i, step]
                    perf = spot_j / s0
                    if perf >= call_triggers[call_idx]:
                        upside = participation_factor * max(
                            spot_j - call_baselines[call_idx], 0.0
                        )
                        path_pv += (
                            call_redemptions[call_idx] + upside
                        ) * discount_factors_call[call_idx]
                        last_step = step
                        alive = False
                call_idx += 1

        if alive:
            s_t = paths[i, -1]
            if barrier_type == BARRIER_MATURITY:
                terminal = s_t if s_t < barrier_abs else notional
            elif barrier_type == BARRIER_PRINCIPAL_PROTECTED:
                terminal = notional
            elif barrier_type == BARRIER_GEARED_BUFFER:
                terminal = notional - gearing * max(barrier_abs - s_t, 0.0)
            elif barrier_type == BARRIER_BUFFER:
                terminal = notional - max(barrier_abs - s_t, 0.0)
            else:
                terminal = s_t
            path_pv += terminal * df_terminal
            last_step = dtm

        pv[i] = path_pv
        last_obs_step[i] = last_step
        coupon_pv[i] = path_coupon

    return pv, last_obs_step, coupon_pv


# =============================================================================
# Marathon Kernel
# =============================================================================


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate_marathon_paths(
    paths: np.ndarray,
    notional: float,
    participation: float,
    barrier_fraction: float,
    barrier_type: int,
    partial_protection_fraction: float,
    df_terminal: float,
    s0_reference: float = -1.0,
) -> np.ndarray:
    """
    Marathon family: participation in both upside and downside.

    Variants (selected by barrier_type):
      BARRIER_NONE:   S_0 + pf * max(S_T-S_0, 0) - max(S_0-S_T, 0)
      BARRIER_MATURITY: same, but S_T if below barrier (cliff)
      BARRIER_BUFFER:  S_0 + pf * max(S_T-S_0, 0) - max(B-S_T, 0)
      5 (partial):     B + max(S_T-B, 0) + (pf-1) * max(S_T-S_0, 0)

    Parameters
    ----------
    paths : np.ndarray
        Shape (n_paths, n_steps+1).
    notional : float
        Product notional (= S_0).
    participation : float
        Upside participation rate.
    barrier_fraction : float
        Barrier as fraction of S_0.
    barrier_type : int
        Protection variant.
    partial_protection_fraction : float
        Protection level for partial variant (as fraction of S_0).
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
    result = np.zeros(n_paths)
    PARTIAL = 5

    for i in prange(n_paths):
        s0 = s0_reference if s0_reference > 0.0 else paths[i, 0]
        s_t = paths[i, -1]
        barrier_abs = barrier_fraction * s0

        if barrier_type == BARRIER_NONE:
            val = s0 + participation * max(s_t - s0, 0.0) - max(s0 - s_t, 0.0)
        elif barrier_type == BARRIER_MATURITY:
            if s_t < barrier_abs:
                val = s_t
            else:
                val = s0 + participation * max(s_t - s0, 0.0)
        elif barrier_type == BARRIER_BUFFER:
            val = s0 + participation * max(s_t - s0, 0.0) - max(barrier_abs - s_t, 0.0)
        elif barrier_type == PARTIAL:
            prot = partial_protection_fraction * s0
            val = (
                prot + max(s_t - prot, 0.0) + (participation - 1.0) * max(s_t - s0, 0.0)
            )
        else:
            val = s_t

        result[i] = val * df_terminal

    return result

