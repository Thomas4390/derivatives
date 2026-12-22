"""
Reference Numba batch kernel for dynamic structured-note anatomy bricks
=======================================================================

Evaluates a single structured note across a 2-D grid ``(n_time, n_spot)`` of
elapsed evaluation dates and starting spot levels in one CRN Monte-Carlo pass,
returning the five disaggregated brick channels of shape ``(n_time, n_spot, 5)``:

- ``0``: ``pv_rf`` — risk-free total PV (cost of replication),
- ``1``: ``coupon_rf`` — risk-free PV of remaining coupons,
- ``2``: ``opt1_rf`` — early-call capital advance (Phoenix), short KI put
  (Reverse Convertible) or long ATM call (Capital Protected),
- ``3``: ``opt2_rf`` — short KI put (Phoenix), ``0.0`` (Reverse Convertible)
  or short cap call (capped Capital Protected, else ``0.0``),
- ``4``: ``pv_funded`` — total PV discounted at ``r + funding_spread``
  (issuer estimated value).

Conventions (binding for the Rust twin ``replication_kernels.anatomy_bricks_grid``)
-----------------------------------------------------------------------------------
- For every path, ``Z(t) + opt1_rf + opt2_rf + coupon_rf == pv_rf`` identically,
  where ``Z(t) = notional * level * exp(-r * tau)``.
- On explicit normals ``z`` of shape ``(n_paths, per_step * n_steps)``, Rust
  and Numba agree to ``1e-10`` relative on every cell and channel.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from backend.accel.note_spec import NoteSpec
from backend.accel.numba_kernels import _ncdf, _path_seed, _poisson_count
from backend.utils.constants.numerical import GARCH_CALIBRATION_VARIANCE_FLOOR
from backend.utils.constants.replication import (
    DECREMENT_NONE,
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    GARCH_KERNEL_DT_ATOL,
    GARCH_KERNEL_STEPS_PER_YEAR,
    MODEL_BATES,
    MODEL_HESTON,
    MODEL_HESTON_NANDI,
    MODEL_IDS,
    MODEL_MERTON,
    MODEL_N_PARAMS,
    MODEL_NGARCH_Q,
    MODEL_NORMALS_PER_STEP,
    NOTE_KIND_CAPITAL_PROTECTED,
    NOTE_KIND_REVERSE_CONVERTIBLE,
)

__all__ = ["ANATOMY_N_CHANNELS", "anatomy_bricks_grid_numba"]

ANATOMY_N_CHANNELS = 5
_CHUNK_PATHS = 64


@njit(parallel=True, cache=True)
def _anatomy_bricks_grid_kernel(
    kind: int,
    notional: float,
    obs_steps: np.ndarray,
    coupon_per_obs: float,
    autocall: float,
    coupon_barrier: float,
    ki_barrier: float,
    memory: bool,
    ki_every_step: bool,
    ki_at_maturity: bool,
    first_call_step: int,
    decrement_mode: int,
    decrement_rate: float,
    participation: float,
    cap: float,
    protection: float,
    model_id: int,
    params: np.ndarray,
    spots: np.ndarray,
    elapsed_steps: np.ndarray,
    missed0_per_time: np.ndarray,
    r: float,
    q: float,
    funding_spread: float,
    t: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray,
    use_z: bool,
    antithetic: bool,
    fixing: float,
    ki_hit0: bool,
) -> np.ndarray:
    """Compute mean disaggregated bricks on ``(n_time, n_spot, 5)``."""
    n_spot = spots.shape[0]
    n_time = elapsed_steps.shape[0]
    n_obs = obs_steps.shape[0]
    dt = t / n_steps
    mu = r - q
    r_fd = r + funding_spread
    ki_level = ki_barrier * fixing
    cb_level = coupon_barrier * fixing
    ac_level = autocall * fixing
    coupon_amt = coupon_per_obs * notional
    drag_slope = (q - decrement_rate) * dt
    q_step = q * dt
    pt_drag = decrement_rate * fixing * dt
    zc_level = protection if kind == NOTE_KIND_CAPITAL_PROTECTED else 1.0
    has_cap = math.isfinite(cap)

    rem_steps = np.empty(n_time, dtype=np.int64)
    df_t_rf_arr = np.empty(n_time, dtype=np.float64)
    df_t_fd_arr = np.empty(n_time, dtype=np.float64)
    spread_df_arr = np.empty(n_time, dtype=np.float64)
    zc_rf_arr = np.empty(n_time, dtype=np.float64)
    fc_rem_arr = np.empty(n_time, dtype=np.int64)
    obs_start = np.empty(n_time, dtype=np.int64)
    obs_count = np.empty(n_time, dtype=np.int64)
    obs_rem_flat = np.empty(n_time * max(n_obs, 1), dtype=np.int64)
    obs_df_rf_flat = np.empty(n_time * max(n_obs, 1), dtype=np.float64)
    obs_df_fd_flat = np.empty(n_time * max(n_obs, 1), dtype=np.float64)
    rc_cpn_rf_arr = np.zeros(n_time, dtype=np.float64)
    rc_cpn_fd_arr = np.zeros(n_time, dtype=np.float64)

    cursor = 0
    for ti in range(n_time):
        e = elapsed_steps[ti]
        nr = n_steps - e
        tau = nr * dt
        rem_steps[ti] = nr
        df_t_rf = math.exp(-r * tau)
        df_t_fd = math.exp(-r_fd * tau)
        df_t_rf_arr[ti] = df_t_rf
        df_t_fd_arr[ti] = df_t_fd
        spread_df_arr[ti] = math.exp(-funding_spread * tau)
        zc_rf_arr[ti] = notional * zc_level * df_t_rf
        fc = first_call_step - e
        fc_rem_arr[ti] = max(0, fc)
        obs_start[ti] = cursor
        cnt = 0
        cpn_rf_sum = 0.0
        cpn_fd_sum = 0.0
        for k in range(n_obs):
            if obs_steps[k] > e:
                step_rem = obs_steps[k] - e
                t_rem = step_rem * dt
                df_rf = math.exp(-r * t_rem)
                df_fd = math.exp(-r_fd * t_rem)
                obs_rem_flat[cursor] = step_rem
                obs_df_rf_flat[cursor] = df_rf
                obs_df_fd_flat[cursor] = df_fd
                cpn_rf_sum += coupon_amt * df_rf
                cpn_fd_sum += coupon_amt * df_fd
                cursor += 1
                cnt += 1
        obs_count[ti] = cnt
        rc_cpn_rf_arr[ti] = cpn_rf_sum
        rc_cpn_fd_arr[ti] = cpn_fd_sum

    merton = model_id == MODEL_MERTON
    heston = model_id == MODEL_HESTON or model_id == MODEL_BATES
    jumps = merton or model_id == MODEL_BATES
    hn = model_id == MODEL_HESTON_NANDI
    ngarch = model_id == MODEL_NGARCH_Q
    garch = hn or ngarch
    kz = 1
    if heston:
        kz = 2
    if jumps:
        kz += 2
    j0 = 1 if merton else 5
    r_step = mu * dt

    lam = params[j0] if jumps else 0.0
    mu_j = params[j0 + 1] if jumps else 0.0
    sigma_j = params[j0 + 2] if jumps else 0.0
    kj = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    mu_eff = mu - lam * kj
    lam_dt = lam * dt
    e_lam = math.exp(-lam_dt)
    sigma = params[0]
    drift = (mu_eff - 0.5 * sigma * sigma) * dt
    diffusion = sigma * math.sqrt(dt)
    v0 = params[4] if garch else params[0]
    kappa = params[1] if heston else 0.0
    theta = params[2] if heston else 0.0
    alpha = params[3] if heston else 0.0
    rho = params[4] if heston else 0.0
    srho = math.sqrt(1.0 - rho * rho)
    omega = params[0] if garch else 0.0
    g_alpha = params[1] if garch else 0.0
    beta = params[2] if garch else 0.0
    gamma = params[3] if garch else 0.0

    n_chunks = (n_paths + _CHUNK_PATHS - 1) // _CHUNK_PATHS
    chunk_sums = np.zeros(
        (n_chunks, n_time, n_spot, ANATOMY_N_CHANNELS), dtype=np.float64
    )

    for ci in prange(n_chunks):
        p_lo = ci * _CHUNK_PATHS
        p_hi = min(p_lo + _CHUNK_PATHS, n_paths)

        log_idx = np.empty(n_steps + 1, dtype=np.float64)
        run_min = np.empty(n_steps + 1, dtype=np.float64)
        step_tr = np.empty(n_steps + 1, dtype=np.float64)
        idx_pts = np.empty(n_steps + 1, dtype=np.float64)
        min_pts = np.empty(n_steps + 1, dtype=np.float64)
        exp_obs = np.empty(max(n_obs, 1), dtype=np.float64)
        local_acc = np.zeros((n_time, n_spot, ANATOMY_N_CHANNELS), dtype=np.float64)

        for p in range(p_lo, p_hi):
            sign = 1.0
            if not use_z:
                if antithetic:
                    np.random.seed(_path_seed(seed, p // 2))
                    if p % 2 == 1:
                        sign = -1.0
                else:
                    np.random.seed(_path_seed(seed, p))

            ls = 0.0
            v = v0
            log_idx[0] = 0.0
            run_min[0] = math.inf
            cur_min = math.inf

            for j in range(1, n_steps + 1):
                prev_ls = ls
                base = kz * (j - 1)
                z2 = 0.0
                z3 = 0.0
                z4 = 0.0
                if use_z:
                    z1 = z[p, base]
                    if kz > 1:
                        z2 = z[p, base + 1]
                    if kz > 2:
                        z3 = z[p, base + 2]
                    if kz > 3:
                        z4 = z[p, base + 3]
                else:
                    z1 = sign * np.random.standard_normal()
                    if kz > 1:
                        z2 = sign * np.random.standard_normal()
                    if kz > 2:
                        z3 = sign * np.random.standard_normal()
                    if kz > 3:
                        z4 = sign * np.random.standard_normal()

                if heston:
                    vp = max(v, 0.0)
                    sq = math.sqrt(vp * dt)
                    ls += (mu_eff - 0.5 * vp) * dt + sq * z1
                    v += kappa * (theta - vp) * dt + alpha * sq * (rho * z1 + srho * z2)
                elif hn:
                    sqrt_h = math.sqrt(max(v, 0.0))
                    ls += r_step - 0.5 * v + sqrt_h * z1
                    d = z1 - gamma * sqrt_h
                    v = omega + beta * v + g_alpha * (d * d)
                elif ngarch:
                    v = max(v, GARCH_CALIBRATION_VARIANCE_FLOOR)
                    sqrt_h = math.sqrt(v)
                    ls += r_step - 0.5 * v + sqrt_h * z1
                    d = z1 - gamma
                    v = omega + g_alpha * v * d * d + beta * v
                else:
                    ls += drift + diffusion * z1

                if jumps:
                    zc = z3 if heston else z2
                    zs = z4 if heston else z3
                    n_jumps = _poisson_count(_ncdf(zc), e_lam, lam_dt)
                    if n_jumps > 0:
                        ls += n_jumps * mu_j + math.sqrt(n_jumps) * sigma_j * zs

                if decrement_mode == DECREMENT_NONE:
                    lg = ls
                    log_idx[j] = lg
                    cur_min = min(cur_min, lg)
                    run_min[j] = cur_min
                elif decrement_mode == DECREMENT_PERCENT:
                    lg = ls + drag_slope * j
                    log_idx[j] = lg
                    cur_min = min(cur_min, lg)
                    run_min[j] = cur_min
                else:
                    step_tr[j] = math.exp((ls - prev_ls) + q_step)

            if decrement_mode != DECREMENT_POINTS:
                for ti in range(n_time):
                    nr = rem_steps[ti]
                    df_t_rf = df_t_rf_arr[ti]
                    df_t_fd = df_t_fd_arr[ti]
                    zc_rf = zc_rf_arr[ti]
                    exp_end = math.exp(log_idx[nr])

                    if kind == NOTE_KIND_CAPITAL_PROTECTED:
                        sp_df = spread_df_arr[ti]
                        for si in range(n_spot):
                            s_end = spots[si] * exp_end
                            perf = s_end / fixing
                            opt1 = notional * participation * max(perf - 1.0, 0.0) * df_t_rf
                            opt2 = (
                                -notional * participation * max(perf - cap, 0.0) * df_t_rf
                                if has_cap
                                else 0.0
                            )
                            pv_rf = zc_rf + opt1 + opt2
                            local_acc[ti, si, 0] += pv_rf
                            local_acc[ti, si, 2] += opt1
                            local_acc[ti, si, 3] += opt2
                            local_acc[ti, si, 4] += pv_rf * sp_df
                    elif kind == NOTE_KIND_REVERSE_CONVERTIBLE:
                        cpn_rf = rc_cpn_rf_arr[ti]
                        cpn_fd = rc_cpn_fd_arr[ti]
                        if ki_at_maturity:
                            for si in range(n_spot):
                                s_end = spots[si] * exp_end
                                red_un = (
                                    notional * min(s_end / fixing, 1.0)
                                    if s_end <= ki_level
                                    else notional
                                )
                                red_rf = red_un * df_t_rf
                                local_acc[ti, si, 0] += cpn_rf + red_rf
                                local_acc[ti, si, 1] += cpn_rf
                                local_acc[ti, si, 2] += red_rf - zc_rf
                                local_acc[ti, si, 4] += cpn_fd + red_un * df_t_fd
                        elif ki_every_step:
                            exp_min = math.exp(run_min[nr])
                            for si in range(n_spot):
                                s0_i = spots[si]
                                hit = (
                                    ki_hit0
                                    or (s0_i <= ki_level)
                                    or (s0_i * exp_min <= ki_level)
                                )
                                if hit:
                                    s_end = s0_i * exp_end
                                    red_un = notional * min(s_end / fixing, 1.0)
                                else:
                                    red_un = notional
                                red_rf = red_un * df_t_rf
                                local_acc[ti, si, 0] += cpn_rf + red_rf
                                local_acc[ti, si, 1] += cpn_rf
                                local_acc[ti, si, 2] += red_rf - zc_rf
                                local_acc[ti, si, 4] += cpn_fd + red_un * df_t_fd
                        else:
                            o0 = obs_start[ti]
                            oc = obs_count[ti]
                            min_obs_lg = math.inf
                            for k in range(oc):
                                lg_k = log_idx[obs_rem_flat[o0 + k]]
                                min_obs_lg = min(min_obs_lg, lg_k)
                            exp_min_obs = math.exp(min_obs_lg) if oc > 0 else math.inf
                            for si in range(n_spot):
                                s0_i = spots[si]
                                hit = ki_hit0 or (
                                    oc > 0 and s0_i * exp_min_obs <= ki_level
                                )
                                if hit:
                                    s_end = s0_i * exp_end
                                    red_un = notional * min(s_end / fixing, 1.0)
                                else:
                                    red_un = notional
                                red_rf = red_un * df_t_rf
                                local_acc[ti, si, 0] += cpn_rf + red_rf
                                local_acc[ti, si, 1] += cpn_rf
                                local_acc[ti, si, 2] += red_rf - zc_rf
                                local_acc[ti, si, 4] += cpn_fd + red_un * df_t_fd
                    else:
                        # Phoenix
                        o0 = obs_start[ti]
                        oc = obs_count[ti]
                        fc_rem = fc_rem_arr[ti]
                        init_unpaid = missed0_per_time[ti] * coupon_amt
                        min_obs_lg = math.inf
                        for k in range(oc):
                            lg_k = log_idx[obs_rem_flat[o0 + k]]
                            exp_obs[k] = math.exp(lg_k)
                            min_obs_lg = min(min_obs_lg, lg_k)
                        exp_min = (
                            math.exp(run_min[nr])
                            if ki_every_step
                            else (math.exp(min_obs_lg) if oc > 0 else math.inf)
                        )
                        for si in range(n_spot):
                            s0_i = spots[si]
                            unpaid = init_unpaid
                            cpn_rf = 0.0
                            cpn_fd = 0.0
                            alive = True
                            early_called = False
                            red_rf = 0.0
                            red_fd = 0.0
                            for k in range(oc):
                                step_k = obs_rem_flat[o0 + k]
                                s_k = s0_i * exp_obs[k]
                                df_k_rf = obs_df_rf_flat[o0 + k]
                                df_k_fd = obs_df_fd_flat[o0 + k]
                                if memory:
                                    unpaid += coupon_amt
                                    if s_k >= cb_level:
                                        cpn_rf += unpaid * df_k_rf
                                        cpn_fd += unpaid * df_k_fd
                                        unpaid = 0.0
                                elif s_k >= cb_level:
                                    cpn_rf += coupon_amt * df_k_rf
                                    cpn_fd += coupon_amt * df_k_fd
                                if (
                                    math.isfinite(ac_level)
                                    and step_k >= fc_rem
                                    and s_k >= ac_level
                                ):
                                    red_rf = notional * df_k_rf
                                    red_fd = notional * df_k_fd
                                    alive = False
                                    early_called = step_k < nr
                                    break
                            if alive:
                                s_end = s0_i * exp_end
                                if ki_at_maturity:
                                    hit = s_end <= ki_level
                                elif ki_every_step:
                                    hit = (
                                        ki_hit0
                                        or (s0_i <= ki_level)
                                        or (s0_i * exp_min <= ki_level)
                                    )
                                else:
                                    hit = ki_hit0 or (
                                        oc > 0 and s0_i * exp_min <= ki_level
                                    )
                                red_un = (
                                    notional * min(s_end / fixing, 1.0)
                                    if hit
                                    else notional
                                )
                                red_rf = red_un * df_t_rf
                                red_fd = red_un * df_t_fd
                            diff_red = red_rf - zc_rf
                            local_acc[ti, si, 0] += cpn_rf + red_rf
                            local_acc[ti, si, 1] += cpn_rf
                            if early_called:
                                local_acc[ti, si, 2] += diff_red
                            else:
                                local_acc[ti, si, 3] += diff_red
                            local_acc[ti, si, 4] += cpn_fd + red_fd
            else:
                # DECREMENT_POINTS: level-dependent index recurrence per spot.
                for si in range(n_spot):
                    s0_i = spots[si]
                    s_cur = s0_i
                    c_min = math.inf
                    idx_pts[0] = s0_i
                    min_pts[0] = math.inf
                    for j in range(1, n_steps + 1):
                        s_cur = max(s_cur * step_tr[j] - pt_drag, 0.0)
                        idx_pts[j] = s_cur
                        c_min = min(c_min, s_cur)
                        min_pts[j] = c_min
                    for ti in range(n_time):
                        nr = rem_steps[ti]
                        df_t_rf = df_t_rf_arr[ti]
                        df_t_fd = df_t_fd_arr[ti]
                        zc_rf = zc_rf_arr[ti]
                        s_end = idx_pts[nr]
                        if kind == NOTE_KIND_CAPITAL_PROTECTED:
                            perf = s_end / fixing
                            opt1 = notional * participation * max(perf - 1.0, 0.0) * df_t_rf
                            opt2 = (
                                -notional * participation * max(perf - cap, 0.0) * df_t_rf
                                if has_cap
                                else 0.0
                            )
                            pv_rf = zc_rf + opt1 + opt2
                            local_acc[ti, si, 0] += pv_rf
                            local_acc[ti, si, 2] += opt1
                            local_acc[ti, si, 3] += opt2
                            local_acc[ti, si, 4] += pv_rf * spread_df_arr[ti]
                        elif kind == NOTE_KIND_REVERSE_CONVERTIBLE:
                            cpn_rf = rc_cpn_rf_arr[ti]
                            cpn_fd = rc_cpn_fd_arr[ti]
                            if ki_at_maturity:
                                hit = s_end <= ki_level
                            elif ki_every_step:
                                hit = (
                                    ki_hit0
                                    or (s0_i <= ki_level)
                                    or (min_pts[nr] <= ki_level)
                                )
                            else:
                                o0 = obs_start[ti]
                                oc = obs_count[ti]
                                hit = ki_hit0
                                if not hit:
                                    for k in range(oc):
                                        if idx_pts[obs_rem_flat[o0 + k]] <= ki_level:
                                            hit = True
                                            break
                            red_un = (
                                notional * min(s_end / fixing, 1.0)
                                if hit
                                else notional
                            )
                            red_rf = red_un * df_t_rf
                            local_acc[ti, si, 0] += cpn_rf + red_rf
                            local_acc[ti, si, 1] += cpn_rf
                            local_acc[ti, si, 2] += red_rf - zc_rf
                            local_acc[ti, si, 4] += cpn_fd + red_un * df_t_fd
                        else:
                            o0 = obs_start[ti]
                            oc = obs_count[ti]
                            fc_rem = fc_rem_arr[ti]
                            unpaid = missed0_per_time[ti] * coupon_amt
                            cpn_rf = 0.0
                            cpn_fd = 0.0
                            alive = True
                            early_called = False
                            obs_hit = False
                            red_rf = 0.0
                            red_fd = 0.0
                            for k in range(oc):
                                step_k = obs_rem_flat[o0 + k]
                                s_k = idx_pts[step_k]
                                if (
                                    (not ki_at_maturity)
                                    and (not ki_every_step)
                                    and s_k <= ki_level
                                ):
                                    obs_hit = True
                                df_k_rf = obs_df_rf_flat[o0 + k]
                                df_k_fd = obs_df_fd_flat[o0 + k]
                                if memory:
                                    unpaid += coupon_amt
                                    if s_k >= cb_level:
                                        cpn_rf += unpaid * df_k_rf
                                        cpn_fd += unpaid * df_k_fd
                                        unpaid = 0.0
                                elif s_k >= cb_level:
                                    cpn_rf += coupon_amt * df_k_rf
                                    cpn_fd += coupon_amt * df_k_fd
                                if (
                                    math.isfinite(ac_level)
                                    and step_k >= fc_rem
                                    and s_k >= ac_level
                                ):
                                    red_rf = notional * df_k_rf
                                    red_fd = notional * df_k_fd
                                    alive = False
                                    early_called = step_k < nr
                                    break
                            if alive:
                                if ki_at_maturity:
                                    hit = s_end <= ki_level
                                elif ki_every_step:
                                    hit = (
                                        ki_hit0
                                        or (s0_i <= ki_level)
                                        or (min_pts[nr] <= ki_level)
                                    )
                                else:
                                    hit = ki_hit0 or obs_hit
                                red_un = (
                                    notional * min(s_end / fixing, 1.0)
                                    if hit
                                    else notional
                                )
                                red_rf = red_un * df_t_rf
                                red_fd = red_un * df_t_fd
                            diff_red = red_rf - zc_rf
                            local_acc[ti, si, 0] += cpn_rf + red_rf
                            local_acc[ti, si, 1] += cpn_rf
                            if early_called:
                                local_acc[ti, si, 2] += diff_red
                            else:
                                local_acc[ti, si, 3] += diff_red
                            local_acc[ti, si, 4] += cpn_fd + red_fd

        chunk_sums[ci, :, :, :] = local_acc

    out = np.zeros((n_time, n_spot, ANATOMY_N_CHANNELS), dtype=np.float64)
    inv_n = 1.0 / n_paths
    for ci in range(n_chunks):
        for ti in range(n_time):
            for si in range(n_spot):
                for ch in range(ANATOMY_N_CHANNELS):
                    out[ti, si, ch] += chunk_sums[ci, ti, si, ch]
    for ti in range(n_time):
        for si in range(n_spot):
            for ch in range(ANATOMY_N_CHANNELS):
                out[ti, si, ch] *= inv_n
    return out


def anatomy_bricks_grid_numba(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    spots: np.ndarray,
    elapsed_steps: np.ndarray,
    missed0_per_time: np.ndarray,
    r: float,
    q: float,
    funding_spread: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
) -> np.ndarray:
    """Mean disaggregated bricks on ``(n_time, n_spot, 5)`` (Numba reference)."""
    model_name, raw_params = model
    if model_name not in MODEL_IDS:
        raise ValueError(
            f"Unknown model {model_name!r}, expected one of {list(MODEL_IDS)}"
        )
    params_arr = np.ascontiguousarray(raw_params, dtype=np.float64)
    if params_arr.ndim != 1 or params_arr.shape[0] != MODEL_N_PARAMS[model_name]:
        raise ValueError(
            f"{model_name} expects {MODEL_N_PARAMS[model_name]} parameters, "
            f"got {params_arr.shape}"
        )
    spots_arr = np.ascontiguousarray(spots, dtype=np.float64)
    if spots_arr.ndim != 1 or spots_arr.size < 1:
        raise ValueError(f"spots must be non-empty 1-D, got {spots_arr.shape}")
    if not np.all(np.isfinite(spots_arr)) or np.any(spots_arr <= 0.0):
        raise ValueError("spots must be positive and finite")
    elapsed_arr = np.ascontiguousarray(elapsed_steps, dtype=np.int64)
    missed_arr = np.ascontiguousarray(missed0_per_time, dtype=np.int64)
    if (
        elapsed_arr.ndim != 1
        or elapsed_arr.size < 1
        or missed_arr.shape != elapsed_arr.shape
    ):
        raise ValueError(
            "elapsed_steps and missed0_per_time must be non-empty 1-D arrays "
            "with identical shape"
        )
    if not (math.isfinite(funding_spread) and funding_spread >= 0.0):
        raise ValueError(f"funding_spread must be finite and >= 0, got {funding_spread}")
    if n_steps < 1 or n_paths < 1 or not (math.isfinite(T) and T > 0.0):
        raise ValueError("T, n_steps and n_paths must be strictly positive")
    if np.any(elapsed_arr < 0) or np.any(elapsed_arr >= n_steps):
        raise ValueError(f"elapsed_steps must lie in [0, {n_steps - 1}]")
    if np.any(missed_arr < 0):
        raise ValueError("missed0_per_time must be non-negative")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    fix = float(spots_arr[0]) if fixing is None else float(fixing)
    if not (math.isfinite(fix) and fix > 0.0):
        raise ValueError(f"fixing must be positive and finite, got {fixing}")
    if antithetic and z is not None:
        raise ValueError(
            "antithetic applies to the internal generator only (z must be None)"
        )
    if antithetic and n_paths % 2 == 1:
        raise ValueError(f"antithetic needs an even n_paths, got {n_paths}")
    if MODEL_IDS[model_name] in (MODEL_HESTON_NANDI, MODEL_NGARCH_Q) and not (
        abs(T / n_steps - 1.0 / GARCH_KERNEL_STEPS_PER_YEAR) <= GARCH_KERNEL_DT_ATOL
    ):
        raise ValueError(
            f"{model_name} is a daily model: T / n_steps must be 1/"
            f"{GARCH_KERNEL_STEPS_PER_YEAR}, got T={T}, n_steps={n_steps}"
        )
    if spec.ki_every_step and spec.ki_at_maturity:
        raise ValueError("ki_every_step and ki_at_maturity cannot both be True")
    if spec.obs_steps.size != spec.obs_df.size:
        raise ValueError("NoteSpec obs_steps and obs_df differ in length")
    if spec.obs_steps.size:
        if int(spec.obs_steps[0]) < 1 or int(spec.obs_steps[-1]) > n_steps:
            raise ValueError("NoteSpec observation steps must lie in [1, n_steps]")
        if np.any(np.diff(spec.obs_steps) <= 0):
            raise ValueError("NoteSpec observation steps must be strictly increasing")
    if z is None:
        z_arr = np.zeros((1, 1), dtype=np.float64)
    else:
        z_arr = np.ascontiguousarray(z, dtype=np.float64)
        expected = (n_paths, MODEL_NORMALS_PER_STEP[model_name] * n_steps)
        if z_arr.shape != expected:
            raise ValueError(f"z must have shape {expected}, got {z_arr.shape}")
    out: np.ndarray = _anatomy_bricks_grid_kernel(
        int(spec.kind_id),
        float(spec.notional),
        np.ascontiguousarray(spec.obs_steps, dtype=np.int64),
        float(spec.coupon_per_obs),
        float(spec.autocall),
        float(spec.coupon_barrier),
        float(spec.ki_barrier),
        bool(spec.memory),
        bool(spec.ki_every_step),
        bool(spec.ki_at_maturity),
        int(spec.first_call_step),
        int(spec.decrement_mode),
        float(spec.decrement_rate),
        float(spec.participation),
        float(spec.cap),
        float(spec.protection),
        int(MODEL_IDS[model_name]),
        params_arr,
        spots_arr,
        elapsed_arr,
        missed_arr,
        float(r),
        float(q),
        float(funding_spread),
        float(T),
        int(n_steps),
        int(n_paths),
        int(seed),
        z_arr,
        z is not None,
        bool(antithetic),
        fix,
        bool(ki_hit0),
    )
    return out
