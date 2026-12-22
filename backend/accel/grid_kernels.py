"""
Reference Numba batch kernel for spot x vol x time structured-note value grids
==============================================================================

Evaluates a single note across a 3-D grid ``(n_time, n_vol, n_spot)`` of
evaluation dates, volatility-shifted model parameters and spot levels using
common random numbers (CRN) across all times and spots.

Conventions (binding for the Rust twin ``replication_kernels.spot_vol_value_grid``)
-----------------------------------------------------------------------------------
- For every cell ``(ti, vi, si)``, the returned value equals the mean PV of
  ``price_note_numba`` started at ``elapsed = elapsed_steps[ti]`` with
  remaining maturity ``(n_steps - elapsed) * (T / n_steps)``, remaining
  observation steps ``obs_steps[obs_steps > elapsed] - elapsed``,
  ``first_call_step = max(0, spec.first_call_step - elapsed)``, model
  ``(model_name, params_grid[vi])``, spot ``spots[si]``, ``fixing``,
  ``ki_hit0`` and ``missed0 = missed0_per_time[ti]``, driven by the prefix
  ``1 .. (n_steps - elapsed)`` of the same normal draws.
- On explicit normals ``z`` of shape ``(n_paths, per_step * n_steps)``, Rust
  and Numba agree to ``1e-10`` relative on every cell.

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

__all__ = ["spot_vol_value_grid_numba"]

_CHUNK_PATHS = 64


@njit(parallel=True, cache=True)
def _spot_vol_value_grid_kernel(
    kind: int,
    notional: float,
    obs_steps: np.ndarray,
    obs_df: np.ndarray,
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
    params_grid: np.ndarray,
    spots: np.ndarray,
    elapsed_steps: np.ndarray,
    missed0_per_time: np.ndarray,
    r: float,
    q: float,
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
    """Compute mean discounted PV on ``(n_time, n_vol, n_spot)``."""
    n_vol = params_grid.shape[0]
    n_spot = spots.shape[0]
    n_time = elapsed_steps.shape[0]
    n_obs = obs_steps.shape[0]
    dt = t / n_steps
    mu = r - q
    ki_level = ki_barrier * fixing
    cb_level = coupon_barrier * fixing
    ac_level = autocall * fixing
    coupon_amt = coupon_per_obs * notional
    drag_slope = (q - decrement_rate) * dt
    q_step = q * dt
    pt_drag = decrement_rate * fixing * dt

    # Precompute per-frame remaining schedule metadata (shared across threads).
    rem_steps = np.empty(n_time, dtype=np.int64)
    df_t_arr = np.empty(n_time, dtype=np.float64)
    fc_rem_arr = np.empty(n_time, dtype=np.int64)
    obs_start = np.empty(n_time, dtype=np.int64)
    obs_count = np.empty(n_time, dtype=np.int64)
    obs_rem_flat = np.empty(n_time * max(n_obs, 1), dtype=np.int64)
    obs_df_flat = np.empty(n_time * max(n_obs, 1), dtype=np.float64)
    rc_cpn_pv = np.zeros(n_time, dtype=np.float64)

    r_disc = r
    last_is_mat = False
    if n_obs > 0 and obs_steps[n_obs - 1] > 0 and obs_df[n_obs - 1] > 0.0:
        r_disc = -math.log(obs_df[n_obs - 1]) / (obs_steps[n_obs - 1] * dt)
        last_is_mat = obs_steps[n_obs - 1] == n_steps

    cursor = 0
    for ti in range(n_time):
        e = elapsed_steps[ti]
        nr = n_steps - e
        rem_steps[ti] = nr
        growth = math.exp(r_disc * e * dt)
        if last_is_mat:
            df_t_arr[ti] = obs_df[n_obs - 1] * growth
        else:
            df_t_arr[ti] = math.exp(-r_disc * nr * dt)
        fc = first_call_step - e
        fc_rem_arr[ti] = max(0, fc)
        obs_start[ti] = cursor
        cnt = 0
        cpn_sum = 0.0
        for k in range(n_obs):
            if obs_steps[k] > e:
                step_rem = obs_steps[k] - e
                df_k = obs_df[k] * growth
                obs_rem_flat[cursor] = step_rem
                obs_df_flat[cursor] = df_k
                cpn_sum += coupon_amt * df_k
                cursor += 1
                cnt += 1
        obs_count[ti] = cnt
        rc_cpn_pv[ti] = cpn_sum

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

    n_chunks = (n_paths + _CHUNK_PATHS - 1) // _CHUNK_PATHS
    # Deterministic per-(vi, chunk) accumulators reduced after prange.
    chunk_sums = np.zeros((n_vol, n_chunks, n_time, n_spot), dtype=np.float64)
    total_tasks = n_vol * n_chunks

    for task in prange(total_tasks):
        vi = task // n_chunks
        ci = task % n_chunks
        p_lo = ci * _CHUNK_PATHS
        p_hi = min(p_lo + _CHUNK_PATHS, n_paths)

        lam = params_grid[vi, j0] if jumps else 0.0
        mu_j = params_grid[vi, j0 + 1] if jumps else 0.0
        sigma_j = params_grid[vi, j0 + 2] if jumps else 0.0
        kj = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
        mu_eff = mu - lam * kj
        lam_dt = lam * dt
        e_lam = math.exp(-lam_dt)
        sigma = params_grid[vi, 0]
        drift = (mu_eff - 0.5 * sigma * sigma) * dt
        diffusion = sigma * math.sqrt(dt)
        v0 = params_grid[vi, 4] if garch else params_grid[vi, 0]
        kappa = params_grid[vi, 1] if heston else 0.0
        theta = params_grid[vi, 2] if heston else 0.0
        alpha = params_grid[vi, 3] if heston else 0.0
        rho = params_grid[vi, 4] if heston else 0.0
        srho = math.sqrt(1.0 - rho * rho)
        omega = params_grid[vi, 0] if garch else 0.0
        g_alpha = params_grid[vi, 1] if garch else 0.0
        beta = params_grid[vi, 2] if garch else 0.0
        gamma = params_grid[vi, 3] if garch else 0.0

        log_idx = np.empty(n_steps + 1, dtype=np.float64)
        run_min = np.empty(n_steps + 1, dtype=np.float64)
        step_tr = np.empty(n_steps + 1, dtype=np.float64)
        idx_pts = np.empty(n_steps + 1, dtype=np.float64)
        min_pts = np.empty(n_steps + 1, dtype=np.float64)
        exp_obs = np.empty(max(n_obs, 1), dtype=np.float64)
        local_acc = np.zeros((n_time, n_spot), dtype=np.float64)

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
                    df_t = df_t_arr[ti]
                    exp_end = math.exp(log_idx[nr])
                    if kind == NOTE_KIND_CAPITAL_PROTECTED:
                        for si in range(n_spot):
                            s_end = spots[si] * exp_end
                            up = min(max(s_end / fixing - 1.0, 0.0), cap - 1.0)
                            local_acc[ti, si] += (
                                (protection + participation * up) * notional * df_t
                            )
                    elif kind == NOTE_KIND_REVERSE_CONVERTIBLE:
                        cpn_pv = rc_cpn_pv[ti]
                        if ki_at_maturity:
                            for si in range(n_spot):
                                s_end = spots[si] * exp_end
                                if s_end <= ki_level:
                                    local_acc[ti, si] += (
                                        cpn_pv
                                        + notional * min(s_end / fixing, 1.0) * df_t
                                    )
                                else:
                                    local_acc[ti, si] += cpn_pv + notional * df_t
                        elif ki_every_step:
                            exp_min = math.exp(run_min[nr])
                            for si in range(n_spot):
                                s0_i = spots[si]
                                hit = ki_hit0 or (s0_i <= ki_level) or (
                                    s0_i * exp_min <= ki_level
                                )
                                if hit:
                                    s_end = s0_i * exp_end
                                    local_acc[ti, si] += (
                                        cpn_pv
                                        + notional * min(s_end / fixing, 1.0) * df_t
                                    )
                                else:
                                    local_acc[ti, si] += cpn_pv + notional * df_t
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
                                    local_acc[ti, si] += (
                                        cpn_pv
                                        + notional * min(s_end / fixing, 1.0) * df_t
                                    )
                                else:
                                    local_acc[ti, si] += cpn_pv + notional * df_t
                    else:
                        # Phoenix
                        o0 = obs_start[ti]
                        oc = obs_count[ti]
                        fc_rem = fc_rem_arr[ti]
                        m0 = missed0_per_time[ti]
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
                            unpaid = m0 * coupon_amt
                            path_pv = 0.0
                            alive = True
                            for k in range(oc):
                                step_k = obs_rem_flat[o0 + k]
                                s_k = s0_i * exp_obs[k]
                                df_k = obs_df_flat[o0 + k]
                                if memory:
                                    unpaid += coupon_amt
                                    if s_k >= cb_level:
                                        path_pv += unpaid * df_k
                                        unpaid = 0.0
                                elif s_k >= cb_level:
                                    path_pv += coupon_amt * df_k
                                if math.isfinite(ac_level) and step_k >= fc_rem and s_k >= ac_level:
                                    path_pv += notional * df_k
                                    alive = False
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
                                if hit:
                                    path_pv += notional * min(s_end / fixing, 1.0) * df_t
                                else:
                                    path_pv += notional * df_t
                            local_acc[ti, si] += path_pv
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
                        df_t = df_t_arr[ti]
                        s_end = idx_pts[nr]
                        if kind == NOTE_KIND_CAPITAL_PROTECTED:
                            up = min(max(s_end / fixing - 1.0, 0.0), cap - 1.0)
                            local_acc[ti, si] += (
                                (protection + participation * up) * notional * df_t
                            )
                        elif kind == NOTE_KIND_REVERSE_CONVERTIBLE:
                            cpn_pv = rc_cpn_pv[ti]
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
                            if hit:
                                local_acc[ti, si] += (
                                    cpn_pv
                                    + notional * min(s_end / fixing, 1.0) * df_t
                                )
                            else:
                                local_acc[ti, si] += cpn_pv + notional * df_t
                        else:
                            o0 = obs_start[ti]
                            oc = obs_count[ti]
                            fc_rem = fc_rem_arr[ti]
                            unpaid = missed0_per_time[ti] * coupon_amt
                            path_pv = 0.0
                            alive = True
                            obs_hit = False
                            for k in range(oc):
                                step_k = obs_rem_flat[o0 + k]
                                s_k = idx_pts[step_k]
                                if (
                                    (not ki_at_maturity)
                                    and (not ki_every_step)
                                    and s_k <= ki_level
                                ):
                                    obs_hit = True
                                df_k = obs_df_flat[o0 + k]
                                if memory:
                                    unpaid += coupon_amt
                                    if s_k >= cb_level:
                                        path_pv += unpaid * df_k
                                        unpaid = 0.0
                                elif s_k >= cb_level:
                                    path_pv += coupon_amt * df_k
                                if math.isfinite(ac_level) and step_k >= fc_rem and s_k >= ac_level:
                                    path_pv += notional * df_k
                                    alive = False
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
                                if hit:
                                    path_pv += notional * min(s_end / fixing, 1.0) * df_t
                                else:
                                    path_pv += notional * df_t
                            local_acc[ti, si] += path_pv

        chunk_sums[vi, ci, :, :] = local_acc

    out = np.zeros((n_time, n_vol, n_spot), dtype=np.float64)
    inv_n = 1.0 / n_paths
    for vi in range(n_vol):
        for ci in range(n_chunks):
            for ti in range(n_time):
                for si in range(n_spot):
                    out[ti, vi, si] += chunk_sums[vi, ci, ti, si]
        for ti in range(n_time):
            for si in range(n_spot):
                out[ti, vi, si] *= inv_n
    return out


def spot_vol_value_grid_numba(
    spec: NoteSpec,
    model_name: str,
    params_grid: np.ndarray,
    spots: np.ndarray,
    elapsed_steps: np.ndarray,
    missed0_per_time: np.ndarray,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
) -> np.ndarray:
    """Mean discounted note PV on ``(n_time, n_vol, n_spot)`` (Numba reference)."""
    if model_name not in MODEL_IDS:
        raise ValueError(
            f"Unknown model {model_name!r}, expected one of {list(MODEL_IDS)}"
        )
    params_arr = np.ascontiguousarray(params_grid, dtype=np.float64)
    if params_arr.ndim != 2 or params_arr.shape[0] < 1:
        raise ValueError(f"params_grid must be non-empty 2-D, got {params_arr.shape}")
    if params_arr.shape[1] != MODEL_N_PARAMS[model_name]:
        raise ValueError(
            f"{model_name} expects {MODEL_N_PARAMS[model_name]} parameters, "
            f"got {params_arr.shape[1]}"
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
    out: np.ndarray = _spot_vol_value_grid_kernel(
        int(spec.kind_id),
        float(spec.notional),
        np.ascontiguousarray(spec.obs_steps, dtype=np.int64),
        np.ascontiguousarray(spec.obs_df, dtype=np.float64),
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
