"""
Reference Numba kernels for the replication app
===============================================

Path simulation (GBM, Heston, Merton, Bates, Heston-Nandi or NGARCH-Q), note
payoff, static vanilla book and dynamic delta hedge. These kernels are the
reference that the Rust twin must match to 1e-10 relative on common normals,
so every convention below is binding.

Conventions
-----------
- Grid: ``dt = T / n_steps``. Step ``j`` (1-based) moves the path from
  ``t_{j-1}`` to ``t_j`` and consumes the ``k`` normals of columns
  ``k(j-1) .. k(j-1)+k-1``, ``k = MODEL_NORMALS_PER_STEP[model]``.
- Normals ``z``: shape ``(n_paths, k * n_steps)``. Column order within a step:
  GBM ``[asset]``, Heston ``[asset, variance]``, Merton ``[diffusion, jump
  count, jump size]``, Bates ``[asset, variance, jump count, jump size]``,
  Heston-Nandi and NGARCH-Q ``[asset]``. When ``z`` is None each path ``p``
  draws from its own stream seeded with ``_path_seed(seed, p)``, all ``k``
  normals of a step in that same column order (jump normals included when the
  step has no jump).
- Per-path seed (binding, the Rust twin derives its own RNG seed the same way),
  with ``mix`` the splitmix64 finaliser and all arithmetic modulo 2**64::

      mix(x) = x ^= x >> 30; x *= 0xBF58476D1CE4E5B9
               x ^= x >> 27; x *= 0x94D049BB133111EB
               x ^= x >> 31
      path_seed(seed, p) = mix(mix(seed) + (p + 1) * 0x9E3779B97F4A7C15) >> 32

  The result lies in the uint32 range accepted by ``np.random.seed``. Seeds
  ``s`` and ``s + 1`` thus give unrelated streams, not a one-path shift.
  ``seed`` must be non-negative.
- Antithetic mode (``antithetic=True``, internal generator only, ``z`` must be
  None, ``n_paths`` even), binding for the Rust twin too: paths ``2k`` and
  ``2k + 1`` share the stream ``_path_seed(seed, k)`` of pair ``k``, and the
  odd path uses the negated normals (asset and variance alike). Within one
  engine the two draws of a pair are exact negatives.
- GBM: exact log-Euler ``ls += (r - q - sigma^2/2) dt + sigma sqrt(dt) z``.
- Heston ``[v0, kappa, theta, alpha, rho]``: full truncation on log S,
  ``vp = max(v, 0)``, ``ls += (r - q - vp/2) dt + sqrt(vp dt) z1``,
  ``v += kappa (theta - vp) dt + alpha sqrt(vp dt) (rho z1 + sqrt(1-rho^2) z2)``.
- Merton ``[sigma, lam, mu_j, sigma_j]``: GBM with the compensated drift
  ``r - q - lam k``, ``k = exp(mu_j + sigma_j^2/2) - 1``, plus the jumps of the
  step. Their number ``n`` inverts the Poisson(``lam dt``) law at ``Phi(z2)``
  (smallest ``n`` with ``Phi(z2) <= P(N <= n)``, capped at
  ``MERTON_MAX_JUMPS_PER_STEP``), their sum is ``n mu_j + sqrt(n) sigma_j z3``.
- Bates ``[v0, kappa, theta, alpha, rho, lam, mu_j, sigma_j]``: the Heston step
  with the drift ``r - q - lam k``, then the Merton jumps driven by ``z3``
  (count) and ``z4`` (size).
- Heston-Nandi ``[omega, alpha, beta, gamma, h0]`` (``HestonNandiGARCHModel``,
  daily ``h``): ``ls += (r - q) dt - h/2 + sqrt(max(h, 0)) z``, then
  ``h = omega + beta h + alpha (z - gamma sqrt(max(h, 0)))^2``.
- NGARCH-Q ``[omega, alpha, beta, gamma, h0]`` (``NGARCHRiskNeutralModel``,
  Duan 1995, daily ``h``): ``h = max(h, GARCH_CALIBRATION_VARIANCE_FLOOR)``,
  ``ls += (r - q) dt - h/2 + sqrt(h) z``, then
  ``h = omega + alpha h (z - gamma)^2 + beta h``.
  Both GARCH models are daily: ``|T / n_steps - 1/252| <= 1e-9``
  (``n_steps = round(252 T)``) or ``ValueError``.
- ``var_stop``: annualised variance state at ``stop_step``. GBM and Merton
  ``sigma^2`` (diffusion only), Heston and Bates the raw ``v`` of the scheme
  (it may be slightly negative under full truncation, restarting from it
  continues the path exactly), GARCH ``252 h`` where ``h`` is the conditional
  variance of the next daily return.
- ``S_j = s0 * exp(ls_j)``. Performance is ``S / fixing``, ``fixing = s0`` by
  default.
- Payoff, at each observation ``k`` of an alive note (engine order):
  coupon, then autocall (``perf >= autocall`` pays notional at ``obs_df[k]``).
  Knock-in is ``S <= ki_barrier * fixing``, checked at every step when
  ``ki_every_step`` else at observation dates only. An uncalled note redeems at
  ``T`` with ``exp(-r T)``: Phoenix and Reverse Convertible pay
  ``notional * min(S_T/fixing, 1)`` if knocked in else ``notional``, the CPN
  pays ``notional * (protection + participation * min(max(S_T/fixing - 1, 0),
  cap - 1))``.
- Start in mid-life (replay of a live note): the caller builds the spec of the
  remaining life (``T`` the remaining maturity, ``obs_steps`` and ``obs_df`` of
  the remaining dates on the new grid, coupon and barriers unchanged) and
  passes the current spot as ``s0``, the note's initial level as ``fixing``,
  ``ki_hit0=True`` if the knock-in has already occurred, and ``missed0`` the
  coupons already missed and kept in memory (memory Phoenix only, ignored
  otherwise). The model parameters carry the current variance state (``v0``,
  or ``h0`` for the GARCH models). The defaults ``fixing=None``,
  ``ki_hit0=False``, ``missed0=0`` give the note at inception.
- Hedge strikes are absolute (price units). ``hedge_steps`` are grid indices in
  ``[1, n_steps]``. Vanilla payoffs are discounted with ``exp(-r t_step)`` and
  computed on the full path, whether or not the note was called.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit, prange

from backend.accel.note_spec import NoteSpec
from backend.utils.constants.numerical import GARCH_CALIBRATION_VARIANCE_FLOOR
from backend.utils.constants.replication import (
    DECREMENT_NONE,
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    DELTA_HEDGE_MIN_TAU,
    GARCH_KERNEL_DT_ATOL,
    GARCH_KERNEL_STEPS_PER_YEAR,
    MERTON_MAX_JUMPS_PER_STEP,
    MODEL_BATES,
    MODEL_HESTON,
    MODEL_HESTON_NANDI,
    MODEL_IDS,
    MODEL_MERTON,
    MODEL_N_PARAMS,
    MODEL_NGARCH_Q,
    MODEL_NORMALS_PER_STEP,
    NOTE_KIND_CAPITAL_PROTECTED,
    NOTE_KIND_PHOENIX,
    NOTE_KIND_REVERSE_CONVERTIBLE,
    SPLITMIX64_GAMMA,
    SPLITMIX64_MUL1,
    SPLITMIX64_MUL2,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)

_GAMMA = np.uint64(SPLITMIX64_GAMMA)
_MUL1 = np.uint64(SPLITMIX64_MUL1)
_MUL2 = np.uint64(SPLITMIX64_MUL2)


@njit(inline="always")
def _mix64(x: np.uint64) -> np.uint64:
    """splitmix64 finaliser, arithmetic modulo 2**64."""
    x = (x ^ (x >> np.uint64(30))) * _MUL1
    x = (x ^ (x >> np.uint64(27))) * _MUL2
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _path_seed(seed: int, p: int) -> np.int64:
    """Seed of path ``p``: decorrelated across both ``seed`` and ``p``."""
    base = _mix64(np.uint64(seed))
    state = base + (np.uint64(p) + np.uint64(1)) * _GAMMA
    return np.int64(_mix64(state) >> np.uint64(32))


@dataclass(frozen=True)
class NotePaths:
    """Per-path outcome of a note simulation.

    Attributes
    ----------
    pv : np.ndarray
        Discounted note cash flows per path, shape (n_paths,).
    stop_step : np.ndarray
        int64 grid index where the note ends (autocall step or ``n_steps``).
    s_stop : np.ndarray
        Underlying level at ``stop_step``.
    called : np.ndarray
        bool, True when the note was autocalled (maturity date included).
    coupon_pv : np.ndarray
        Discounted coupons per path, the coupon leg inside ``pv``. Call and
        knock-in never depend on the coupon, so ``pv - coupon_pv`` is the note
        without its coupons on the same paths.
    var_stop : np.ndarray
        Annualised variance state at ``stop_step`` (module docstring), the
        starting variance of a revaluation from that date.
    """

    pv: np.ndarray
    stop_step: np.ndarray
    s_stop: np.ndarray
    called: np.ndarray
    coupon_pv: np.ndarray
    var_stop: np.ndarray


@njit(inline="always")
def _poisson_count(u: float, e_lam: float, lam_dt: float) -> int:
    """Smallest ``n`` with ``u <= P(N <= n)``, ``N ~ Poisson(lam_dt)``, capped."""
    n = 0
    pk = e_lam
    cdf = pk
    while u > cdf and n < MERTON_MAX_JUMPS_PER_STEP:
        n += 1
        pk *= lam_dt / n
        cdf += pk
    return n


@njit(inline="always")
def _annual_var(
    v: float, heston: bool, garch: bool, sigma2: float, var_scale: float
) -> float:
    """Annualised variance state: ``v`` (Heston, Bates), ``252 h``, else ``sigma^2``."""
    if heston:
        return v
    if garch:
        return v * var_scale
    return sigma2


@njit(parallel=True, cache=True)
def _simulate_note(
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
    params: np.ndarray,
    s0: float,
    r: float,
    q: float,
    t: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray,
    use_z: bool,
    rec_steps: np.ndarray,
    antithetic: bool,
    fixing: float,
    ki_hit0: bool,
    missed0: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Simulate paths, evaluate the note and record S at ``rec_steps``."""
    dt = t / n_steps
    mu = r - q
    df_t = math.exp(-r * t)
    n_obs = obs_steps.shape[0]
    n_rec = rec_steps.shape[0]
    last_rec = rec_steps[n_rec - 1] if n_rec > 0 else 0
    ki_level = ki_barrier * fixing
    coupon_amt = coupon_per_obs * notional

    # Model flags and normals per step.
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
    # Merton jumps, compensated drift ``mu_eff = mu`` without jumps.
    j0 = 1 if merton else 5
    lam = params[j0] if jumps else 0.0
    mu_j = params[j0 + 1] if jumps else 0.0
    sigma_j = params[j0 + 2] if jumps else 0.0
    kj = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    mu_eff = mu - lam * kj
    lam_dt = lam * dt
    e_lam = math.exp(-lam_dt)
    # GBM constants (engine order of operations).
    sigma = params[0]
    sigma2 = sigma * sigma
    drift = (mu_eff - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt)
    # Heston constants (Bates too).
    v0 = params[4] if garch else params[0]
    kappa = params[1] if heston else 0.0
    theta = params[2] if heston else 0.0
    alpha = params[3] if heston else 0.0
    rho = params[4] if heston else 0.0
    srho = math.sqrt(1.0 - rho * rho)
    # GARCH constants (daily step, ``h`` per period).
    omega = params[0] if garch else 0.0
    g_alpha = params[1] if garch else 0.0
    beta = params[2] if garch else 0.0
    gamma = params[3] if garch else 0.0
    r_step = mu * dt
    var_scale = float(GARCH_KERNEL_STEPS_PER_YEAR)

    pv = np.zeros(n_paths)
    stop_step = np.full(n_paths, n_steps, dtype=np.int64)
    s_stop = np.zeros(n_paths)
    called = np.zeros(n_paths, dtype=np.bool_)
    coupon_pv = np.zeros(n_paths)
    var_stop = np.zeros(n_paths)
    s_rec = np.zeros((n_paths, n_rec))

    for p in prange(n_paths):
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
        s_mkt = s0
        s_idx = s0
        alive = True
        breached = (not ki_at_maturity) and (ki_hit0 or (ki_every_step and s0 <= ki_level))
        unpaid = missed0 * coupon_amt
        path_pv = 0.0
        path_cpn = 0.0
        k = 0
        u = 0
        drag_slope = (q - decrement_rate) * dt
        q_step = q * dt
        pt_drag = decrement_rate * fixing * dt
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
                if v < GARCH_CALIBRATION_VARIANCE_FLOOR:  # noqa: PLR1730  (as garch_q)
                    v = GARCH_CALIBRATION_VARIANCE_FLOOR
                sqrt_h = math.sqrt(v)
                ls += r_step - 0.5 * v + sqrt_h * z1
                d = z1 - gamma
                v = omega + g_alpha * v * d * d + beta * v
            else:
                ls += drift + diffusion * z1
            if jumps:
                # Bates: count z3, size z4. Merton: count z2, size z3.
                zc = z3 if heston else z2
                zs = z4 if heston else z3
                n_jumps = _poisson_count(_ncdf(zc), e_lam, lam_dt)
                if n_jumps > 0:
                    ls += n_jumps * mu_j + math.sqrt(n_jumps) * sigma_j * zs

            at_rec = u < n_rec and rec_steps[u] == j
            need_idx = j == n_steps or (
                alive
                and (
                    (not ki_at_maturity and ki_every_step)
                    or (k < n_obs and obs_steps[k] == j)
                )
            )
            if decrement_mode == DECREMENT_NONE:
                if at_rec or need_idx:
                    s_mkt = s0 * math.exp(ls)
                    s_idx = s_mkt
            elif decrement_mode == DECREMENT_PERCENT:
                if at_rec:
                    s_mkt = s0 * math.exp(ls)
                if need_idx:
                    s_idx = s0 * math.exp(ls + drag_slope * j)
            elif decrement_mode == DECREMENT_POINTS:
                step_tr = math.exp((ls - prev_ls) + q_step)
                s_idx = max(s_idx * step_tr - pt_drag, 0.0)
                if at_rec:
                    s_mkt = s0 * math.exp(ls)

            while u < n_rec and rec_steps[u] == j:
                s_rec[p, u] = s_mkt
                u += 1

            if alive:
                if (not ki_at_maturity) and ki_every_step and s_idx <= ki_level:
                    breached = True
                if k < n_obs and obs_steps[k] == j:
                    if (not ki_at_maturity) and (not ki_every_step) and s_idx <= ki_level:
                        breached = True
                    perf = s_idx / fixing
                    df = obs_df[k]
                    if kind == NOTE_KIND_PHOENIX:
                        if memory:
                            unpaid += coupon_amt
                            if perf >= coupon_barrier:
                                path_pv += unpaid * df
                                path_cpn += unpaid * df
                                unpaid = 0.0
                        elif perf >= coupon_barrier:
                            path_pv += coupon_amt * df
                            path_cpn += coupon_amt * df
                        if math.isfinite(autocall) and j >= first_call_step and perf >= autocall:
                            path_pv += notional * df
                            alive = False
                            called[p] = True
                            stop_step[p] = j
                            s_stop[p] = s_idx
                            var_stop[p] = _annual_var(
                                v, heston, garch, sigma2, var_scale
                            )
                    elif kind == NOTE_KIND_REVERSE_CONVERTIBLE:
                        path_pv += coupon_amt * df
                        path_cpn += coupon_amt * df
                    k += 1
            elif j >= last_rec:
                break

        if alive:
            s_stop[p] = s_idx
            var_stop[p] = _annual_var(v, heston, garch, sigma2, var_scale)
            if kind == NOTE_KIND_CAPITAL_PROTECTED:
                upside = min(max(s_idx / fixing - 1.0, 0.0), cap - 1.0)
                path_pv += protection * notional * df_t
                path_pv += notional * participation * upside * df_t
            elif (s_idx <= ki_level) if ki_at_maturity else breached:
                path_pv += notional * min(s_idx / fixing, 1.0) * df_t
            else:
                path_pv += notional * df_t
        pv[p] = path_pv
        coupon_pv[p] = path_cpn

    return pv, stop_step, s_stop, called, coupon_pv, var_stop, s_rec


def _validate_model_params(name: str, params: np.ndarray) -> None:
    """Validate finite model parameters and domain bounds (parity with Rust domain.rs)."""
    if not np.all(np.isfinite(params)):
        raise ValueError(f"{name} parameters must be finite")
    if name == "gbm":
        if params[0] < 0.0:
            raise ValueError(f"gbm sigma must be >= 0, got {params[0]}")
    elif name == "heston":
        if np.any(params[:4] < 0.0):
            raise ValueError("heston v0, kappa, theta, alpha must be >= 0")
        if abs(float(params[4])) > 1.0:
            raise ValueError(f"heston rho must lie in [-1, 1], got {params[4]}")
    elif name == "merton":
        if params[0] < 0.0 or params[1] < 0.0 or params[3] < 0.0:
            raise ValueError("merton sigma, lam, sigma_j must be >= 0")
    elif name == "bates":
        if (
            np.any(params[:4] < 0.0)
            or params[5] < 0.0
            or params[7] < 0.0
        ):
            raise ValueError(
                "bates v0, kappa, theta, alpha, lam, sigma_j must be >= 0"
            )
        if abs(float(params[4])) > 1.0:
            raise ValueError(f"bates rho must lie in [-1, 1], got {params[4]}")
    elif name in ("heston_nandi", "ngarch_q"):
        if params[0] < 0.0 or params[1] < 0.0 or params[2] < 0.0 or params[4] < 0.0:
            raise ValueError(f"{name} omega, alpha, beta, h0 must be >= 0")


def _run(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray | None,
    rec_steps: np.ndarray,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[NotePaths, np.ndarray]:
    """Validate inputs, dispatch the model and run ``_simulate_note``."""
    name, params = model
    if not (math.isfinite(s0) and s0 > 0.0):
        raise ValueError(f"s0 must be positive and finite, got {s0}")
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"T must be positive and finite, got {T}")
    if not (math.isfinite(r) and math.isfinite(q)):
        raise ValueError("r and q must be finite")
    if n_steps < 1 or n_paths < 0:
        raise ValueError(f"need n_steps >= 1 and n_paths >= 0, got {n_steps}, {n_paths}")
    fix = float(s0) if fixing is None else float(fixing)
    if not (math.isfinite(fix) and fix > 0.0):
        raise ValueError(f"fixing must be positive and finite, got {fixing}")
    if int(missed0) != missed0 or missed0 < 0:
        raise ValueError(f"missed0 must be a non-negative integer, got {missed0}")
    if spec.kind_id not in (
        NOTE_KIND_PHOENIX,
        NOTE_KIND_REVERSE_CONVERTIBLE,
        NOTE_KIND_CAPITAL_PROTECTED,
    ):
        raise ValueError(f"Unknown note kind_id {spec.kind_id}")
    if spec.decrement_mode not in (DECREMENT_NONE, DECREMENT_PERCENT, DECREMENT_POINTS):
        raise ValueError(f"Unknown decrement_mode {spec.decrement_mode}")
    if not math.isfinite(spec.decrement_rate):
        raise ValueError(f"decrement_rate must be finite, got {spec.decrement_rate}")
    if spec.ki_every_step and spec.ki_at_maturity:
        raise ValueError("ki_every_step and ki_at_maturity cannot both be True")
    if spec.obs_steps.size != spec.obs_df.size:
        raise ValueError("NoteSpec obs_steps and obs_df differ in length")
    if spec.obs_steps.size:
        if int(spec.obs_steps[0]) < 1 or int(spec.obs_steps[-1]) > n_steps:
            raise ValueError("NoteSpec observation steps must lie in [1, n_steps]")
        if np.any(np.diff(spec.obs_steps) <= 0):
            raise ValueError("NoteSpec observation steps must be strictly increasing")
    if antithetic and z is not None:
        raise ValueError(
            "antithetic applies to the internal generator only (z must be None)"
        )
    if antithetic and n_paths % 2 == 1:
        raise ValueError(f"antithetic needs an even n_paths, got {n_paths}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if name not in MODEL_IDS:
        raise ValueError(f"Unknown model {name!r}, expected one of {list(MODEL_IDS)}")
    params = np.ascontiguousarray(params, dtype=np.float64)
    if params.shape != (MODEL_N_PARAMS[name],):
        raise ValueError(
            f"{name} expects {MODEL_N_PARAMS[name]} parameters, got {params.shape}"
        )
    _validate_model_params(name, params)
    if MODEL_IDS[name] in (MODEL_HESTON_NANDI, MODEL_NGARCH_Q) and not (
        abs(T / n_steps - 1.0 / GARCH_KERNEL_STEPS_PER_YEAR) <= GARCH_KERNEL_DT_ATOL
    ):
        raise ValueError(
            f"{name} is a daily model: T / n_steps must be 1/"
            f"{GARCH_KERNEL_STEPS_PER_YEAR}, got T={T}, n_steps={n_steps}"
        )
    if z is None:
        z_arr = np.zeros((1, 1))
    else:
        z_arr = np.ascontiguousarray(z, dtype=np.float64)
        expected = (n_paths, MODEL_NORMALS_PER_STEP[name] * n_steps)
        if z_arr.shape != expected:
            raise ValueError(f"z must have shape {expected}, got {z_arr.shape}")
    pv, stop_step, s_stop, called, coupon_pv, var_stop, s_rec = _simulate_note(
        spec.kind_id,
        spec.notional,
        np.ascontiguousarray(spec.obs_steps, dtype=np.int64),
        np.ascontiguousarray(spec.obs_df, dtype=np.float64),
        spec.coupon_per_obs,
        spec.autocall,
        spec.coupon_barrier,
        spec.ki_barrier,
        spec.memory,
        spec.ki_every_step,
        spec.ki_at_maturity,
        int(spec.first_call_step),
        int(spec.decrement_mode),
        float(spec.decrement_rate),
        spec.participation,
        spec.cap,
        spec.protection,
        MODEL_IDS[name],
        params,
        float(s0),
        float(r),
        float(q),
        float(T),
        int(n_steps),
        int(n_paths),
        int(seed),
        z_arr,
        z is not None,
        rec_steps,
        bool(antithetic),
        fix,
        bool(ki_hit0),
        int(missed0),
    )
    paths = NotePaths(
        pv=pv,
        stop_step=stop_step,
        s_stop=s_stop,
        called=called,
        coupon_pv=coupon_pv,
        var_stop=var_stop,
    )
    return paths, s_rec


def price_note_numba(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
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
    missed0: int = 0,
) -> NotePaths:
    """Simulate ``n_paths`` paths and return the per-path note outcome.

    Parameters
    ----------
    spec : NoteSpec
        Flat note description (``note_spec_from_product``).
    model : tuple[str, np.ndarray]
        ``(name, params)`` with ``name`` in ``MODEL_IDS``: ``("gbm", [sigma])``,
        ``("heston", [v0, kappa, theta, alpha, rho])``, ``("merton", [sigma,
        lam, mu_j, sigma_j])``, ``("bates", [v0, kappa, theta, alpha, rho, lam,
        mu_j, sigma_j])``, ``("heston_nandi", [omega, alpha, beta, gamma,
        h0])`` or ``("ngarch_q", [omega, alpha, beta, gamma, h0])``.
    s0, r, q, T : float
        Spot, rate, dividend yield, maturity in years.
    n_steps, n_paths, seed : int
        Grid size, number of paths, base seed >= 0 (path ``p`` uses
        ``_path_seed(seed, p)``).
    z : np.ndarray, optional
        Pre-drawn normals (see module docstring for the shape).
    antithetic : bool
        Antithetic pairs from the internal generator (module docstring).
    fixing : float, optional
        Initial level of the note, the reference of barriers and performance
        (``None`` = ``s0``). With ``ki_hit0`` and ``missed0``, starts a note in
        mid-life (module docstring).
    ki_hit0 : bool
        The knock-in barrier has already been touched.
    missed0 : int
        Coupons already missed and kept in memory (memory Phoenix only).

    Returns
    -------
    NotePaths
    """
    paths, _ = _run(
        spec,
        model,
        s0,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        z,
        np.zeros(0, dtype=np.int64),
        antithetic,
        fixing,
        ki_hit0,
        missed0,
    )
    return paths


def book_payoffs_numba(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    hedge_strikes: np.ndarray,
    hedge_steps: np.ndarray,
    hedge_is_call: np.ndarray,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[NotePaths, np.ndarray]:
    """Note outcome plus discounted vanilla payoffs on the same paths.

    Arguments as in ``price_note_numba``. Hedge strikes stay absolute, so a
    start in mid-life does not rescale them with ``fixing``.

    Returns
    -------
    tuple[NotePaths, np.ndarray]
        The note outcome (identical to ``price_note_numba``) and the
        ``(n_paths, n_hedge)`` matrix of discounted vanilla payoffs, where
        hedge ``h`` pays ``max(±(S_{hedge_steps[h]} - hedge_strikes[h]), 0)``
        discounted with ``exp(-r * hedge_steps[h] * T / n_steps)``.
    """
    strikes = np.asarray(hedge_strikes, dtype=np.float64)
    steps = np.asarray(hedge_steps, dtype=np.int64)
    is_call = np.asarray(hedge_is_call, dtype=bool)
    if not (strikes.shape == steps.shape == is_call.shape) or strikes.ndim != 1:
        raise ValueError(
            "hedge_strikes, hedge_steps and hedge_is_call must be 1-D, same length"
        )
    if steps.size and (steps.min() < 1 or steps.max() > n_steps):
        raise ValueError(f"hedge_steps must lie in [1, {n_steps}]")
    rec_steps, col = np.unique(steps, return_inverse=True)
    paths, s_rec = _run(
        spec,
        model,
        s0,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        z,
        rec_steps.astype(np.int64),
        antithetic,
        fixing,
        ki_hit0,
        missed0,
    )
    s_at = s_rec[:, col]
    intrinsic = np.where(is_call, s_at - strikes, strikes - s_at)
    df = np.exp(-r * steps * (T / n_steps))
    return paths, np.maximum(intrinsic, 0.0) * df


def price_note_issuer_numba(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    funded_obs_df: np.ndarray,
    funded_coupon_per_obs: float,
    funding_spread: float,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[NotePaths, np.ndarray, np.ndarray]:
    """Numba fallback for ``price_note_issuer``.

    Returns ``(risk_free_paths, funded_redemption_pv, funded_coupon_pv)``
    with bit-exact ``risk_free_paths`` matching ``price_note_numba``.
    """
    spread = float(funding_spread)
    cpn = float(funded_coupon_per_obs)
    fdf = np.asarray(funded_obs_df, dtype=np.float64)
    if fdf.ndim != 1 or fdf.shape[0] != spec.obs_steps.shape[0]:
        raise ValueError(
            f"funded_obs_df length {fdf.shape} must match spec.obs_steps {spec.obs_steps.shape}"
        )
    if not math.isfinite(cpn):
        raise ValueError(f"funded_coupon_per_obs must be finite, got {cpn}")
    if not (math.isfinite(spread) and spread >= 0.0):
        raise ValueError(f"funding_spread must be finite and >= 0, got {spread}")

    rf_paths = price_note_numba(
        spec,
        model,
        s0,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        z,
        antithetic,
        fixing,
        ki_hit0,
        missed0,
    )
    funded_spec = replace(spec, obs_df=fdf, coupon_per_obs=cpn)
    funded_paths = price_note_numba(
        funded_spec,
        model,
        s0,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        z,
        antithetic,
        fixing,
        ki_hit0,
        missed0,
    )
    redemption = funded_paths.pv - funded_paths.coupon_pv
    if spread != 0.0:
        redemption = np.where(
            funded_paths.called, redemption, redemption * math.exp(-spread * T)
        )
    return rf_paths, redemption, funded_paths.coupon_pv


@njit(inline="always")
def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit(parallel=True, cache=True)
def _delta_hedge(
    z: np.ndarray,
    t: float,
    r: float,
    v: float,
    k: float,
    reb: int,
    tc: float,
    prem: float,
) -> np.ndarray:
    n, steps = z.shape
    dt = t / steps
    out = np.empty(n)
    for p in prange(n):
        s = 1.0
        h = _ncdf((math.log(s / k) + (r + 0.5 * v * v) * t) / (v * math.sqrt(t)))
        cash = prem - h * s - tc * abs(h) * s
        for j in range(steps):
            s *= math.exp((r - 0.5 * v * v) * dt + v * math.sqrt(dt) * z[p, j])
            cash *= math.exp(r * dt)
            tau = t - (j + 1) * dt
            if (j + 1) % reb == 0 and tau > DELTA_HEDGE_MIN_TAU:
                nh = _ncdf(
                    (math.log(s / k) + (r + 0.5 * v * v) * tau) / (v * math.sqrt(tau))
                )
                cash -= (nh - h) * s + tc * abs(nh - h) * s
                h = nh
        out[p] = cash + h * s - max(s - k, 0.0)
    return out


def delta_hedge_numba(
    z: np.ndarray,
    T: float,
    r: float,
    sigma: float,
    K: float,
    reb: int,
    tc: float,
    premium: float,
) -> np.ndarray:
    """Terminal P&L of a short call delta-hedged under Black-Scholes.

    The underlying starts at 1 and follows exact GBM with drift ``r`` driven by
    ``z`` of shape ``(n_paths, n_steps)``. The seller receives ``premium``,
    rebalances to the Black-Scholes delta every ``reb`` steps (none at expiry),
    pays ``tc * |trade| * S`` per trade, accrues cash at ``r`` and delivers
    ``max(S_T - K, 0)``.

    Returns
    -------
    np.ndarray
        Terminal hedging P&L per path, shape (n_paths,).
    """
    if reb < 1:
        raise ValueError(f"reb must be >= 1, got {reb}")
    if not (
        math.isfinite(T)
        and T > 0.0
        and math.isfinite(sigma)
        and sigma > 0.0
        and math.isfinite(K)
        and K > 0.0
        and math.isfinite(r)
        and math.isfinite(tc)
        and math.isfinite(premium)
    ):
        raise ValueError(
            "T, sigma and K must be positive and finite; r, tc and premium must be finite"
        )
    z_arr = np.ascontiguousarray(z, dtype=np.float64)
    if z_arr.ndim != 2 or z_arr.shape[1] < 1:
        raise ValueError("z must be 2-D with at least 1 time step")
    pnl: np.ndarray = _delta_hedge(
        z_arr,
        float(T),
        float(r),
        float(sigma),
        float(K),
        int(reb),
        float(tc),
        float(premium),
    )
    return pnl
