"""
Heston side of the sensitivities service
========================================

Chain rule through the calibration
----------------------------------
``pipeline_greeks`` differentiates ``market IVs -> calibrated theta* -> note``
in one reverse pass, but it re-runs the Levenberg-Marquardt calibration on
every call (about 5 s warm on 2 threads). The calibration does not depend on
the note, so the service splits the same derivative by the chain rule:

- ``calibration_jacobian(market)``: ``dtheta*/d(ivs, S, r, q)``, the
  implicit-function Jacobian of the **same** calibration
  (``full_pipeline`` with a pricer that returns ``theta*``, ``jax.jacrev``),
  memoised per market. This is where AAD pays: 180 quotes, 5 reverse passes.
- ``note_partials``: the note value and its partials at fixed ``theta`` on
  the normals ``make_heston_exotic_pricer`` draws (``heston_normals``, the same
  ``simulate_heston`` draws split into blocks for the standard errors), with
  ``heston_payoff_fn``:
  ``dV/dS``, ``dV/dr``, ``dV/dq`` by AAD, ``dV/dtheta`` by central differences
  on those same normals (see below).
- ``assemble_first_order``: bucket vega ``J_ivs^T dV/dtheta``, total delta
  ``dV/dS + dV/dtheta . dtheta*/dS`` and total rho likewise. A test checks this
  assembly against ``pipeline_greeks`` fed with the same pricer gradient.

Why ``dV/dtheta`` is not pathwise
---------------------------------
The pricer simulates full-truncation Euler, ``V += kappa (theta - V+) dt +
alpha sqrt(V+) dW``. Its pathwise derivative carries ``alpha dW / (2 sqrt(V+))``
at every step, which explodes when the variance touches its floor, and the
synthetic truth violates the Feller condition (2 kappa theta = 0.15 <
alpha^2 = 0.36), so it does often. On the 5-year CPN the AAD ``dV/dtheta``
changes sign between seeds and does not settle at 100 000 paths, while central
differences on common normals sit near the COS reference. Spot, rate and
dividend enter the log-spot drift and the level only, their pathwise
derivatives are well behaved and stay AAD. ``pipeline_greeks`` has the same
defect for any caller of ``make_heston_exotic_pricer``.

Rho and the discount factors
----------------------------
``heston_payoff_fn`` bakes ``exp(-r t_k)`` into the payoff and the pricer
discounts with ``exp(-r T)``, so the pricer's ``dV/dr`` treats every cash flow
as paid at ``T``. The PV is linear in the discount factors, so a forward run of
the same paths with ``t_k exp(-r t_k)`` gives ``D = E[sum t_k PV_k]`` and the
fixed-parameter rho is ``dP/dr + T V - D``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from backend.engines.aad import enable_jax_x64

enable_jax_x64()

import jax
import jax.numpy as jnp

from backend.accel import heston_sens_dual
from backend.accel.note_spec import NoteSpec, note_spec_from_product
from backend.engines.aad.calibration.cos_pricer import cos_price_call
from backend.engines.aad.calibration.pipeline import full_pipeline
from backend.engines.aad.heston_simulator import simulate_heston_from_normals
from backend.engines.aad.note_payoffs import (
    apply_decrement_paths_jax,
    heston_payoff_fn,
    note_payoff_masked,
)
from backend.market.synthetic import SyntheticMarket
from backend.models.heston import HestonModel
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    HESTON_CALIB_COS_N,
    HESTON_CALIB_FELLER_WEIGHT,
    SENS_HESTON_PARAM_BUMPS_REL,
    SENS_MAX_OBS,
    SENS_MAX_STEPS,
    SENS_SE_BLOCKS,
    SENS_SPOT_BUMP_REL,
    SYNTH_MARKET_DIGEST,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.services._calibration import synthetic_market_digest
from streamlit_app.replication.services._jacobian_data import load_jacobian
from streamlit_app.replication.services._sens_common import (
    barrier_vol_for_bgk,
    bgk_adjust_spec,
    bind_numbers,
    block_se,
    n_steps_for,
    numerical_rank,
    spec_numbers,
)
from streamlit_app.replication.services.pricing import calibrate_models
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "CalibrationJacobian",
    "HestonGreeks",
    "NotePartials",
    "assemble_first_order",
    "bucket_rank",
    "calibration_jacobian",
    "compute_calibration_jacobian",
    "heston_greeks",
    "heston_normals",
    "n_steps_for",
    "note_partials",
    "shipped_jacobian",
    "vanilla_bucket_vega",
]

_CALIBRATOR_CONFIG = {
    "n_cos_terms": HESTON_CALIB_COS_N,
    "feller_penalty_weight": HESTON_CALIB_FELLER_WEIGHT,
}


@dataclass(frozen=True)
class CalibrationJacobian:
    """``theta* = (v0, kappa, theta, alpha, rho)`` and its implicit derivatives.

    ``d_ivs`` has shape ``(5, n_quotes)`` in the row-major quote order of
    ``SyntheticMarket.quotes``. ``d_spot``, ``d_rate``, ``d_div`` have shape ``(5,)``.
    """

    theta_star: np.ndarray
    d_ivs: np.ndarray
    d_spot: np.ndarray
    d_rate: np.ndarray
    d_div: np.ndarray


@lru_cache(maxsize=1)
def shipped_jacobian() -> CalibrationJacobian | None:
    """The Jacobian shipped for the default synthetic market (R35), or None."""
    arrays = load_jacobian(SYNTH_MARKET_DIGEST)
    return None if arrays is None else CalibrationJacobian(**arrays)


@lru_cache(maxsize=8)
def calibration_jacobian(market: SyntheticMarket) -> CalibrationJacobian:
    """Implicit-diff Jacobian of the Heston calibration, memoised per market.

    The default synthetic market loads the shipped one (``shipped_jacobian``,
    ruling R35), any other market computes it.
    """
    if synthetic_market_digest(market) == SYNTH_MARKET_DIGEST:
        shipped = shipped_jacobian()
        if shipped is not None:
            return shipped
    return compute_calibration_jacobian(market)


def compute_calibration_jacobian(market: SyntheticMarket) -> CalibrationJacobian:
    """``full_pipeline`` with a pricer returning ``theta*``, through ``jax.jacrev``."""
    h = calibrate_models(market, float(market.maturities[0]))["Heston"]
    assert isinstance(h, HestonModel)
    strikes, maturities, ivs, is_call = market.quotes()
    rs = _rust_kernels()
    if rs is not None:
        theta0_np = _f64([h.v0, h.kappa, h.theta, h.alpha, h.rho])
        point_r, d_ivs_r, d_s_r, d_r_r, d_q_r = rs.cos_heston_calibration_jacobian(
            theta0_np,
            _f64(strikes),
            _f64(maturities),
            _f64(ivs),
            np.asarray(is_call, dtype=bool),
            float(market.spot),
            float(market.rate),
            float(market.dividend_yield),
            HESTON_CALIB_COS_N,
            HESTON_CALIB_FELLER_WEIGHT,
        )
        point = np.asarray(point_r, dtype=np.float64)
        d_ivs = np.asarray(d_ivs_r, dtype=np.float64)
        d_s = np.asarray(d_s_r, dtype=np.float64)
        d_r = np.asarray(d_r_r, dtype=np.float64)
        d_q = np.asarray(d_q_r, dtype=np.float64)
        logger.info("Heston calibration Jacobian: rank %d", numerical_rank(d_ivs))
        return CalibrationJacobian(point, d_ivs, d_s, d_r, d_q)
    theta0 = jnp.array([h.v0, h.kappa, h.theta, h.alpha, h.rho])
    strikes_j, mats_j, calls_j = (
        jnp.asarray(strikes),
        jnp.asarray(maturities),
        jnp.asarray(is_call),
    )

    def theta_star(ivs_, s, r, q):
        return full_pipeline(
            ivs_,
            strikes_j,
            mats_j,
            calls_j,
            s,
            r,
            q,
            lambda th, *_: th,
            calibrator_config=_CALIBRATOR_CONFIG,
            theta_init=theta0,
        )

    args = (jnp.asarray(ivs), market.spot, market.rate, market.dividend_yield)
    # The pipeline re-runs LM from the cached fit, the Jacobian is taken at
    # its output: use that same point for the note.
    point = np.asarray(theta_star(*args), dtype=np.float64)
    jac = jax.jacrev(theta_star, argnums=(0, 1, 2, 3))(*args)
    d_ivs, d_s, d_r, d_q = (np.asarray(j, dtype=np.float64) for j in jac)
    logger.info("Heston calibration Jacobian: rank %d", numerical_rank(d_ivs))
    return CalibrationJacobian(point, d_ivs, d_s, d_r, d_q)


def bucket_rank(jac: CalibrationJacobian) -> int:
    """Numerical rank of ``dtheta*/d ivs`` (at most 5)."""
    return numerical_rank(jac.d_ivs)


def assemble_first_order(
    jac: CalibrationJacobian, g_theta: np.ndarray, g_spot: float, g_rate: float
) -> tuple[np.ndarray, float, float]:
    """Bucket vega (flat, quote order), total delta and total rho."""
    g = np.asarray(g_theta, dtype=np.float64)
    bucket = jac.d_ivs.T @ g
    delta = float(g_spot) + float(g @ jac.d_spot)
    rho = float(g_rate) + float(g @ jac.d_rate)
    return bucket, delta, rho


@dataclass(frozen=True)
class NotePartials:
    """Value and partials of the note at fixed Heston parameters, per block.

    Every field has one row per path block (``SENS_SE_BLOCKS``), the estimate is
    the mean over blocks. ``g_spot``, ``rho_fixed`` (every cash flow
    rediscounted), ``g_div``: AAD. ``g_theta`` (shape ``(B, 5)``), ``v_vv =
    d2V/dv0^2``, ``v_sv = d2V/dS dv0``: central differences on the same normals,
    bumps ``param_bumps``.
    """

    value: np.ndarray
    g_spot: np.ndarray
    rho_fixed: np.ndarray
    g_div: np.ndarray
    g_theta: np.ndarray
    v_vv: np.ndarray
    v_sv: np.ndarray


def heston_normals(
    n_paths: int, n_steps: int, seed: int
) -> tuple[jax.Array, jax.Array]:
    """The normals ``make_heston_exotic_pricer(seed)`` draws, split into blocks.

    ``simulate_heston`` splits ``PRNGKey(seed)`` into an asset and a variance key
    and draws ``(n_paths, n_steps)`` from each. The same draws, reshaped to
    ``(SENS_SE_BLOCKS, n_paths / SENS_SE_BLOCKS, n_steps)``, so the mean over the
    blocks is exactly that pricer's estimate.
    """
    key_s, key_v = jax.random.split(jax.random.PRNGKey(seed))
    shape = (n_paths, n_steps)
    blocks = (SENS_SE_BLOCKS, n_paths // SENS_SE_BLOCKS, n_steps)
    z1 = jax.random.normal(key_s, shape=shape).reshape(blocks)
    z2 = jax.random.normal(key_v, shape=shape).reshape(blocks)
    return z1, z2


def _padded_normals(
    n_paths: int, n_steps: int, seed: int
) -> tuple[jax.Array, jax.Array]:
    """``heston_normals`` padded with zero columns to ``SENS_MAX_STEPS`` (R34).

    The first ``n_steps`` columns are exactly ``heston_normals``: the note never
    reads the padded steps.
    """
    pad = ((0, 0), (0, 0), (0, SENS_MAX_STEPS - n_steps))
    z1, z2 = heston_normals(n_paths, n_steps, seed)
    return jnp.pad(z1, pad), jnp.pad(z2, pad)


@dataclass(frozen=True)
class _KindKey:
    """``(kind_id, memory, ki_every_step, ki_at_maturity, decrement_mode)``,
    the note structure of the fixed grid.

    ``template`` (any note with that structure) rides along uncompared.
    """

    kind: tuple[int, bool, bool, bool, int]
    template: NoteSpec = dataclasses.field(compare=False, hash=False)

    @classmethod
    def of(cls, spec: NoteSpec) -> _KindKey:
        kind = (
            int(spec.kind_id),
            bool(spec.memory),
            bool(spec.ki_every_step),
            bool(spec.ki_at_maturity),
            int(spec.decrement_mode),
        )
        return cls(kind, spec)


@lru_cache(maxsize=16)
def _evaluators(
    key: _KindKey,
    rate: float,
    fixing: float,
    eps: float,
) -> tuple[Callable, Callable, Callable]:
    """``(evaluate, values)`` compiled once per note kind and flags, over the blocks.

    ``key`` holds ``(kind_id, memory, ki_every_step)`` and a template note.
    Ruling R34: the grid has ``SENS_MAX_STEPS`` steps
    and ``SENS_MAX_OBS`` observation slots whatever the note, and ``grid``
    (``_grid``) carries the note's own step count, maturity and masked
    observation indices as traced arrays, so neither a new maturity nor a new
    frequency compiles again.

    ``evaluate(nums, grid, theta, s, r, q, z1, z2) -> (V, D, (dV/dS, dV/dr,
    dV/dq))`` per block, ``values(nums, grid, thetas, spots, r, q, z1, z2) -> V``
    of shape ``(n_points, B)`` (``lax.map`` over the points, one dispatch).
    ``nums`` are the note's numbers (``spec_numbers``, ``obs_df`` padded).
    """
    template = key.template

    def _sim_and_value(nums, grid, theta, s, r, q, z1, z2):
        T, last = grid["T"], grid["last"]
        spec = bind_numbers(template, nums)
        df_t = jnp.exp(-rate * T)
        # dt = T / last on every one of the SENS_MAX_STEPS steps.
        paths, _ = simulate_heston_from_normals(
            z1,
            z2,
            s,
            theta[0],
            r,
            q,
            theta[1],
            theta[2],
            theta[3],
            theta[4],
            T * SENS_MAX_STEPS / last,
            SENS_MAX_STEPS,
        )
        paths = apply_decrement_paths_jax(
            paths, fixing, template.decrement_mode, spec.decrement_rate, q, T / last
        )
        obs = (grid["obs_index"], grid["obs_mask"], grid["last_index"])
        # As heston_payoff_fn: the PV compounded back to T, discounted by r.
        payoff = (
            note_payoff_masked(spec, paths, *obs, eps, df_maturity=df_t, fixing=fixing)
            / df_t
        )
        value = jnp.exp(-r * T) * jnp.mean(payoff)
        return value, spec, paths, obs, df_t, T

    def block(nums, grid, theta, s, r, q, z1, z2):
        """Pricer of ``make_heston_exotic_pricer`` on one block, and ``D``."""
        value, spec, paths, obs, df_t, T = _sim_and_value(
            nums, grid, theta, s, r, q, z1, z2
        )
        spec_d = dataclasses.replace(spec, obs_df=spec.obs_df * grid["obs_t"])
        pv_t = note_payoff_masked(
            spec_d, paths, *obs, eps, df_maturity=df_t * T, fixing=fixing
        )
        return value, jnp.mean(pv_t)

    def value_only(nums, grid, theta, s, r, q, z1, z2):
        return _sim_and_value(nums, grid, theta, s, r, q, z1, z2)[0]

    grad_with_aux = jax.value_and_grad(block, argnums=(3, 4, 5), has_aux=True)
    grad_spot = jax.grad(value_only, argnums=3)
    blocks = (None, None, None, None, None, None, 0, 0)

    @jax.jit
    def evaluate(nums, grid, theta, s, r, q, z1, z2):
        (v, d), g = jax.vmap(grad_with_aux, in_axes=blocks)(
            nums, grid, theta, s, r, q, z1, z2
        )
        return v, d, g

    @jax.jit
    def spot_delta(nums, grid, theta, s, r, q, z1, z2):
        return jax.vmap(grad_spot, in_axes=blocks)(nums, grid, theta, s, r, q, z1, z2)

    @jax.jit
    def values(nums, grid, thetas, spots, r, q, z1, z2):
        def one(x):
            return jax.vmap(value_only, in_axes=blocks)(
                nums, grid, x[0], x[1], r, q, z1, z2
            )

        return jax.lax.map(one, (thetas, spots))

    return evaluate, values, spot_delta


def _grid(spec: NoteSpec, T: float) -> dict[str, jax.Array]:
    """The note's own grid as traced arrays, observations padded and masked."""
    n_steps = int(spec.obs_steps[-1])
    k = int(spec.obs_steps.size)
    if n_steps > SENS_MAX_STEPS or k > SENS_MAX_OBS:
        raise ValueError(
            f"note grid ({n_steps} steps, {k} observations) exceeds the fixed "
            f"Greeks grid ({SENS_MAX_STEPS}, {SENS_MAX_OBS})"
        )
    index = np.full(SENS_MAX_OBS, n_steps, dtype=np.int64)
    index[:k] = spec.obs_steps
    mask = np.zeros(SENS_MAX_OBS)
    mask[:k] = 1.0
    return {
        "T": jnp.asarray(float(T)),
        "last": jnp.asarray(float(n_steps)),
        "last_index": jnp.asarray(n_steps),
        "obs_index": jnp.asarray(index),
        "obs_mask": jnp.asarray(mask),
        "obs_t": jnp.asarray(index * (float(T) / n_steps) * mask),
    }


def _numbers(spec: NoteSpec) -> dict[str, jax.Array]:
    """``spec_numbers`` with ``obs_df`` padded with zeros to ``SENS_MAX_OBS``."""
    nums = spec_numbers(spec)
    nums["obs_df"] = jnp.pad(nums["obs_df"], (0, SENS_MAX_OBS - spec.obs_df.size))
    return nums


def param_bumps(theta: np.ndarray, bumps_rel: Sequence[float]) -> np.ndarray:
    """Absolute bumps ``bumps_rel * |theta|``, positive params and rho kept in-domain."""
    rel = np.asarray(bumps_rel, dtype=np.float64)
    h = rel * np.abs(theta)
    for i in range(4):
        if theta[i] > 0.0:
            h[i] = min(h[i], 0.99 * abs(theta[i]))
    if theta[4] == 0.0:
        h[4] = rel[4]
    h[4] = min(h[4], 0.5 * (1.0 - abs(theta[4])))
    return np.asarray(h, dtype=np.float64)


def _fd_points(
    theta: np.ndarray, spot: float, h_s: float, bumps: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Base, +-bump of each parameter, then (S +- h_s, v0 +- h_v) crosses."""
    thetas, spots = [theta], [spot]
    for i, h in enumerate(bumps):
        for sign in (1.0, -1.0):
            th = theta.copy()
            th[i] += sign * h
            thetas.append(th)
            spots.append(spot)
    for ds in (h_s, -h_s):
        for dv in (bumps[0], -bumps[0]):
            th = theta.copy()
            th[0] += dv
            thetas.append(th)
            spots.append(spot + ds)
    return np.array(thetas), np.array(spots)


def _compiled_for(
    spec: NoteSpec, T: float, market: SyntheticMarket, eps: float
) -> tuple[Callable, Callable, Callable, tuple[dict, dict]]:
    """Compiled evaluators for ``spec`` and their first two arguments.

    Returns ``(evaluate, values, spot_delta, (nums, grid))``.
    """
    heston_payoff_fn(spec, market.rate, T, eps)  # raises on a rate / maturity mismatch
    evaluate, values, spot_delta = _evaluators(
        _KindKey.of(spec), float(market.rate), float(market.spot), float(eps)
    )
    return evaluate, values, spot_delta, (_numbers(spec), _grid(spec, T))


def note_partials(
    spec: NoteSpec,
    T: float,
    market: SyntheticMarket,
    theta: jax.Array,
    spot: float,
    eps: float,
    n_paths: int,
    seed: int,
    bumps_rel: Sequence[float] = SENS_HESTON_PARAM_BUMPS_REL,
    *,
    normals: tuple[jax.Array, jax.Array] | None = None,
) -> NotePartials:
    """Per-block partials of the note at ``(theta, spot)`` (market rate, dividend)."""
    n_steps = int(spec.obs_steps[-1])
    usable = n_paths - n_paths % SENS_SE_BLOCKS
    if normals is None and usable < 2 * SENS_SE_BLOCKS:
        raise ValueError(f"n_paths must be >= {2 * SENS_SE_BLOCKS}, got {n_paths}")
    if normals is not None:
        z1_in = np.ascontiguousarray(
            np.asarray(normals[0], dtype=np.float64)[..., :n_steps]
        )
        z2_in = np.ascontiguousarray(
            np.asarray(normals[1], dtype=np.float64)[..., :n_steps]
        )
        n_eff = (
            int(z1_in.shape[0] * z1_in.shape[1])
            if z1_in.ndim == 3
            else int(z1_in.shape[0])
        )
        dual = heston_sens_dual(
            spec,
            np.asarray(theta, dtype=np.float64),
            float(spot),
            float(market.rate),
            float(market.dividend_yield),
            float(T),
            n_steps,
            n_eff,
            int(seed),
            float(eps),
            float(market.spot),
            np.asarray(bumps_rel, dtype=np.float64),
            SENS_SPOT_BUMP_REL,
            n_blocks=SENS_SE_BLOCKS,
            compute_gamma=False,
            z1=z1_in,
            z2=z2_in,
        )
        if dual is not None:
            v_r, g_s_r, rho_f_r, g_q_r, g_theta_r, v_vv_r, v_sv_r, _, _ = dual
            return NotePartials(
                value=v_r,
                g_spot=g_s_r,
                rho_fixed=rho_f_r,
                g_div=g_q_r,
                g_theta=g_theta_r,
                v_vv=v_vv_r,
                v_sv=v_sv_r,
            )
    else:
        z1_j, z2_j = heston_normals(usable, n_steps, seed)
        dual = heston_sens_dual(
            spec,
            np.asarray(theta, dtype=np.float64),
            float(spot),
            float(market.rate),
            float(market.dividend_yield),
            float(T),
            n_steps,
            usable,
            int(seed),
            float(eps),
            float(market.spot),
            np.asarray(bumps_rel, dtype=np.float64),
            SENS_SPOT_BUMP_REL,
            n_blocks=SENS_SE_BLOCKS,
            compute_gamma=False,
            z1=np.ascontiguousarray(np.asarray(z1_j, dtype=np.float64)),
            z2=np.ascontiguousarray(np.asarray(z2_j, dtype=np.float64)),
        )
        if dual is not None:
            v_r, g_s_r, rho_f_r, g_q_r, g_theta_r, v_vv_r, v_sv_r, _, _ = dual
            return NotePartials(
                value=v_r,
                g_spot=g_s_r,
                rho_fixed=rho_f_r,
                g_div=g_q_r,
                g_theta=g_theta_r,
                v_vv=v_vv_r,
                v_sv=v_sv_r,
            )

    evaluate, values, _, args = _compiled_for(spec, T, market, eps)
    z1, z2 = (
        normals
        if normals is not None
        else _padded_normals(usable, int(spec.obs_steps[-1]), seed)
    )
    r, q = market.rate, market.dividend_yield
    v, d, (g_s, g_r, g_q) = evaluate(*args, theta, spot, r, q, z1, z2)
    v, d = np.asarray(v), np.asarray(d)
    th = np.asarray(theta, dtype=np.float64)
    h = param_bumps(th, bumps_rel)
    h_s = SENS_SPOT_BUMP_REL * spot
    thetas, spots = _fd_points(th, spot, h_s, h)
    # Reuse ``v`` as base instead of re-simulating (thetas[0], spots[0]).
    bumped = np.asarray(
        values(*args, jnp.asarray(thetas[1:]), jnp.asarray(spots[1:]), r, q, z1, z2)
    )
    base, pm = v, bumped[:10].reshape(5, 2, -1)
    g_theta = ((pm[:, 0] - pm[:, 1]) / (2.0 * h)[:, None]).T
    v_vv = (pm[0, 0] - 2.0 * base + pm[0, 1]) / h[0] ** 2
    pp, pmn, mp, mm = bumped[10:14]
    v_sv = (pp - pmn - mp + mm) / (4.0 * h_s * h[0])
    return NotePartials(
        value=v,
        g_spot=np.asarray(g_s),
        rho_fixed=np.asarray(g_r) + T * v - d,
        g_div=np.asarray(g_q),
        g_theta=g_theta,
        v_vv=v_vv,
        v_sv=v_sv,
    )


@dataclass(frozen=True)
class HestonGreeks:
    """Greeks, bucket vega ``(n_T, n_K)``, their SEs and ``bucket_rank``."""

    greeks: dict[str, float]
    greeks_se: dict[str, float]
    bucket: np.ndarray
    bucket_se: np.ndarray
    rank: int


def heston_greeks(
    ts: TermSheet, market: SyntheticMarket, eps: float, n_paths: int, seed: int
) -> HestonGreeks:
    """Greeks, bucket vega and their batch-means standard errors under Heston.

    Delta, rho and the bucket vega include the recalibration (the
    ``pipeline_greeks`` derivative, IVs held fixed). Gamma is at fixed
    calibrated parameters, the central difference of the AAD delta. Theta
    solves the Heston PDE at fixed parameters, ``Theta = rV - (r-q) S V_S -
    v S^2 V_SS / 2 - kappa (theta - v) V_v - alpha^2 v V_vv / 2 -
    rho alpha v S V_Sv``. Every scalar is computed block by block, its SE is
    the batch-means SE. The bucket SE propagates the 5 x 5 covariance
    ``Sigma`` of the block estimates of ``dV/dtheta`` through the Jacobian,
    ``Var(bucket_i) = J_i Sigma J_i^T``.
    """
    usable = n_paths - n_paths % SENS_SE_BLOCKS
    if usable < 2 * SENS_SE_BLOCKS:
        raise ValueError(f"n_paths must be >= {2 * SENS_SE_BLOCKS}, got {n_paths}")
    jac = calibration_jacobian(market)
    T = float(ts.maturity)
    n_steps = n_steps_for(T)
    sigma_bgk = barrier_vol_for_bgk(
        market,
        float(ts.ki_barrier),
        T,
        fallback_sigma=math.sqrt(
            0.5 * (float(jac.theta_star[0]) + float(jac.theta_star[2]))
        ),
    )
    spec = bgk_adjust_spec(
        note_spec_from_product(ts.build_note(), n_steps, market.rate),
        T,
        n_steps,
        sigma_bgk,
    )
    s, r, q = market.spot, market.rate, market.dividend_yield
    h_s = SENS_SPOT_BUMP_REL * s
    dual = heston_sens_dual(
        spec,
        np.asarray(jac.theta_star, dtype=np.float64),
        float(s),
        float(r),
        float(q),
        T,
        n_steps,
        usable,
        int(seed),
        float(eps),
        float(s),
        np.asarray(SENS_HESTON_PARAM_BUMPS_REL, dtype=np.float64),
        SENS_SPOT_BUMP_REL,
        n_blocks=SENS_SE_BLOCKS,
        compute_gamma=True,
    )
    if dual is not None:
        v_r, g_s_r, rho_f_r, g_q_r, g, v_vv_r, v_sv_r, g_up, g_dn = dual
        p = NotePartials(
            value=v_r,
            g_spot=g_s_r,
            rho_fixed=rho_f_r,
            g_div=g_q_r,
            g_theta=g,
            v_vv=v_vv_r,
            v_sv=v_sv_r,
        )
    else:
        theta = jnp.asarray(jac.theta_star)
        z1, z2 = _padded_normals(usable, n_steps, seed)
        p = note_partials(
            spec, T, market, theta, s, eps, usable, seed, normals=(z1, z2)
        )
        _, _, spot_delta, args = _compiled_for(spec, T, market, eps)
        g_up = np.asarray(spot_delta(*args, theta, s + h_s, r, q, z1, z2))
        g_dn = np.asarray(spot_delta(*args, theta, s - h_s, r, q, z1, z2))
        g = p.g_theta
    gamma = (g_up - g_dn) / (2.0 * h_s)
    v0, kappa, theta_lr, alpha, corr = (float(x) for x in jac.theta_star)
    # Feynman-Kac PDE drift of the note's underlying index at (s, fixing=s):
    # - none: (r - q) * s; - percent AR d: (r - d) * s; - points AR D: r * s - D.
    if spec.decrement_mode == DECREMENT_PERCENT:
        drift_s = (r - spec.decrement_rate) * s
    elif spec.decrement_mode == DECREMENT_POINTS:
        drift_s = r * s - spec.decrement_rate * s
    else:
        drift_s = (r - q) * s
    blocks = {
        "delta": p.g_spot + g @ jac.d_spot,
        "gamma": gamma,
        "vega": g @ jac.d_ivs.sum(axis=1),
        "rho": p.rho_fixed + g @ jac.d_rate,
        "theta": (
            r * p.value
            - drift_s * p.g_spot
            - 0.5 * v0 * s**2 * gamma
            - kappa * (theta_lr - v0) * g[:, 0]
            - 0.5 * alpha**2 * v0 * p.v_vv
            - corr * alpha * v0 * s * p.v_sv
        ),
    }
    bucket, _, _ = assemble_first_order(jac, g.mean(axis=0), 0.0, 0.0)
    sigma = np.cov(g, rowvar=False) / g.shape[0]  # covariance of the mean
    var = np.einsum("ki,kl,li->i", jac.d_ivs, sigma, jac.d_ivs)
    return HestonGreeks(
        greeks={k: float(x.mean()) for k, x in blocks.items()},
        greeks_se={k: float(block_se(x)) for k, x in blocks.items()},
        bucket=bucket.reshape(market.ivs.shape),
        bucket_se=np.sqrt(np.maximum(var, 0.0)).reshape(market.ivs.shape),
        rank=bucket_rank(jac),
    )


def vanilla_bucket_vega(
    market: SyntheticMarket,
    strikes: Sequence[float],
    maturities: Sequence[float],
    is_call: Sequence[bool],
) -> np.ndarray:
    """``d price / d market_ivs`` of COS vanillas through the same calibration.

    Shape ``(n_instruments, n_quotes)``: ``(d price / d theta) . J_ivs``, with
    ``d price / d theta`` by forward mode (5 directions). The result depends on
    the market and the instruments only, never on the note, so it is memoised.
    """
    out = _vanilla_bucket_vega(
        market,
        tuple(float(k) for k in strikes),
        tuple(float(t) for t in maturities),
        tuple(bool(c) for c in is_call),
    )
    return out.copy()


@lru_cache(maxsize=32)
def _vanilla_bucket_vega(
    market: SyntheticMarket,
    strikes: tuple[float, ...],
    maturities: tuple[float, ...],
    is_call: tuple[bool, ...],
) -> np.ndarray:
    """Body of ``vanilla_bucket_vega``, one COS call per maturity.

    The strikes of a maturity are priced together, padded to the strike count
    of the market grid, so every group has one shape and ``cos_price_call``
    compiles once.
    """
    jac = calibration_jacobian(market)
    if not strikes:
        return np.zeros((0, market.ivs.size))
    s, r, q = market.spot, market.rate, market.dividend_yield
    rs = _rust_kernels()
    if rs is not None:
        _, d_price = rs.cos_price_and_jac_quotes(
            0,
            _f64(jac.theta_star),
            np.array([float(s)], dtype=np.float64),
            _f64(strikes),
            _f64(maturities),
            np.asarray(is_call, dtype=bool),
            float(r),
            float(q),
            HESTON_CALIB_COS_N,
            252,
            True,
            True,
            False,
        )
        out = np.asarray(
            np.asarray(d_price, dtype=np.float64) @ jac.d_ivs, dtype=np.float64
        )
        out.setflags(write=False)
        return out
    groups: dict[float, list[int]] = {}
    for i, t in enumerate(maturities):
        groups.setdefault(t, []).append(i)
    if not groups:
        return np.zeros((0, market.ivs.size))
    order = np.concatenate([np.asarray(ix, dtype=np.int64) for ix in groups.values()])
    inverse = np.argsort(order)

    def prices(theta):
        parts = []
        for t, ix in groups.items():
            k = np.asarray([strikes[i] for i in ix])
            width = max(int(market.strikes.size), k.size)
            padded = np.concatenate([k, np.full(width - k.size, k[0])])
            call = cos_price_call(
                jnp.asarray(padded), t, s, r, q, *theta, HESTON_CALIB_COS_N
            )[: k.size]
            put = call - s * math.exp(-q * t) + k * math.exp(-r * t)
            parts.append(jnp.where(np.asarray([is_call[i] for i in ix]), call, put))
        return jnp.concatenate(parts)[inverse]

    d_price = np.asarray(jax.jacfwd(prices)(jnp.asarray(jac.theta_star)))
    out = np.asarray(d_price @ jac.d_ivs, dtype=np.float64)
    out.setflags(write=False)
    return out
