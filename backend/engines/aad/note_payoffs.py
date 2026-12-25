"""
JAX payoffs of the replication notes
====================================

Differentiable twin of the Numba reference kernel (``backend.accel``) for the
Phoenix autocallable, the Reverse Convertible and the Capital Protected Note.
With ``eps = 0`` the payoff reproduces ``price_note`` path by path on the same
paths (parity to 1e-10). With ``eps > 0`` every indicator becomes a sigmoid of
width ``eps`` on the performance ``S / S0``, so ``jax.grad`` flows through the
barriers.

Conventions (binding, see ``backend.accel.note_spec`` and ``numba_kernels``)
----------------------------------------------------------------------------
- ``paths`` has shape ``(n_paths, n_steps + 1)`` in absolute levels, column 0
  is ``S0``. This is the layout ``simulate_heston`` returns and the one
  ``make_heston_exotic_pricer`` hands to its ``payoff_fn``. Note that the
  pricer discounts with ``exp(-rT)`` again, while ``note_payoff_jax`` already
  returns a discounted PV: give the pricer ``heston_payoff_fn`` instead, which
  compounds the PV back to ``T`` and checks the rate against the spec.
- At each observation of an alive note: coupon first, then autocall
  (``perf >= autocall``, the maturity date included). Phoenix coupons need
  ``perf >= coupon_barrier``, with memory the unpaid coupons are paid at the
  next coupon event. Reverse Convertible coupons are unconditional.
- Knock-in is ``S <= ki_barrier * S0``, on every grid column (``S0`` included)
  when ``ki_every_step`` else on the observation dates only. An uncalled
  Phoenix or Reverse Convertible redeems ``min(S_T/S0, 1)`` if knocked in,
  else par. The CPN redeems
  ``protection + participation * min(max(S_T/S0 - 1, 0), cap - 1)``.
- Redemption is discounted with ``obs_df[-1]``, which equals ``exp(-rT)``
  when the last observation sits on the last grid step. Otherwise pass
  ``df_maturity``.

Smoothing (``eps > 0``)
-----------------------
- Coupon, autocall: ``sigmoid((perf - barrier) / eps)``.
- Knock-in: smoothed indicator of a soft running minimum. Over the ``n``
  monitored performance columns (observation dates when discrete, every
  column when continuous), ``m = -eps_m * logsumexp(-perf / eps_m)`` and the
  breach probability is ``sigmoid((ki - m) / eps)``. The soft-min satisfies
  ``min - eps_m log(n) <= m <= min``, so with ``eps_m = eps / max(log n, 1)``
  its bias is at most ``eps`` in performance units (``eps * S0`` in levels)
  whatever the number of steps. A product of per-step smoothed survivals was
  rejected: a path lingering near the barrier accumulates many factors below
  one, and the bias grows with ``n_steps``.
- The probability of being alive at an observation is the product of the
  smoothed non-call probabilities at the earlier ones.

``gbm_term_paths_jax`` simulates GBM with a piecewise constant volatility,
one ``sigma`` per maturity bucket. Step ``j`` (moving from ``t_{j-1}`` to
``t_j``) uses the bucket that contains ``t_{j-1}``. Buckets are given by their
right edges in years (``bucket_edges``), or by default split ``[0, T]`` into
``len(sigmas)`` equal widths, i.e. index ``(j - 1) * n_buckets // n_steps``. Step ``j`` consumes ``z[:, j - 1]``, the
Numba GBM convention, so equal sigmas reproduce ``price_note`` exactly.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from backend.engines.aad import enable_jax_x64

enable_jax_x64()

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from backend.accel.note_spec import NoteSpec
from backend.utils.constants.replication import (
    DECREMENT_NONE,
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    JAX_BUCKET_EDGE_ATOL,
    JAX_RATE_CONSISTENCY_RTOL,
    NOTE_KIND_CAPITAL_PROTECTED,
    NOTE_KIND_PHOENIX,
    NOTE_KIND_REVERSE_CONVERTIBLE,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "apply_decrement_paths_jax",
    "gbm_term_paths_jax",
    "heston_payoff_fn",
    "note_payoff_jax",
    "note_payoff_masked",
]


def apply_decrement_paths_jax(
    paths: jax.Array,
    fixing: float,
    decrement_mode: int,
    decrement_rate: jax.Array | float,
    q: jax.Array | float,
    dt: jax.Array | float,
) -> jax.Array:
    """Transform market spot paths into adjusted-return (AR) index paths in JAX.

    ``decrement_mode`` is static (selects the branch at trace time):
    - ``DECREMENT_NONE``: returns ``paths`` unchanged.
    - ``DECREMENT_PERCENT``: ``I_j = S_j * exp((q - d) * j * dt)`` (GTR minus ``d``).
    - ``DECREMENT_POINTS``: ``I_j = max(I_{j-1} * (S_j / S_{j-1}) * exp(q * dt) - d * fixing * dt, 0)``.
    """
    if decrement_mode == DECREMENT_NONE:
        return paths
    if decrement_mode == DECREMENT_PERCENT:
        steps = jnp.arange(paths.shape[1], dtype=jnp.float64)
        return paths * jnp.exp((q - decrement_rate) * steps * dt)[None, :]
    if decrement_mode == DECREMENT_POINTS:
        ratios = (paths[:, 1:] / paths[:, :-1]) * jnp.exp(q * dt)
        drag = decrement_rate * fixing * dt

        def step(s_prev: jax.Array, r_j: jax.Array) -> tuple[jax.Array, jax.Array]:
            s_next = jnp.maximum(s_prev * r_j - drag, 0.0)
            return s_next, s_next

        _, rest = jax.lax.scan(step, paths[:, 0], ratios.T)
        return jnp.concatenate([paths[:, :1], rest.T], axis=1)
    raise ValueError(f"Unknown decrement_mode {decrement_mode}")


def _above(x: jax.Array, level: float, eps: float) -> jax.Array:
    """``1{x >= level}`` or its sigmoid of width ``eps``."""
    if eps > 0.0:
        return jax.nn.sigmoid((x - level) / eps)
    return (x >= level).astype(x.dtype)


def _soft_relu(x: jax.Array, eps: float) -> jax.Array:
    """Smooth ``max(x, 0)`` of width ``eps`` (``eps * softplus(x / eps)``)."""
    if eps > 0.0:
        return eps * jax.nn.softplus(x / eps)
    return jnp.maximum(x, 0.0)


def _cpn_upside(perf_t: jax.Array, cap: jax.Array | float, eps: float) -> jax.Array:
    """Capped call-spread upside ``min(max(perf_t - 1, 0), cap - 1)``.

    When ``eps > 0``, smooths both piecewise-linear kinks (at 1 and at ``cap``)
    with ``eps * softplus((perf_t - level) / eps)``, guarding infinite caps so
    reverse-mode AAD never differentiates through ``inf``.
    """
    if eps > 0.0:
        finite_cap = jnp.isfinite(cap)
        safe_cap = jnp.where(finite_cap, cap, 1.0)
        low = _soft_relu(perf_t - 1.0, eps)
        high = jnp.where(finite_cap, _soft_relu(perf_t - safe_cap, eps), 0.0)
        return low - high
    return jnp.minimum(jnp.maximum(perf_t - 1.0, 0.0), cap - 1.0)


def _knock_in(
    spec: NoteSpec,
    perf: jax.Array,
    eps: float,
) -> jax.Array:
    """Knock-in indicator (or smoothed breach probability) per path."""
    if spec.ki_at_maturity:
        perf_t = perf[:, -1]
        if eps > 0.0:
            return jax.nn.sigmoid((spec.ki_barrier - perf_t) / eps)
        return (perf_t <= spec.ki_barrier).astype(perf.dtype)
    cols = slice(None) if spec.ki_every_step else spec.obs_steps
    if eps > 0.0:
        monitored = perf[:, cols]
        eps_m = eps / max(math.log(monitored.shape[1]), 1.0)
        soft_min = -eps_m * logsumexp(-monitored / eps_m, axis=1)
        return jax.nn.sigmoid((spec.ki_barrier - soft_min) / eps)
    return jnp.any(perf[:, cols] <= spec.ki_barrier, axis=1).astype(perf.dtype)


def _phoenix_coupons(
    spec: NoteSpec, coupon_hit: jax.Array, coupon_amt: float
) -> jax.Array:
    """Coupon paid at each observation if the note is alive, shape (n, n_obs)."""
    if not spec.memory:
        return coupon_amt * coupon_hit

    def step(unpaid: jax.Array, hit: jax.Array) -> tuple[jax.Array, jax.Array]:
        due = unpaid + coupon_amt
        return due * (1.0 - hit), due * hit

    _, paid = jax.lax.scan(step, jnp.zeros(coupon_hit.shape[0]), coupon_hit.T)
    return paid.T


def note_payoff_jax(
    spec: NoteSpec,
    paths: jax.Array,
    eps: float = 0.0,
    *,
    df_maturity: float | None = None,
    fixing: float | jax.Array | None = None,
) -> jax.Array:
    """Discounted note cash flows per path.

    Parameters
    ----------
    spec : NoteSpec
        Flat note description (``note_spec_from_product``), built on the same
        ``n_steps`` as ``paths``.
    paths : jax.Array
        Underlying levels, shape ``(n_paths, n_steps + 1)``, column 0 = ``S0``.
    eps : float
        0 for the exact payoff, > 0 for the sigmoid-smoothed one. Must be a
        Python float (it selects the branch at trace time).
    df_maturity : float, optional
        Redemption discount factor ``exp(-rT)``. Required only when the last
        observation is not on the last grid step.
    fixing : float or jax.Array, optional
        Initial fixing level (defaults to ``paths[:, :1]``). Passing an explicit
        constant ``fixing`` preserves non-zero spot sensitivity ``dV/dS0`` and
        exact step-0 continuous knock-in monitoring when ``S0 != fixing``.

    Returns
    -------
    jax.Array
        Present value per path, shape ``(n_paths,)``.
    """
    paths = jnp.asarray(paths, dtype=jnp.float64)
    n_steps = paths.shape[1] - 1
    obs_steps = np.asarray(spec.obs_steps, dtype=np.int64)
    if obs_steps.size == 0 or obs_steps[-1] > n_steps:
        raise ValueError("NoteSpec observation steps do not fit the path grid")
    if df_maturity is None:
        if obs_steps[-1] != n_steps:
            raise ValueError(
                "last observation is not on the last grid step: pass df_maturity"
            )
        df_maturity = float(spec.obs_df[-1])
    if eps < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")

    notional = spec.notional
    obs_df = jnp.asarray(spec.obs_df, dtype=jnp.float64)
    denom = paths[:, :1] if fixing is None else jnp.asarray(fixing, dtype=jnp.float64)
    perf = paths / denom
    perf_obs = perf[:, obs_steps]
    perf_t = perf[:, -1]

    if spec.kind_id == NOTE_KIND_CAPITAL_PROTECTED:
        upside = _cpn_upside(perf_t, spec.cap, eps)
        return (
            spec.protection * notional * df_maturity
            + notional * spec.participation * upside * df_maturity
        )

    coupon_amt = spec.coupon_per_obs * notional
    breach = _knock_in(spec, perf, eps)
    redemption = notional * (breach * jnp.minimum(perf_t, 1.0) + (1.0 - breach))

    if spec.kind_id == NOTE_KIND_REVERSE_CONVERTIBLE:
        coupons = jnp.sum(coupon_amt * obs_df) * jnp.ones(paths.shape[0])
        return coupons + redemption * df_maturity

    if spec.kind_id != NOTE_KIND_PHOENIX:
        raise ValueError(f"Unknown note kind_id {spec.kind_id}")

    call_active = (jnp.asarray(obs_steps) >= spec.first_call_step).astype(paths.dtype)
    called = _above(perf_obs, spec.autocall, eps) * call_active[None, :]
    survive = jnp.cumprod(1.0 - called, axis=1)
    alive = jnp.concatenate([jnp.ones((paths.shape[0], 1)), survive[:, :-1]], axis=1)
    coupons = _phoenix_coupons(
        spec, _above(perf_obs, spec.coupon_barrier, eps), coupon_amt
    )
    cash = alive * (coupons + notional * called) * obs_df
    return jnp.sum(cash, axis=1) + survive[:, -1] * redemption * df_maturity


def note_payoff_masked(
    spec: NoteSpec,
    paths: jax.Array,
    obs_index: jax.Array,
    obs_mask: jax.Array,
    last_index: jax.Array,
    eps: float = 0.0,
    *,
    df_maturity: jax.Array | float,
    fixing: float | jax.Array | None = None,
) -> jax.Array:
    """``note_payoff_jax`` on a fixed-shape grid, for a compile shared by notes.

    The note lives on columns ``0 .. last_index`` of ``paths``; the columns
    after it are padding and never read. Its observations are
    ``obs_index[obs_mask == 1]`` (the padded entries of ``obs_index`` must
    still be valid column indices), and ``spec.obs_df`` is padded alike, with
    zeros. ``obs_index``, ``obs_mask``, ``last_index``, ``df_maturity`` and the
    numbers of ``spec`` may be traced, so maturity and observation frequency
    change no shape. ``spec.obs_steps`` is not read. Same conventions and
    smoothing as ``note_payoff_jax``, to rounding: the soft running minimum
    of the knock-in uses the count of real monitored columns.
    """
    if eps < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    paths = jnp.asarray(paths, dtype=jnp.float64)
    mask = jnp.asarray(obs_mask, dtype=jnp.float64)
    notional = spec.notional
    obs_df = jnp.asarray(spec.obs_df, dtype=jnp.float64)
    denom = paths[:, :1] if fixing is None else jnp.asarray(fixing, dtype=jnp.float64)
    perf = paths / denom
    perf_obs = jnp.take(perf, obs_index, axis=1)
    perf_t = jnp.take(perf, last_index, axis=1)
    if spec.kind_id == NOTE_KIND_CAPITAL_PROTECTED:
        upside = _cpn_upside(perf_t, spec.cap, eps)
        return (
            spec.protection * notional * df_maturity
            + notional * spec.participation * upside * df_maturity
        )
    coupon_amt = spec.coupon_per_obs * notional
    if spec.ki_at_maturity:
        if eps > 0.0:
            breach = jax.nn.sigmoid((spec.ki_barrier - perf_t) / eps)
        else:
            breach = (perf_t <= spec.ki_barrier).astype(paths.dtype)
    else:
        if spec.ki_every_step:
            monitored = perf
            cols = (jnp.arange(paths.shape[1]) <= last_index).astype(jnp.float64)
        else:
            monitored, cols = perf_obs, mask
        if eps > 0.0:
            eps_m = eps / jnp.maximum(jnp.log(jnp.sum(cols)), 1.0)
            soft_min = -eps_m * logsumexp(-monitored / eps_m, axis=1, b=cols[None, :])
            breach = jax.nn.sigmoid((spec.ki_barrier - soft_min) / eps)
        else:
            hit = (monitored <= spec.ki_barrier) & (cols[None, :] > 0.0)
            breach = jnp.any(hit, axis=1).astype(paths.dtype)
    redemption = notional * (breach * jnp.minimum(perf_t, 1.0) + (1.0 - breach))
    if spec.kind_id == NOTE_KIND_REVERSE_CONVERTIBLE:
        coupons = jnp.sum(coupon_amt * obs_df * mask) * jnp.ones(paths.shape[0])
        return coupons + redemption * df_maturity
    if spec.kind_id != NOTE_KIND_PHOENIX:
        raise ValueError(f"Unknown note kind_id {spec.kind_id}")
    call_active = (obs_index >= spec.first_call_step).astype(jnp.float64) * mask
    called = _above(perf_obs, spec.autocall, eps) * call_active
    survive = jnp.cumprod(1.0 - called, axis=1)
    alive = jnp.concatenate([jnp.ones((paths.shape[0], 1)), survive[:, :-1]], axis=1)
    hit_c = _above(perf_obs, spec.coupon_barrier, eps) * mask
    if spec.memory:

        def step(unpaid: jax.Array, x: tuple) -> tuple[jax.Array, jax.Array]:
            hit, m = x
            due = unpaid + coupon_amt * m
            return due * (1.0 - hit), due * hit

        _, paid = jax.lax.scan(step, jnp.zeros(paths.shape[0]), (hit_c.T, mask))
        coupons = paid.T
    else:
        coupons = coupon_amt * hit_c
    cash = alive * (coupons + notional * called) * obs_df
    return jnp.sum(cash, axis=1) + survive[:, -1] * redemption * df_maturity


def gbm_term_paths_jax(
    s0: float,
    r: float,
    q: float,
    sigmas: jax.Array,
    T: float,
    z: jax.Array,
    bucket_edges: jax.Array | None = None,
) -> jax.Array:
    """GBM paths with a piecewise constant volatility term structure.

    Parameters
    ----------
    s0, r, q : float
        Spot, rate, dividend yield (drift ``r - q``).
    sigmas : jax.Array
        One volatility per maturity bucket.
    T : float
        Horizon in years (Python float, it sets the static grid).
    z : jax.Array
        Standard normals, shape ``(n_paths, n_steps)``. Step ``j`` uses
        ``z[:, j - 1]``.
    bucket_edges : jax.Array, optional
        Right edges of the buckets in years, strictly increasing, one per
        sigma, the last one ``>= T``. Bucket ``b`` covers
        ``[edges[b-1], edges[b])`` with ``edges[-1] = 0``, and step ``j`` uses
        the bucket containing its start time ``t_{j-1}``. Concrete values only
        (they set the static step-to-bucket map). None splits ``[0, T]`` into
        ``len(sigmas)`` equal-width buckets.

    Returns
    -------
    jax.Array
        Levels, shape ``(n_paths, n_steps + 1)``, column 0 = ``s0``.
    """
    z = jnp.asarray(z, dtype=jnp.float64)
    sigmas = jnp.asarray(sigmas, dtype=jnp.float64)
    n_paths, n_steps = z.shape
    n_buckets = sigmas.shape[0]
    if n_buckets < 1:
        raise ValueError("sigmas must hold at least one volatility")
    dt = T / n_steps
    if bucket_edges is None:
        bucket = (np.arange(n_steps) * n_buckets) // n_steps
    else:
        edges = np.asarray(bucket_edges, dtype=np.float64)
        if (
            edges.shape != (n_buckets,)
            or np.any(np.diff(edges) <= 0.0)
            or edges[0] <= 0.0
            or edges[-1] < T - JAX_BUCKET_EDGE_ATOL
        ):
            raise ValueError(
                "bucket_edges must be increasing, positive, one per sigma, "
                f"and reach T={T}, got {edges}"
            )
        starts = np.arange(n_steps) * T / n_steps
        bucket = np.searchsorted(edges, starts, side="right")
    sig = sigmas[bucket]
    drift = (r - q - 0.5 * sig**2) * dt
    diffusion = sig * math.sqrt(dt)
    log_s = jnp.cumsum(drift + diffusion * z, axis=1)
    log_s = jnp.concatenate([jnp.zeros((n_paths, 1)), log_s], axis=1)
    return s0 * jnp.exp(log_s)


def heston_payoff_fn(
    spec: NoteSpec,
    rate: float,
    T: float,
    eps: float = 0.0,
    *,
    fixing: float | None = None,
    q: float = 0.0,
) -> Callable[[jax.Array], jax.Array]:
    """Payoff function for ``make_heston_exotic_pricer``.

    The pricer averages ``payoff_fn(paths)`` and multiplies by
    ``exp(-rate * T)``. This adapter returns the note PV per path compounded
    to ``T`` with ``exp(rate * T)``, so that the pricer's discount gives back
    the PV of ``note_payoff_jax`` instead of discounting twice.

    When ``fixing`` is provided, performance is measured against that fixed
    strike reference (preserving non-zero ``dV/dS0``). Otherwise
    ``jax.lax.stop_gradient(paths[:, :1])`` is used so ``dV/dS0`` differentiates
    through the simulated paths rather than cancelling ``S0 / S0 = 1``.

    Parameters
    ----------
    spec : NoteSpec
        Note built with ``note_spec_from_product(product, n_steps, rate)`` on
        the pricer's ``n_steps`` and the same ``rate``.
    rate : float
        Rate the pricer will be called with.
    T : float
        Maturity given to the pricer.
    eps : float
        Smoothing width (see ``note_payoff_jax``).
    fixing : float, optional
        Initial fixing level. Defaults to ``stop_gradient(paths[:, :1])``.
    q : float
        Continuous dividend yield (used when ``spec.decrement_mode != 0``).

    Raises
    ------
    ValueError
        If ``spec.obs_df[-1]`` differs from ``exp(-rate * T)``: the spec was
        built with another rate (or maturity) than the pricer will use.
    """
    df_t = math.exp(-rate * T)
    if not math.isclose(
        float(spec.obs_df[-1]), df_t, rel_tol=JAX_RATE_CONSISTENCY_RTOL, abs_tol=0.0
    ):
        raise ValueError(
            f"rate={rate} and T={T} give exp(-rT)={df_t!r} but the NoteSpec "
            f"discounts its last observation with {float(spec.obs_df[-1])!r}"
        )
    growth = 1.0 / df_t

    def payoff_fn(paths: jax.Array) -> jax.Array:
        n_steps = paths.shape[1] - 1
        dt = T / n_steps
        fix_val = (
            jax.lax.stop_gradient(paths[:, :1])
            if fixing is None
            else jnp.asarray(fixing, dtype=jnp.float64)
        )
        idx_paths = apply_decrement_paths_jax(
            paths,
            fix_val if fixing is None else float(fixing),
            spec.decrement_mode,
            spec.decrement_rate,
            q,
            dt,
        )
        return (
            note_payoff_jax(spec, idx_paths, eps, df_maturity=df_t, fixing=fix_val)
            * growth
        )

    return payoff_fn
