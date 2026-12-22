"""
GBM side of the sensitivities service
=====================================

Forward-volatility buckets (« vol forward par intervalle »)
-----------------------------------------------------------
The note is priced under GBM with a piecewise constant volatility, one
**forward** vol per interval between consecutive market maturities
``[T_{b-1}, T_b)`` (``bucket_edges`` of ``gbm_term_paths_jax``, the last edge
the first market maturity at or after the note maturity). ``bucket_vega[b] =
dV/dsigma_b``. A parallel shift of the forward vols is a parallel shift of the
flat GBM vol, so the buckets add up to the parallel vega. A vanilla expiring at
``T_j`` has implied vol ``sigma_T^2 T_j = sum_k sigma_k^2 dt_k`` and spreads its
Black-Scholes vega over the buckets up to ``T_j`` by
``dsigma_T / dsigma_k = sigma_k dt_k / (sigma_T T_j)``
(``instrument_bucket_vega``). These coordinates are chosen because the
pathwise forward gradients are stable (about 5 % seed spread on the Phoenix at
20 000 paths), while term-vol coordinates, which difference adjacent forward
buckets, spread by about their own size.

Discount factors are traced from ``r`` (``exp(-r t_k)`` at each observation),
so ``dV/dr`` holds the discounting of every coupon and early redemption.

Normals are antithetic (pairs ``z, -z`` adjacent), fixed per ``(n_paths,
n_steps, seed)`` and shared by every bump. The paths are split into
``SENS_SE_BLOCKS`` blocks, evaluated by one ``vmap``. The block means give the
standard errors (batch means) at no extra cost.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from backend.engines.aad import enable_jax_x64

enable_jax_x64()

import jax
import jax.numpy as jnp

from backend.accel import price_note
from backend.accel.note_spec import NoteSpec, note_spec_from_product
from backend.engines.aad.note_payoffs import (
    apply_decrement_paths_jax,
    gbm_term_paths_jax,
    note_payoff_jax,
)
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    JAX_BUCKET_EDGE_ATOL,
    SENS_BENCH_REPEATS,
    SENS_BENCH_SMOOTH_FD_BUMP,
    SENS_BENCH_STEPS_PER_YEAR,
    SENS_BENCH_VOL_BUMP,
    SENS_SE_BLOCKS,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.services._sens_common import (
    SpecKey,
    SpecShape,
    bind_numbers,
    block_se,
    n_steps_for,
    spec_numbers,
)
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)


def term_edges(market: SyntheticMarket, T: float) -> np.ndarray:
    """Market maturities up to the first one at or after ``T`` (bucket right edges)."""
    mats = np.asarray(market.maturities, dtype=np.float64)
    k = int(np.searchsorted(mats, T - JAX_BUCKET_EDGE_ATOL, side="left"))
    if k >= mats.size:
        raise ValueError(f"maturity {T} beyond the last market maturity {mats[-1]}")
    return mats[: k + 1].copy()


@lru_cache(maxsize=8)
def _normals(n_paths: int, n_steps: int, seed: int) -> np.ndarray:
    """Antithetic normals, pairs adjacent, a multiple of ``2 * SENS_SE_BLOCKS`` rows."""
    unit = 2 * SENS_SE_BLOCKS
    n = max(n_paths // unit, 1) * unit
    half = np.random.default_rng(seed).standard_normal((n // 2, n_steps))
    z = np.empty((n, n_steps))
    z[0::2], z[1::2] = half, -half
    z.setflags(write=False)
    return z


def _blocks(z: np.ndarray) -> jax.Array:
    return jnp.asarray(z).reshape(SENS_SE_BLOCKS, -1, z.shape[1])


@lru_cache(maxsize=16)
def _compiled(
    shape: SpecShape,
    T: float,
    n_steps: int,
    edges: tuple[float, ...],
    fixing: float,
    eps: float,
) -> tuple[Callable, Callable]:
    """``(values, values_and_grads)`` over the blocks of the normals.

    Compiled per note structure: both take the note's numbers (``spec_numbers``)
    first, then ``s0, r, q, sigmas, z``.
    """
    template = shape.template
    edges_np = np.asarray(edges, dtype=np.float64)
    obs_t = np.asarray(template.obs_steps, dtype=np.float64) * (T / n_steps)
    dt = T / n_steps

    def value(nums, s0, r, q, sigmas, z):  # noqa: ANN001, ANN202
        # Traced arrays where the backend annotations say ndarray / float.
        spec_r = dataclasses.replace(
            bind_numbers(template, nums),
            obs_df=jnp.exp(-r * obs_t),  # type: ignore[arg-type]
        )
        raw_paths = gbm_term_paths_jax(s0, r, q, sigmas, T, z, edges_np)  # type: ignore[arg-type]
        idx_paths = apply_decrement_paths_jax(
            raw_paths, fixing, template.decrement_mode, spec_r.decrement_rate, q, dt
        )
        df_t = jnp.exp(-r * T)
        pv = note_payoff_jax(spec_r, idx_paths, eps, df_maturity=df_t, fixing=fixing)  # type: ignore[arg-type]
        return jnp.mean(pv)

    over_blocks = (None, None, None, None, None, 0)
    values = jax.vmap(value, in_axes=over_blocks)
    grads = jax.vmap(
        jax.value_and_grad(value, argnums=(1, 2, 3, 4)), in_axes=over_blocks
    )
    return jax.jit(values), jax.jit(grads)


@dataclass(frozen=True, eq=False)
class GbmProblem:
    """A note under GBM with forward-vol buckets, on fixed antithetic normals."""

    spec: NoteSpec
    T: float
    n_steps: int
    edges: np.ndarray
    fixing: float
    sigma: float
    z: np.ndarray
    eps: float
    _values: Callable
    _values_and_grads: Callable

    def flat_sigmas(self) -> jax.Array:
        """The flat forward vols at the calibrated GBM vol."""
        return jnp.full(self.edges.size, self.sigma)

    def block_values_and_grads(
        self, s0: float, r: float, q: float, sigmas: jax.Array
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        """Per-block value ``(B,)`` and ``(dV/ds0, dV/dr, dV/dq, dV/dsigma)``."""
        nums = spec_numbers(self.spec)
        v, g = self._values_and_grads(nums, s0, r, q, sigmas, _blocks(self.z))
        return np.asarray(v), tuple(np.asarray(x) for x in g)

    def value(self, s0: float, r: float, q: float, sigmas: jax.Array) -> float:
        nums = spec_numbers(self.spec)
        return float(np.mean(self._values(nums, s0, r, q, sigmas, _blocks(self.z))))

    def value_and_grad(
        self, s0: float, r: float, q: float, sigmas: jax.Array
    ) -> tuple[float, tuple[np.ndarray, ...]]:
        """Value and ``(dV/ds0, dV/dr, dV/dq, dV/dsigma)`` (block means)."""
        v, g = self.block_values_and_grads(s0, r, q, sigmas)
        return float(v.mean()), tuple(x.mean(axis=0) for x in g)


def gbm_problem(
    ts: TermSheet, market: SyntheticMarket, eps: float, n_paths: int, seed: int
) -> GbmProblem:
    """Note of ``ts`` under GBM at the ATM vol of its maturity, on the AAD grid."""
    T = float(ts.maturity)
    n_steps = n_steps_for(T)
    spec = note_spec_from_product(ts.build_note(), n_steps, market.rate)
    edges = term_edges(market, T)
    fixing = float(market.spot)
    values, vg = _compiled(
        SpecShape.of(spec), T, n_steps, tuple(edges.tolist()), fixing, float(eps)
    )
    return GbmProblem(
        spec=spec,
        T=T,
        n_steps=n_steps,
        edges=edges,
        fixing=fixing,
        sigma=market.atm_vol(T),
        z=_normals(n_paths, n_steps, seed),
        eps=float(eps),
        _values=values,
        _values_and_grads=vg,
    )


@dataclass(frozen=True)
class GbmGreeks:
    """Greeks, forward-vol bucket vega (all market maturities) and their SEs."""

    greeks: dict[str, float]
    greeks_se: dict[str, float]
    bucket: np.ndarray
    bucket_se: np.ndarray


def gbm_greeks(
    problem: GbmProblem, market: SyntheticMarket, spot_bump_rel: float
) -> GbmGreeks:
    """Greeks of the note and their batch-means standard errors.

    Gamma is the central difference of the AAD delta (same normals), theta comes
    from the Black-Scholes PDE ``Theta = rV - (r - q) S Delta - sigma^2 S^2 Gamma / 2``,
    evaluated block by block.
    """
    s, r, q = market.spot, market.rate, market.dividend_yield
    sig = problem.flat_sigmas()
    v, (d_s, d_r, _, d_sig) = problem.block_values_and_grads(s, r, q, sig)
    h = spot_bump_rel * s
    up = problem.block_values_and_grads(s + h, r, q, sig)[1][0]
    dn = problem.block_values_and_grads(s - h, r, q, sig)[1][0]
    gamma = (up - dn) / (2.0 * h)
    # Feynman-Kac PDE drift of the note's underlying index at (s, fixing):
    # - none: (r - q) * s; - percent AR d: (r - d) * s; - points AR D: r * s - D.
    if problem.spec.decrement_mode == DECREMENT_PERCENT:
        drift_s = (r - problem.spec.decrement_rate) * s
    elif problem.spec.decrement_mode == DECREMENT_POINTS:
        drift_s = r * s - problem.spec.decrement_rate * problem.fixing
    else:
        drift_s = (r - q) * s
    theta = r * v - drift_s * d_s - 0.5 * problem.sigma**2 * s**2 * gamma
    blocks = {
        "delta": d_s,
        "gamma": gamma,
        "vega": d_sig.sum(axis=1),
        "rho": d_r,
        "theta": theta,
    }
    n = problem.edges.size
    bucket = np.zeros(market.maturities.size)
    bucket_se = np.zeros(market.maturities.size)
    bucket[:n] = d_sig.mean(axis=0)
    bucket_se[:n] = block_se(d_sig)
    return GbmGreeks(
        greeks={k: float(x.mean()) for k, x in blocks.items()},
        greeks_se={k: float(block_se(x)) for k, x in blocks.items()},
        bucket=bucket,
        bucket_se=bucket_se,
    )


def vanilla_forward_buckets(
    market: SyntheticMarket, maturity: float, vega: float, sigma: float
) -> np.ndarray:
    """BS vega of a vanilla spread over the forward buckets up to its maturity.

    Flat forward vols ``sigma``: bucket ``k`` gets ``vega * dt_k / T`` (the
    general weight is ``sigma_k dt_k / (sigma_T T)``), the last interval cut at
    ``T``. Shape ``(n_T,)``, zero after the bucket containing ``T``.
    """
    edges = term_edges(market, maturity)
    starts = np.concatenate([[0.0], edges[:-1]])
    widths = np.minimum(edges, maturity) - starts
    out = np.zeros(market.maturities.size)
    out[: edges.size] = vega * (sigma * widths) / (sigma * maturity)
    return out


# --- AAD against finite differences ------------------------------------------------


@lru_cache(maxsize=16)
def _bench_fns(
    key: SpecKey, T: float, n_buckets: int, fixing: float, eps: float
) -> tuple[Callable, Callable, Callable]:
    """``(value, grad, fd_smooth)`` of the smoothed note in ``n_buckets`` equal forward buckets."""
    spec = key.spec
    n_steps = int(spec.obs_steps[-1])
    dt = T / n_steps

    def value(sigmas, s0, r, q, z):  # noqa: ANN001, ANN202
        raw = gbm_term_paths_jax(s0, r, q, sigmas, T, z)
        paths = apply_decrement_paths_jax(
            raw, fixing, spec.decrement_mode, spec.decrement_rate, q, dt
        )
        return jnp.mean(note_payoff_jax(spec, paths, eps, fixing=fixing))

    def fd_smooth(sigmas, s0, r, q, z, h_smooth):  # noqa: ANN001, ANN202
        eye = jnp.eye(n_buckets, dtype=sigmas.dtype)

        def one_bucket(e):  # noqa: ANN001, ANN202
            return (
                value(sigmas + h_smooth * e, s0, r, q, z)
                - value(sigmas - h_smooth * e, s0, r, q, z)
            ) / (2.0 * h_smooth)

        return jax.lax.map(one_bucket, eye)

    return jax.jit(value), jax.jit(jax.grad(value)), jax.jit(fd_smooth)


def _shift_normals(
    z: np.ndarray, cols: np.ndarray, sigma0: float, sigma1: float, dt: float
) -> np.ndarray:
    """Normals that make the constant-vol kernel at ``sigma0`` follow ``sigma1`` on ``cols``.

    ``sigma0 sqrt(dt) z' - sigma0^2 dt / 2 = sigma1 sqrt(dt) z - sigma1^2 dt / 2``.
    """
    out = np.array(z, dtype=np.float64, order="C")
    shift = (sigma0**2 - sigma1**2) * math.sqrt(dt) / (2.0 * sigma0)
    out[:, cols] = (sigma1 * z[:, cols]) / sigma0 + shift
    return out


def _best_of(fn: Callable[[], object], repeats: int) -> tuple[float, object]:
    best, out = math.inf, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def aad_vs_fd(
    ts: TermSheet,
    market: SyntheticMarket,
    n_buckets: Sequence[int],
    n_paths: int,
    eps: float,
    seed: int,
) -> pd.DataFrame:
    """Bucketed forward-vol vega: AAD timing against ``backend.accel`` FD timing.

    ``max_abs_diff`` compares the AAD vector with central differences of the
    same smoothed JAX function on the same normals (bump
    ``SENS_BENCH_SMOOTH_FD_BUMP``), so it holds truncation and rounding only.
    """
    T = float(ts.maturity)
    n_steps = max(round(SENS_BENCH_STEPS_PER_YEAR * T), max(n_buckets))
    spec = note_spec_from_product(ts.build_note(), n_steps, market.rate)
    s, r, q = market.spot, market.rate, market.dividend_yield
    sigma, dt = market.atm_vol(T), T / n_steps
    z = np.array(_normals(n_paths, n_steps, seed), dtype=np.float64, order="C", copy=True)
    zj = jnp.asarray(z)
    key, model = SpecKey.of(spec), ("gbm", np.array([sigma]))
    h, h_smooth = SENS_BENCH_VOL_BUMP, SENS_BENCH_SMOOTH_FD_BUMP

    def fd_price(cols: np.ndarray, sig1: float) -> float:
        saved = z[:, cols].copy()
        shift = (sigma**2 - sig1**2) * math.sqrt(dt) / (2.0 * sigma)
        try:
            z[:, cols] = (sig1 * saved) / sigma + shift
            res = price_note(spec, model, s, r, q, T, n_steps, z.shape[0], seed, z=z)
            return float(res.pv.mean())
        finally:
            z[:, cols] = saved

    rows = []
    for nb in (int(x) for x in n_buckets):
        _, grad, fd_smooth_fn = _bench_fns(key, T, nb, float(s), float(eps))
        sig = jnp.full(nb, sigma)
        jax.block_until_ready(grad(sig, s, r, q, zj))  # compile outside the timing
        aad_s, aad = _best_of(
            lambda: np.asarray(jax.block_until_ready(grad(sig, s, r, q, zj))),  # noqa: B023
            SENS_BENCH_REPEATS,
        )
        bucket_of = (np.arange(n_steps) * nb) // n_steps

        def fd_all() -> np.ndarray:
            return np.array(
                [
                    (
                        fd_price(bucket_of == b, sigma + h)
                        - fd_price(bucket_of == b, sigma - h)
                    )  # noqa: B023
                    / (2.0 * h)
                    for b in range(nb)  # noqa: B023
                ]
            )

        fd_s, _ = _best_of(fd_all, SENS_BENCH_REPEATS)
        fd_smooth = np.asarray(
            jax.block_until_ready(fd_smooth_fn(sig, s, r, q, zj, h_smooth))
        )
        rows.append(
            {
                "n_buckets": nb,
                "aad_s": aad_s,
                "fd_s": fd_s,
                "ratio": fd_s / aad_s,
                "max_abs_diff": float(np.max(np.abs(np.asarray(aad) - fd_smooth))),
            }
        )
    return pd.DataFrame(
        rows, columns=["n_buckets", "aad_s", "fd_s", "ratio", "max_abs_diff"]
    )
