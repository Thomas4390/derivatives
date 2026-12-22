"""
Digital scene of the sensitivities service
==========================================

Delta of a cash-or-nothing call ``exp(-rT) 1{S_T > K}`` under GBM, four ways:

- ``naïf``: ``jax`` through the indicator. Its derivative is zero almost
  everywhere, so the pathwise delta is exactly 0.
- ``lissé``: the indicator replaced by ``smoothing.smooth_indicator``
  (``Phi(ln(S_T / K) / eps)``), one row per ``eps``. Biased, the bias grows with
  ``eps`` and the variance shrinks.
- ``vibrato``: the last step integrated out analytically,
  ``E[1{S_T > K} | S_{T - dt}] = Phi(d)`` (``smoothing.vibrato_barrier``, the
  per-step kernel of ``payoffs.vibrato_barrier_payoff``), then differentiated
  pathwise. Unbiased and smooth. ``vibrato_barrier_payoff`` itself prices a
  barrier option (crossing probability times intrinsic), not a digital, so the
  scene uses its kernel directly.
- ``différences finies``: central bump of the exact payoff on common normals.

Each value comes with the standard error of its per-path estimator.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from backend.engines.aad import enable_jax_x64

enable_jax_x64()

import jax
import jax.numpy as jnp

from backend.accel import digital_sens_dual
from backend.engines.aad.smoothing import smooth_indicator, vibrato_barrier
from backend.utils.constants.replication import (
    DIGITAL_FD_BUMP_REL,
    DIGITAL_MATURITY,
    DIGITAL_N_PATHS,
    DIGITAL_N_STEPS,
    DIGITAL_RATE,
    DIGITAL_SIGMA,
    DIGITAL_SPOT,
    DIGITAL_STRIKE,
)

COLUMNS = ["method", "eps", "value", "std_error"]


def _paths(s0: jax.Array, z: jax.Array) -> jax.Array:
    """GBM levels at every step, shape ``(n_paths, n_steps)`` (S0 excluded)."""
    dt = DIGITAL_MATURITY / z.shape[1]
    drift = (DIGITAL_RATE - 0.5 * DIGITAL_SIGMA**2) * dt
    return s0 * jnp.exp(jnp.cumsum(drift + DIGITAL_SIGMA * math.sqrt(dt) * z, axis=1))


def _smoothed(paths: jax.Array, k: float, eps: float) -> jax.Array:
    return smooth_indicator(paths[:, -1], k, eps)


def _row(method: str, eps: float, per_path: np.ndarray) -> dict[str, object]:
    per_path = np.asarray(per_path, dtype=np.float64)
    return {
        "method": method,
        "eps": eps,
        "value": float(per_path.mean()),
        "std_error": float(per_path.std(ddof=1) / math.sqrt(per_path.size)),
    }


def _pathwise(payoff: Callable[[jax.Array], jax.Array], z: jax.Array) -> np.ndarray:
    """Per-path derivative of ``payoff(paths)`` w.r.t. the spot (forward mode)."""

    def per_path(s0: jax.Array) -> jax.Array:
        return math.exp(-DIGITAL_RATE * DIGITAL_MATURITY) * payoff(_paths(s0, z))

    return np.asarray(jax.jacfwd(per_path)(jnp.asarray(DIGITAL_SPOT)))


def digital_deltas(
    eps_values: Sequence[float], n_paths: int = DIGITAL_N_PATHS, seed: int = 0
) -> pd.DataFrame:
    """Delta of the digital by the four methods (see module docstring)."""
    eps_seq = [float(eps) for eps in eps_values]
    rust_res = digital_sens_dual(
        eps_seq,
        DIGITAL_SPOT,
        DIGITAL_STRIKE,
        DIGITAL_MATURITY,
        DIGITAL_RATE,
        DIGITAL_SIGMA,
        DIGITAL_N_STEPS,
        int(n_paths),
        int(seed),
        DIGITAL_FD_BUMP_REL,
    )
    if rust_res is not None:
        values, std_errors = rust_res
        rows: list[dict[str, object]] = [
            {
                "method": "naïf",
                "eps": math.nan,
                "value": float(values[0]),
                "std_error": float(std_errors[0]),
            }
        ]
        for idx, eps in enumerate(eps_seq, start=1):
            rows.append(
                {
                    "method": "lissé",
                    "eps": eps,
                    "value": float(values[idx]),
                    "std_error": float(std_errors[idx]),
                }
            )
        vib_idx = len(eps_seq) + 1
        rows.append(
            {
                "method": "vibrato",
                "eps": math.nan,
                "value": float(values[vib_idx]),
                "std_error": float(std_errors[vib_idx]),
            }
        )
        fd_idx = len(eps_seq) + 2
        rows.append(
            {
                "method": "différences finies",
                "eps": math.nan,
                "value": float(values[fd_idx]),
                "std_error": float(std_errors[fd_idx]),
            }
        )
        return pd.DataFrame(rows, columns=COLUMNS)

    z = jnp.asarray(
        np.random.default_rng(seed).standard_normal((n_paths, DIGITAL_N_STEPS))
    )
    k = DIGITAL_STRIKE
    rows = [
        _row(
            "naïf",
            math.nan,
            _pathwise(lambda p: (p[:, -1] > k).astype(p.dtype), z),
        )
    ]
    for eps in eps_seq:
        rows.append(
            _row(
                "lissé",
                eps,
                _pathwise(functools.partial(_smoothed, k=k, eps=eps), z),
            )
        )
    dt = DIGITAL_MATURITY / DIGITAL_N_STEPS
    rows.append(
        _row(
            "vibrato",
            math.nan,
            _pathwise(
                lambda p: vibrato_barrier(
                    p[:, -2], k, DIGITAL_RATE, 0.0, DIGITAL_SIGMA, dt
                ),
                z,
            ),
        )
    )
    h = DIGITAL_FD_BUMP_REL * DIGITAL_SPOT
    df = math.exp(-DIGITAL_RATE * DIGITAL_MATURITY)
    up = np.asarray(_paths(jnp.asarray(DIGITAL_SPOT + h), z)[:, -1] > k, dtype=float)
    dn = np.asarray(_paths(jnp.asarray(DIGITAL_SPOT - h), z)[:, -1] > k, dtype=float)
    rows.append(_row("différences finies", math.nan, df * (up - dn) / (2.0 * h)))
    return pd.DataFrame(rows, columns=COLUMNS)
