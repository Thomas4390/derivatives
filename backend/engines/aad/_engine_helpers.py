"""Stateless helpers extracted from :class:`AADEngine` (ADR-C, 2026-06-21).

Pure functions with no engine state — independently testable. ``AADEngine``
methods delegate here, keeping the public API unchanged. Warning-emitting
helpers stay on the engine (their ``warnings.warn`` stacklevel is sensitive to
the call frame and must not move).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from backend.core.interfaces import Model
from backend.core.result_types import GreeksResult
from backend.greeks.analytic import (
    CHARM_SCALE,
    RHO_SCALE,
    THETA_SCALE,
    VANNA_SCALE,
    VEGA_SCALE,
    VETA_SCALE,
    VOLGA_SCALE,
)

if TYPE_CHECKING:
    import jax


def compute_n_steps(n_steps_config: int | None, T: float) -> int:
    """Resolve the number of time steps: explicit config, else ``max(252·T, 10)``."""
    if n_steps_config is not None:
        return n_steps_config
    return max(int(252 * T), 10)


def extract_sigma(model: Model) -> float:
    """Extract the volatility parameter for the pricer signature.

    - GBM/Merton: ``sigma``
    - Heston/Bates: ``sqrt(v0)``
    - GARCH family: ``sigma0`` (initial volatility)
    """
    params = model.get_parameters()
    if "sigma0" in params:
        return float(params["sigma0"])
    if "sigma" in params:
        return float(params["sigma"])
    # Heston/Bates: use sqrt(v0) as the effective vol for the pricer signature
    return float(params["v0"]) ** 0.5


def build_cached_gbm_pricer(
    payoff_fn: Callable,
    n_steps: int,
    n_paths: int,
    key: jax.Array,
    S0_ref: float,
    sigma_ref: float,
    r_ref: float,
    q_ref: float,
    T_ref: float,
) -> Callable:
    """Build a cached pricer for terminal payoffs.

    Pre-simulates paths once, rescales for S0/sigma/r/q bumps. Only valid for
    terminal payoffs (``spec.path_dependent == False``). ``T`` must equal
    ``T_ref`` (theta computed via a separate pricer).
    """
    import jax
    import jax.numpy as jnp

    from backend.engines.aad.jax_simulator import simulate_gbm

    ref_paths = simulate_gbm(
        key, S0_ref, r_ref, q_ref, sigma_ref, T_ref, n_steps, n_paths
    )
    ref_S_T = ref_paths[:, -1]

    @jax.jit
    def pricer(S0, sigma, r, q, T):
        log_scale = (
            jnp.log(S0)
            - jnp.log(S0_ref)
            + (r - q - 0.5 * sigma**2) * T
            - (r_ref - q_ref - 0.5 * sigma_ref**2) * T_ref
        )
        S_T_new = ref_S_T * jnp.exp(log_scale)
        return jnp.exp(-r * T) * jnp.mean(payoff_fn(S_T_new))

    return pricer


def scaled_greeks_result(
    *,
    price: Any,
    delta: Any,
    gamma: Any,
    vega: Any,
    theta: Any,
    rho: Any,
    vanna: Any,
    volga: Any,
    charm: Any,
    veta: Any,
    speed: Any,
) -> GreeksResult:
    """Package raw AAD sensitivities into a :class:`GreeksResult`.

    Single source of truth for the per-Greek display scaling (``*_SCALE``).
    ``price``/``delta``/``gamma``/``speed`` are unscaled; the rest are divided
    by their scale. All inputs are coerced via ``float`` (JAX scalars or
    Python floats), reproducing the four former inline constructions exactly.
    """
    return GreeksResult(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega) / VEGA_SCALE,
        theta=float(theta) / THETA_SCALE,
        rho=float(rho) / RHO_SCALE,
        vanna=float(vanna) / VANNA_SCALE,
        volga=float(volga) / VOLGA_SCALE,
        charm=float(charm) / CHARM_SCALE,
        veta=float(veta) / VETA_SCALE,
        speed=float(speed),
    )
