"""
MC Error Estimation
===================

Standard error of the Monte Carlo price estimate.

Replaces the ~134-line ``_compute_stderr()`` method in AADEngine which
contained a full model-dispatch chain. With the Strategy pattern, the
estimator delegates path generation to ``strategy.simulate()``, making
it model-agnostic in ~30 lines.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from backend.engines.aad.pricer_factory import apply_payoff

if TYPE_CHECKING:
    from backend.engines.aad.discontinuity import PayoffSpec
    from backend.engines.aad.model_strategy import ModelStrategy


class ErrorEstimator:
    """Estimate Monte Carlo standard error via payoff sample variance."""

    @staticmethod
    def estimate_from_payoffs(
        payoffs: jax.Array, r: float, T: float, n_paths: int
    ) -> float:
        """Compute MC standard error from pre-computed payoffs (no re-simulation).

        Parameters
        ----------
        payoffs : jax.Array
            Raw (undiscounted) payoff values, shape ``(n_paths,)``.
        r, T : float
            Risk-free rate and time to maturity for discounting.
        n_paths : int
            Number of paths.

        Returns
        -------
        float
            Standard error of the MC price estimate.
        """
        discounted = jnp.exp(-r * T) * payoffs
        return float(jnp.std(discounted, ddof=1) / jnp.sqrt(n_paths))

    def estimate(
        self,
        strategy: ModelStrategy,
        spec: PayoffSpec,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
        n_paths: int,
        n_steps: int,
        seed: int,
    ) -> float:
        """Compute MC standard error = std(discounted payoffs) / sqrt(n_paths).

        Uses ``strategy.simulate()`` for path generation, so this works for
        all 7 model types without any isinstance dispatch.

        Parameters
        ----------
        strategy : ModelStrategy
            Encapsulates model-specific simulation logic.
        spec : PayoffSpec
            Payoff specification (fn, path_dependent flag, etc.).
        S0, sigma, r, q, T : float
            Market and pricing parameters.
        n_paths : int
            Number of Monte Carlo paths.
        n_steps : int
            Number of time steps per path.
        seed : int
            PRNG seed for reproducibility.

        Returns
        -------
        float
            Standard error of the MC price estimate.
        """
        key = jax.random.PRNGKey(seed)
        paths = strategy.simulate(key, S0, r, q, sigma, T, n_steps, n_paths)
        payoffs = apply_payoff(spec, paths)
        discounted = jnp.exp(-r * T) * payoffs
        return float(jnp.std(discounted, ddof=1) / jnp.sqrt(n_paths))
