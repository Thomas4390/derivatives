"""
GBM (Geometric Brownian Motion) strategy for AAD engine.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax

from backend.engines.aad.model_strategy import ModelStrategy

if TYPE_CHECKING:
    from backend.core.interfaces import Model


class GBMStrategy(ModelStrategy):
    """
    Strategy for Geometric Brownian Motion.

    GBM has no captured parameters — sigma is passed through the pricer
    call (it comes from model.get_parameters() at call time). This strategy
    simply delegates to the JIT-compiled simulators in jax_simulator.py.
    """

    @property
    def name(self) -> str:
        return "GBM"

    @property
    def n_dims(self) -> int:
        return 1

    @property
    def is_gbm(self) -> bool:
        return True

    @classmethod
    def from_model(cls, model: Model) -> GBMStrategy:
        """GBM captures no model-specific params; returns a plain instance."""
        return cls()

    def simulate(
        self,
        key: jax.Array,
        S0: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        n_steps: int,
        n_paths: int,
    ) -> jax.Array:
        """Delegate to jax_simulator.simulate_gbm."""
        from backend.engines.aad.jax_simulator import simulate_gbm

        return simulate_gbm(key, S0, r, q, sigma, T, n_steps, n_paths)

    def simulate_from_normals(
        self,
        Z: jax.Array,
        S0: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        n_steps: int,
    ) -> jax.Array:
        """
        Delegate to jax_simulator.simulate_gbm_from_normals.

        Z may be (n_paths, n_steps) or (n_paths, n_steps, n_dims).
        GBM uses only the first dimension, so we squeeze if 3-D.
        """
        from backend.engines.aad.jax_simulator import simulate_gbm_from_normals

        if Z.ndim == 3:
            Z = Z[:, :, 0]
        return simulate_gbm_from_normals(Z, S0, r, q, sigma, T, n_steps)
