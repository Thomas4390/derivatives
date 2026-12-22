"""
Heston stochastic volatility strategy for AAD engine.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax

from backend.engines.aad.model_strategy import (
    StochasticVolStrategy,
    adjust_steps_for_feller,
)

if TYPE_CHECKING:
    from backend.core.interfaces import Model


class HestonStrategy(StochasticVolStrategy):
    """
    Strategy for Heston stochastic volatility model.

    Captures all 5 Heston parameters (v0, kappa, theta, alpha, rho).
    Returns only spot_paths from the (spot_paths, vol_paths) tuple.
    """

    def __init__(
        self,
        v0: float,
        kappa: float,
        theta: float,
        alpha: float,
        rho: float,
    ) -> None:
        self._v0 = v0
        self._kappa = kappa
        self._theta = theta
        self._xi = alpha
        self._rho = rho

    @classmethod
    def from_model(cls, model: Model) -> HestonStrategy:
        p = model.get_parameters()
        return cls(
            v0=float(p["v0"]),
            kappa=float(p["kappa"]),
            theta=float(p["theta"]),
            alpha=float(p["alpha"]),
            rho=float(p["rho"]),
        )

    @property
    def name(self) -> str:
        return "Heston"

    @property
    def n_dims(self) -> int:
        return 2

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
        from backend.engines.aad.heston_simulator import simulate_heston

        spot_paths, _ = simulate_heston(
            key,
            S0,
            self._v0,
            r,
            q,
            self._kappa,
            self._theta,
            self._xi,
            self._rho,
            T,
            n_steps,
            n_paths,
        )
        return spot_paths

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
        from backend.engines.aad.heston_simulator import simulate_heston_from_normals

        Z1 = Z[:, :, 0]
        Z2 = Z[:, :, 1]
        spot_paths, _ = simulate_heston_from_normals(
            Z1,
            Z2,
            S0,
            self._v0,
            r,
            q,
            self._kappa,
            self._theta,
            self._xi,
            self._rho,
            T,
            n_steps,
        )
        return spot_paths

    def check_feller(self, n_steps: int) -> int:
        """Increase n_steps if Feller condition is violated."""
        return adjust_steps_for_feller(self._kappa, self._theta, self._xi, n_steps)

    def params_hash(self) -> int:
        return hash(
            (self.name, self._v0, self._kappa, self._theta, self._xi, self._rho)
        )

    @property
    def extended_param_names(self) -> tuple[str, ...]:
        return ("v0", "kappa", "theta", "alpha", "rho")

    def simulate_extended(
        self,
        key: jax.Array,
        S0: float,
        r: float,
        q: float,
        T: float,
        n_steps: int,
        n_paths: int,
        v0: float,
        kappa: float,
        theta: float,
        alpha: float,
        rho: float,
    ) -> jax.Array:
        """Simulate Heston with SDE params as explicit traceable args."""
        from backend.engines.aad.heston_simulator import simulate_heston

        spot_paths, _ = simulate_heston(
            key,
            S0,
            v0,
            r,
            q,
            kappa,
            theta,
            alpha,
            rho,
            T,
            n_steps,
            n_paths,
        )
        return spot_paths
