"""
Bates stochastic volatility + jumps strategy for AAD engine.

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


class BatesStrategy(StochasticVolStrategy):
    """
    Strategy for Bates stochastic volatility + jumps model.

    Captures all 5 Heston params plus 3 jump params.
    Returns only spot_paths from the (spot_paths, vol_paths) tuple.
    """

    def __init__(
        self,
        v0: float,
        kappa: float,
        theta: float,
        alpha: float,
        rho: float,
        lam: float,
        alpha_j: float,
        sigma_j: float,
        seed: int | None = None,
    ) -> None:
        self._v0 = v0
        self._kappa = kappa
        self._theta = theta
        self._xi = alpha
        self._rho = rho
        self._lambda_j = lam
        self._mu_j = alpha_j
        self._sigma_j = sigma_j
        self._seed = seed

    def _resolve_jump_key(
        self, Z: jax.Array, key_jumps: jax.Array | None = None
    ) -> jax.Array:
        """Resolve a deterministic PRNG key for Poisson jump draws."""
        if key_jumps is not None:
            return key_jumps
        if self._seed is not None:
            return jax.random.PRNGKey(self._seed)
        shape_seed = (Z.shape[0] * 1_000_003 + Z.shape[1]) & 0xFFFFFFFF
        return jax.random.PRNGKey(shape_seed)

    @classmethod
    def from_model(cls, model: Model) -> BatesStrategy:
        p = model.get_parameters()
        return cls(
            v0=float(p["v0"]),
            kappa=float(p["kappa"]),
            theta=float(p["theta"]),
            alpha=float(p["alpha"]),
            rho=float(p["rho"]),
            lam=float(p["lam"]),
            alpha_j=float(p["alpha_j"]),
            sigma_j=float(p["sigma_j"]),
        )

    @property
    def name(self) -> str:
        return "Bates"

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
        from backend.engines.aad.bates_simulator import simulate_bates

        spot_paths, _ = simulate_bates(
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
            self._lambda_j,
            self._mu_j,
            self._sigma_j,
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
        key_jumps: jax.Array | None = None,
    ) -> jax.Array:
        from backend.engines.aad.bates_simulator import simulate_bates_from_normals

        Z1 = Z[:, :, 0]
        Z2 = Z[:, :, 1]
        resolved_key = self._resolve_jump_key(Z, key_jumps)
        spot_paths, _ = simulate_bates_from_normals(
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
            resolved_key,
            self._lambda_j,
            self._mu_j,
            self._sigma_j,
        )
        return spot_paths

    def check_feller(self, n_steps: int) -> int:
        """Increase n_steps if Feller condition is violated."""
        return adjust_steps_for_feller(self._kappa, self._theta, self._xi, n_steps)

    def params_hash(self) -> int:
        return hash(
            (
                self.name,
                self._v0,
                self._kappa,
                self._theta,
                self._xi,
                self._rho,
                self._lambda_j,
                self._mu_j,
                self._sigma_j,
            )
        )

    @property
    def extended_param_names(self) -> tuple[str, ...]:
        return ("v0", "kappa", "theta", "alpha", "rho", "lam", "alpha_j", "sigma_j")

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
        lam: float,
        alpha_j: float,
        sigma_j: float,
    ) -> jax.Array:
        """Simulate Bates with SDE + jump params as explicit traceable args."""
        from backend.engines.aad.bates_simulator import simulate_bates

        spot_paths, _ = simulate_bates(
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
            lam,
            alpha_j,
            sigma_j,
        )
        return spot_paths
