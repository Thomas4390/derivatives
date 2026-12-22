"""
Merton jump-diffusion strategy for AAD engine.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax

from backend.engines.aad.model_strategy import ModelStrategy

if TYPE_CHECKING:
    from backend.core.interfaces import Model


class MertonStrategy(ModelStrategy):
    """
    Strategy for Merton jump-diffusion model.

    Captures sigma and the 3 jump parameters (lam, alpha_j, sigma_j).
    In ``simulate()``, ``key`` is split internally for diffusion and jump draws
    so ``AADEngine.seed`` controls both streams. In ``simulate_from_normals()``,
    an explicit ``key_jumps`` may be supplied; otherwise a deterministic key is
    derived from ``seed`` or ``Z.shape``.
    """

    def __init__(
        self,
        sigma: float,
        lam: float,
        alpha_j: float,
        sigma_j: float,
        seed: int | None = None,
    ) -> None:
        self._sigma = sigma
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
    def from_model(cls, model: Model) -> MertonStrategy:
        p = model.get_parameters()
        return cls(
            sigma=float(p["sigma"]),
            lam=float(p["lam"]),
            alpha_j=float(p["alpha_j"]),
            sigma_j=float(p["sigma_j"]),
        )

    @property
    def name(self) -> str:
        return "Merton"

    @property
    def n_dims(self) -> int:
        return 1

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
        from backend.engines.aad.merton_simulator import simulate_merton

        return simulate_merton(
            key,
            S0,
            r,
            q,
            sigma,
            T,
            n_steps,
            n_paths,
            self._lambda_j,
            self._mu_j,
            self._sigma_j,
        )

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
        from backend.engines.aad.merton_simulator import simulate_merton_from_normals

        if Z.ndim == 3:
            Z = Z[:, :, 0]
        resolved_key = self._resolve_jump_key(Z, key_jumps)
        return simulate_merton_from_normals(
            Z,
            S0,
            r,
            q,
            sigma,
            T,
            n_steps,
            resolved_key,
            self._lambda_j,
            self._mu_j,
            self._sigma_j,
        )

    def params_hash(self) -> int:
        return hash((self.name, self._sigma, self._lambda_j, self._mu_j, self._sigma_j))
