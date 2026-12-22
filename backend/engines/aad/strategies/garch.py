"""
GARCH-family strategies for AAD engine.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax

from backend.engines.aad.model_strategy import ModelStrategy

if TYPE_CHECKING:
    from backend.core.interfaces import Model


class GARCHStrategy(ModelStrategy):
    """
    Strategy for plain GARCH(1,1) model.

    Captures sigma0, omega, alpha, beta. Returns only spot_paths.
    """

    def __init__(
        self,
        sigma0: float,
        omega: float,
        alpha: float,
        beta: float,
    ) -> None:
        self._sigma0 = sigma0
        self._omega = omega
        self._alpha = alpha
        self._beta = beta

    @classmethod
    def from_model(cls, model: Model) -> GARCHStrategy:
        p = model.get_parameters()
        return cls(
            sigma0=float(p["sigma0"]),
            omega=float(p["omega"]),
            alpha=float(p["alpha"]),
            beta=float(p["beta"]),
        )

    @property
    def name(self) -> str:
        return "GARCH"

    @property
    def n_dims(self) -> int:
        return 1

    @property
    def is_stochastic_vol(self) -> bool:
        return True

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
        from backend.engines.aad.garch_simulator import simulate_garch

        spot_paths, _ = simulate_garch(
            key,
            S0,
            sigma,
            self._omega,
            self._alpha,
            self._beta,
            r,
            q,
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
        from backend.engines.aad.garch_simulator import simulate_garch_from_normals

        if Z.ndim == 3:
            Z = Z[:, :, 0]
        spot_paths, _ = simulate_garch_from_normals(
            Z,
            S0,
            sigma,
            self._omega,
            self._alpha,
            self._beta,
            r,
            q,
            T,
            n_steps,
        )
        return spot_paths

    def params_hash(self) -> int:
        return hash((self.name, self._sigma0, self._omega, self._alpha, self._beta))


class NGARCHStrategy(ModelStrategy):
    """
    Strategy for NGARCH (Nonlinear Asymmetric GARCH) model.

    Captures sigma0, omega, alpha, beta, gamma. Returns only spot_paths.
    """

    def __init__(
        self,
        sigma0: float,
        omega: float,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> None:
        self._sigma0 = sigma0
        self._omega = omega
        self._alpha = alpha
        self._beta = beta
        self._theta = gamma

    @classmethod
    def from_model(cls, model: Model) -> NGARCHStrategy:
        p = model.get_parameters()
        return cls(
            sigma0=float(p["sigma0"]),
            omega=float(p["omega"]),
            alpha=float(p["alpha"]),
            beta=float(p["beta"]),
            gamma=float(p["gamma"]),
        )

    @property
    def name(self) -> str:
        return "NGARCH"

    @property
    def n_dims(self) -> int:
        return 1

    @property
    def is_stochastic_vol(self) -> bool:
        return True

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
        from backend.engines.aad.garch_simulator import simulate_ngarch

        spot_paths, _ = simulate_ngarch(
            key,
            S0,
            sigma,
            self._omega,
            self._alpha,
            self._beta,
            self._theta,
            r,
            q,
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
        from backend.engines.aad.garch_simulator import simulate_ngarch_from_normals

        if Z.ndim == 3:
            Z = Z[:, :, 0]
        spot_paths, _ = simulate_ngarch_from_normals(
            Z,
            S0,
            sigma,
            self._omega,
            self._alpha,
            self._beta,
            self._theta,
            r,
            q,
            T,
            n_steps,
        )
        return spot_paths

    def params_hash(self) -> int:
        return hash(
            (
                self.name,
                self._sigma0,
                self._omega,
                self._alpha,
                self._beta,
                self._theta,
            )
        )


class GJRGARCHStrategy(ModelStrategy):
    """
    Strategy for GJR-GARCH model.

    Captures sigma0, omega, alpha, beta, gamma. Returns only spot_paths.
    """

    def __init__(
        self,
        sigma0: float,
        omega: float,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> None:
        self._sigma0 = sigma0
        self._omega = omega
        self._alpha = alpha
        self._beta = beta
        self._gamma = gamma

    @classmethod
    def from_model(cls, model: Model) -> GJRGARCHStrategy:
        p = model.get_parameters()
        return cls(
            sigma0=float(p["sigma0"]),
            omega=float(p["omega"]),
            alpha=float(p["alpha"]),
            beta=float(p["beta"]),
            gamma=float(p["gamma"]),
        )

    @property
    def name(self) -> str:
        return "GJR-GARCH"

    @property
    def n_dims(self) -> int:
        return 1

    @property
    def is_stochastic_vol(self) -> bool:
        return True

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
        from backend.engines.aad.garch_simulator import simulate_gjr_garch

        spot_paths, _ = simulate_gjr_garch(
            key,
            S0,
            sigma,
            self._omega,
            self._alpha,
            self._beta,
            self._gamma,
            r,
            q,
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
        from backend.engines.aad.garch_simulator import simulate_gjr_garch_from_normals

        if Z.ndim == 3:
            Z = Z[:, :, 0]
        spot_paths, _ = simulate_gjr_garch_from_normals(
            Z,
            S0,
            sigma,
            self._omega,
            self._alpha,
            self._beta,
            self._gamma,
            r,
            q,
            T,
            n_steps,
        )
        return spot_paths

    def params_hash(self) -> int:
        return hash(
            (
                self.name,
                self._sigma0,
                self._omega,
                self._alpha,
                self._beta,
                self._gamma,
            )
        )
