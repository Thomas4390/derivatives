"""
Model Strategy Pattern for AAD Engine
======================================

Encapsulates model-specific simulation logic behind a uniform interface,
replacing the duplicated _build_*_pricer() and _is_*() methods in AADEngine.

Each ModelStrategy knows:
- How to simulate paths (from key or from pre-generated normals)
- Model dimensionality (1 for GBM/Merton, 2 for stochastic vol)
- Whether the model has stochastic volatility
- Feller condition checks (for Heston-family models)

The StrategyRegistry maps Model instances to the correct Strategy via isinstance.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable, Protocol, runtime_checkable

import jax

if TYPE_CHECKING:
    from backend.core.interfaces import Model


# =============================================================================
# FREE HELPERS
# =============================================================================


def adjust_steps_for_feller(kappa: float, theta: float, alpha: float, n_steps: int) -> int:
    """Increase n_steps when Feller condition 2*kappa*theta > alpha^2 is violated.

    Shared by HestonStrategy and BatesStrategy.
    """
    if alpha <= 0:
        feller_ratio = float("inf")
    else:
        feller_ratio = 2 * kappa * theta / (alpha**2)
    if feller_ratio < 1.0:
        if not (0.0 < feller_ratio < 1.0):
            return n_steps
        try:
            adjusted = min(int(n_steps / feller_ratio), n_steps * 10)
        except (OverflowError, ValueError):
            adjusted = n_steps * 10
        return max(n_steps, adjusted)
    return n_steps


# =============================================================================
# ABSTRACT BASE: ModelStrategy
# =============================================================================


class ModelStrategy(ABC):
    """
    Abstract base for model-specific AAD simulation strategies.

    Concrete implementations delegate to the pure-functional JAX simulators
    in ``backend.engines.aad.*_simulator.py``.
    """

    # -- Abstract methods / properties ---------------------------------------

    @abstractmethod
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
        """Simulate paths from a PRNG key. Returns (n_paths, n_steps+1)."""

    @abstractmethod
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
        """Simulate paths from pre-generated normals. Returns (n_paths, n_steps+1)."""

    @property
    @abstractmethod
    def n_dims(self) -> int:
        """Number of Brownian dimensions (1 for GBM/Merton, 2 for Heston/Bates)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier, e.g. 'GBM', 'Heston'."""

    @classmethod
    @abstractmethod
    def from_model(cls, model: Model) -> ModelStrategy:
        """Construct a strategy from a domain Model instance."""

    # -- Default implementations ---------------------------------------------

    @property
    def is_stochastic_vol(self) -> bool:
        """True for Heston / Bates / GARCH-family models."""
        return False

    @property
    def is_gbm(self) -> bool:
        """True only for plain GBM."""
        return False

    def check_feller(self, n_steps: int) -> int:
        """
        Validate Feller condition and optionally increase n_steps.

        Default: no-op (return n_steps unchanged).
        Override in Heston/Bates strategies that need sub-stepping.
        """
        return n_steps

    def params_hash(self) -> int:
        """
        Hash of captured model parameters for caching.

        Strategies that capture parameters (Heston, etc.) should override.
        """
        return hash(self.name)


@runtime_checkable
class ExtendedSDECapable(Protocol):
    """Structural protocol for strategies supporting differentiable SDE sensitivities."""

    def simulate_extended(
        self,
        key: jax.Array,
        S0: float,
        r: float,
        q: float,
        T: float,
        n_steps: int,
        n_paths: int,
        *sde_args: float,
    ) -> jax.Array: ...

    @property
    def extended_param_names(self) -> tuple[str, ...]: ...

    def check_feller(self, n_steps: int) -> int: ...


class StochasticVolStrategy(ModelStrategy):
    """Base for models with stochastic variance (Heston, Bates).

    Subclasses must implement simulate_extended() and extended_param_names.
    """

    @property
    def is_stochastic_vol(self) -> bool:
        """True for stochastic-variance strategies."""
        return True

    @abstractmethod
    def simulate_extended(
        self, key, S0, r, q, T, n_steps, n_paths, *sde_args
    ) -> jax.Array:
        """Simulate with SDE params as explicit JAX-traceable positional args."""
        ...

    @property
    @abstractmethod
    def extended_param_names(self) -> tuple[str, ...]:
        """Names of SDE parameters for extended Greeks."""
        ...

    @abstractmethod
    def check_feller(self, n_steps: int) -> int:
        """Adjust n_steps for Feller condition."""
        ...


# =============================================================================
# REGISTRY
# =============================================================================


class StrategyRegistry:
    """
    Maps domain Model types to their AAD ModelStrategy.

    Strategies are registered in insertion order (OrderedDict) so that
    subclass checks (e.g. Bates before Heston) can be ordered correctly.

    Each instance gets its own copy of the default strategies to ensure
    isolation between engine instances and test runs.
    """

    _default_strategies: OrderedDict[type, type[ModelStrategy]] = OrderedDict()

    def __init__(self) -> None:
        self._strategies: OrderedDict[type, type[ModelStrategy]] = OrderedDict(
            self._default_strategies
        )

    @classmethod
    def register_default(
        cls, model_cls: type
    ) -> Callable[[type[ModelStrategy]], type[ModelStrategy]]:
        """
        Decorator that registers a strategy in the default (class-level) map.

        Usage::

            @StrategyRegistry.register_default(GBMModel)
            class GBMStrategy(ModelStrategy):
                ...
        """

        def decorator(strategy_cls: type[ModelStrategy]) -> type[ModelStrategy]:
            cls._default_strategies[model_cls] = strategy_cls
            return strategy_cls

        return decorator

    @classmethod
    def register(
        cls, model_cls: type
    ) -> Callable[[type[ModelStrategy]], type[ModelStrategy]]:
        """
        Class-level decorator for backward compatibility.

        Registers in the default map so all new instances pick it up.
        """

        def decorator(strategy_cls: type[ModelStrategy]) -> type[ModelStrategy]:
            cls._default_strategies[model_cls] = strategy_cls
            return strategy_cls

        return decorator

    def register_instance(
        self, model_cls: type, strategy_cls: type[ModelStrategy]
    ) -> None:
        """Register a strategy on this instance only (does not affect other instances)."""
        self._strategies[model_cls] = strategy_cls

    def _get(self, model: Model) -> ModelStrategy:
        """Instance-level lookup using this instance's strategy map."""
        for model_cls, strategy_cls in self._strategies.items():
            if isinstance(model, model_cls):
                return strategy_cls.from_model(model)
        raise ValueError(
            f"No strategy registered for {type(model).__name__}. "
            f"Known: {[c.__name__ for c in self._strategies]}"
        )

    @classmethod
    def get(cls, model: Model) -> ModelStrategy:
        """
        Look up and instantiate the correct strategy for *model*.

        Uses the class-level default strategies. For per-instance isolation,
        create a StrategyRegistry() instance and call instance_get() instead.
        """
        for model_cls, strategy_cls in cls._default_strategies.items():
            if isinstance(model, model_cls):
                return strategy_cls.from_model(model)
        raise ValueError(
            f"No strategy registered for {type(model).__name__}. "
            f"Known: {[c.__name__ for c in cls._default_strategies]}"
        )


# Backward-compat alias
ModelRegistry = StrategyRegistry


# =============================================================================
# RE-EXPORT strategies from subpackage
# (must be AFTER ModelStrategy is defined to avoid circular imports)
# =============================================================================

from backend.engines.aad.strategies import (  # noqa: E402
    BatesStrategy,
    GARCHStrategy,
    GBMStrategy,
    GJRGARCHStrategy,
    HestonStrategy,
    MertonStrategy,
    NGARCHStrategy,
)


# =============================================================================
# AUTO-REGISTRATION at module import time
# =============================================================================


def _register_builtin_strategies() -> None:
    """
    Register all built-in strategies. Called once at import time.

    Order matters: more-specific model types must be registered before
    their parent classes so that isinstance() checks resolve correctly.
    E.g. GJRGARCHModel before BaseGARCHModel, BatesModel before HestonModel.
    """
    from backend.models.bates import BatesModel
    from backend.models.garch import BaseGARCHModel, GJRGARCHModel, NGARCHModel
    from backend.models.gbm import GBMModel
    from backend.models.heston import HestonModel
    from backend.models.merton import MertonModel

    # Most-specific first
    StrategyRegistry.register_default(GJRGARCHModel)(GJRGARCHStrategy)
    StrategyRegistry.register_default(NGARCHModel)(NGARCHStrategy)
    StrategyRegistry.register_default(BaseGARCHModel)(
        GARCHStrategy
    )  # catches plain GARCHModel
    StrategyRegistry.register_default(BatesModel)(BatesStrategy)  # before HestonModel
    StrategyRegistry.register_default(MertonModel)(MertonStrategy)
    StrategyRegistry.register_default(HestonModel)(HestonStrategy)
    StrategyRegistry.register_default(GBMModel)(GBMStrategy)


_register_builtin_strategies()
