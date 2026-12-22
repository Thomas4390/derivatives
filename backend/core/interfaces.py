"""
Core Interfaces
===============

Abstract base classes and capability protocols defining the three pillars
of the pricing architecture:
- Instrument & Payoff (the "What"): Financial contracts and payoffs
- Model (the "Physics"): Stochastic dynamics
- PricingEngine (the "How"): Numerical methods

This module has **zero** upward dependencies on ``backend.instruments``,
``backend.models``, or ``backend.engines``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import is_dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from backend.core.market import MarketEnvironment
    from backend.core.result_types import (
        ExerciseStyle,
        GreeksResult,
        PricingCapability,
        PricingResult,
    )


# =============================================================================
# MEASURE ENUM (canonical definition)
# =============================================================================


class Measure(Enum):
    """Probability measure for simulation/pricing.

    Canonical members: PHYSICAL, RISK_NEUTRAL
    Backward-compat aliases: P, Q, P_MEASURE, Q_MEASURE
    """

    PHYSICAL = "physical"
    RISK_NEUTRAL = "risk_neutral"
    P = "physical"
    Q = "risk_neutral"
    P_MEASURE = "physical"
    Q_MEASURE = "risk_neutral"


# =============================================================================
# CAPABILITY PROTOCOLS (structural, @runtime_checkable)
# =============================================================================


@runtime_checkable
class Priceable(Protocol):
    """Structural type for anything that can be priced.

    Both ``Instrument`` and ``StructuredProduct`` satisfy this protocol.
    Used by ``EngineRegistry``, ``GreeksCalculator``, and ``Portfolio``
    to accept any priceable contract without coupling to a specific ABC.
    """

    @property
    def maturity(self) -> float: ...


@runtime_checkable
class CharacteristicFunctionCapable(Protocol):
    """Model that supports Fourier/FFT pricing via characteristic function."""

    def characteristic_function(
        self, u: complex, s0: float, t: float, r: float, q: float = 0.0
    ) -> complex: ...


@runtime_checkable
class SDECapable(Protocol):
    """Model that exposes continuous-time SDE drift and diffusion."""

    def drift(self, s: float, v: float, t: float, r: float, q: float) -> float: ...

    def diffusion(self, s: float, v: float, t: float) -> float: ...


@runtime_checkable
class SimulatorCapable(Protocol):
    """Model that can create a Monte Carlo simulator."""

    def create_simulator(self, **kwargs: Any) -> Any: ...


@runtime_checkable
class VolBumpable(Protocol):
    """Model whose initial volatility can be inspected and bumped."""

    @property
    def initial_vol(self) -> float: ...

    def with_bumped_vol(self, bump: float, *, parallel_theta: bool = False) -> Self: ...


@runtime_checkable
class GreeksCapable(Protocol):
    """Engine capable of computing Greeks directly alongside pricing."""

    def greeks(
        self,
        instrument: Priceable,
        model: Model,
        market: MarketEnvironment,
    ) -> GreeksResult: ...


class VectorizedCFMixin:
    """Default ``characteristic_function_vectorized`` delegating to scalar CF."""

    __slots__ = ()

    def characteristic_function_vectorized(
        self, u: np.ndarray, s0: float, t: float, r: float, q: float = 0.0
    ) -> np.ndarray:
        return eval_cf_vectorized(self, u, s0, t, r, q)


def eval_cf_vectorized(
    model: Any,
    u: np.ndarray,
    s0: float,
    t: float,
    r: float,
    q: float = 0.0,
) -> np.ndarray:
    """Evaluate a model's characteristic function across an array ``u``.

    Uses ``model.characteristic_function_vectorized`` when defined (fast path
    for built-in Numba/vectorized models), falling back transparently to
    ``model.characteristic_function`` (vectorized if accepted, else elementwise)
    for custom user-defined ``Model`` subclasses.
    """
    vec_fn = getattr(model, "characteristic_function_vectorized", None)
    if (
        vec_fn is not None
        and getattr(vec_fn, "__func__", None)
        is not VectorizedCFMixin.characteristic_function_vectorized
    ):
        return np.asarray(vec_fn(u, s0, t, r, q), dtype=np.complex128)
    try:
        out = np.asarray(model.characteristic_function(u, s0, t, r, q), dtype=np.complex128)
        if out.shape == u.shape:
            return out
    except (TypeError, ValueError):
        pass
    return np.array(
        [model.characteristic_function(complex(ui), s0, t, r, q) for ui in u],
        dtype=np.complex128,
    )


# Runtime imports after Protocol/Enum declarations to avoid circular init
# when ``backend.core.market`` or ``backend.core.result_types`` load first.
from backend.core.market import MarketEnvironment as _MarketEnvironment  # noqa: F401
from backend.core.result_types import (
    ExerciseStyle,
    PricingCapability,
    PricingResult,
)


# =============================================================================
# PILLAR 1: PAYOFF (The Contract Terms)
# =============================================================================


def _validate_terminal_spots(spot: np.ndarray | float) -> np.ndarray:
    """Validate 1D terminal spot array without importing ``instruments``."""
    spot_arr = np.atleast_1d(np.asarray(spot, dtype=np.float64))
    if np.any(~np.isfinite(spot_arr)):
        raise ValueError("Spot prices must be finite (no NaN or Inf)")
    if np.any(spot_arr < 0):
        raise ValueError("Spot prices must be non-negative")
    return spot_arr


class Payoff(ABC):
    """
    Atomic payoff function.

    The Payoff knows the contractual rules but NOTHING about:
    - Market data (spot, rates)
    - Stochastic dynamics
    - Pricing method

    Subclasses should inherit from :class:`TerminalPayoff` (1D terminal spot)
    or :class:`PathPayoff` (2D price paths).
    """

    __slots__ = ()

    @abstractmethod
    def __call__(self, spot: np.ndarray) -> np.ndarray:
        """Evaluate payoff on terminal spot prices (or paths for PathPayoff)."""

    @property
    @abstractmethod
    def is_path_dependent(self) -> bool:
        """Whether payoff depends on full path (vs terminal only)."""

    @property
    def is_callable_payoff(self) -> bool:
        """Whether ``__call__`` evaluates a real payoff (False for markers)."""
        return True

    def _as_legs(self) -> tuple[tuple[float, Payoff], ...]:
        """Return this payoff as weighted legs for portfolio algebra."""
        return ((1.0, self),)

    # ----- Portfolio algebra operators -----

    def __add__(self, other: object) -> Any:
        """Payoff + Payoff -> CompositePayoff."""
        if isinstance(other, Payoff):
            return CompositePayoff(list(self._as_legs()) + list(other._as_legs()))
        return NotImplemented

    def __radd__(self, other: object) -> Any:
        if other == 0:
            return self
        return NotImplemented

    def __sub__(self, other: object) -> Any:
        """Payoff - Payoff -> CompositePayoff."""
        if isinstance(other, Payoff):
            neg_right = [(-w, p) for w, p in other._as_legs()]
            return CompositePayoff(list(self._as_legs()) + neg_right)
        return NotImplemented

    def __mul__(self, scalar: object) -> Any:
        """Payoff * scalar -> CompositePayoff."""
        if isinstance(scalar, (int, float)) and not isinstance(scalar, bool):
            s = float(scalar)
            return CompositePayoff([(w * s, p) for w, p in self._as_legs()])
        return NotImplemented

    def __rmul__(self, scalar: object) -> Any:
        """scalar * Payoff -> CompositePayoff."""
        return self.__mul__(scalar)

    def __neg__(self) -> Payoff:
        """-Payoff -> CompositePayoff with weight -1."""
        return CompositePayoff([(-w, p) for w, p in self._as_legs()])


class TerminalPayoff(Payoff):
    """Payoff evaluated solely on terminal spot prices ``S_T`` (1D array)."""

    __slots__ = ()

    @property
    def is_path_dependent(self) -> bool:
        return False


class PathPayoff(Payoff):
    """Payoff evaluated on simulated price paths ``(n_paths, n_steps + 1)``."""

    __slots__ = ()

    @property
    def is_path_dependent(self) -> bool:
        return True

    def evaluate_paths(self, paths: np.ndarray) -> np.ndarray:
        """Explicit 2D-path evaluation alias for ``__call__``."""
        return self(paths)


class CompositePayoff(TerminalPayoff):
    """
    Immutable weighted sum of terminal payoffs for multi-leg strategies.

    Defined in ``backend.core`` so :class:`Payoff` algebra has zero upward
    dependency on ``backend.instruments``. Re-exported from
    ``backend.instruments.payoffs``.
    """

    __slots__ = ("_legs",)
    _legs: tuple[tuple[float, Payoff], ...]

    def __init__(self, legs: Iterable[tuple[int | float, Payoff]]) -> None:
        normalized = tuple((float(w), p) for w, p in legs)
        if not normalized:
            raise ValueError("CompositePayoff requires at least one leg")
        if any(p.is_path_dependent for _, p in normalized):
            raise ValueError(
                "CompositePayoff supports only terminal (spot-dependent) legs; "
                "a path-dependent leg has no terminal-spot payoff here."
            )
        if any(not p.is_callable_payoff for _, p in normalized):
            raise ValueError(
                "CompositePayoff cannot combine non-callable analytical-only marker payoffs."
            )
        object.__setattr__(self, "_legs", normalized)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            f"CompositePayoff is immutable; cannot set attribute {name!r}"
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError(
            f"CompositePayoff is immutable; cannot delete attribute {name!r}"
        )

    def _as_legs(self) -> tuple[tuple[float, Payoff], ...]:
        return self._legs

    @property
    def legs(self) -> tuple[tuple[float, Payoff], ...]:
        """Immutable tuple of ``(weight, payoff)`` pairs."""
        return self._legs

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        spot_arr = _validate_terminal_spots(spot)
        result = np.zeros_like(spot_arr)
        for weight, payoff in self._legs:
            result += weight * payoff(spot_arr)
        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CompositePayoff):
            return NotImplemented
        return self._legs == other._legs

    def __hash__(self) -> int:
        return hash(self._legs)

    def __repr__(self) -> str:
        legs_str = ", ".join(f"{w}*{p}" for w, p in self._legs)
        return f"CompositePayoff([{legs_str}])"


# =============================================================================
# PILLAR 1: INSTRUMENT (The "What")
# =============================================================================


class Instrument(ABC):
    """
    Financial contract = Payoff + Exercise Style + Maturity.

    Instruments are IMMUTABLE after construction.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def payoff(self) -> Payoff:
        """The payoff function."""

    @property
    @abstractmethod
    def exercise_style(self) -> ExerciseStyle:
        """When the payoff can be triggered."""

    @property
    @abstractmethod
    def maturity(self) -> float:
        """Time to expiration in years."""

    @property
    def is_european(self) -> bool:
        """True if European exercise."""
        return self.exercise_style == ExerciseStyle.EUROPEAN

    @property
    def is_american(self) -> bool:
        """True if American exercise."""
        return self.exercise_style == ExerciseStyle.AMERICAN

    @property
    def is_bermudan(self) -> bool:
        """True if Bermudan exercise."""
        return self.exercise_style == ExerciseStyle.BERMUDAN

    def with_maturity(self, new_maturity: float) -> Self:
        """Return a copy of this instrument with ``maturity`` set to ``new_maturity``.

        Used by finite-difference theta/charm/color/veta calculators so they
        work polymorphically across every instrument without ``isinstance``
        chains. Dataclass instruments inherit this automatically via
        ``dataclasses.replace``; non-dataclass subclasses should override.
        """
        inst: Any = self
        if is_dataclass(inst):
            replace_fn: Any = replace
            out: Self = replace_fn(inst, maturity=new_maturity)
            return out
        raise NotImplementedError(
            f"{type(self).__name__} does not implement with_maturity()"
        )


# =============================================================================
# PILLAR 2: MODEL (The "Physics")
# =============================================================================


class Model(ABC):
    """
    Stochastic model for asset dynamics.

    The Model knows the mathematics of randomness but NOTHING about:
    - What a "Call" or "Put" is
    - How to price an option

    Models are IMMUTABLE after construction (frozen dataclasses).

    Optional capabilities are advertised structurally via the
    ``@runtime_checkable`` protocols above:
    - :class:`CharacteristicFunctionCapable`
    - :class:`SDECapable`
    - :class:`SimulatorCapable`
    - :class:`VolBumpable`
    """

    __slots__ = ()

    @property
    def model_id(self) -> str:
        """Canonical lowercase model identifier used by registries.

        Distinct from the human-readable display ``name``. Concrete models
        override this with a stable key (e.g. ``'gbm'``, ``'heston'``,
        ``'bates'``, ``'heston_nandi'``).
        """
        return self.name.lower().replace(" ", "_")

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name."""

    @property
    @abstractmethod
    def supported_engines(self) -> list[PricingCapability]:
        """Which pricing methods this model supports."""

    @abstractmethod
    def get_parameters(self) -> dict[str, Any]:
        """Return model parameters as dictionary."""


# =============================================================================
# PILLAR 3: ENGINE (The "How")
# =============================================================================


class PricingEngine(ABC):
    """
    Numerical method for option valuation.

    The Engine is the ONLY component that bridges:
    - Priceable contract (Instrument or StructuredProduct)
    - Model (stochastic dynamics)
    - MarketEnvironment (market conditions)

    Engines are STATELESS calculators.
    """

    @property
    @abstractmethod
    def capability(self) -> PricingCapability:
        """What type of engine this is."""

    @property
    @abstractmethod
    def supported_exercises(self) -> list[ExerciseStyle]:
        """Which exercise styles this engine can handle."""

    @abstractmethod
    def price(
        self,
        instrument: Priceable,
        model: Model,
        market: MarketEnvironment,
    ) -> PricingResult:
        """Price a contract under a model and market environment."""

    def can_price(self, instrument: Priceable, model: Model) -> bool:
        """Check if this engine can price the given contract/model pair."""
        if not isinstance(instrument, Instrument):
            return False
        return (
            self.capability in model.supported_engines
            and instrument.exercise_style in self.supported_exercises
        )
