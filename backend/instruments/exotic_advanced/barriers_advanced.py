"""Soft-, partial-time- and binary-barrier options (Hart-Ross, Heynen-Kat, Reiner-Rubinstein).

Part of the Haug exotic-options catalog; see the package overview in
``backend.instruments.exotic_advanced``.

Author: Thomas Vaudescal
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Self

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff

__all__ = [
    "SoftBarrierOption",
    "PartialTimeBarrierOption",
    "BinaryBarrierOption",
]


# =============================================================================
# SOFT-BARRIER OPTION (Hart-Ross 1994)
# =============================================================================


@dataclass(frozen=True, slots=True)
class SoftBarrierOption(Instrument):
    """
    Soft-barrier option (Hart-Ross 1994).

    The barrier is a *range* ``[lower, upper]`` rather than a single level; the
    option knocks in/out gradually as the underlying's extreme traverses the
    band. A call uses a soft DOWN band (below spot), a put a soft UP band. As
    ``upper -> lower`` it collapses to a standard barrier.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (> 0).
    lower : float
        Lower edge L of the soft band (> 0).
    upper : float
        Upper edge U of the soft band (>= lower).
    maturity : float
        Time to expiration in years (> 0).
    is_call : bool
        True for call (soft-down), False for put (soft-up).
    is_knock_in : bool
        True for knock-in, False for knock-out (default).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).
    """

    strike: float
    lower: float
    upper: float
    maturity: float = field()
    is_call: bool = True
    is_knock_in: bool = False
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.lower <= 0:
            raise ValueError(f"Lower edge must be positive, got {self.lower}")
        if self.upper < self.lower:
            raise ValueError(
                f"Upper edge must be >= lower, got upper={self.upper}, lower={self.lower}"
            )
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "SoftBarrierOption",
                "soft-barrier uses the Hart-Ross closed-form",
                path_dependent=True,
            ),
        )

    @property
    def payoff(self) -> Payoff:
        """An :class:`AnalyticalOnlyPayoff` (closed-form pricing only)."""
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        direction = "down" if self.is_call else "up"
        knock = "in" if self.is_knock_in else "out"
        opt = "call" if self.is_call else "put"
        return f"soft_barrier_{direction}_{knock}_{opt}"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        knock = "In" if self.is_knock_in else "Out"
        return (
            f"SoftBarrierOption({knock}{opt_type}, K={self.strike}, "
            f"L={self.lower}, U={self.upper}, T={self.maturity})"
        )


# =============================================================================
# PARTIAL-TIME BARRIER OPTION (Heynen-Kat 1994)
# =============================================================================

_PARTIAL_BARRIER_TYPES = frozenset(
    {"down_out_A", "up_out_A", "out_B1", "down_out_B2", "up_out_B2"}
)


@dataclass(frozen=True, slots=True)
class PartialTimeBarrierOption(Instrument):
    """
    Partial-time single-asset barrier option (Heynen-Kat 1994).

    The barrier ``barrier`` is only live over part of the option's life:

    - ``*_A`` (start) types monitor over ``[0, t1]``;
    - ``*_B1`` / ``*_B2`` (end) types monitor over ``[t1, T2]``. ``B1`` knocks on
      any touch (direction-agnostic); ``B2`` is directional (down/up-out).

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (> 0).
    barrier : float
        Barrier level H (> 0).
    t1 : float
        Monitoring-window boundary (``0 < t1 <= maturity``).
    maturity : float
        Time to expiration T2 in years (> 0).
    barrier_type : str
        One of ``down_out_A``, ``up_out_A``, ``out_B1``, ``down_out_B2``,
        ``up_out_B2``.
    is_call : bool
        True for call, False for put.
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).
    """

    strike: float
    barrier: float
    t1: float
    maturity: float = field()
    barrier_type: str = "out_B1"
    is_call: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.barrier <= 0:
            raise ValueError(f"Barrier must be positive, got {self.barrier}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.t1 <= self.maturity):
            raise ValueError(f"t1 must satisfy 0 < t1 <= maturity, got {self.t1}")
        if self.barrier_type not in _PARTIAL_BARRIER_TYPES:
            raise ValueError(
                f"barrier_type must be one of {sorted(_PARTIAL_BARRIER_TYPES)}, "
                f"got '{self.barrier_type}'"
            )

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "PartialTimeBarrierOption",
                "partial-time barrier uses the Heynen-Kat closed-form",
                path_dependent=True,
            ),
        )

    @property
    def payoff(self) -> Payoff:
        """An :class:`AnalyticalOnlyPayoff` (closed-form pricing only)."""
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        opt = "call" if self.is_call else "put"
        return f"partial_barrier_{self.barrier_type}_{opt}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_t1 = min(self.t1, new_maturity)
        return replace(self, t1=new_t1, maturity=new_maturity)

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        return (
            f"PartialTimeBarrierOption({self.barrier_type}{opt_type}, "
            f"K={self.strike}, H={self.barrier}, t1={self.t1}, "
            f"T2={self.maturity})"
        )


# =============================================================================
# BINARY-BARRIER OPTION (Reiner-Rubinstein 1991)
# =============================================================================

# Short labels for the 28 binary-barrier types (Haug 4.19.5, 1-indexed).
_BINARY_BARRIER_LABELS = (
    "down_in_cash_athit",
    "up_in_cash_athit",
    "down_in_asset_athit",
    "up_in_asset_athit",
    "down_in_cash_atexp",
    "up_in_cash_atexp",
    "down_in_asset_atexp",
    "up_in_asset_atexp",
    "down_out_cash",
    "up_out_cash",
    "down_out_asset",
    "up_out_asset",
    "down_in_cash_call",
    "up_in_cash_call",
    "down_in_asset_call",
    "up_in_asset_call",
    "down_in_cash_put",
    "up_in_cash_put",
    "down_in_asset_put",
    "up_in_asset_put",
    "down_out_cash_call",
    "up_out_cash_call",
    "down_out_asset_call",
    "up_out_asset_call",
    "down_out_cash_put",
    "up_out_cash_put",
    "down_out_asset_put",
    "up_out_asset_put",
)


@dataclass(frozen=True, slots=True)
class BinaryBarrierOption(Instrument):
    """
    Binary-barrier option (Reiner-Rubinstein 1991, one of 28 types).

    A barrier digital: pays a fixed ``cash`` amount (cash-or-nothing types) or
    one unit of the asset (asset-or-nothing types), contingent on the barrier
    ``barrier`` being hit (in) or not hit (out) and, for the strike-gated types,
    on the terminal spot relative to ``strike``. The ``binary_type`` integer
    (1..28) selects the exact variant per Haug's catalogue (4.19.5); see the
    ``BB_*`` constants in :mod:`backend.engines.exotic.binary_barrier`.

    For the asset-or-nothing types the ``cash`` field is ignored (the payout is
    the asset). For the asset-(at-hit) types 3 & 4 the payout equals the barrier
    level by construction.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price X (> 0). Parameterises every type; the strike-gated types
        (13..28) compare the terminal spot against it.
    barrier : float
        Barrier level H (> 0).
    cash : float
        Cash payout K for the cash-or-nothing types (>= 0; ignored otherwise).
    maturity : float
        Time to expiration in years (> 0).
    binary_type : int
        Binary-barrier type code, 1..28 (Haug 4.19.5).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    # Down-and-in cash-or-nothing call paying 15 if S_T > 102, given H=100 hit.
    bb = BinaryBarrierOption(102, 100, 15, 0.5, binary_type=13)
    """

    strike: float
    barrier: float
    cash: float
    maturity: float = field()
    binary_type: int
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.barrier <= 0:
            raise ValueError(f"Barrier must be positive, got {self.barrier}")
        if self.cash < 0:
            raise ValueError(f"Cash payout must be non-negative, got {self.cash}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (1 <= self.binary_type <= 28):
            raise ValueError(
                f"binary_type must be an integer in 1..28, got {self.binary_type}"
            )

        object.__setattr__(self, "binary_type", int(self.binary_type))
        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "BinaryBarrierOption",
                "binary-barrier uses the Reiner-Rubinstein closed-form",
                path_dependent=True,
            ),
        )

    @property
    def payoff(self) -> Payoff:
        """An :class:`AnalyticalOnlyPayoff` (closed-form pricing only)."""
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        return f"binary_barrier_{_BINARY_BARRIER_LABELS[self.binary_type - 1]}"

    def __repr__(self) -> str:
        label = _BINARY_BARRIER_LABELS[self.binary_type - 1]
        return (
            f"BinaryBarrierOption(#{self.binary_type} {label}, K={self.strike}, "
            f"H={self.barrier}, cash={self.cash}, T={self.maturity})"
        )
