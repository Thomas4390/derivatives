"""Powered and capped power options (Esser 2003).

Part of the Haug exotic-options catalog; see the package overview in
``backend.instruments.exotic_advanced``.

Author: Thomas Vaudescal
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff

__all__ = [
    "PoweredOption",
    "CappedPowerOption",
]


# =============================================================================
# POWERED OPTION (Esser 2003, Haug 4.4.4)
# =============================================================================


@dataclass(frozen=True, slots=True)
class PoweredOption(Instrument):
    """
    Powered option (Esser 2003) on a single asset (Haug 4.4.4).

    The standard payoff is raised to an integer power: a call pays
    ``max(S_T - strike, 0) ** power``, a put ``max(strike - S_T, 0) ** power``.
    Priced by Haug's 4.10/4.11 binomial sum (distinct from the legacy
    :class:`~backend.instruments.exotic_options.PowerOption`, which powers the
    *asset* as ``max(S^i - X, 0)``).

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike ``X`` (> 0).
    maturity : float
        Time to expiration ``T`` (> 0).
    power : int
        Power ``i`` applied to the payoff (positive integer).
    is_call : bool
        True for call, False for put.
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    po = PoweredOption(strike=100.0, maturity=0.5, power=2)
    """

    strike: float
    maturity: float = field()
    power: int
    is_call: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if int(self.power) != self.power or self.power < 1:
            raise ValueError(f"power must be a positive integer, got {self.power}")

        object.__setattr__(self, "power", int(self.power))
        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "PoweredOption",
                "powered option uses the Esser/Haug 4.10-4.11 binomial sum",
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
        return f"powered_{opt}"

    def __repr__(self) -> str:
        opt = "Call" if self.is_call else "Put"
        return (
            f"PoweredOption({opt}, X={self.strike}, T={self.maturity}, "
            f"i={self.power})"
        )


# =============================================================================
# CAPPED POWER OPTION (Esser 2003, Haug 4.4.3)
# =============================================================================


@dataclass(frozen=True, slots=True)
class CappedPowerOption(Instrument):
    """
    Capped power option (Esser 2003) on a single asset (Haug 4.4.3).

    A standard power option whose payoff is capped at ``cap``: a call pays
    ``min(max(S_T ** power - strike, 0), cap)``, a put
    ``min(max(strike - S_T ** power, 0), cap)``. Relaxing ``cap -> inf`` recovers
    the standard power option (Haug 4.4.2). Priced by Haug's 4.8/4.9 closed form.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike ``X`` (> 0).
    maturity : float
        Time to expiration ``T`` (> 0).
    power : float
        Power ``i`` applied to the asset (> 0).
    cap : float
        Maximum payoff ``C`` (> 0; for a put, ``cap < strike``).
    is_call : bool
        True for call, False for put.
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    cp = CappedPowerOption(strike=100.0, maturity=0.5, power=2.0, cap=30.0)
    """

    strike: float
    maturity: float = field()
    power: float
    cap: float
    is_call: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.power <= 0:
            raise ValueError(f"power must be positive, got {self.power}")
        if self.cap <= 0:
            raise ValueError(f"cap must be positive, got {self.cap}")
        if not self.is_call and self.cap >= self.strike:
            raise ValueError(
                f"for a capped power put, cap must be < strike, got {self.cap} >= {self.strike}"
            )

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "CappedPowerOption",
                "capped power option uses the Esser/Haug 4.8-4.9 closed-form",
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
        return f"capped_power_{opt}"

    def __repr__(self) -> str:
        opt = "Call" if self.is_call else "Put"
        return (
            f"CappedPowerOption({opt}, X={self.strike}, T={self.maturity}, "
            f"i={self.power}, C={self.cap})"
        )
