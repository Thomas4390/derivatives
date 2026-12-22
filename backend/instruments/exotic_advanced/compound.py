"""Compound option / option on an option (Geske 1979).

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

__all__ = ["CompoundOption"]


@dataclass(frozen=True, slots=True)
class CompoundOption(Instrument):
    """
    Compound option (option on an option, Geske 1979) on a single asset.

    The underlying is itself a vanilla option (strike ``strike1``, expiry
    ``maturity``). At the compound expiry ``t1`` the holder may take a position
    in that underlying option for the compound strike ``strike2``. Four types via
    ``is_call_on`` (the compound) and ``is_call_underlying`` (the underlying):
    call-on-call, put-on-call, call-on-put, put-on-put. Priced by the Geske
    (1979) closed form (Haug 4.13), whose critical asset price at ``t1`` is found
    by a safeguarded bisection.

    Immutable after construction.

    Parameters
    ----------
    strike1 : float
        Strike of the underlying option ``K1`` (> 0).
    strike2 : float
        Strike of the compound option ``K2`` (> 0), paid/received at ``t1``.
    t1 : float
        Compound expiry (``0 < t1 < maturity``).
    maturity : float
        Underlying-option expiry ``T2`` (> 0).
    is_call_on : bool
        The compound option is a call-on (True) or put-on (False).
    is_call_underlying : bool
        The underlying option is a call (True) or put (False).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    poc = CompoundOption(520, 50, 0.25, 0.5, is_call_on=False, is_call_underlying=True)
    """

    strike1: float
    strike2: float
    t1: float
    maturity: float = field()
    is_call_on: bool = True
    is_call_underlying: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike1 <= 0:
            raise ValueError(f"Underlying strike must be positive, got {self.strike1}")
        if self.strike2 <= 0:
            raise ValueError(f"Compound strike must be positive, got {self.strike2}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.t1 < self.maturity):
            raise ValueError(f"t1 must satisfy 0 < t1 < maturity, got {self.t1}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "CompoundOption",
                "compound option uses the Geske closed-form",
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
        on = "call" if self.is_call_on else "put"
        under = "call" if self.is_call_underlying else "put"
        return f"compound_{on}_on_{under}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_t1 = (
            self.t1
            if self.t1 < new_maturity
            else self.t1 * (new_maturity / self.maturity)
        )
        return replace(self, t1=new_t1, maturity=new_maturity)

    def __repr__(self) -> str:
        on = "Call" if self.is_call_on else "Put"
        under = "Call" if self.is_call_underlying else "Put"
        return (
            f"CompoundOption({on}On{under}, K1={self.strike1}, "
            f"K2={self.strike2}, t1={self.t1}, T2={self.maturity})"
        )
