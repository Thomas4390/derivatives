"""Complex chooser option (Rubinstein 1991).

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

__all__ = ["ComplexChooserOption"]


@dataclass(frozen=True, slots=True)
class ComplexChooserOption(Instrument):
    """
    Complex chooser option (Rubinstein 1991) on a single asset.

    At the choice date ``choice_time`` the holder decides whether the option
    becomes a call (strike ``call_strike``, maturity ``call_maturity``) or a put
    (strike ``put_strike``, maturity ``put_maturity``); the call and put may
    differ in BOTH strike and maturity. Priced by the Rubinstein (1991) closed
    form (Haug 4.12.2), whose critical asset price at the choice date is found by
    a safeguarded bisection. When the two legs share a strike and a maturity the
    price collapses to the simple chooser.

    Immutable after construction.

    Parameters
    ----------
    call_strike : float
        Strike of the call leg ``Kc`` (> 0).
    put_strike : float
        Strike of the put leg ``Kp`` (> 0).
    call_maturity : float
        Time to maturity of the call leg ``Tc`` (> choice_time).
    put_maturity : float
        Time to maturity of the put leg ``Tp`` (> choice_time).
    choice_time : float
        Choice date ``t`` (``0 < t < min(call_maturity, put_maturity)``).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    cc = ComplexChooserOption(55, 48, 0.5, 0.5833, 0.25)
    """

    call_strike: float
    put_strike: float
    call_maturity: float
    put_maturity: float
    choice_time: float
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.call_strike <= 0:
            raise ValueError(f"Call strike must be positive, got {self.call_strike}")
        if self.put_strike <= 0:
            raise ValueError(f"Put strike must be positive, got {self.put_strike}")
        if self.call_maturity <= 0:
            raise ValueError(
                f"Call maturity must be positive, got {self.call_maturity}"
            )
        if self.put_maturity <= 0:
            raise ValueError(f"Put maturity must be positive, got {self.put_maturity}")
        if not (0 < self.choice_time < min(self.call_maturity, self.put_maturity)):
            raise ValueError(
                "choice_time must satisfy 0 < choice_time < min(call_maturity, "
                f"put_maturity), got {self.choice_time}"
            )

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "ComplexChooserOption",
                "complex chooser uses the Rubinstein closed-form",
            ),
        )

    @property
    def maturity(self) -> float:
        """Time to expiration (the longer of the two legs) -- Instrument interface."""
        return max(self.call_maturity, self.put_maturity)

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
        return "complex_chooser"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        ratio = new_maturity / self.maturity
        if self.call_maturity >= self.put_maturity:
            new_call_mat = new_maturity
            new_put_mat = self.put_maturity * ratio
        else:
            new_call_mat = self.call_maturity * ratio
            new_put_mat = new_maturity
        min_leg = min(new_call_mat, new_put_mat)
        new_choice = min(self.choice_time * ratio, min_leg * (1.0 - 1e-12))
        return replace(
            self,
            call_maturity=new_call_mat,
            put_maturity=new_put_mat,
            choice_time=new_choice,
        )

    def __repr__(self) -> str:
        return (
            f"ComplexChooserOption(Kc={self.call_strike}, Kp={self.put_strike}, "
            f"Tc={self.call_maturity}, Tp={self.put_maturity}, "
            f"t={self.choice_time})"
        )
