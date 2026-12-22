"""
Simple chooser option (Rubinstein 1991).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Self

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff


@dataclass(frozen=True, slots=True)
class ChooserOption(Instrument):
    """
    Simple chooser option (Rubinstein 1991).

    At choice time t_c, the holder chooses max(Call, Put).
    Uses the identity: V = BS_call(S, K, T) + BS_put(S, K*exp(-(r-q)*(T-t_c)), t_c)

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (must be positive)
    maturity : float
        Time to expiration in years (must be positive)
    choice_time : float
        Time at which the holder chooses call or put (must be 0 < choice_time <= maturity)
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    chooser = ChooserOption(strike=100, maturity=1.0, choice_time=0.5)
    """

    strike: float
    maturity: float = field()
    choice_time: float
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.choice_time <= 0 or self.choice_time > self.maturity:
            raise ValueError(
                f"Choice time must be in (0, maturity], got {self.choice_time} "
                f"with maturity={self.maturity}"
            )

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "ChooserOption",
                "Rubinstein (1991) closed-form via call/put combination",
            ),
        )

    @property
    def payoff(self) -> Payoff:
        """The payoff function (an :class:`AnalyticalOnlyPayoff` for this
        instrument since pricing is analytical only)."""
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        return "chooser"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_choice = min(self.choice_time, new_maturity)
        return replace(self, maturity=new_maturity, choice_time=new_choice)

    def __repr__(self) -> str:
        return (
            f"ChooserOption(K={self.strike}, T={self.maturity}, "
            f"t_c={self.choice_time})"
        )


def Chooser(strike: float, maturity: float, choice_time: float) -> ChooserOption:
    """Create a chooser option."""
    return ChooserOption(strike=strike, maturity=maturity, choice_time=choice_time)
