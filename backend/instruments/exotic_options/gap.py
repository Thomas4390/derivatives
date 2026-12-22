"""
Gap option with separate payment/trigger strikes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff


@dataclass(frozen=True, slots=True)
class GapOption(Instrument):
    """
    Gap option.

    Has separate trigger strike (K2) and payment strike (K1).
    Call payoff: (S_T - K1) if S_T > K2, else 0.
    Note: payoff can be negative when K1 > K2 and K2 < S_T < K1.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Payment strike K1 (must be positive)
    trigger : float
        Trigger strike K2 (must be positive)
    maturity : float
        Time to expiration in years (must be positive)
    is_call : bool
        True for call, False for put
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    gap_call = GapOption(strike=105, trigger=100, maturity=0.5, is_call=True)
    """

    strike: float
    trigger: float
    maturity: float = field()
    is_call: bool
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.trigger <= 0:
            raise ValueError(f"Trigger must be positive, got {self.trigger}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "GapOption",
                "gap option uses dual-strike Black-Scholes, no MC payoff",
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
        return "gap_call" if self.is_call else "gap_put"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        return (
            f"GapOption({opt_type}, K1={self.strike}, K2={self.trigger}, "
            f"T={self.maturity})"
        )


def GapCall(strike: float, trigger: float, maturity: float) -> GapOption:
    """Create a gap call option."""
    return GapOption(strike=strike, trigger=trigger, maturity=maturity, is_call=True)


def GapPut(strike: float, trigger: float, maturity: float) -> GapOption:
    """Create a gap put option."""
    return GapOption(strike=strike, trigger=trigger, maturity=maturity, is_call=False)
