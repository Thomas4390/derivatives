"""
Power option on S^n (Esser 2003).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff


@dataclass(frozen=True, slots=True)
class PowerOption(Instrument):
    """
    Power option.

    Option on S^n with payoff max(S_T^n - K, 0) for calls.
    Uses adjusted drift and volatility for pricing.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (must be positive)
    maturity : float
        Time to expiration in years (must be positive)
    is_call : bool
        True for call, False for put
    power : float
        Power exponent n (must be positive)
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    power_call = PowerOption(strike=10000, maturity=0.5, is_call=True, power=2)
    """

    strike: float
    maturity: float = field()
    is_call: bool
    power: float
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.power <= 0:
            raise ValueError(f"Power must be positive, got {self.power}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "PowerOption",
                "power option uses adjusted-drift closed-form, no MC payoff",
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
        return "power_call" if self.is_call else "power_put"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        return (
            f"PowerOption({opt_type}, K={self.strike}, n={self.power}, "
            f"T={self.maturity})"
        )


def PowerCall(strike: float, maturity: float, power: float) -> PowerOption:
    """Create a power call option."""
    return PowerOption(strike=strike, maturity=maturity, is_call=True, power=power)


def PowerPut(strike: float, maturity: float, power: float) -> PowerOption:
    """Create a power put option."""
    return PowerOption(strike=strike, maturity=maturity, is_call=False, power=power)
