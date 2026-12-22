"""
Asian (average-price) options: arithmetic (MC) + geometric (analytical).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import (
    AnalyticalOnlyPayoff,
    AsianCallPayoff,
    AsianPutPayoff,
)


@dataclass(frozen=True, slots=True)
class AsianOption(Instrument):
    """
    Asian option based on average price.

    Supports arithmetic average (MC pricing) and geometric average
    (closed-form analytical pricing via Kemna-Vorst 1990).

    The payoff depends on the average price over the option's life,
    not just the terminal price.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (must be positive)
    maturity : float
        Time to expiration in years (must be positive)
    is_call : bool
        True for call, False for put
    average_type : str
        "arithmetic" or "geometric" (default "arithmetic")
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    asian_call = AsianOption(strike=100, maturity=0.5, is_call=True)
    geo_call = AsianOption(strike=100, maturity=0.5, is_call=True, average_type="geometric")
    """

    strike: float
    maturity: float = field()
    is_call: bool = True
    average_type: str = "arithmetic"
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.average_type not in ("arithmetic", "geometric"):
            raise ValueError(
                f"average_type must be 'arithmetic' or 'geometric', got '{self.average_type}'"
            )

        cached_payoff: Payoff
        if self.average_type == "arithmetic":
            cached_payoff = (
                AsianCallPayoff(self.strike)
                if self.is_call
                else AsianPutPayoff(self.strike)
            )
        else:
            cached_payoff = AnalyticalOnlyPayoff(
                "AsianOption(geometric)",
                "geometric average has closed-form (Kemna-Vorst) but no MC payoff",
                path_dependent=True,
            )
        object.__setattr__(self, "_payoff", cached_payoff)

    @property
    def payoff(self) -> Payoff:
        """The payoff function.

        For geometric average (analytical-only), returns an
        :class:`AnalyticalOnlyPayoff` whose ``__call__`` raises
        ``NotImplementedError`` with a clear message.
        """
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        avg = "geometric_" if self.average_type == "geometric" else ""
        opt = "call" if self.is_call else "put"
        return f"asian_{avg}{opt}"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        avg_str = "Geometric" if self.average_type == "geometric" else "Arithmetic"
        return f"AsianOption({avg_str}{opt_type}, K={self.strike}, T={self.maturity})"


def AsianCall(strike: float, maturity: float) -> AsianOption:
    """Create an Asian call option."""
    return AsianOption(strike=strike, maturity=maturity, is_call=True)


def AsianPut(strike: float, maturity: float) -> AsianOption:
    """Create an Asian put option."""
    return AsianOption(strike=strike, maturity=maturity, is_call=False)


def AsianGeometricCall(strike: float, maturity: float) -> AsianOption:
    """Create a geometric Asian call option."""
    return AsianOption(
        strike=strike, maturity=maturity, is_call=True, average_type="geometric"
    )


def AsianGeometricPut(strike: float, maturity: float) -> AsianOption:
    """Create a geometric Asian put option."""
    return AsianOption(
        strike=strike, maturity=maturity, is_call=False, average_type="geometric"
    )
