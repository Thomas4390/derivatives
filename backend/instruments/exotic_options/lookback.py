"""
Lookback options: floating-strike (MC) + fixed-strike (analytical).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import (
    AnalyticalOnlyPayoff,
    LookbackFloatingCallPayoff,
    LookbackFloatingPutPayoff,
)


@dataclass(frozen=True, slots=True)
class LookbackOption(Instrument):
    """
    Lookback option (floating or fixed strike).

    Floating strike:
        Call: S_T - min(S_t) (buy at the lowest price)
        Put: max(S_t) - S_T (sell at the highest price)

    Fixed strike:
        Call: max(max(S_t) - K, 0)
        Put: max(K - min(S_t), 0)

    Immutable after construction.

    Parameters
    ----------
    maturity : float
        Time to expiration in years (must be positive)
    is_call : bool
        True for call, False for put
    strike : float, optional
        Strike price for fixed-strike lookbacks (must be positive if provided)
    lookback_type : str
        "floating" or "fixed" (default "floating")
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    floating_call = LookbackOption(maturity=0.5, is_call=True)
    fixed_call = LookbackOption(maturity=0.5, is_call=True, strike=100, lookback_type="fixed")
    """

    maturity: float = field()
    is_call: bool = True
    strike: float | None = None
    lookback_type: str = "floating"
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.lookback_type not in ("floating", "fixed"):
            raise ValueError(
                f"lookback_type must be 'floating' or 'fixed', got '{self.lookback_type}'"
            )
        if self.lookback_type == "fixed" and (self.strike is None or self.strike <= 0):
            raise ValueError(
                f"Fixed-strike lookback requires positive strike, got {self.strike}"
            )

        cached_payoff: Payoff
        if self.lookback_type == "floating":
            cached_payoff = (
                LookbackFloatingCallPayoff()
                if self.is_call
                else LookbackFloatingPutPayoff()
            )
        else:
            cached_payoff = AnalyticalOnlyPayoff(
                "LookbackOption(fixed-strike)",
                "fixed-strike lookback uses Goldman-Sosin-Gatto closed-form",
                path_dependent=True,
            )
        object.__setattr__(self, "_payoff", cached_payoff)

    @property
    def payoff(self) -> Payoff:
        """The payoff function.

        For fixed-strike lookbacks (analytical only), returns an
        :class:`AnalyticalOnlyPayoff`.
        """
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        opt = "call" if self.is_call else "put"
        return f"lookback_{self.lookback_type}_{opt}"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        lb_type = self.lookback_type.capitalize()
        strike_str = f", K={self.strike}" if self.strike is not None else ""
        return f"LookbackOption({lb_type}{opt_type}{strike_str}, T={self.maturity})"


def LookbackCall(maturity: float) -> LookbackOption:
    """Create a lookback call option (floating strike)."""
    return LookbackOption(maturity=maturity, is_call=True)


def LookbackPut(maturity: float) -> LookbackOption:
    """Create a lookback put option (floating strike)."""
    return LookbackOption(maturity=maturity, is_call=False)


def LookbackFixedCall(strike: float, maturity: float) -> LookbackOption:
    """Create a fixed-strike lookback call option."""
    return LookbackOption(
        maturity=maturity, is_call=True, strike=strike, lookback_type="fixed"
    )


def LookbackFixedPut(strike: float, maturity: float) -> LookbackOption:
    """Create a fixed-strike lookback put option."""
    return LookbackOption(
        maturity=maturity, is_call=False, strike=strike, lookback_type="fixed"
    )
