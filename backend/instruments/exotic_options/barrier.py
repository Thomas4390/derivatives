"""
Single-barrier knock-in/knock-out options (all 8 orientations).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import (
    AnalyticalOnlyPayoff,
    BarrierDownOutPutPayoff,
    BarrierUpOutCallPayoff,
)


@dataclass(frozen=True, slots=True)
class BarrierOption(Instrument):
    """
    Barrier option (knock-in or knock-out).

    Knock-out: becomes worthless if the price touches the barrier.
    Knock-in: only activates if the price touches the barrier.

    Supports all 8 barrier types:
    - Up-and-Out Call/Put, Down-and-Out Call/Put
    - Up-and-In Call/Put, Down-and-In Call/Put

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (must be positive)
    barrier : float
        Barrier level (must be positive)
    maturity : float
        Time to expiration in years (must be positive)
    is_call : bool
        True for call, False for put
    is_up : bool
        True for up barrier, False for down barrier
    is_knock_in : bool
        True for knock-in, False for knock-out (default False)
    rebate : float
        Rebate paid at knockout (default 0.0, must be >= 0)
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    barrier_call = BarrierOption(strike=100, barrier=120, maturity=0.5,
                                  is_call=True, is_up=True)
    knock_in = BarrierOption(strike=100, barrier=90, maturity=0.5,
                              is_call=True, is_up=False, is_knock_in=True)
    """

    strike: float
    barrier: float
    maturity: float = field()
    is_call: bool = True
    is_up: bool = True
    is_knock_in: bool = False
    rebate: float = 0.0
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.barrier <= 0:
            raise ValueError(f"Barrier must be positive, got {self.barrier}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.rebate < 0:
            raise ValueError(f"Rebate must be non-negative, got {self.rebate}")

        cached_payoff: Payoff
        if self.is_knock_in:
            direction = "up" if self.is_up else "down"
            opt = "call" if self.is_call else "put"
            cached_payoff = AnalyticalOnlyPayoff(
                f"BarrierOption({direction}-and-in-{opt})",
                "knock-in barriers are priced analytically (reflection principle)",
                path_dependent=True,
            )
        elif self.is_up and self.is_call:
            cached_payoff = BarrierUpOutCallPayoff(self.strike, self.barrier)
        elif not self.is_up and not self.is_call:
            cached_payoff = BarrierDownOutPutPayoff(self.strike, self.barrier)
        else:
            direction = "up" if self.is_up else "down"
            opt = "call" if self.is_call else "put"
            cached_payoff = AnalyticalOnlyPayoff(
                f"BarrierOption({direction}-and-out-{opt})",
                "this barrier orientation has no MC payoff implementation",
                path_dependent=True,
            )
        object.__setattr__(self, "_payoff", cached_payoff)

    @property
    def payoff(self) -> Payoff:
        """The payoff function.

        For analytical-only barrier orientations (knock-in, up-out put,
        down-out call), returns an :class:`AnalyticalOnlyPayoff`.
        """
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        direction = "up" if self.is_up else "down"
        knock = "in" if self.is_knock_in else "out"
        opt = "call" if self.is_call else "put"
        return f"barrier_{direction}_{knock}_{opt}"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        direction = "Up" if self.is_up else "Down"
        knock = "In" if self.is_knock_in else "Out"
        rebate_str = f", R={self.rebate}" if self.rebate > 0 else ""
        return (
            f"BarrierOption({direction}{knock}{opt_type}, K={self.strike}, "
            f"B={self.barrier}, T={self.maturity}{rebate_str})"
        )


def BarrierUpOutCall(
    strike: float, barrier: float, maturity: float, rebate: float = 0.0
) -> BarrierOption:
    """Create an up-and-out call option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=True,
        is_up=True,
        is_knock_in=False,
        rebate=rebate,
    )


def BarrierUpInCall(strike: float, barrier: float, maturity: float) -> BarrierOption:
    """Create an up-and-in call option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=True,
        is_up=True,
        is_knock_in=True,
    )


def BarrierDownOutCall(
    strike: float, barrier: float, maturity: float, rebate: float = 0.0
) -> BarrierOption:
    """Create a down-and-out call option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=True,
        is_up=False,
        is_knock_in=False,
        rebate=rebate,
    )


def BarrierDownInCall(strike: float, barrier: float, maturity: float) -> BarrierOption:
    """Create a down-and-in call option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=True,
        is_up=False,
        is_knock_in=True,
    )


def BarrierUpOutPut(
    strike: float, barrier: float, maturity: float, rebate: float = 0.0
) -> BarrierOption:
    """Create an up-and-out put option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=False,
        is_up=True,
        is_knock_in=False,
        rebate=rebate,
    )


def BarrierUpInPut(strike: float, barrier: float, maturity: float) -> BarrierOption:
    """Create an up-and-in put option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=False,
        is_up=True,
        is_knock_in=True,
    )


def BarrierDownOutPut(
    strike: float, barrier: float, maturity: float, rebate: float = 0.0
) -> BarrierOption:
    """Create a down-and-out put option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=False,
        is_up=False,
        is_knock_in=False,
        rebate=rebate,
    )


def BarrierDownInPut(strike: float, barrier: float, maturity: float) -> BarrierOption:
    """Create a down-and-in put option."""
    return BarrierOption(
        strike=strike,
        barrier=barrier,
        maturity=maturity,
        is_call=False,
        is_up=False,
        is_knock_in=True,
    )
