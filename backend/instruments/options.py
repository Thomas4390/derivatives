"""
Option Instruments
==================

Concrete option classes wrapping payoffs with exercise style and maturity.

Instruments are IMMUTABLE after construction.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import (
    DigitalCallPayoff,
    DigitalPutPayoff,
    VanillaCallPayoff,
    VanillaPutPayoff,
)

# Re-export exotic options for backward compatibility
from backend.instruments.exotic_options import (  # noqa: F401
    AsianCall,
    AsianGeometricCall,
    AsianGeometricPut,
    AsianOption,
    AsianPut,
    AssetOrNothingCall,
    AssetOrNothingOption,
    AssetOrNothingPut,
    BarrierDownInCall,
    BarrierDownInPut,
    BarrierDownOutCall,
    BarrierDownOutPut,
    BarrierOption,
    BarrierUpInCall,
    BarrierUpInPut,
    BarrierUpOutCall,
    BarrierUpOutPut,
    Chooser,
    ChooserOption,
    GapCall,
    GapOption,
    GapPut,
    LookbackCall,
    LookbackFixedCall,
    LookbackFixedPut,
    LookbackOption,
    LookbackPut,
    PowerCall,
    PowerOption,
    PowerPut,
)

# =============================================================================
# VANILLA OPTIONS
# =============================================================================


@dataclass(frozen=True, slots=True)
class VanillaOption(Instrument):
    """
    Vanilla European/American option.

    This is the most common option type. It wraps a vanilla payoff
    with exercise style and maturity.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (must be positive)
    maturity : float
        Time to expiration in years (must be positive)
    is_call : bool
        True for call, False for put
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    call = VanillaOption(strike=100, maturity=0.5, is_call=True)
    put = VanillaOption(strike=100, maturity=0.5, is_call=False, exercise=ExerciseStyle.AMERICAN)
    """

    strike: float
    maturity: float = field()
    is_call: bool
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")

        cached_payoff: Payoff = (
            VanillaCallPayoff(self.strike)
            if self.is_call
            else VanillaPutPayoff(self.strike)
        )
        object.__setattr__(self, "_payoff", cached_payoff)

    @property
    def payoff(self) -> Payoff:
        """The payoff function (cached for immutability)."""
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        return "call" if self.is_call else "put"

    def __repr__(self) -> str:
        return (
            f"VanillaOption({self.option_type}, K={self.strike}, "
            f"T={self.maturity}, {self.exercise.name})"
        )


# =============================================================================
# DIGITAL OPTIONS
# =============================================================================


@dataclass(frozen=True, slots=True)
class DigitalOption(Instrument):
    """
    Digital (binary) option.

    Pays a fixed amount if the option expires in-the-money.
    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price
    maturity : float
        Time to expiration in years
    is_call : bool
        True for call, False for put
    payout : float
        Fixed payout amount (default 1.0)
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN)

    Examples
    --------
    digital = DigitalOption(strike=100, maturity=0.5, is_call=True, payout=10)
    """

    strike: float
    maturity: float = field()
    is_call: bool
    payout: float = 1.0
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.payout <= 0:
            raise ValueError(f"Payout must be positive, got {self.payout}")

        cached_payoff: Payoff = (
            DigitalCallPayoff(self.strike, self.payout)
            if self.is_call
            else DigitalPutPayoff(self.strike, self.payout)
        )
        object.__setattr__(self, "_payoff", cached_payoff)

    @property
    def payoff(self) -> Payoff:
        """The payoff function (cached for immutability)."""
        return self._payoff

    @property
    def exercise_style(self) -> ExerciseStyle:
        """Exercise style (Instrument interface)."""
        return self.exercise

    @property
    def option_type(self) -> str:
        """String representation of option type."""
        return "digital_call" if self.is_call else "digital_put"

    def __repr__(self) -> str:
        return (
            f"DigitalOption({self.option_type}, K={self.strike}, "
            f"T={self.maturity}, payout={self.payout})"
        )


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================


def create_vanilla_option(
    strike: float,
    maturity: float,
    is_call: bool = True,
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> VanillaOption:
    """
    Generic factory for vanilla options.

    This is the primary factory function. Use the convenience aliases
    (EuropeanCall, EuropeanPut, etc.) for simpler usage.

    Parameters
    ----------
    strike : float
        Strike price
    maturity : float
        Time to expiration in years
    is_call : bool, default True
        True for call, False for put
    exercise : ExerciseStyle, default EUROPEAN
        Exercise style (EUROPEAN, AMERICAN, BERMUDAN)

    Returns
    -------
    VanillaOption
        Configured option instrument

    Examples
    --------
    call = create_vanilla_option(100, 0.5, is_call=True)
    american_put = create_vanilla_option(100, 0.5, False, ExerciseStyle.AMERICAN)
    """
    return VanillaOption(
        strike=strike,
        maturity=maturity,
        is_call=is_call,
        exercise=exercise,
    )


# -----------------------------------------------------------------------------
# Convenience Aliases
# -----------------------------------------------------------------------------
# These provide backward-compatible, expressive names for common option types.


def EuropeanCall(strike: float, maturity: float) -> VanillaOption:
    """Create a European call option."""
    return create_vanilla_option(strike, maturity, True, ExerciseStyle.EUROPEAN)


def EuropeanPut(strike: float, maturity: float) -> VanillaOption:
    """Create a European put option."""
    return create_vanilla_option(strike, maturity, False, ExerciseStyle.EUROPEAN)


def AmericanCall(strike: float, maturity: float) -> VanillaOption:
    """Create an American call option."""
    return create_vanilla_option(strike, maturity, True, ExerciseStyle.AMERICAN)


def AmericanPut(strike: float, maturity: float) -> VanillaOption:
    """Create an American put option."""
    return create_vanilla_option(strike, maturity, False, ExerciseStyle.AMERICAN)


def BermudanCall(strike: float, maturity: float) -> VanillaOption:
    """Create a Bermudan call option."""
    return create_vanilla_option(strike, maturity, True, ExerciseStyle.BERMUDAN)


def BermudanPut(strike: float, maturity: float) -> VanillaOption:
    """Create a Bermudan put option."""
    return create_vanilla_option(strike, maturity, False, ExerciseStyle.BERMUDAN)
