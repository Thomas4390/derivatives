"""
Asset-or-nothing binary option (Cox-Ross).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff


@dataclass(frozen=True, slots=True)
class AssetOrNothingOption(Instrument):
    """
    Asset-or-nothing option.

    Pays S_T if the option expires ITM (vs cash-or-nothing which pays a fixed amount).
    Call: S_T if S_T > K, else 0. Put: S_T if S_T < K, else 0.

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
    aon_call = AssetOrNothingOption(strike=100, maturity=0.5, is_call=True)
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

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "AssetOrNothingOption",
                "asset-or-nothing has Cox-Ross closed-form, no MC payoff",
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
        return "asset_or_nothing_call" if self.is_call else "asset_or_nothing_put"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        return f"AssetOrNothingOption({opt_type}, K={self.strike}, T={self.maturity})"


def AssetOrNothingCall(strike: float, maturity: float) -> AssetOrNothingOption:
    """Create an asset-or-nothing call option."""
    return AssetOrNothingOption(strike=strike, maturity=maturity, is_call=True)


def AssetOrNothingPut(strike: float, maturity: float) -> AssetOrNothingOption:
    """Create an asset-or-nothing put option."""
    return AssetOrNothingOption(strike=strike, maturity=maturity, is_call=False)
