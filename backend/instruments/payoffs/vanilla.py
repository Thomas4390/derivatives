"""
Terminal / spot-dependent payoff value-objects (vanilla, digital, spot, bond,
composite).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.core.interfaces import CompositePayoff, Payoff, TerminalPayoff  # noqa: F401
from backend.instruments.payoffs._internals import (
    _call_payoff,
    _digital_call_payoff,
    _digital_put_payoff,
    _put_payoff,
    _validate_spot_array,
)


@dataclass(frozen=True, slots=True)
class VanillaCallPayoff(TerminalPayoff):
    """
    Vanilla call payoff: max(S - K, 0).

    Parameters
    ----------
    strike : float
        Strike price (must be positive)

    Examples
    --------
    call = VanillaCallPayoff(strike=100.0)
    call(np.array([90, 100, 110]))  # array([0, 0, 10])
    """

    strike: float

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        spot_arr = _validate_spot_array(spot)
        return _call_payoff(spot_arr, self.strike)

    def __repr__(self) -> str:
        return f"VanillaCallPayoff(strike={self.strike})"


@dataclass(frozen=True, slots=True)
class VanillaPutPayoff(TerminalPayoff):
    """
    Vanilla put payoff: max(K - S, 0).

    Parameters
    ----------
    strike : float
        Strike price (must be positive)

    Examples
    --------
    put = VanillaPutPayoff(strike=100.0)
    put(np.array([90, 100, 110]))  # array([10, 0, 0])
    """

    strike: float

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        spot_arr = _validate_spot_array(spot)
        return _put_payoff(spot_arr, self.strike)

    def __repr__(self) -> str:
        return f"VanillaPutPayoff(strike={self.strike})"


@dataclass(frozen=True, slots=True)
class DigitalCallPayoff(TerminalPayoff):
    """
    Digital (binary) call payoff: pays fixed amount if S >= K.

    Note: Standard convention is that digital call pays at spot >= strike.
    This means at-the-money (S == K), the call pays.

    Parameters
    ----------
    strike : float
        Strike price
    payout : float
        Fixed payout amount (default 1.0)

    Examples
    --------
    digital = DigitalCallPayoff(strike=100.0, payout=10.0)
    digital(np.array([99, 100, 101]))  # array([0, 10, 10])
    """

    strike: float
    payout: float = 1.0

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.payout <= 0:
            raise ValueError(f"Payout must be positive, got {self.payout}")

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        spot_arr = _validate_spot_array(spot)
        return _digital_call_payoff(spot_arr, self.strike, self.payout)

    def __repr__(self) -> str:
        return f"DigitalCallPayoff(strike={self.strike}, payout={self.payout})"


@dataclass(frozen=True, slots=True)
class DigitalPutPayoff(TerminalPayoff):
    """
    Digital (binary) put payoff: pays fixed amount if S < K.

    Parameters
    ----------
    strike : float
        Strike price
    payout : float
        Fixed payout amount (default 1.0)

    Examples
    --------
    digital = DigitalPutPayoff(strike=100.0, payout=10.0)
    digital(np.array([99, 100, 101]))  # array([10, 0, 0])
    """

    strike: float
    payout: float = 1.0

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.payout <= 0:
            raise ValueError(f"Payout must be positive, got {self.payout}")

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        spot_arr = _validate_spot_array(spot)
        return _digital_put_payoff(spot_arr, self.strike, self.payout)

    def __repr__(self) -> str:
        return f"DigitalPutPayoff(strike={self.strike}, payout={self.payout})"


@dataclass(frozen=True, slots=True)
class SpotPayoff(TerminalPayoff):
    """
    Identity payoff: returns the terminal spot price.

    Equivalent to holding the underlying asset. Used as a building block
    in portfolio algebra for constructing structured product payoffs.

    Examples
    --------
    spot = SpotPayoff()
    spot(np.array([90, 100, 110]))  # array([90, 100, 110])
    """

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        return _validate_spot_array(spot).copy()

    def __repr__(self) -> str:
        return "SpotPayoff()"


@dataclass(frozen=True, slots=True)
class BondPayoff(TerminalPayoff):
    """
    Constant payoff: returns a fixed amount regardless of spot.

    Represents a zero-coupon bond paying `notional` at maturity.

    Parameters
    ----------
    notional : float
        Fixed payout amount (default 1.0)

    Examples
    --------
    bond = BondPayoff(notional=100.0)
    bond(np.array([90, 100, 110]))  # array([100, 100, 100])
    """

    notional: float = 1.0

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        spot_arr = _validate_spot_array(spot)
        return np.full_like(spot_arr, self.notional)

    def __repr__(self) -> str:
        return f"BondPayoff(notional={self.notional})"
