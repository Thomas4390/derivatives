"""Double- and discrete-monitored barrier options (Ikeda-Kunitomo, BGK).

Part of the Haug exotic-options catalog; see the package overview in
``backend.instruments.exotic_advanced``.

Author: Thomas Vaudescal
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff

__all__ = [
    "DoubleBarrierOption",
    "DoubleBarrierKnockOutCall",
    "DoubleBarrierKnockOutPut",
    "DoubleBarrierKnockInCall",
    "DoubleBarrierKnockInPut",
    "DiscreteBarrierOption",
]

# =============================================================================
# DOUBLE-BARRIER OPTION (Ikeda-Kunitomo 1992)
# =============================================================================


@dataclass(frozen=True, slots=True)
class DoubleBarrierOption(Instrument):
    """
    Double-barrier option (knock-out or knock-in) on a single asset.

    Priced by the Ikeda-Kunitomo (1992) infinite-series formula. The option is
    knocked out (or in) if the underlying touches the lower barrier ``lower``
    or the upper barrier ``upper`` before expiry. Optional curvature
    parameters let the flat boundaries grow/decay exponentially.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (> 0).
    lower : float
        Lower barrier L (> 0).
    upper : float
        Upper barrier U (> lower).
    maturity : float
        Time to expiration in years (> 0).
    is_call : bool
        True for call, False for put.
    is_knock_in : bool
        True for knock-in (priced by parity), False for knock-out (default).
    curvature : tuple[float, float]
        ``(delta1, delta2)`` upper/lower boundary curvature (default flat
        ``(0.0, 0.0)``).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    dko = DoubleBarrierOption(100, 80, 120, 0.5, is_call=True)
    """

    strike: float
    lower: float
    upper: float
    maturity: float = field()
    is_call: bool = True
    is_knock_in: bool = False
    curvature: tuple[float, float] = (0.0, 0.0)
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.lower <= 0:
            raise ValueError(f"Lower barrier must be positive, got {self.lower}")
        if self.upper <= self.lower:
            raise ValueError(
                f"Upper barrier must exceed lower, got upper={self.upper}, lower={self.lower}"
            )
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if len(self.curvature) != 2:
            raise ValueError(f"curvature must be a 2-tuple, got {self.curvature!r}")

        object.__setattr__(
            self, "curvature", (float(self.curvature[0]), float(self.curvature[1]))
        )
        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "DoubleBarrierOption",
                "double-barrier uses the Ikeda-Kunitomo closed-form series",
                path_dependent=True,
            ),
        )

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
        knock = "in" if self.is_knock_in else "out"
        opt = "call" if self.is_call else "put"
        return f"double_barrier_{knock}_{opt}"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        knock = "In" if self.is_knock_in else "Out"
        curv = f", curv={self.curvature}" if self.curvature != (0.0, 0.0) else ""
        return (
            f"DoubleBarrierOption({knock}{opt_type}, K={self.strike}, "
            f"L={self.lower}, U={self.upper}, T={self.maturity}{curv})"
        )


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================


def DoubleBarrierKnockOutCall(
    strike: float, lower: float, upper: float, maturity: float
) -> DoubleBarrierOption:
    """Create a double knock-out call (up-and-out-down-and-out)."""
    return DoubleBarrierOption(strike, lower, upper, maturity, is_call=True)


def DoubleBarrierKnockOutPut(
    strike: float, lower: float, upper: float, maturity: float
) -> DoubleBarrierOption:
    """Create a double knock-out put."""
    return DoubleBarrierOption(strike, lower, upper, maturity, is_call=False)


def DoubleBarrierKnockInCall(
    strike: float, lower: float, upper: float, maturity: float
) -> DoubleBarrierOption:
    """Create a double knock-in call."""
    return DoubleBarrierOption(
        strike, lower, upper, maturity, is_call=True, is_knock_in=True
    )


def DoubleBarrierKnockInPut(
    strike: float, lower: float, upper: float, maturity: float
) -> DoubleBarrierOption:
    """Create a double knock-in put."""
    return DoubleBarrierOption(
        strike, lower, upper, maturity, is_call=False, is_knock_in=True
    )


# =============================================================================
# DISCRETE-BARRIER OPTION (Broadie-Glasserman-Kou 1997 continuity correction)
# =============================================================================


@dataclass(frozen=True, slots=True)
class DiscreteBarrierOption(Instrument):
    """
    Discretely-monitored single-barrier option.

    Priced by the continuous Reiner-Rubinstein formula with the barrier shifted
    away from spot by the Broadie-Glasserman-Kou correction
    (``H * exp(+/- 0.5826 * sigma * sqrt(T / m))``), an accurate approximation
    to the option monitored at ``monitoring_points`` equally-spaced dates.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike price (> 0).
    barrier : float
        Barrier level H (> 0).
    maturity : float
        Time to expiration in years (> 0).
    is_call : bool
        True for call, False for put.
    is_up : bool
        True for up-barrier, False for down-barrier.
    is_knock_in : bool
        True for knock-in, False for knock-out (default).
    monitoring_points : int
        Number of equally-spaced monitoring dates (> 0).
    rebate : float
        Rebate paid at knockout (default 0.0, >= 0).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).
    """

    strike: float
    barrier: float
    maturity: float = field()
    is_call: bool = True
    is_up: bool = True
    is_knock_in: bool = False
    monitoring_points: int = 252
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
        if self.monitoring_points <= 0:
            raise ValueError(
                f"monitoring_points must be positive, got {self.monitoring_points}"
            )
        if self.rebate < 0:
            raise ValueError(f"Rebate must be non-negative, got {self.rebate}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "DiscreteBarrierOption",
                "discrete barrier uses the BGK-corrected continuous formula",
                path_dependent=True,
            ),
        )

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
        direction = "up" if self.is_up else "down"
        knock = "in" if self.is_knock_in else "out"
        opt = "call" if self.is_call else "put"
        return f"discrete_barrier_{direction}_{knock}_{opt}"

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        direction = "Up" if self.is_up else "Down"
        knock = "In" if self.is_knock_in else "Out"
        return (
            f"DiscreteBarrierOption({direction}{knock}{opt_type}, K={self.strike}, "
            f"H={self.barrier}, T={self.maturity}, m={self.monitoring_points})"
        )
