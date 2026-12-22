"""Partial-time floating/fixed lookbacks and extreme-spread options (Heynen-Kat, Bermin).

Part of the Haug exotic-options catalog; see the package overview in
``backend.instruments.exotic_advanced``.

Author: Thomas Vaudescal
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Self

from backend.core.interfaces import Instrument, Payoff
from backend.core.result_types import ExerciseStyle
from backend.instruments.payoffs import AnalyticalOnlyPayoff

__all__ = [
    "PartialFloatLookbackOption",
    "PartialFixedLookbackOption",
    "ExtremeSpreadOption",
]


# =============================================================================
# PARTIAL-TIME FLOATING-STRIKE LOOKBACK OPTION (Heynen-Kat 1994c)
# =============================================================================


@dataclass(frozen=True, slots=True)
class PartialFloatLookbackOption(Instrument):
    """
    Partial-time floating-strike lookback option (Heynen-Kat 1994c).

    A floating-strike lookback whose lookback window covers only the *start* of
    the option's life, ``[0, t1]``; after ``t1`` the strike is locked at the
    extreme seen so far (minimum for a call, maximum for a put). As ``t1`` grows
    toward ``maturity`` the option approaches the standard floating-strike
    lookback (Goldman-Sosin-Gatto); a shorter window makes it cheaper.

    Freshly struck: the observed extreme equals the spot at pricing, so the
    pricer uses the current spot as both running min and max. The ``weight``
    (lambda) sets the strike at a fraction of the extreme for "fractional"
    lookbacks (``>= 1`` for calls, ``in (0, 1]`` for puts); ``1.0`` is standard.

    Immutable after construction.

    Parameters
    ----------
    t1 : float
        End of the lookback window ``[0, t1]`` (``0 < t1 <= maturity``).
    maturity : float
        Time to expiration T2 in years (> 0).
    is_call : bool
        True for call (lookback on the minimum), False for put (maximum).
    weight : float
        Fractional-lookback factor lambda (> 0; default 1.0 = standard).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).
    """

    t1: float
    maturity: float = field()
    is_call: bool = True
    weight: float = 1.0
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.t1 <= self.maturity):
            raise ValueError(f"t1 must satisfy 0 < t1 <= maturity, got {self.t1}")
        if self.weight <= 0:
            raise ValueError(f"weight (lambda) must be positive, got {self.weight}")

        object.__setattr__(self, "weight", float(self.weight))
        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "PartialFloatLookbackOption",
                "partial-time floating lookback uses the Heynen-Kat closed-form",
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
        opt = "call" if self.is_call else "put"
        return f"partial_float_lookback_{opt}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_t1 = min(self.t1, new_maturity)
        return replace(self, t1=new_t1, maturity=new_maturity)

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        wt = f", lambda={self.weight}" if self.weight != 1.0 else ""
        return (
            f"PartialFloatLookbackOption({opt_type}, t1={self.t1}, "
            f"T2={self.maturity}{wt})"
        )


# =============================================================================
# PARTIAL-TIME FIXED-STRIKE LOOKBACK OPTION (Heynen-Kat 1994c)
# =============================================================================


@dataclass(frozen=True, slots=True)
class PartialFixedLookbackOption(Instrument):
    """
    Partial-time fixed-strike lookback option (Heynen-Kat 1994c).

    A fixed-strike lookback whose lookback period starts only at a predetermined
    date ``t1`` *after* the contract is initiated, and runs to expiry
    ``maturity``. The call pays ``max(S_max - strike, 0)`` and the put
    ``max(strike - S_min, 0)``, where the extreme is observed over ``[t1,
    maturity]`` only. Because that window is shorter than a standard
    fixed-strike lookback, this option is cheaper; as ``t1 -> 0`` the window
    spans the whole life and the price approaches the standard fixed-strike
    lookback (Conze-Viswanathan). A larger ``t1`` (shorter window) is worth
    less.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Fixed strike price X (> 0).
    t1 : float
        Start of the lookback window ``[t1, maturity]`` (``0 < t1 < maturity``).
    maturity : float
        Time to expiration T2 in years (> 0).
    is_call : bool
        True for call (lookback on the maximum), False for put (minimum).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).
    """

    strike: float
    t1: float
    maturity: float = field()
    is_call: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.t1 < self.maturity):
            raise ValueError(f"t1 must satisfy 0 < t1 < maturity, got {self.t1}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "PartialFixedLookbackOption",
                "partial-time fixed lookback uses the Heynen-Kat closed-form",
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
        opt = "call" if self.is_call else "put"
        return f"partial_fixed_lookback_{opt}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_t1 = (
            self.t1
            if self.t1 < new_maturity
            else self.t1 * (new_maturity / self.maturity)
        )
        return replace(self, t1=new_t1, maturity=new_maturity)

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        return (
            f"PartialFixedLookbackOption({opt_type}, K={self.strike}, "
            f"t1={self.t1}, T2={self.maturity})"
        )


# =============================================================================
# EXTREME-SPREAD OPTION (Bermin 1996b)
# =============================================================================


@dataclass(frozen=True, slots=True)
class ExtremeSpreadOption(Instrument):
    """
    Extreme-spread (and reverse extreme-spread) option on a single asset.

    Priced by the Bermin (1996b) closed-form. The life is split into a first
    period ``[0, t1]`` and a second period ``[t1, maturity]``. Writing
    ``Smax_i`` / ``Smin_i`` for the extremes of period ``i``:

    * extreme-spread call pays ``max(Smax_2 - Smax_1, 0)``;
    * extreme-spread put  pays ``max(Smin_1 - Smin_2, 0)``;
    * reverse extreme-spread call pays ``max(Smin_2 - Smin_1, 0)``;
    * reverse extreme-spread put  pays ``max(Smax_1 - Smax_2, 0)``.

    The relevant first-period extreme is seeded by the observed running extreme
    carried into the contract (``Smax`` for the call / ``Smin`` for the put);
    a freshly issued option carries the spot as that extreme.

    Immutable after construction.

    Parameters
    ----------
    t1 : float
        End of the first period / start of the second period (``0 < t1 <
        maturity``).
    maturity : float
        Time to expiration T2 in years (> 0).
    is_call : bool
        True for call, False for put.
    is_reverse : bool
        True for the reverse extreme-spread variant (default False).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    es = ExtremeSpreadOption(t1=0.5, maturity=1.0, is_call=True)
    """

    t1: float
    maturity: float = field()
    is_call: bool = True
    is_reverse: bool = False
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.t1 < self.maturity):
            raise ValueError(f"t1 must satisfy 0 < t1 < maturity, got {self.t1}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "ExtremeSpreadOption",
                "extreme-spread option uses the Bermin closed-form",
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
        opt = "call" if self.is_call else "put"
        kind = "reverse_extreme_spread" if self.is_reverse else "extreme_spread"
        return f"{kind}_{opt}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_t1 = (
            self.t1
            if self.t1 < new_maturity
            else self.t1 * (new_maturity / self.maturity)
        )
        return replace(self, t1=new_t1, maturity=new_maturity)

    def __repr__(self) -> str:
        opt_type = "Call" if self.is_call else "Put"
        kind = "Reverse" if self.is_reverse else ""
        return (
            f"ExtremeSpreadOption({kind}{opt_type}, t1={self.t1}, T2={self.maturity})"
        )
