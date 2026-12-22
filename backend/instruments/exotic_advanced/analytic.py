"""Closed-form univariate exotics: log contract/option, time-switch, supershare, arithmetic Asian.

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
    "LogContract",
    "LogOption",
    "TimeSwitchOption",
    "SupershareOption",
    "ArithmeticAsianOption",
]


# =============================================================================
# LOG CONTRACT (Neuberger 1994) / LOG(S) CONTRACT (Haug 4.14/4.15)
# =============================================================================


@dataclass(frozen=True, slots=True)
class LogContract(Instrument):
    """
    Log contract (Neuberger 1994/1996) on a single asset (Haug 4.14).

    Pays ``ln(S_T / strike)`` at maturity -- not strictly an option, but a key
    building block for variance/volatility derivatives. The ``strike = 1`` case
    is the log(S) contract (Haug 4.15), whose payoff is simply ``ln(S_T)``.
    Priced by the closed form ``e^{-rT}[ln(S/X) + (b - sigma^2/2)T]``.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike ``X`` (> 0); ``strike = 1`` recovers the log(S) contract.
    maturity : float
        Time to expiration ``T`` (> 0).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    lc = LogContract(strike=80.0, maturity=0.25)
    """

    strike: float
    maturity: float = field()
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "LogContract",
                "log contract uses the Neuberger/Haug 4.14 closed-form",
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
        """String representation of contract type."""
        return "log_contract"

    def __repr__(self) -> str:
        return f"LogContract(X={self.strike}, T={self.maturity})"


# =============================================================================
# LOG OPTION (Wilmott 2000, Haug 4.16)
# =============================================================================


@dataclass(frozen=True, slots=True)
class LogOption(Instrument):
    """
    Log option (Wilmott 2000) on a single asset (Haug 4.16).

    Pays ``max(ln(S_T / strike), 0)`` at maturity -- an option on the asset's
    log-return, struck at ``ln(strike)``. Priced by Haug's 4.16 closed form.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike ``X`` (> 0); the option is on the log-return struck at ln(X).
    maturity : float
        Time to expiration ``T`` (> 0).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    lo = LogOption(strike=100.0, maturity=0.75)
    """

    strike: float
    maturity: float = field()
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "LogOption",
                "log option uses the Wilmott/Haug 4.16 closed-form",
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
        return "log_option"

    def __repr__(self) -> str:
        return f"LogOption(X={self.strike}, T={self.maturity})"


# =============================================================================
# DISCRETE TIME-SWITCH OPTION (Pechtl 1995, Haug 4.11)
# =============================================================================


@dataclass(frozen=True, slots=True)
class TimeSwitchOption(Instrument):
    """
    Discrete time-switch option (Pechtl 1995) on a single asset (Haug 4.11).

    Pays a fixed amount ``accrual * step`` at maturity for every monitoring
    instant ``i * step`` (``i = 1..T/step``) at which the asset is on the
    in-condition side of ``strike`` -- above it for a call, below it for a put.
    Priced by Haug's 4.24/4.25 discounted digital sum. Accrual swaps in rates
    markets price as a sum of these.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike ``X`` (> 0); accrual is conditioned on ``S_t`` vs ``X``.
    accrual : float
        Accumulated amount per time unit ``A`` (> 0); each in-condition instant
        pays ``A * step``.
    maturity : float
        Time to expiration ``T`` (> 0).
    step : float
        Monitoring time step ``Delta t`` (``0 < step <= maturity``), e.g.
        ``1/365`` for daily accrual.
    is_call : bool
        True accrues while ``S > X`` (call), False while ``S < X`` (put).
    units_filled : int
        Number of past time units already fulfilling the condition (seasoned
        option); ``0`` for a fresh option.
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    ts = TimeSwitchOption(strike=110.0, accrual=5.0, maturity=1.0, step=1 / 365)
    """

    strike: float
    accrual: float
    maturity: float = field()
    step: float
    is_call: bool = True
    units_filled: int = 0
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"strike must be positive, got {self.strike}")
        if self.accrual <= 0:
            raise ValueError(f"accrual must be positive, got {self.accrual}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.step <= self.maturity):
            raise ValueError(
                f"step must satisfy 0 < step <= maturity, got {self.step}"
            )
        if self.units_filled < 0:
            raise ValueError(f"units_filled must be >= 0, got {self.units_filled}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "TimeSwitchOption",
                "time-switch uses the Pechtl/Haug 4.24-4.25 digital sum",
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
        return f"time_switch_{opt}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_step = min(self.step, new_maturity)
        return replace(self, maturity=new_maturity, step=new_step)

    def __repr__(self) -> str:
        opt = "Call" if self.is_call else "Put"
        return (
            f"TimeSwitchOption({opt}, X={self.strike}, A={self.accrual}, "
            f"T={self.maturity}, dt={self.step}, m={self.units_filled})"
        )


# =============================================================================
# SUPERSHARE OPTION (Hakansson 1976, Haug 4.19.4)
# =============================================================================


@dataclass(frozen=True, slots=True)
class SupershareOption(Instrument):
    """
    Supershare option (Hakansson 1976) on a single asset (Haug 4.19.4).

    Pays ``S_T / lower_strike`` at maturity if ``lower_strike < S_T <
    upper_strike`` and 0 otherwise -- a normalised asset-or-nothing band.
    Portfolios of supershares build the "superfund" (SuperShares / SuperUnits)
    traded products. Priced by Haug's 4.88 closed form (it is ``1/lower_strike``
    times the difference of two asset-or-nothing calls struck at the boundaries).

    Immutable after construction. Neither call nor put -- it is its own contract.

    Parameters
    ----------
    lower_strike : float
        Lower boundary ``X_L`` (> 0).
    upper_strike : float
        Upper boundary ``X_H`` (> ``lower_strike``).
    maturity : float
        Time to expiration ``T`` (> 0).
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    ss = SupershareOption(lower_strike=90.0, upper_strike=110.0, maturity=0.25)
    """

    lower_strike: float
    upper_strike: float
    maturity: float = field()
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.lower_strike <= 0:
            raise ValueError(f"lower_strike must be positive, got {self.lower_strike}")
        if self.upper_strike <= self.lower_strike:
            raise ValueError(
                f"upper_strike must exceed lower_strike, got "
                f"{self.upper_strike} <= {self.lower_strike}"
            )
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "SupershareOption",
                "supershare uses the Hakansson/Haug 4.88 closed-form",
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
        return "supershare"

    def __repr__(self) -> str:
        return (
            f"SupershareOption(X_L={self.lower_strike}, "
            f"X_H={self.upper_strike}, T={self.maturity})"
        )


# =============================================================================
# ARITHMETIC AVERAGE-RATE OPTION (Turnbull-Wakeman 1991, Haug 4.20.2)
# =============================================================================


@dataclass(frozen=True, slots=True)
class ArithmeticAsianOption(Instrument):
    """
    Arithmetic average-rate (Asian) option (Turnbull-Wakeman 1991, Haug 4.20.2).

    Payoff on the *arithmetic* average of the asset over the averaging window:
    ``max(A - strike, 0)`` (call) or ``max(strike - A, 0)`` (put). Priced by the
    Turnbull-Wakeman moment-matching approximation (Haug 4.97/4.98); the legacy
    :func:`~backend.engines.exotic.asian.asian_geometric_price` prices the
    distinct *geometric* average and is left untouched.

    Immutable after construction.

    Parameters
    ----------
    strike : float
        Strike ``X`` (> 0).
    maturity : float
        Remaining time to maturity ``T`` in years (> 0).
    average_period : float
        Length of the averaging window ``T2`` in years (> 0; constant over the
        option's life). ``average_period > maturity`` means the option is already
        into the average period (seasoned).
    realized_average : float
        Arithmetic average ``SA`` realized so far. Required (> 0) for a seasoned
        option (``average_period > maturity``); ignored otherwise (a fresh
        option's average is taken as the spot at pricing time).
    is_call : bool
        True for call, False for put.
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    aa = ArithmeticAsianOption(strike=95.0, maturity=0.25, average_period=0.25)
    """

    strike: float
    maturity: float = field()
    average_period: float
    realized_average: float = 0.0
    is_call: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"strike must be positive, got {self.strike}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if self.average_period <= 0:
            raise ValueError(
                f"average_period must be positive, got {self.average_period}"
            )
        if self.average_period > self.maturity and self.realized_average <= 0:
            raise ValueError(
                "a seasoned option (average_period > maturity) requires "
                f"realized_average > 0, got {self.realized_average}"
            )

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "ArithmeticAsianOption",
                "arithmetic Asian uses the Turnbull-Wakeman/Haug 4.97-4.98 form",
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
        return f"arithmetic_asian_{opt}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        if self.realized_average <= 0 and self.average_period > new_maturity:
            return replace(
                self, maturity=new_maturity, average_period=new_maturity
            )
        return replace(self, maturity=new_maturity)

    def __repr__(self) -> str:
        opt = "Call" if self.is_call else "Put"
        return (
            f"ArithmeticAsianOption({opt}, X={self.strike}, T={self.maturity}, "
            f"T2={self.average_period}, SA={self.realized_average})"
        )
