"""Extendible-maturity option (Longstaff 1990).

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

__all__ = ["ExtendibleOption"]


@dataclass(frozen=True, slots=True)
class ExtendibleOption(Instrument):
    """
    Extendible-maturity option (Longstaff 1990) on a single asset.

    The option can be exercised at its initial expiry ``t1`` but its life may
    also be extended to ``maturity`` (``T2``) with the strike adjusted from
    ``strike1`` to ``strike2``. Two styles:

    * holder-extendible (``holder_extendible=True``): the holder may extend at
      ``t1`` by paying the writer the fee ``extension_fee`` (``A``). Payoff at
      ``t1``: call ``max(S - strike1, c_BSM(S, strike2, T2 - t1) - A, 0)``.
    * writer-extendible (``holder_extendible=False``): the writer extends
      automatically (no fee) if the option is out-of-the-money at ``t1``. Payoff
      at ``t1``: call ``S - strike1`` if ``S >= strike1`` else ``c_BSM(S,
      strike2, T2 - t1)``.

    Priced by the Longstaff (1990) closed form (Haug 4.14). The holder variant's
    two critical asset prices at ``t1`` are found by safeguarded bisection.

    Immutable after construction.

    Parameters
    ----------
    strike1 : float
        Initial strike ``X1`` (> 0).
    strike2 : float
        Extended strike ``X2`` (> 0).
    t1 : float
        Initial expiry (``0 < t1 < maturity``).
    maturity : float
        Extended expiry ``T2`` (> 0).
    extension_fee : float
        Holder extension fee ``A`` (>= 0); ignored for the writer variant.
    is_call : bool
        True for call, False for put.
    holder_extendible : bool
        True for holder-extendible (default), False for writer-extendible.
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    ext = ExtendibleOption(100, 105, 0.5, 0.75, extension_fee=1.0, is_call=True)
    """

    strike1: float
    strike2: float
    t1: float
    maturity: float = field()
    extension_fee: float = 0.0
    is_call: bool = True
    holder_extendible: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.strike1 <= 0:
            raise ValueError(f"Initial strike must be positive, got {self.strike1}")
        if self.strike2 <= 0:
            raise ValueError(f"Extended strike must be positive, got {self.strike2}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.t1 < self.maturity):
            raise ValueError(f"t1 must satisfy 0 < t1 < maturity, got {self.t1}")
        if self.extension_fee < 0:
            raise ValueError(
                f"Extension fee must be non-negative, got {self.extension_fee}"
            )

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "ExtendibleOption",
                "extendible option uses the Longstaff closed-form",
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
        style = "holder" if self.holder_extendible else "writer"
        opt = "call" if self.is_call else "put"
        return f"extendible_{style}_{opt}"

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
        style = "Holder" if self.holder_extendible else "Writer"
        opt = "Call" if self.is_call else "Put"
        return (
            f"ExtendibleOption({style}{opt}, X1={self.strike1}, "
            f"X2={self.strike2}, t1={self.t1}, T2={self.maturity}, "
            f"A={self.extension_fee})"
        )
