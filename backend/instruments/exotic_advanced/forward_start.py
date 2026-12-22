"""Forward-start option (Rubinstein 1990).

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

__all__ = ["ForwardStartOption"]


@dataclass(frozen=True, slots=True)
class ForwardStartOption(Instrument):
    """
    Forward-start option (Rubinstein 1990) on a single asset.

    Paid for now but only "starts" at the grant date ``grant_time``: the strike
    is then set to ``alpha * S(grant_time)`` and the option runs to expiry
    ``maturity``. ``alpha < 1`` grants the call in-the-money, ``alpha = 1``
    at-the-money, ``alpha > 1`` out-of-the-money. Priced by the Rubinstein (1990)
    closed form (Haug 4.6); ratchet/cliquet options are sums of these.

    Immutable after construction.

    Parameters
    ----------
    alpha : float
        Forward-strike moneyness (> 0); strike = ``alpha * S(grant_time)``.
    grant_time : float
        Grant date ``t1`` (``0 < grant_time < maturity``).
    maturity : float
        Time to expiration ``T`` (> 0).
    is_call : bool
        True for call, False for put.
    exercise : ExerciseStyle
        Exercise style (default EUROPEAN).

    Examples
    --------
    fs = ForwardStartOption(alpha=1.1, grant_time=0.25, maturity=1.0)
    """

    alpha: float
    grant_time: float
    maturity: float = field()
    is_call: bool = True
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN
    _payoff: Payoff = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")
        if self.maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {self.maturity}")
        if not (0 < self.grant_time < self.maturity):
            raise ValueError(
                f"grant_time must satisfy 0 < grant_time < maturity, got {self.grant_time}"
            )

        object.__setattr__(
            self,
            "_payoff",
            AnalyticalOnlyPayoff(
                "ForwardStartOption",
                "forward-start uses the Rubinstein closed-form",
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
        return f"forward_start_{opt}"

    def with_maturity(self, new_maturity: float) -> Self:
        if new_maturity <= 0:
            raise ValueError(f"Maturity must be positive, got {new_maturity}")
        new_grant = (
            self.grant_time
            if self.grant_time < new_maturity
            else self.grant_time * (new_maturity / self.maturity)
        )
        return replace(self, grant_time=new_grant, maturity=new_maturity)

    def __repr__(self) -> str:
        opt = "Call" if self.is_call else "Put"
        return (
            f"ForwardStartOption({opt}, alpha={self.alpha}, "
            f"t1={self.grant_time}, T={self.maturity})"
        )
