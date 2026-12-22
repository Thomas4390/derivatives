"""
Non-callable marker payoff for analytical-only instruments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.core.interfaces import Payoff


@dataclass(frozen=True, slots=True)
class AnalyticalOnlyPayoff(Payoff):
    """
    Immutable marker payoff for instruments that only support analytical pricing.

    Calling it raises ``NotImplementedError`` with a precise diagnostic message.
    ``is_callable_payoff`` is ``False`` so :class:`CompositePayoff` rejects it
    immediately instead of failing lazily at evaluation time.
    """

    instrument_type: str
    reason: str = "no Monte Carlo payoff implemented; use the analytical engine"
    path_dependent: bool = False

    @property
    def is_path_dependent(self) -> bool:
        return self.path_dependent

    @property
    def is_callable_payoff(self) -> bool:
        return False

    def __call__(self, spot: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{self.instrument_type} has no callable payoff: {self.reason}."
        )

    def __repr__(self) -> str:
        return f"AnalyticalOnlyPayoff({self.instrument_type!r})"
