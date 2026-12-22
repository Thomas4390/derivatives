"""
Instrument utility functions for Greeks calculations.

Provides helpers to create modified copies of immutable instruments
(e.g., with bumped maturity for theta/charm/color/veta calculations).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.core.interfaces import Priceable


def create_decayed_instrument(
    instrument: Priceable, new_maturity: float
) -> Priceable | None:
    """
    Create a copy of the instrument with a different maturity.

    Delegates polymorphically to :meth:`Instrument.with_maturity`, enabling
    exact finite-difference theta/charm/color/veta across all option classes.
    Returns ``None`` if the instrument does not implement ``with_maturity()``
    or if ``new_maturity`` violates the instrument's domain constraints.

    Parameters
    ----------
    instrument : Priceable
        Original instrument
    new_maturity : float
        New maturity value (must be > 0)

    Returns
    -------
    Priceable or None
        New instrument with modified maturity, or None if unsupported
    """
    with_maturity = getattr(instrument, "with_maturity", None)
    if with_maturity is None:
        return None
    try:
        return with_maturity(new_maturity)
    except (NotImplementedError, ValueError, TypeError):
        return None
