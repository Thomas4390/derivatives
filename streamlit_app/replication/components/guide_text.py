"""
Bilingual number and level formatting of the plain-language guides
==================================================================

The guides (``product_guide``, ``barrier_coupon``) quote numbers of the active
term sheet, so they are written twice with ``t(en, fr)`` rather than through the
French-to-English catalog. These helpers format one value in the active
language: French with a narrow no-break space (U+202F) before « % » and « : »,
English with none, so that the English page never carries a U+202F.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from streamlit_app.i18n import t
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_years

__all__ = ["NBSP", "colon", "lvl", "num", "pct", "quote", "years"]

NBSP = " "


def num(value: float, decimals: int = 2) -> str:
    """``1234.5`` reads « 1 234,50 » or « 1,234.50 »."""
    return t(f"{value:,.{decimals}f}", fr_num(value, decimals))


def pct(value: float, decimals: int = 0) -> str:
    """``value`` already in percent: ``4.75`` reads « 4,75 % » or « 4.75% »."""
    return t(f"{value:,.{decimals}f}%", f"{fr_num(value, decimals)}{NNBSP}%")


def lvl(fraction: float, decimals: int = 0) -> str:
    """A fraction of the initial level: ``0.6`` reads « 60 % » or « 60% »."""
    return pct(100.0 * fraction, decimals)


def years(value: float) -> str:
    """``3`` reads « 3 ans » or « 3 years », ``0.5`` reads « 0,5 an » or « 0.5 year »."""
    value = round(value, 2)
    unit = "year" if value <= 1.0 else "years"
    return t(f"{value:g} {unit}", fr_years(value))


def colon() -> str:
    """« : » with its French narrow space, or a bare English colon."""
    return t(":", f"{NNBSP}:")


def quote(text: str) -> str:
    """French guillemets with no-break spaces, or English double quotes."""
    return t(f'"{text}"', f"«{NBSP}{text}{NBSP}»")
