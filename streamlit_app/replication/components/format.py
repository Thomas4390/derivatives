"""
French number formatting of the replication app
===============================================

One formatter for every tab: decimal comma, narrow no-break space (U+202F) as
thousands separator and before ``%``, typographic minus sign. Plotly figures
get the same convention through ``PLOTLY_SEPARATORS``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math

__all__ = [
    "NNBSP",
    "PLOTLY_SEPARATORS",
    "fr_num",
    "fr_pct",
    "fr_pct_trim",
    "fr_sci",
    "fr_sig",
    "fr_signed",
    "fr_trim",
    "fr_years",
]

NNBSP = " "
# Plotly ``layout.separators``: decimal mark, then thousands separator.
PLOTLY_SEPARATORS = "," + NNBSP
_MINUS = "−"


def fr_num(value: float, decimals: int = 2) -> str:
    """``1234.5`` becomes ``1 234,50`` (narrow spaces, typographic minus)."""
    if not math.isfinite(value):
        return "n. d."
    text = f"{abs(value):,.{decimals}f}".replace(",", NNBSP).replace(".", ",")
    negative = value < 0 and text.strip("0, ") != ""
    return (_MINUS if negative else "") + text


def fr_signed(value: float, decimals: int = 2) -> str:
    """Like ``fr_num`` with an explicit ``+`` on strictly positive rounded values."""
    if not math.isfinite(value):
        return "n. d."
    text = fr_num(value, decimals)
    if text.startswith(_MINUS) or text.strip("0," + NNBSP) == "":
        return text
    return "+" + text


def fr_pct(fraction: float, decimals: int = 1) -> str:
    """A fraction as a French percentage: ``0.0815`` becomes ``8,2 %``."""
    return f"{fr_num(100.0 * fraction, decimals)}{NNBSP}%"


def fr_pct_trim(fraction: float, decimals: int = 2) -> str:
    """A fraction as a compact French percentage: ``0.80`` -> ``80 %``, ``1.125`` -> ``112,5 %``."""
    return f"{fr_trim(100.0 * fraction, decimals)}{NNBSP}%"


def fr_years(duration: float) -> str:
    """French duration: ``0.25`` becomes ``0,25 an``, ``3`` becomes ``3 ans``."""
    text = f"{duration:.4f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{text} {'an' if duration < 2 else 'ans'}"


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fr_sig(value: float, digits: int = 2) -> str:
    """``value`` with ``digits`` significant digits: ``0.0001234`` becomes ``0,00012``."""
    if not math.isfinite(value) or value == 0.0:
        return fr_num(value, 0)
    magnitude = math.floor(math.log10(abs(value)))
    return fr_num(value, max(0, digits - 1 - magnitude))


def fr_trim(value: float, decimals: int = 4) -> str:
    """At most ``decimals`` decimals, trailing zeros dropped: ``2.25``, ``3``."""
    text = fr_num(value, decimals)
    return text.rstrip("0").rstrip(",") if "," in text else text


def fr_sci(value: float, digits: int = 3) -> str:
    """French scientific notation: ``1.19e-5`` becomes ``1,19 × 10⁻⁵``."""
    if not math.isfinite(value) or value == 0.0:
        return fr_num(value, 0)
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / 10.0**exponent
    if round(abs(mantissa), digits - 1) >= 10.0:  # 9,999 rounds up to 10,0
        mantissa, exponent = mantissa / 10.0, exponent + 1
    power = str(exponent).translate(_SUPERSCRIPT)
    return f"{fr_num(mantissa, digits - 1)} × 10{power}"
