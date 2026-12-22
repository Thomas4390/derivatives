"""
AAD constants (backward-compatible re-exports).

All constants now live in backend.utils.constants.numerical.

Author: Thomas Vaudescal
Created: 2026
"""

from backend.utils.constants.numerical import (
    SMOOTHING_EPS,
    VAR_FLOOR,
)

__all__ = [
    "SMOOTHING_EPS",
    "VAR_FLOOR",
]
