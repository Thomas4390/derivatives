"""
Backward-compatibility shim — pure Numba kernels now live in
``backend.math_kernels.structured``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.math_kernels import structured as _structured
from backend.math_kernels.structured import *  # noqa: F401,F403

__all__ = list(_structured.__all__)
