"""
Backward-compatibility shim -- use ``backend.math_kernels.structured`` instead.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.math_kernels import structured as _kernels
from backend.math_kernels.structured import *  # noqa: F401,F403

__all__ = list(_kernels.__all__)
