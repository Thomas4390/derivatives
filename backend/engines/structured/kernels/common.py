"""Backward-compatibility shim — use ``backend.math_kernels.structured.common``."""

from __future__ import annotations

from backend.math_kernels.structured.common import (
    BARRIER_BUFFER,
    BARRIER_GEARED_BUFFER,
    BARRIER_MATURITY,
    BARRIER_NONE,
    BARRIER_PRINCIPAL_PROTECTED,
    FIXINGS_AVERAGE,
    FIXINGS_LOOKBACK_MIN,
    aggregate_result_stats,
    check_barrier_breach,
    check_barrier_breach_continuous,
)

__all__ = [
    "BARRIER_BUFFER",
    "BARRIER_GEARED_BUFFER",
    "BARRIER_MATURITY",
    "BARRIER_NONE",
    "BARRIER_PRINCIPAL_PROTECTED",
    "FIXINGS_AVERAGE",
    "FIXINGS_LOOKBACK_MIN",
    "aggregate_result_stats",
    "check_barrier_breach",
    "check_barrier_breach_continuous",
]
