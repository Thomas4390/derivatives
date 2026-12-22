"""
Structured Product Numba Kernels
=================================

Numba-optimized evaluation kernels for structured-product cashflows.
Family sub-modules are re-exported flat so existing
``from backend.engines.structured_kernels import X`` keeps working.

Author: Thomas Vaudescal
Created: 2026
"""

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
from backend.math_kernels.structured.autocall import (
    evaluate_autocallable_paths,
    evaluate_cmi_ac_paths,
    evaluate_generalized_ac_paths,
    evaluate_marathon_paths,
    evaluate_snowball_paths,
)
from backend.math_kernels.structured.coupon import (
    evaluate_cmi_coupon_paths,
    evaluate_conditional_coupon_paths,
    evaluate_cpn_paths,
    evaluate_range_accrual_paths,
    evaluate_rc_paths,
)
from backend.math_kernels.structured.participation import (
    evaluate_asian_participation_paths,
    evaluate_cliquet_paths,
    evaluate_geared_ki_put_paths,
    evaluate_knock_out_participation_paths,
    evaluate_lookback_participation_paths,
    evaluate_twin_win_paths,
)
from backend.math_kernels.structured.terminal import (
    evaluate_daily_barrier_paths,
    evaluate_fixings_call_paths,
    evaluate_lowpoint_forward_paths,
    evaluate_terminal_product_paths,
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
    "evaluate_asian_participation_paths",
    "evaluate_autocallable_paths",
    "evaluate_cliquet_paths",
    "evaluate_cmi_ac_paths",
    "evaluate_cmi_coupon_paths",
    "evaluate_conditional_coupon_paths",
    "evaluate_cpn_paths",
    "evaluate_daily_barrier_paths",
    "evaluate_fixings_call_paths",
    "evaluate_geared_ki_put_paths",
    "evaluate_generalized_ac_paths",
    "evaluate_knock_out_participation_paths",
    "evaluate_lookback_participation_paths",
    "evaluate_lowpoint_forward_paths",
    "evaluate_marathon_paths",
    "evaluate_range_accrual_paths",
    "evaluate_rc_paths",
    "evaluate_snowball_paths",
    "evaluate_terminal_product_paths",
    "evaluate_twin_win_paths",
]
