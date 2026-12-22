"""Backward-compatibility shim — use ``backend.math_kernels.structured.coupon``."""

from __future__ import annotations

from backend.math_kernels.structured.coupon import (
    evaluate_cmi_coupon_paths,
    evaluate_conditional_coupon_paths,
    evaluate_cpn_paths,
    evaluate_range_accrual_paths,
    evaluate_rc_paths,
)

__all__ = [
    "evaluate_cmi_coupon_paths",
    "evaluate_conditional_coupon_paths",
    "evaluate_cpn_paths",
    "evaluate_range_accrual_paths",
    "evaluate_rc_paths",
]
