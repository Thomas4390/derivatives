"""
Differentiable Heston / Bates Calibrators — compatibility facade
================================================================

Backward-compatible re-export shim. The differentiable calibrators were split
into cohesive sibling modules (``_bs_jax``, ``_market_iv``, ``heston_calibrator``,
``bates_calibrator``); this module re-exports every public symbol so the historical
import path ``backend.engines.aad.calibration.calibrator`` keeps resolving
identically. Pure code-movement, behavior-preserving.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import backend.engines.aad._jax_config as _jax_cfg  # noqa: F401 -- ensures x64
from backend.engines.aad.calibration._bs_jax import (
    _bs_price_jax,
    _bs_price_numpy,
    _bs_vega_jax,
    _bs_vega_numpy,
)
from backend.engines.aad.calibration._market_iv import (
    MarketIVData,
    market_iv_data_from_arrays,
    market_iv_data_from_option_market_data,
)
from backend.engines.aad.calibration.bates_calibrator import (
    DifferentiableBatesCalibrator,
    _bates_to_raw,
    _raw_to_bates,
)
from backend.engines.aad.calibration.heston_calibrator import (
    DifferentiableHestonCalibrator,
)

__all__ = [
    "DifferentiableHestonCalibrator",
    "DifferentiableBatesCalibrator",
    "MarketIVData",
    "market_iv_data_from_arrays",
    "market_iv_data_from_option_market_data",
    "_bs_price_jax",
    "_bs_vega_jax",
    "_bs_price_numpy",
    "_bs_vega_numpy",
    "_raw_to_bates",
    "_bates_to_raw",
]


if __name__ == "__main__":
    import jax.numpy as jnp
    import numpy as np

    from backend.engines.aad.calibration.constraints import heston_to_raw
    from backend.engines.aad.calibration.cos_pricer import cos_price_call

    print("=" * 50)
    print("Differentiable Heston Calibrator Smoke Test")
    print("=" * 50)

    # Generate synthetic Heston market data
    true_params = jnp.array([0.04, 2.0, 0.04, 0.3, -0.7])

    strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    maturities = np.array([0.25, 0.25, 0.25, 0.25, 0.25])
    is_calls = np.array([True, True, True, True, True])

    # Generate "market" prices from true Heston model via COS
    true_prices = cos_price_call(
        jnp.array(strikes),
        0.25,
        100.0,
        0.05,
        0.0,
        0.04,
        2.0,
        0.04,
        0.3,
        -0.7,
    )
    print(f"  True COS prices: {true_prices}")

    # Back-out IVs from true prices (approximate)
    market_ivs = np.full(len(strikes), 0.20)  # approximate

    # Create market data
    market_data = market_iv_data_from_arrays(
        strikes,
        maturities,
        market_ivs,
        is_calls,
        spot=100.0,
        rate=0.05,
        dividend_yield=0.0,
    )
    # Override market prices with true COS prices
    market_data = market_data._replace(market_prices=true_prices)

    # Calibrate
    calibrator = DifferentiableHestonCalibrator(
        max_iter=50,
        feller_penalty_weight=5.0,
    )

    # Start from a perturbed initial guess
    init = jnp.array([0.06, 3.0, 0.06, 0.5, -0.5])
    calibrated = calibrator.calibrate(market_data, theta_init=init)
    print(f"  True params:      {true_params}")
    print(f"  Calibrated params: {calibrated}")

    # Check recovery
    for i, name in enumerate(["v0", "kappa", "theta", "alpha", "rho"]):
        rel_err = abs(float(calibrated[i] - true_params[i])) / max(
            abs(float(true_params[i])), 1e-6
        )
        print(
            f"    {name}: true={float(true_params[i]):.4f}, "
            f"cal={float(calibrated[i]):.4f}, rel_err={rel_err:.2%}"
        )

    # Verify residuals are small
    if calibrator.use_reparametrisation:
        raw_cal = heston_to_raw(calibrated)
    else:
        raw_cal = calibrated
    resid = calibrator.residuals(raw_cal, market_data)
    rmse = float(jnp.sqrt(jnp.mean(resid[: len(strikes)] ** 2)))
    print(f"  Residual RMSE: {rmse:.6f}")

    print("\n  Smoke test completed")
