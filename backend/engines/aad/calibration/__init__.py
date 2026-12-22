"""
Calibration-in-the-Graph AAD
==============================

Differentiable calibration pipeline for end-to-end hedging Greeks.

Modules:
    heston_cf   : Heston + Bates characteristic functions in pure JAX
    merton_cf   : Merton jump-diffusion CF in pure JAX
    fft         : Differentiable Carr-Madan FFT option pricer
    garch_nll   : GARCH/NGARCH/GJR-GARCH negative log-likelihoods (JAX)
    cos_pricer  : COS method European option pricer
    constraints : Heston parameter reparametrization
    calibrator  : Differentiable Heston calibrator (jaxopt LM + implicit diff)
    pipeline    : End-to-end pipeline assembling calibration and pricing

Author: Thomas Vaudescal
Created: 2026
"""

from backend.engines.aad.calibration.calibrator import (
    DifferentiableBatesCalibrator,
    DifferentiableHestonCalibrator,
    MarketIVData,
    market_iv_data_from_arrays,
    market_iv_data_from_option_market_data,
)
from backend.engines.aad.calibration.cos_pricer import (
    cos_price,
    cos_price_call,
    cos_price_call_bates,
    cos_price_put,
)
from backend.engines.aad.calibration.heston_cf import bates_cf_jax, heston_cf_jax
from backend.engines.aad.calibration.heston_nandi_cf import heston_nandi_cf_jax
from backend.engines.aad.calibration.merton_cf import merton_cf_jax
from backend.engines.aad.calibration.pipeline import (
    full_pipeline,
    make_heston_exotic_pricer,
    make_heston_vanilla_pricer,
    pipeline_greeks,
)

__all__ = [
    # calibrator
    "DifferentiableBatesCalibrator",
    "DifferentiableHestonCalibrator",
    "MarketIVData",
    "market_iv_data_from_arrays",
    "market_iv_data_from_option_market_data",
    # cos_pricer
    "cos_price",
    "cos_price_call",
    "cos_price_call_bates",
    "cos_price_put",
    # characteristic functions
    "bates_cf_jax",
    "heston_cf_jax",
    "heston_nandi_cf_jax",
    "merton_cf_jax",
    # pipeline
    "full_pipeline",
    "make_heston_exotic_pricer",
    "make_heston_vanilla_pricer",
    "pipeline_greeks",
]
