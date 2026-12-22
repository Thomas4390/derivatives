"""
Models Module
=============

Financial models for derivatives pricing.

Architecture:
- Immutable frozen dataclasses
- Parameters merged directly into model class
- Provides characteristic_function() for FFT pricing
- Provides drift()/diffusion() for Monte Carlo

Available Models:
- GBMModel: Geometric Brownian Motion (Black-Scholes)
- HestonModel: Heston stochastic volatility
- MertonModel: Merton jump-diffusion
- BatesModel: Bates (Heston + jumps)
- GARCHModel: GARCH(1,1) volatility model
- NGARCHModel: Nonlinear Asymmetric GARCH
- GJRGARCHModel: GJR-GARCH with leverage effect

Author: Thomas Vaudescal
Created: 2026
Version: 3.0.0
"""

# =============================================================================
# NEW ARCHITECTURE (Model ABC from core)
# =============================================================================

# Core model classes (new architecture)
# PricingCapability is canonical in backend.core.result_types
from backend.core.result_types import PricingCapability

# =============================================================================
# Base Classes and Registry
# =============================================================================
from backend.models.base import Measure
from backend.models.bates import BatesModel

# Characteristic functions (Numba-optimized)
from backend.models.characteristic_functions import (
    bates_cf_vectorized,
    bates_characteristic_function,
    heston_cf_vectorized,
    heston_characteristic_function,
    merton_cf_vectorized,
    merton_characteristic_function,
)

# GARCH family models (now also using merged parameters)
from backend.models.garch import (
    BaseGARCHModel,
    GARCHModel,
    # Backward compatibility aliases (params classes now alias model classes)
    GARCHParams,
    GJRGARCHModel,
    GJRGARCHParams,
    NGARCHModel,
    NGARCHParams,
)
from backend.models.gbm import GBMModel
from backend.models.heston import HestonModel
from backend.models.heston_nandi import HestonNandiGARCHModel
from backend.models.merton import MertonModel
from backend.models.ngarch_q import (
    GARCHRiskNeutralModel,
    GJRGARCHRiskNeutralModel,
    NGARCHRiskNeutralModel,
)
from backend.models.registry import ModelFactory, ModelRegistry, registry


def _register_builtin_models() -> None:
    """Auto-register all 11 built-in models with canonical keys and aliases."""
    registry.register(
        "gbm", GBMModel, aliases=["bs", "black-scholes", "black_scholes"]
    )
    registry.register("heston", HestonModel, aliases=["sv", "stochvol"])
    registry.register("merton", MertonModel, aliases=["mjd", "jump", "jump_diffusion"])
    registry.register("bates", BatesModel, aliases=["svj", "heston_jump"])
    registry.register(
        "heston_nandi",
        HestonNandiGARCHModel,
        aliases=["hn", "heston-nandi", "hn_garch"],
    )
    registry.register("garch", GARCHModel, aliases=["garch11"])
    registry.register("ngarch", NGARCHModel, aliases=["nagarch"])
    registry.register(
        "gjr_garch", GJRGARCHModel, aliases=["gjr", "gjr-garch", "tgarch"]
    )
    registry.register("garch_q", GARCHRiskNeutralModel, aliases=["garch-q"])
    registry.register(
        "ngarch_q", NGARCHRiskNeutralModel, aliases=["ngarch-q", "duan_ngarch"]
    )
    registry.register(
        "gjr_q", GJRGARCHRiskNeutralModel, aliases=["gjr-q", "gjr_garch_q"]
    )


_register_builtin_models()

# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # New architecture models
    "GBMModel",
    "HestonModel",
    "HestonNandiGARCHModel",
    "GARCHRiskNeutralModel",
    "GJRGARCHRiskNeutralModel",
    "NGARCHRiskNeutralModel",
    "MertonModel",
    "BatesModel",
    # GARCH family
    "BaseGARCHModel",
    "GARCHModel",
    "NGARCHModel",
    "GJRGARCHModel",
    # GARCH params (aliases)
    "GARCHParams",
    "NGARCHParams",
    "GJRGARCHParams",
    # Characteristic functions
    "heston_characteristic_function",
    "heston_cf_vectorized",
    "bates_characteristic_function",
    "bates_cf_vectorized",
    "merton_characteristic_function",
    "merton_cf_vectorized",
    # Base classes
    "Measure",
    "PricingCapability",
    # Registry
    "registry",
    "ModelFactory",
    "ModelRegistry",
]

__version__ = "3.0.0"
