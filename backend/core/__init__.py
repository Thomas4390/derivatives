"""
Core Module
===========

Interfaces, types, and registry for the option pricing system.

Quick Start
-----------
    from backend.core import (
        # Market data
        MarketEnvironment,
        # Types and enums
        ExerciseStyle, PricingCapability,
        PricingResult, GreeksResult,
        # Interfaces (for implementing new components)
        Payoff, Instrument, Model, PricingEngine,
        # Registry
        EngineRegistry, price,
    )

Example
-------
    market = MarketEnvironment(spot=100, rate=0.05)
    bumped = market.bump_spot(5.0)  # spot = 105
    print(bumped.spot)  # 105.0

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import Any

# Interfaces (ABCs & capability Protocols)
from backend.core.interfaces import (
    CharacteristicFunctionCapable,
    CompositePayoff,
    GreeksCapable,
    Instrument,
    Measure,
    Model,
    PathPayoff,
    Payoff,
    Priceable,
    PricingEngine,
    SDECapable,
    SimulatorCapable,
    TerminalPayoff,
    VectorizedCFMixin,
    VolBumpable,
    eval_cf_vectorized,
)

# Market environment
from backend.core.market import (
    EnrichedMarketEnvironment,
    MarketEnvironment,
    YieldCurve,
)

# Registry and pricing function
from backend.core.registry import (
    EngineProvider,
    EngineRegistry,
    price,
)
from backend.core.result_types import (
    ExerciseStyle,
    GreeksResult,
    PricingCapability,
    PricingResult,
)
from backend.core.structured_product import ComponentCategory

# Lazily forwarded from ``backend.utils.math`` so ``import backend.core`` stays
# Numba-free until a Black-Scholes helper is actually accessed.
_LAZY_BS_EXPORTS: frozenset[str] = frozenset(
    {
        "bs_delta",
        "bs_gamma",
        "bs_greeks",
        "bs_price",
        "bs_rho",
        "bs_theta",
        "bs_vega",
        "d1_d2",
        "norm_cdf",
        "norm_pdf",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_BS_EXPORTS:
        from backend.utils import math as _math

        val = getattr(_math, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Types & Enums
    "ExerciseStyle",
    "Measure",
    "PricingCapability",
    "PricingResult",
    "GreeksResult",
    "ComponentCategory",
    # Market
    "MarketEnvironment",
    "EnrichedMarketEnvironment",
    "YieldCurve",
    # Protocols
    "Priceable",
    "CharacteristicFunctionCapable",
    "SDECapable",
    "SimulatorCapable",
    "VolBumpable",
    "GreeksCapable",
    "VectorizedCFMixin",
    "eval_cf_vectorized",
    # Interfaces
    "Payoff",
    "TerminalPayoff",
    "PathPayoff",
    "CompositePayoff",
    "Instrument",
    "Model",
    "PricingEngine",
    # Registry
    "EngineRegistry",
    "EngineProvider",
    "price",
    # Black-Scholes formulas
    "norm_cdf",
    "norm_pdf",
    "d1_d2",
    "bs_price",
    "bs_delta",
    "bs_gamma",
    "bs_vega",
    "bs_theta",
    "bs_rho",
    "bs_greeks",
]


if __name__ == "__main__":
    # Smoke test
    print("=" * 50)
    print("Core Module Smoke Test")
    print("=" * 50)

    # Test enums
    print(f"\nExerciseStyle: {list(ExerciseStyle)}")
    print(f"PricingCapability: {list(PricingCapability)}")

    # Test MarketEnvironment
    market = MarketEnvironment(spot=100.0, rate=0.05)
    bumped = market.bump_spot(5.0)
    print(f"\nMarket: spot={market.spot}, rate={market.rate}")
    print(f"Bumped: spot={bumped.spot}")

    # Test PricingResult
    result = PricingResult(price=5.0, engine="Test", model="GBM")
    print(f"\nPricingResult: {result}")

    # Test GreeksResult
    greeks = GreeksResult(delta=0.5, gamma=0.02, theta=-0.05, vega=0.2, rho=0.1)
    print(f"GreeksResult: {greeks}")

    # Test EngineRegistry
    print(f"\nEngineRegistry priority: {[c.name for c in EngineRegistry.PRIORITY]}")
    print(f"Registered engines: {EngineRegistry.list_engines()}")

    print("\n" + "=" * 50)
    print("✓ Core module smoke test passed")
    print("=" * 50)
