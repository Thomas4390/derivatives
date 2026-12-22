"""
Backend Package - Unified API
=============================

High-performance derivatives pricing and portfolio management.

Exports are resolved lazily via PEP 562 ``__getattr__`` so importing
``backend`` or ``backend.core`` does not eagerly initialize Numba or JAX.

Author: Thomas Vaudescal
Created: 2026
Version: 5.0.0
"""

from __future__ import annotations

import importlib
from typing import Any

from backend.core.registry import EngineRegistry


def _bootstrap_engines() -> None:
    from backend.engines._registration import ensure_registered

    ensure_registered()


EngineRegistry.set_bootstrap(_bootstrap_engines)

# Public export table: exported name -> (module_path, attribute_name)
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Core interfaces, market, types
    "BaseModel": ("backend.core.interfaces", "Model"),
    "ExerciseStyle": ("backend.core.result_types", "ExerciseStyle"),
    "Instrument": ("backend.core.interfaces", "Instrument"),
    "MarketEnvironment": ("backend.core.market", "MarketEnvironment"),
    "Model": ("backend.core.interfaces", "Model"),
    "Payoff": ("backend.core.interfaces", "Payoff"),
    "PricingEngine": ("backend.core.interfaces", "PricingEngine"),
    "PricingResult": ("backend.core.result_types", "PricingResult"),
    "EnrichedMarketEnvironment": ("backend.core.market", "EnrichedMarketEnvironment"),
    "YieldCurve": ("backend.core.market", "YieldCurve"),
    "StructuredProductResult": ("backend.core.result_types", "StructuredProductResult"),
    "ObservationSchedule": ("backend.core.structured_product", "ObservationSchedule"),
    "ProductComponent": ("backend.core.structured_product", "ProductComponent"),
    "StructuredProduct": ("backend.core.structured_product", "StructuredProduct"),
    # Engines
    "BSAnalyticEngine": ("backend.engines", "BSAnalyticEngine"),
    "ExoticAnalyticEngine": ("backend.engines", "ExoticAnalyticEngine"),
    "FFTEngine": ("backend.engines", "FFTEngine"),
    "MonteCarloEngine": ("backend.engines", "MonteCarloEngine"),
    "StructuredProductMCEngine": ("backend.engines.structured", "StructuredProductMCEngine"),
    "CarrMadanFFTEngine": ("backend.engines.fourier.carr_madan", "CarrMadanFFTEngine"),
    "FFTConfig": ("backend.engines.fourier.carr_madan", "FFTConfig"),
    "GARCHMCPricer": ("backend.engines.monte_carlo.garch_pricer", "GARCHMCPricer"),
    "GARCHPricingResult": ("backend.engines.monte_carlo.garch_pricer", "GARCHPricingResult"),
    "GARCHType": ("backend.engines.monte_carlo.garch_pricer", "GARCHType"),
    "GenericMCEngine": ("backend.engines.monte_carlo.mc_base", "GenericMCEngine"),
    "MCConfig": ("backend.engines.monte_carlo.mc_base", "MCConfig"),
    "MCResult": ("backend.engines.monte_carlo.mc_base", "MCResult"),
    # Greeks
    "GreeksCalculator": ("backend.greeks", "GreeksCalculator"),
    "bs_all_greeks": ("backend.greeks", "bs_all_greeks"),
    "bs_greeks_first_order": ("backend.greeks", "bs_greeks_first_order"),
    "bs_greeks_second_order": ("backend.greeks", "bs_greeks_second_order"),
    "bs_greeks_third_order": ("backend.greeks", "bs_greeks_third_order"),
    "calculate_greeks": ("backend.greeks", "calculate_greeks"),
    "finite_difference_greeks": ("backend.greeks", "finite_difference_greeks"),
    # Instruments, payoffs, strategies
    "AmericanCall": ("backend.instruments", "AmericanCall"),
    "AmericanPut": ("backend.instruments", "AmericanPut"),
    "AsianCall": ("backend.instruments", "AsianCall"),
    "AsianGeometricCall": ("backend.instruments", "AsianGeometricCall"),
    "AsianGeometricPut": ("backend.instruments", "AsianGeometricPut"),
    "AsianOption": ("backend.instruments", "AsianOption"),
    "AsianPut": ("backend.instruments", "AsianPut"),
    "BarrierDownInCall": ("backend.instruments", "BarrierDownInCall"),
    "BarrierDownInPut": ("backend.instruments", "BarrierDownInPut"),
    "BarrierDownOutCall": ("backend.instruments", "BarrierDownOutCall"),
    "BarrierDownOutPut": ("backend.instruments", "BarrierDownOutPut"),
    "BarrierOption": ("backend.instruments", "BarrierOption"),
    "BarrierUpInCall": ("backend.instruments", "BarrierUpInCall"),
    "BarrierUpInPut": ("backend.instruments", "BarrierUpInPut"),
    "BarrierUpOutCall": ("backend.instruments", "BarrierUpOutCall"),
    "BarrierUpOutPut": ("backend.instruments", "BarrierUpOutPut"),
    "Butterfly": ("backend.instruments", "Butterfly"),
    "CompositePayoff": ("backend.instruments", "CompositePayoff"),
    "DigitalOption": ("backend.instruments", "DigitalOption"),
    "EuropeanCall": ("backend.instruments", "EuropeanCall"),
    "EuropeanPut": ("backend.instruments", "EuropeanPut"),
    "IronCondor": ("backend.instruments", "IronCondor"),
    "LookbackCall": ("backend.instruments", "LookbackCall"),
    "LookbackFixedCall": ("backend.instruments", "LookbackFixedCall"),
    "LookbackFixedPut": ("backend.instruments", "LookbackFixedPut"),
    "LookbackOption": ("backend.instruments", "LookbackOption"),
    "LookbackPut": ("backend.instruments", "LookbackPut"),
    "OptionStrategy": ("backend.instruments", "OptionStrategy"),
    "Straddle": ("backend.instruments", "Straddle"),
    "StrategyLeg": ("backend.instruments", "StrategyLeg"),
    "VanillaCallPayoff": ("backend.instruments", "VanillaCallPayoff"),
    "VanillaOption": ("backend.instruments", "VanillaOption"),
    "VanillaPutPayoff": ("backend.instruments", "VanillaPutPayoff"),
    # Structured products & components
    "AutocallTrigger": ("backend.instruments.structured", "AutocallTrigger"),
    "BondFloor": ("backend.instruments.structured", "BondFloor"),
    "ConditionalCoupon": ("backend.instruments.structured", "ConditionalCoupon"),
    "FixedCoupon": ("backend.instruments.structured", "FixedCoupon"),
    "KnockInPut": ("backend.instruments.structured", "KnockInPut"),
    "UpsideParticipation": ("backend.instruments.structured", "UpsideParticipation"),
    "Autocallable": ("backend.instruments.structured", "Autocallable"),
    "CapitalProtectedNote": ("backend.instruments.structured", "CapitalProtectedNote"),
    "ReverseConvertible": ("backend.instruments.structured", "ReverseConvertible"),
    # Models
    "BatesModel": ("backend.models", "BatesModel"),
    "GARCHModel": ("backend.models", "GARCHModel"),
    "GARCHParams": ("backend.models", "GARCHParams"),
    "GBMModel": ("backend.models", "GBMModel"),
    "GJRGARCHModel": ("backend.models", "GJRGARCHModel"),
    "GJRGARCHParams": ("backend.models", "GJRGARCHParams"),
    "HestonModel": ("backend.models", "HestonModel"),
    "MertonModel": ("backend.models", "MertonModel"),
    "NGARCHModel": ("backend.models", "NGARCHModel"),
    "NGARCHParams": ("backend.models", "NGARCHParams"),
    "PricingCapability": ("backend.core.result_types", "PricingCapability"),
    "registry": ("backend.models", "registry"),
    # Portfolio
    "BreakevenCalculator": ("backend.portfolio", "BreakevenCalculator"),
    "BreakevenResult": ("backend.portfolio", "BreakevenResult"),
    "GreeksResult": ("backend.core.result_types", "GreeksResult"),
    "OptionsPortfolio": ("backend.portfolio", "OptionsPortfolio"),
    "PortfolioPosition": ("backend.portfolio", "PortfolioPosition"),
    "StockPosition": ("backend.portfolio", "StockPosition"),
    "StructuredProductPosition": ("backend.portfolio", "StructuredProductPosition"),
    "find_breakevens": ("backend.portfolio", "find_breakevens"),
    "find_breakevens_from_portfolio": ("backend.portfolio", "find_breakevens_from_portfolio"),
    "long_call": ("backend.portfolio", "long_call"),
    "long_put": ("backend.portfolio", "long_put"),
    "long_stock": ("backend.portfolio", "long_stock"),
    "short_call": ("backend.portfolio", "short_call"),
    "short_put": ("backend.portfolio", "short_put"),
    "short_stock": ("backend.portfolio", "short_stock"),
    # Simulation
    "BaseSimulator": ("backend.simulation", "BaseSimulator"),
    "BatesSimulator": ("backend.simulation", "BatesSimulator"),
    "DiscretizationScheme": ("backend.simulation", "DiscretizationScheme"),
    "GARCHSimulator": ("backend.simulation", "GARCHSimulator"),
    "GBMSimulator": ("backend.simulation", "GBMSimulator"),
    "GJRGARCHSimulator": ("backend.simulation", "GJRGARCHSimulator"),
    "HestonSimulator": ("backend.simulation", "HestonSimulator"),
    "Measure": ("backend.simulation", "Measure"),
    "MertonSimulator": ("backend.simulation", "MertonSimulator"),
    "ModelType": ("backend.simulation", "ModelType"),
    "NGARCHSimulator": ("backend.simulation", "NGARCHSimulator"),
    "RiskMetrics": ("backend.simulation", "RiskMetrics"),
    "SimulationResult": ("backend.simulation", "SimulationResult"),
    "compute_risk_metrics": ("backend.simulation", "compute_risk_metrics"),
    "create_simulator": ("backend.simulation", "create_simulator"),
    # Utilities
    "d1_d2": ("backend.utils.math", "d1_d2"),
    "norm_cdf": ("backend.utils.math", "norm_cdf"),
    "norm_cdf_vec": ("backend.utils.math", "norm_cdf_vec"),
    "norm_pdf": ("backend.utils.math", "norm_pdf"),
    "norm_pdf_vec": ("backend.utils.math", "norm_pdf_vec"),
}

__all__: list[str] = sorted(_LAZY_EXPORTS)  # noqa: PLE0605
__version__ = "5.0.0"


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr = target
    value = getattr(importlib.import_module(module_path), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
