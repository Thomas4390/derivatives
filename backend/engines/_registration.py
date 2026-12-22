"""
Engine Registration
===================

Auto-registration of engines with the EngineRegistry.

Registers engines under canonical ``model_id`` keys (and preserves legacy
display-name aliases for callers inspecting ``EngineRegistry.list_engines()``).
Multi-engine capability slots register vanilla engines before exotic engines so
both ``EngineRegistry.get_engine()`` (via ``can_price()``) and
``ModelRegistry.create_pricer()`` dispatch accurately.

This module is imported by ``backend/engines/__init__.py`` to ensure
all engines are registered when the engines package is imported.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.core.registry import EngineProvider, EngineRegistry
from backend.core.result_types import PricingCapability

# Canonical model_id -> legacy display name aliases (retained for tests/callers
# that filter EngineRegistry.list_engines() by model.name).
_MODEL_ALIASES: dict[str, str] = {
    "gbm": "Geometric Brownian Motion",
    "heston": "Heston Stochastic Volatility",
    "bates": "Bates (Heston + Jumps)",
    "merton": "Merton Jump-Diffusion",
    "heston_nandi": "Heston-Nandi GARCH",
    "garch": "GARCH(1,1)",
    "ngarch": "NGARCH (Nonlinear Asymmetric)",
    "gjr_garch": "GJR-GARCH",
}


def _register_for_model(
    model_id: str,
    capability: PricingCapability,
    *providers: EngineProvider,
) -> None:
    """Register one or more providers under ``model_id`` (and its display alias)."""
    for provider in providers:
        EngineRegistry.register(model_id, capability, provider)
        legacy_name = _MODEL_ALIASES.get(model_id)
        if legacy_name is not None:
            EngineRegistry.register(legacy_name, capability, provider)


def register_all_engines() -> None:
    """
    Register all engines with the EngineRegistry.

    This function registers each engine for each model it supports.
    Called automatically when the engines package is imported.
    """
    # Import engines (deferred to avoid circular imports)
    from backend.engines.analytic_engine import BSAnalyticEngine
    from backend.engines.exotic import (
        ExoticAnalyticEngine,
        ExoticFourierEngine,
        ExoticMonteCarloEngine,
    )
    from backend.engines.fft_engine import FFTEngine
    from backend.engines.mc_engine import MonteCarloEngine
    from backend.engines.structured import StructuredProductMCEngine

    # GBM: closed-form (vanilla + exotic), FFT (vanilla + terminal exotic), MC (vanilla + exotic)
    _register_for_model(
        "gbm", PricingCapability.ANALYTICAL, BSAnalyticEngine, ExoticAnalyticEngine
    )
    _register_for_model(
        "gbm", PricingCapability.FFT, FFTEngine, ExoticFourierEngine
    )
    _register_for_model(
        "gbm", PricingCapability.MONTE_CARLO, MonteCarloEngine, ExoticMonteCarloEngine
    )

    # Characteristic-function + SDE models (Heston, Bates, Merton, Heston-Nandi)
    for model_id in ("heston", "bates", "merton", "heston_nandi"):
        _register_for_model(
            model_id, PricingCapability.FFT, FFTEngine, ExoticFourierEngine
        )
        _register_for_model(
            model_id,
            PricingCapability.MONTE_CARLO,
            MonteCarloEngine,
            ExoticMonteCarloEngine,
        )

    # Physical GARCH family: MonteCarloEngine does not support LRNVR vanilla
    # pricing (they use create_pricer() / AAD), while ExoticMonteCarloEngine
    # prices exotics via model.create_simulator().
    for model_id in ("garch", "ngarch", "gjr_garch"):
        _register_for_model(
            model_id, PricingCapability.MONTE_CARLO, ExoticMonteCarloEngine
        )

    # Risk-neutral discrete GARCH models (MC-only)
    for model_id in ("garch_q", "ngarch_q", "gjr_q"):
        _register_for_model(
            model_id,
            PricingCapability.MONTE_CARLO,
            MonteCarloEngine,
            ExoticMonteCarloEngine,
        )

    # AAD engine (requires JAX — defer JAX import until AAD is actually requested)
    import importlib.util

    if importlib.util.find_spec("jax") is not None:

        def _create_aad_engine():
            from backend.engines.aad import AADEngine

            return AADEngine()

        for model_id in (
            "gbm",
            "heston",
            "merton",
            "bates",
            "garch",
            "ngarch",
            "gjr_garch",
        ):
            _register_for_model(model_id, PricingCapability.AAD, _create_aad_engine)

    # Structured Product MC Engine — uses can_price() for dispatch,
    # registered as a fallback engine (not keyed by model name).
    EngineRegistry.register_fallback(StructuredProductMCEngine)


# Track if registration has been done
_registered: bool = False


def ensure_registered() -> None:
    """
    Ensure engines are registered (idempotent).

    This function can be called multiple times safely.
    Only the first call will perform registration.
    """
    global _registered
    if not _registered:
        register_all_engines()
        _registered = True
