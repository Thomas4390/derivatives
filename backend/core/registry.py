"""
Engine Registry
===============

Factory that automatically selects the optimal pricing engine.

Priority: ANALYTICAL > FFT > MONTE_CARLO > AAD

Supports multiple engines per ``(model_key, capability)`` pair (stored as
immutable tuples so ``dict(EngineRegistry._engines)`` snapshots in tests
are isolation-safe) and resolves both canonical ``model.model_id`` and
legacy display ``model.name`` keys.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Callable

from backend.core.interfaces import Instrument, Model, Priceable, PricingEngine
from backend.core.market import MarketEnvironment
from backend.core.result_types import PricingCapability, PricingResult
from backend.utils.logging import get_logger

logger = get_logger(__name__)

# Type alias for engine providers: Class, pre-configured instance, or factory
EngineProvider = type[PricingEngine] | Callable[[], PricingEngine] | PricingEngine


def _normalize_providers(
    value: EngineProvider | tuple[EngineProvider, ...],
) -> tuple[EngineProvider, ...]:
    """Accept both legacy single providers and multi-engine tuples."""
    if isinstance(value, tuple):
        return value
    return (value,)


class EngineRegistry:
    """
    Factory that automatically selects the optimal pricing engine.

    Priority: ANALYTICAL > FFT > MONTE_CARLO > AAD

    Maintains a mapping of ``(model_key, capability) -> tuple[EngineProvider, ...]``
    so multiple disjoint engines (e.g. ``BSAnalyticEngine`` for vanillas and
    ``ExoticAnalyticEngine`` for exotics) can coexist under the same
    ``(model, capability)`` slot and dispatch via ``can_price()``.
    """

    PRIORITY = [
        PricingCapability.ANALYTICAL,
        PricingCapability.FFT,
        PricingCapability.MONTE_CARLO,
        PricingCapability.AAD,
    ]

    _engines: dict[tuple[str, PricingCapability], tuple[EngineProvider, ...]] = {}
    _fallback_engines: list[EngineProvider] = []
    _bootstrap: Callable[[], None] | None = None
    _bootstrapped: bool = False

    @classmethod
    def set_bootstrap(cls, fn: Callable[[], None]) -> None:
        """Register a lazy one-shot initializer invoked before first lookup."""
        cls._bootstrap = fn

    @classmethod
    def _ensure_bootstrapped(cls) -> None:
        if cls._bootstrapped or cls._engines or cls._fallback_engines:
            return
        cls._bootstrapped = True
        if cls._bootstrap is not None:
            cls._bootstrap()

    @classmethod
    def register(
        cls,
        model_name: str,
        capability: PricingCapability,
        engine_provider: EngineProvider,
        *,
        replace_existing: bool = False,
    ) -> None:
        """
        Register an engine for a model/capability pair.

        By default appends to the provider tuple for ``(model_name, capability)``
        (deduplicating identical providers) so vanilla and exotic engines can
        share a capability slot. Pass ``replace_existing=True`` to overwrite.
        """
        key = (model_name, capability)
        if replace_existing or key not in cls._engines:
            cls._engines[key] = (engine_provider,)
            return
        existing = _normalize_providers(cls._engines[key])
        if engine_provider not in existing:
            cls._engines[key] = existing + (engine_provider,)

    @classmethod
    def _instantiate(cls, provider: EngineProvider) -> PricingEngine:
        """Instantiate an engine from a provider."""
        if isinstance(provider, PricingEngine):
            return provider
        if callable(provider):
            return provider()
        raise TypeError(f"Invalid engine provider: {provider}")

    @classmethod
    def unregister(cls, model_name: str, capability: PricingCapability) -> bool:
        """Remove all engine registrations for a model/capability pair."""
        key = (model_name, capability)
        if key in cls._engines:
            del cls._engines[key]
            return True
        return False

    @classmethod
    def clear(cls) -> None:
        """Remove all registered engines and fallbacks."""
        cls._engines.clear()
        cls._fallback_engines.clear()
        cls._bootstrapped = True

    @classmethod
    def register_fallback(cls, engine_provider: EngineProvider) -> None:
        """Register a fallback engine that uses ``can_price()`` for dispatch."""
        if engine_provider not in cls._fallback_engines:
            cls._fallback_engines.append(engine_provider)

    @classmethod
    def _lookup_providers(
        cls, model: Model, capability: PricingCapability
    ) -> tuple[EngineProvider, ...]:
        """Collect providers registered under ``model.model_id`` and ``model.name``."""
        providers: list[EngineProvider] = []
        seen_keys: set[str] = set()
        for model_key in (model.model_id, model.name):
            if model_key in seen_keys:
                continue
            seen_keys.add(model_key)
            raw = cls._engines.get((model_key, capability))
            if raw is not None:
                for p in _normalize_providers(raw):
                    if p not in providers:
                        providers.append(p)
        return tuple(providers)

    @classmethod
    def get_engine(
        cls,
        instrument: Priceable,
        model: Model,
        preferred: PricingCapability | None = None,
    ) -> PricingEngine:
        """
        Get the optimal engine for an instrument/model pair.

        Enforces ``engine.can_price(instrument, model)`` in both automatic
        priority selection and explicit ``preferred`` mode.
        """
        cls._ensure_bootstrapped()
        if isinstance(instrument, Instrument):
            exercise = instrument.exercise_style

            if preferred is not None:
                providers = cls._lookup_providers(model, preferred)
                saw_exercise_mismatch = False
                for provider in providers:
                    engine = cls._instantiate(provider)
                    if exercise not in engine.supported_exercises:
                        saw_exercise_mismatch = True
                        continue
                    if engine.can_price(instrument, model):
                        return engine
                if saw_exercise_mismatch and not cls._fallback_engines:
                    raise ValueError(
                        f"Engine {preferred.name} does not support {exercise.name} exercise"
                    )
                if providers and saw_exercise_mismatch:
                    # Check if a fallback matches before raising exercise mismatch
                    for provider in cls._fallback_engines:
                        engine = cls._instantiate(provider)
                        if (
                            engine.capability == preferred
                            and engine.can_price(instrument, model)
                        ):
                            return engine
                    raise ValueError(
                        f"Engine {preferred.name} does not support {exercise.name} exercise"
                    )
                # Try matching-capability fallbacks
                for provider in cls._fallback_engines:
                    engine = cls._instantiate(provider)
                    if (
                        engine.capability == preferred
                        and engine.can_price(instrument, model)
                    ):
                        return engine
                raise ValueError(
                    f"No compatible {preferred.name} engine found for "
                    f"{type(instrument).__name__} under {model.name}. "
                    f"Registered engines: {cls.list_engines()}"
                )

            # Auto-select by priority
            for capability in cls.PRIORITY:
                if capability not in model.supported_engines:
                    continue
                for provider in cls._lookup_providers(model, capability):
                    engine = cls._instantiate(provider)
                    if exercise in engine.supported_exercises and engine.can_price(
                        instrument, model
                    ):
                        logger.debug(
                            "Selected engine %s for %s/%s",
                            engine.__class__.__name__,
                            model.name,
                            type(instrument).__name__,
                        )
                        return engine

        # Fallback: try engines that use can_price() for dispatch (e.g. StructuredProduct)
        for provider in cls._fallback_engines:
            engine = cls._instantiate(provider)
            if preferred is not None and engine.capability != preferred:
                continue
            if engine.can_price(instrument, model):
                logger.debug(
                    "Fallback engine %s matched for %s",
                    engine.__class__.__name__,
                    type(instrument).__name__,
                )
                return engine

        registered = cls.list_engines()
        raise ValueError(
            f"No compatible engine found for {type(instrument).__name__} / {model.name}. "
            f"Registered engines: {registered}"
        )

    @classmethod
    def price(
        cls,
        instrument: Priceable,
        model: Model,
        market: MarketEnvironment,
        preferred: PricingCapability | None = None,
    ) -> PricingResult:
        """Convenience method: get engine and price in one call."""
        engine = cls.get_engine(instrument, model, preferred)
        return engine.price(instrument, model, market)

    @classmethod
    def list_engines(cls) -> list[tuple[str, str]]:
        """List all registered ``(model_key, capability_name)`` slots."""
        cls._ensure_bootstrapped()
        return [(model, cap.name) for model, cap in cls._engines]

    @classmethod
    def list_fallbacks(cls) -> list[str]:
        """List class names of registered fallback engines."""
        cls._ensure_bootstrapped()
        names: list[str] = []
        for provider in cls._fallback_engines:
            if isinstance(provider, type):
                names.append(provider.__name__)
            elif isinstance(provider, PricingEngine):
                names.append(provider.__class__.__name__)
            else:
                names.append(getattr(provider, "__name__", repr(provider)))
        return names


# =============================================================================
# Module-level convenience function
# =============================================================================


def price(
    instrument: Priceable,
    model: Model,
    market: MarketEnvironment,
    method: PricingCapability | None = None,
) -> PricingResult:
    """Price an instrument or structured product under a model."""
    return EngineRegistry.price(instrument, model, market, method)
