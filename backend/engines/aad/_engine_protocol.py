"""
AAD Engine — structural typing view for method-group mixins
===========================================================

Typing-only Protocol describing the core ``AADEngine`` attributes and helper
methods that the extracted method-group mixins (``_StripBatchMixin``,
``_VolGreeksMixin``, ``_CalibrationMixin``) call on ``self``.

At runtime the mixins inherit ``object``; under ``TYPE_CHECKING`` they inherit
this Protocol so the static checker can resolve ``self._factory``,
``self._get_strategy(...)`` etc. on the mixins without re-declaring them. This
has **no runtime effect** — it exists purely to keep ``mypy`` accurate after the
god-class decomposition (pure code-movement, behavior-preserving).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    from backend.core.interfaces import Instrument, Model
    from backend.core.market import MarketEnvironment
    from backend.engines.aad.greeks_computer import GreeksComputer
    from backend.engines.aad.pricer_factory import PricerFactory


class _AADEngineCore(Protocol):
    """Core engine surface the mixins rely on (see module docstring)."""

    n_paths: int
    seed: int
    _factory: PricerFactory
    _greeks_computer: GreeksComputer

    def _get_strategy(self, model: Model) -> Any: ...

    def _get_n_steps(self, T: float) -> int: ...

    def _get_sigma(self, model: Model) -> float: ...

    def _select_payoff(
        self,
        instrument: Instrument,
        market: MarketEnvironment | None = ...,
        model_or_strategy: Any = ...,
    ) -> Any: ...

    def _engine_label(self, model: Model) -> str: ...

    def _build_extended_pricer(
        self, instrument: Instrument, model: Model, market: MarketEnvironment
    ) -> tuple[Callable, Any]: ...

    def _sde_params(self, model: Model) -> dict[str, float]: ...
