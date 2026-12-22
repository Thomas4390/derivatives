"""
AAD Engine — Heston / Bates stochastic-vol parameter sensitivities (mixin)
==========================================================================

Method group extracted verbatim from ``AADEngine`` (behavior-preserving
code-movement): thin wrappers computing SDE (+ jump) parameter sensitivities via
``GreeksComputer.stochvol_greeks``. Stateful — they call ``self._build_extended_pricer``
/ ``self._sde_params`` / ``self._greeks_computer`` — so they live on a mixin that
``AADEngine`` inherits (resolves on the instance via the MRO). See
``_engine_protocol._AADEngineCore`` for the typed view of ``self``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.core.interfaces import Instrument, Model
from backend.core.market import MarketEnvironment

if TYPE_CHECKING:
    from backend.engines.aad._engine_protocol import _AADEngineCore

    _Base = _AADEngineCore
else:
    _Base = object


class _VolGreeksMixin(_Base):
    """Stochastic-vol parameter-sensitivity methods for ``AADEngine``."""

    def _stochvol_greeks(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
        expected_model_cls: type[Model] | None = None,
    ) -> dict[str, float]:
        """Shared implementation for Heston / Bates SDE parameter sensitivities."""
        if expected_model_cls is not None and not isinstance(model, expected_model_cls):
            raise TypeError(
                f"Expected {expected_model_cls.__name__}, got {type(model).__name__}"
            )
        extended_pricer, strategy = self._build_extended_pricer(
            instrument, model, market
        )
        sde_params = self._sde_params(model)
        return self._greeks_computer.stochvol_greeks(
            extended_pricer,
            S0=float(market.spot),
            r=float(market.rate),
            q=float(market.dividend_yield),
            T=float(instrument.maturity),
            sde_params=sde_params,
            param_names=strategy.extended_param_names,
        )

    def heston_vol_greeks(
        self, instrument: Instrument, model: Model, market: MarketEnvironment
    ) -> dict[str, float]:
        """Compute Heston SDE parameter sensitivities via AAD.

        Thin wrapper around GreeksComputer.stochvol_greeks().

        Returns dict with keys:
        - "price", "delta", "rho", "theta"
        - "dV_dv0", "dV_dkappa", "dV_dtheta", "dV_dalpha", "dV_drho"
        """
        from backend.models.heston import HestonModel

        return self._stochvol_greeks(instrument, model, market, HestonModel)

    def bates_vol_greeks(
        self, instrument: Instrument, model: Model, market: MarketEnvironment
    ) -> dict[str, float]:
        """Compute Bates SDE + jump parameter sensitivities via AAD.

        Thin wrapper around GreeksComputer.stochvol_greeks().

        Returns all Heston sensitivities plus:
        - "dV_dlam", "dV_dalpha_j", "dV_dsigma_j"
        """
        from backend.models.bates import BatesModel

        return self._stochvol_greeks(instrument, model, market, BatesModel)
