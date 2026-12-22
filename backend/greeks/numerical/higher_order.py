"""
Higher-Order Numerical Greeks
=============================

Standalone cross finite-difference computation for second-order (vanna, volga,
charm, veta) and third-order (speed, zomma, color, ultima) Greeks.

Extracted from ``GreeksCalculator`` so ``backend.greeks.strategies`` and
``backend.greeks.calculator`` can share the implementation without a circular
dependency.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import Any

from backend.core.interfaces import Model, Priceable, PricingEngine
from backend.core.market import MarketEnvironment
from backend.greeks._instrument_utils import create_decayed_instrument
from backend.greeks.numerical.config import DEFAULT_BUMP_CONFIG, GreeksBumpConfig
from backend.models.vol_bump import create_vol_bumped_model
from backend.utils.constants.greeks import (
    ULTIMA_SCALE,
    VANNA_SCALE,
    VEGA_SCALE,
    VOLGA_SCALE,
    ZOMMA_SCALE,
)
from backend.utils.constants.time import CALENDAR_DAYS_PER_YEAR


def compute_numerical_higher_order_greeks(
    engine: PricingEngine,
    instrument: Priceable,
    model: Model,
    market: MarketEnvironment,
    config: GreeksBumpConfig | None = None,
) -> dict[str, float]:
    """
    Calculate higher-order Greeks using numerical cross finite differences.

    Volatility-related Greeks (vanna, volga, zomma, veta, ultima) delegate to
    ``create_vol_bumped_model`` (``VolBumpable``). Time-decay Greeks (charm,
    color, veta) delegate to ``create_decayed_instrument`` (``with_maturity``).

    Parameters
    ----------
    engine : PricingEngine
        Pricing engine used to revalue bumped scenarios.
    instrument : Priceable
        Instrument to differentiate.
    model : Model
        Stochastic pricing model.
    market : MarketEnvironment
        Base market conditions.
    config : GreeksBumpConfig, optional
        Perturbation step sizes (defaults to ``DEFAULT_BUMP_CONFIG``).

    Returns
    -------
    dict[str, float]
        Mapping with keys ``vanna``, ``volga``, ``charm``, ``veta``,
        ``speed``, ``zomma``, ``color``, ``ultima``.
    """
    cfg = config or DEFAULT_BUMP_CONFIG
    price_cache: dict[tuple[Any, Any, Any], float] = {}

    def price_at(inst: Priceable, mod: Model, mkt: MarketEnvironment) -> float:
        try:
            key: tuple[Any, Any, Any] = (inst, mod, mkt)
            hash(key)
        except TypeError:
            key = (id(inst), id(mod), id(mkt))
        val = price_cache.get(key)
        if val is None:
            val = engine.price(inst, mod, mkt).price
            price_cache[key] = val
        return val

    h_s = market.spot * cfg.spot_bump
    h_t = cfg.time_bump_days / CALENDAR_DAYS_PER_YEAR
    h_v = cfg.vol_bump

    s_up = market.bump_spot(h_s)
    s_down = market.bump_spot(-h_s)
    mod_up = create_vol_bumped_model(model, h_v)
    mod_down = create_vol_bumped_model(model, -h_v)

    result: dict[str, float] = {
        "vanna": 0.0,
        "volga": 0.0,
        "charm": 0.0,
        "veta": 0.0,
        "speed": 0.0,
        "zomma": 0.0,
        "color": 0.0,
        "ultima": 0.0,
    }

    # VANNA, VOLGA, ZOMMA, ULTIMA
    if mod_up is not None and mod_down is not None:
        v_up_vup = price_at(instrument, mod_up, s_up)
        v_mid_vup = price_at(instrument, mod_up, market)
        v_dn_vup = price_at(instrument, mod_up, s_down)
        v_up_vdn = price_at(instrument, mod_down, s_up)
        v_mid_vdn = price_at(instrument, mod_down, market)
        v_dn_vdn = price_at(instrument, mod_down, s_down)

        delta_vup = (v_up_vup - v_dn_vup) / (2 * h_s)
        delta_vdn = (v_up_vdn - v_dn_vdn) / (2 * h_s)
        result["vanna"] = (delta_vup - delta_vdn) / (2 * h_v) / VANNA_SCALE

        gamma_vup = (v_up_vup - 2 * v_mid_vup + v_dn_vup) / (h_s**2)
        gamma_vdn = (v_up_vdn - 2 * v_mid_vdn + v_dn_vdn) / (h_s**2)
        result["zomma"] = (gamma_vup - gamma_vdn) / (2 * h_v) / ZOMMA_SCALE

        mod_2up = create_vol_bumped_model(model, 2 * h_v)
        mod_2dn = create_vol_bumped_model(model, -2 * h_v)
        if mod_2up is not None and mod_2dn is not None:
            v_2up = price_at(instrument, mod_2up, market)
            v_0 = price_at(instrument, model, market)
            v_2dn = price_at(instrument, mod_2dn, market)
            result["volga"] = (v_2up - 2 * v_0 + v_2dn) / (2 * h_v) ** 2 / VOLGA_SCALE
            volga_up = (v_2up - 2 * v_mid_vup + v_0) / (h_v**2)
            volga_dn = (v_0 - 2 * v_mid_vdn + v_2dn) / (h_v**2)
            result["ultima"] = (volga_up - volga_dn) / (2 * h_v) / ULTIMA_SCALE

    # CHARM, COLOR, VETA
    decayed = create_decayed_instrument(instrument, max(instrument.maturity - h_t, 0.001))
    v_up = price_at(instrument, model, s_up)
    v_dn = price_at(instrument, model, s_down)
    if decayed is not None:
        v_0 = price_at(instrument, model, market)
        v_up_later = price_at(decayed, model, s_up)
        v_mid_later = price_at(decayed, model, market)
        v_dn_later = price_at(decayed, model, s_down)

        delta_now = (v_up - v_dn) / (2 * h_s)
        delta_later = (v_up_later - v_dn_later) / (2 * h_s)
        result["charm"] = (delta_later - delta_now) / cfg.time_bump_days

        gamma_now = (v_up - 2 * v_0 + v_dn) / (h_s**2)
        gamma_later = (v_up_later - 2 * v_mid_later + v_dn_later) / (h_s**2)
        result["color"] = (gamma_later - gamma_now) / cfg.time_bump_days

        if mod_up is not None and mod_down is not None:
            vega_now = (
                price_at(instrument, mod_up, market) - price_at(instrument, mod_down, market)
            ) / (2 * h_v)
            vega_later = (
                price_at(decayed, mod_up, market) - price_at(decayed, mod_down, market)
            ) / (2 * h_v)
            result["veta"] = (vega_later - vega_now) / cfg.time_bump_days / VEGA_SCALE

    # SPEED = dGamma/dS (four-point stencil reusing v_up / v_dn)
    v_2up = price_at(instrument, model, market.bump_spot(2 * h_s))
    v_2dn = price_at(instrument, model, market.bump_spot(-2 * h_s))
    result["speed"] = (v_2up - 2 * v_up + 2 * v_dn - v_2dn) / (2 * h_s**3)

    return result
