"""
Greeks Service for Simulation Explorer.

Computes Greeks surfaces (vs spot) for:
- Option strategies (vanilla + exotic) via analytical BS / exotic engine
- Structured products via MC bump-and-reprice

Author: Thomas Vaudescal
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import numpy as np

from backend.engines.exotic_engine import (
    ASIAN_GEO,
    ASSET_OR_NOTHING,
    BARRIER,
    CHOOSER,
    DIGITAL,
    GAP,
    LOOKBACK_FIXED,
    LOOKBACK_FLOATING,
    POWER,
    exotic_greeks_surface,
)
from backend.engines.vectorized_bs import calculate_greeks_vectorized
from backend.utils.math import implied_volatility
from config.constants import CONTRACT_MULTIPLIER

_TYPE_MAP = {
    "barrier": BARRIER,
    "asian": ASIAN_GEO,
    "digital": DIGITAL,
    "lookback_floating": LOOKBACK_FLOATING,
    "lookback_fixed": LOOKBACK_FIXED,
    "chooser": CHOOSER,
    "asset_or_nothing": ASSET_OR_NOTHING,
    "power": POWER,
    "gap": GAP,
}

_GREEK_NAMES = ["price", "delta", "gamma", "vega", "theta", "rho"]
DISPLAY_GREEKS = ["delta", "gamma", "vega", "theta", "rho"]


def _haug_greeks_surface(
    inst_cls: str,
    spot_range: np.ndarray,
    strike: float,
    t: float,
    rate: float,
    sigma: float,
    is_call: bool,
    meta: dict,
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """Per-spot registry Greeks for a Haug family that has no integer Numba kernel.

    Returns an ``(n, 6)`` array ``[price, delta, gamma, vega, theta, rho]`` built
    by differentiating the ``exotic_advanced`` instrument through the backend
    ``GreeksCalculator`` (via the options_greeks adapter). Threads ``dividend_yield``
    and family-specific ``params`` cleanly.
    """
    from streamlit_app.simulation.utils.exotic_loader import get_exotic_all_greeks_fn

    all_greeks = get_exotic_all_greeks_fn()
    p = meta.get("params", {}) or {}
    bar = float(p.get("barrier", meta.get("barrier", 0.0)))
    is_up = bool(p.get("is_up", meta.get("is_up", True)))
    is_ki = bool(p.get("is_knock_in", meta.get("is_knock_in", False)))
    extra1 = (
        float(meta.get("power_n", 0.0))
        if inst_cls in ("powered", "capped_power")
        else 0.0
    )
    cap = float(meta.get("cap", 0.0))
    opt_int = 1 if is_call else 0
    out = np.zeros((len(spot_range), 6))
    for i, s in enumerate(spot_range):
        g = all_greeks(
            float(s),
            float(strike),
            t,
            rate,
            sigma,
            opt_int,
            inst_cls,
            barrier=bar,
            is_up=is_up,
            is_knock_in=is_ki,
            extra1=extra1,
            dividend_yield=dividend_yield,
            cap=cap,
            params=p or None,
            include_higher_order=False,
        )
        out[i] = np.where(np.isnan(g[:6]), 0.0, g[:6])
    return out


GREEK_TITLES = {
    "price": "Price (V)",
    "delta": "Delta (\u2202V/\u2202S)",
    "gamma": "Gamma (\u2202\u00b2V/\u2202S\u00b2)",
    "vega": "Vega (\u2202V/\u2202\u03c3)",
    "theta": "Theta (\u2202V/\u2202t)",
    "rho": "Rho (\u2202V/\u2202r)",
}


# ─────────────────────────────────────────────────────────────────────
# Internal: compute Greeks at a single DTE
# ─────────────────────────────────────────────────────────────────────


def _compute_greeks_at_dte(
    position_arrays: dict,
    spot_range: np.ndarray,
    rate: float,
    sigma: float,
    time_to_expiry: float,
    current_spot: float = 0.0,
    sigmas: np.ndarray | None = None,
    q: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute aggregated Greeks across spot_range for a single time_to_expiry.

    ``sigmas`` (optional) supplies a per-leg volatility so each leg is greeked at
    its own implied vol (the practitioner-BS convention); when omitted the shared
    scalar ``sigma`` is used for every leg (flat-vol BS). Continuous dividend
    yield ``q`` is threaded into vanilla BS, basic exotic and Haug exotic kernels.
    """
    n = len(spot_range)
    strikes = position_arrays.get("strikes", np.array([]))
    option_types = position_arrays.get("option_types", np.array([]))
    position_types = position_arrays.get("position_types", np.array([]))
    quantities = position_arrays.get("quantities", np.array([]))
    exotic_metadata = position_arrays.get("exotic_metadata", [])
    stock_quantity = position_arrays.get("stock_quantity", 0.0)

    total = {name: np.zeros(n) for name in _GREEK_NAMES}
    t = max(time_to_expiry, 1e-6)

    for j in range(len(strikes)):
        meta = exotic_metadata[j] if j < len(exotic_metadata) else None
        is_exotic = meta and meta.get("instrument_class", "vanilla") != "vanilla"
        leg_sigma = float(sigmas[j]) if sigmas is not None else sigma

        if is_exotic and meta["instrument_class"] not in _TYPE_MAP:
            # Haug-catalog family (no integer Numba kernel) → registry Greeks.
            inst_cls = meta["instrument_class"]
            is_call = option_types[j] == 1.0
            leg_greeks = _haug_greeks_surface(
                inst_cls,
                spot_range,
                strikes[j],
                t,
                rate,
                leg_sigma,
                is_call,
                meta,
                dividend_yield=q,
            )
        elif is_exotic:
            inst_cls = meta["instrument_class"]
            opt_type = _TYPE_MAP[inst_cls]
            H = meta.get("barrier", 0.0) if inst_cls == "barrier" else 0.0
            ref_spot = (
                meta.get("ref_spot", current_spot)
                if inst_cls == "lookback_floating"
                else 0.0
            )
            extra1 = 0.0
            if inst_cls == "chooser":
                extra1 = meta.get("extra1", meta.get("choice_time_pct", 0.5) * t)
            elif inst_cls == "power":
                extra1 = meta.get("extra1", meta.get("power_n", 2.0))
            elif inst_cls == "gap":
                extra1 = meta.get("extra1", meta.get("gap_trigger", strikes[j]))

            is_call = option_types[j] == 1.0
            surface = exotic_greeks_surface(
                opt_type,
                spot_range,
                strikes[j],
                t,
                rate,
                q,
                leg_sigma,
                is_call,
                H,
                ref_spot,
                ref_spot,
                meta.get("is_knock_in", False),
                meta.get("is_up", True),
                meta.get("rebate", 0.0),
                meta.get("payout", 1.0),
                extra1,
            )
            leg_greeks = np.where(np.isnan(surface), 0.0, surface)
        else:
            opt_int = int(option_types[j]) if option_types[j] == 1.0 else 0
            full = calculate_greeks_vectorized(
                spot_range,
                strikes[j],
                t,
                rate,
                leg_sigma,
                opt_int,
                dividend_yield=q,
            )
            leg_greeks = np.where(np.isnan(full[:, :6]), 0.0, full[:, :6])

        # Option Greeks are per share; scale to share-equivalents (1 contract =
        # CONTRACT_MULTIPLIER shares) so they combine with the stock leg's delta
        # (raw shares) on the same footing — see the options_greeks reference.
        scale = quantities[j] * position_types[j] * CONTRACT_MULTIPLIER
        for k, name in enumerate(_GREEK_NAMES):
            total[name] += leg_greeks[:, k] * scale

    if stock_quantity != 0:
        total["delta"] += stock_quantity

    return total


# ─────────────────────────────────────────────────────────────────────
# Public: single-DTE Greeks (kept for SP mode)
# ─────────────────────────────────────────────────────────────────────


def compute_strategy_greeks(
    position_arrays: dict,
    spot: float,
    rate: float,
    sigma: float,
    time_to_expiry: float,
    n_points: int = 200,
    spot_range_pct: float = 0.30,
    q: float = 0.0,
) -> dict:
    """Compute Greeks across spot range at a single DTE."""
    spot_range = np.linspace(
        spot * (1 - spot_range_pct),
        spot * (1 + spot_range_pct),
        n_points,
    )
    total = _compute_greeks_at_dte(
        position_arrays,
        spot_range,
        rate,
        sigma,
        time_to_expiry,
        current_spot=spot,
        q=q,
    )
    current_idx = np.argmin(np.abs(spot_range - spot))
    return {
        "spot_range": spot_range,
        "greeks": {name: total[name] for name in DISPLAY_GREEKS},
        "current_values": {
            name: float(total[name][current_idx]) for name in DISPLAY_GREEKS
        },
        "price_curve": total["price"],
    }


# ─────────────────────────────────────────────────────────────────────
# Public: multi-DTE surface (for DTE slider + 3D)
# ─────────────────────────────────────────────────────────────────────


def _build_dte_range(max_dte_days: int, n_steps: int = 25) -> list[int]:
    """Build a DTE range adapted to the maturity."""
    if max_dte_days <= 1:
        return [1]
    step = max(1, max_dte_days // n_steps)
    values = list(range(1, max_dte_days + 1, step))
    if max_dte_days not in values:
        values.append(max_dte_days)
    return values


def compute_strategy_greeks_surface(
    position_arrays: dict,
    spot: float,
    rate: float,
    sigma: float,
    time_to_expiry: float,
    n_spot_points: int = 200,
    spot_range_pct: float = 0.30,
    n_dte_steps: int = 25,
    n_steps: int = 252,
    q: float = 0.0,
) -> dict:
    """
    Compute Greeks across spot_range x DTE_range.

    The DTE axis indexes the simulation grid: 1 step = 1 "day", so the maximum
    days-to-expiration equals ``n_steps`` (the configured "Time Steps") and the
    maturity at ``d`` days is ``d * (time_to_expiry / n_steps)`` years.

    Returns dict with keys:
        spot_range, dte_values, greeks_by_dte, price_by_dte
    """
    spot_range = np.linspace(
        spot * (1 - spot_range_pct),
        spot * (1 + spot_range_pct),
        n_spot_points,
    )
    max_dte_days = max(1, n_steps)
    dt = time_to_expiry / n_steps
    dte_values = _build_dte_range(max_dte_days, n_dte_steps)

    greeks_by_dte = {}
    price_by_dte = {}

    for dte in dte_values:
        t = dte * dt
        total = _compute_greeks_at_dte(
            position_arrays,
            spot_range,
            rate,
            sigma,
            t,
            current_spot=spot,
            q=q,
        )
        greeks_by_dte[dte] = {name: total[name] for name in DISPLAY_GREEKS}
        price_by_dte[dte] = total["price"]

    return {
        "spot_range": spot_range,
        "dte_values": dte_values,
        "greeks_by_dte": greeks_by_dte,
        "price_by_dte": price_by_dte,
    }


def compute_strategy_greeks_surface_practitioner(
    position_arrays: dict,
    spot: float,
    rate: float,
    time_to_expiry: float,
    fallback_sigma: float,
    q: float = 0.0,
    n_spot_points: int = 121,
    spot_range_pct: float = 0.30,
    n_dte_steps: int = 12,
    n_steps: int = 252,
) -> dict:
    """Black-Scholes Greeks surface with a PER-LEG implied volatility.

    Each vanilla leg is greeked at its own implied vol, backed out from that
    leg's premium via the safeguarded-Newton BS inversion (the practitioner-BS
    convention), instead of a single flat vol shared across the whole position.
    Legs whose IV cannot be inverted (exotics, or premiums outside the
    no-arbitrage band) fall back to ``fallback_sigma``. The grid defaults match
    ``compute_strategy_greeks_surface_model`` so the two can be overlaid on a
    shared DTE slider.

    Returns the same dict shape as ``compute_strategy_greeks_surface``.
    """
    strikes = np.asarray(position_arrays.get("strikes", []), dtype=float)
    option_types = np.asarray(position_arrays.get("option_types", []), dtype=float)
    premiums = np.asarray(position_arrays.get("premiums", []), dtype=float)
    exotic_metadata = position_arrays.get("exotic_metadata", [])

    # Per-leg implied vol: vanilla legs invert BS from their own premium; exotic
    # or non-invertible legs keep the flat fallback vol.
    sigmas = np.full(len(strikes), float(fallback_sigma), dtype=float)
    for j in range(len(strikes)):
        meta = exotic_metadata[j] if j < len(exotic_metadata) else None
        is_exotic = meta and meta.get("instrument_class", "vanilla") != "vanilla"
        if is_exotic or j >= len(premiums):
            continue
        iv = implied_volatility(
            float(premiums[j]),
            spot,
            float(strikes[j]),
            time_to_expiry,
            rate,
            bool(option_types[j] == 1.0),
            q,
        )
        if np.isfinite(iv) and iv > 0.0:
            sigmas[j] = iv

    spot_range = np.linspace(
        spot * (1 - spot_range_pct), spot * (1 + spot_range_pct), n_spot_points
    )
    max_dte_days = max(1, n_steps)
    dt = time_to_expiry / n_steps
    dte_values = _build_dte_range(max_dte_days, n_dte_steps)

    greeks_by_dte: dict = {}
    price_by_dte: dict = {}
    for dte in dte_values:
        t = dte * dt
        total = _compute_greeks_at_dte(
            position_arrays,
            spot_range,
            rate,
            float(fallback_sigma),
            t,
            current_spot=spot,
            sigmas=sigmas,
            q=q,
        )
        greeks_by_dte[dte] = {name: total[name] for name in DISPLAY_GREEKS}
        price_by_dte[dte] = total["price"]

    return {
        "spot_range": spot_range,
        "dte_values": dte_values,
        "greeks_by_dte": greeks_by_dte,
        "price_by_dte": price_by_dte,
    }


# ─────────────────────────────────────────────────────────────────────
# Model-consistent Greeks surface (vanilla strategies)
# ─────────────────────────────────────────────────────────────────────


def _second_derivative_uniform(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Direct 3-point centered second derivative on a uniform spot grid.

    Avoids the 4x truncation-error blowup of applying ``np.gradient`` twice
    (which spans ``2*dx`` instead of ``dx``).
    """
    n = len(y)
    if n < 4:
        return np.gradient(np.gradient(y, x), x)
    dx = float(x[1] - x[0])
    dx2 = dx * dx
    out = np.empty(n, dtype=float)
    out[1:-1] = (y[2:] - 2.0 * y[1:-1] + y[:-2]) / dx2
    out[0] = (2.0 * y[0] - 5.0 * y[1] + 4.0 * y[2] - y[3]) / dx2
    out[-1] = (2.0 * y[-1] - 5.0 * y[-2] + 4.0 * y[-3] - y[-4]) / dx2
    return out


def compute_strategy_greeks_surface_model(
    position_arrays: dict,
    model_key: str,
    model_params: dict,
    spot: float,
    rate: float,
    q: float,
    time_to_expiry: float,
    n_spot_points: int = 121,
    spot_range_pct: float = 0.30,
    n_dte_steps: int = 12,
    n_steps: int = 252,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict | None:
    """Greeks surface under the SELECTED model.

    * Pure-vanilla **GBM** uses exact analytical Black-Scholes Greeks directly
      (eliminating FFT interpolation/differentiation error).
    * **Heston / Merton / Bates / custom-FFT** differentiate the $C^2$ cubic-spline
      FFT value curve with direct 3-point centered Gamma.
    * **GARCH / NGARCH / GJR** reuse a single shared innovation matrix across
      ``(N-1, N, N+1)`` daily steps and divide by the actual discrete step span
      so Theta preserves exact CRN without step-count noise or scaling bias.
    """
    from config.constants import GREEKS_MC_PATHS, MC_PRICING_SEED
    from services.consistent_pricing import _GARCH_KEYS, strategy_value_curve

    spot_range = np.linspace(
        spot * (1 - spot_range_pct), spot * (1 + spot_range_pct), n_spot_points
    )
    # DTE axis indexes the simulation grid: 1 step = 1 "day" (max = n_steps).
    max_dte_days = max(1, n_steps)
    dt = time_to_expiry / n_steps
    dte_values = _build_dte_range(max_dte_days, n_dte_steps)

    strikes = np.asarray(position_arrays.get("strikes", []), dtype=float)
    if strikes.size == 0:
        return None
    exotic_meta = position_arrays.get("exotic_metadata", [])
    has_exotic = any(
        (exotic_meta[j] or {}).get("instrument_class", "vanilla") != "vanilla"
        for j in range(min(strikes.size, len(exotic_meta)))
    )

    mk = model_key.lower()

    # Pure-vanilla GBM: model-consistent Greeks ARE exact analytical BS Greeks.
    if mk == "gbm" and not has_exotic:
        sigma_gbm = float(model_params.get("sigma", 0.20))
        greeks_by_dte: dict = {}
        price_by_dte: dict = {}
        n_total = len(dte_values)
        for n_done, dte in enumerate(dte_values, start=1):
            t = dte * dt
            total = _compute_greeks_at_dte(
                position_arrays,
                spot_range,
                rate,
                sigma_gbm,
                t,
                current_spot=spot,
                q=q,
            )
            greeks_by_dte[dte] = {name: total[name] for name in DISPLAY_GREEKS}
            price_by_dte[dte] = total["price"]
            if progress_callback:
                progress_callback(
                    n_done / n_total, f"Model Greeks: {n_done}/{n_total} DTE"
                )
        return {
            "spot_range": spot_range,
            "dte_values": dte_values,
            "greeks_by_dte": greeks_by_dte,
            "price_by_dte": price_by_dte,
        }

    d_vol, d_rate = 0.005, 1e-4
    d_t = 1.0 / 365.0  # one calendar day (theta reporting scale, see THETA_SCALE)

    greeks_by_dte = {}
    price_by_dte = {}
    n_done, n_total = 0, len(dte_values)
    is_garch = mk in _GARCH_KEYS

    for dte in dte_values:
        t = dte * dt

        def value(vol_bump=0.0, rate_bump=0.0, mat=t, base_t=t, garch_noise=None):
            # ``step_ref_maturity=base_t`` keeps any exotic-leg MC step count fixed
            # across the theta maturity bumps (mat = t +- 1 day) so the bumped
            # curves stay common-random-number aligned (no step-count jump noise).
            return strategy_value_curve(
                model_key,
                model_params,
                position_arrays,
                spot_range,
                rate,
                q,
                mat,
                vol_bump=vol_bump,
                rate_bump=rate_bump,
                step_ref_maturity=base_t,
                garch_noise=garch_noise,
            )

        if is_garch:
            # Discrete daily GARCH: share one (half_paths, n_base + 1) innovation
            # matrix across N-1, N, and N+1 steps and divide by the exact daily
            # step span so CRN stays 100% aligned and Theta has zero scaling bias.
            n_base = max(round(t * 252.0), 1)
            n_up = n_base + 1
            t_base = n_base / 252.0
            t_up_g = n_up / 252.0
            half_paths = (
                GREEKS_MC_PATHS // 2
                if GREEKS_MC_PATHS % 2 == 0
                else GREEKS_MC_PATHS
            )
            z_max = np.random.default_rng(MC_PRICING_SEED).standard_normal(
                (half_paths, n_up)
            )
            z_base = np.ascontiguousarray(z_max[:, :n_base])

            base = value(mat=t_base, garch_noise=z_base)
            if base is None:
                return None

            v_up = value(vol_bump=d_vol, mat=t_base, garch_noise=z_base)
            v_dn = value(vol_bump=-d_vol, mat=t_base, garch_noise=z_base)
            r_up = value(rate_bump=d_rate, mat=t_base, garch_noise=z_base)
            r_dn = value(rate_bump=-d_rate, mat=t_base, garch_noise=z_base)
            val_up = value(mat=t_up_g, garch_noise=z_max)

            if n_base >= 2:
                n_dn = n_base - 1
                t_dn_g = n_dn / 252.0
                z_dn = np.ascontiguousarray(z_max[:, :n_dn])
                val_dn = value(mat=t_dn_g, garch_noise=z_dn)
                theta_span = t_up_g - t_dn_g
            else:
                val_dn = base
                theta_span = t_up_g - t_base

            if any(c is None for c in (v_up, v_dn, r_up, r_dn, val_up, val_dn)):
                return None

            theta = -(val_up - val_dn) / theta_span / 365.0
        else:
            base = value()
            if base is None:
                return None  # exotic legs / unsupported model -> BS fallback

            v_up, v_dn = value(vol_bump=d_vol), value(vol_bump=-d_vol)
            r_up, r_dn = value(rate_bump=d_rate), value(rate_bump=-d_rate)
            t_up_mat = t + d_t
            t_dn_mat = max(t - d_t, 1e-6)
            t_up_val, t_dn_val = value(mat=t_up_mat), value(mat=t_dn_mat)
            if any(c is None for c in (v_up, v_dn, r_up, r_dn, t_up_val, t_dn_val)):
                return None

            theta = -(t_up_val - t_dn_val) / (t_up_mat - t_dn_mat) / 365.0

        delta = np.gradient(base, spot_range)
        gamma = _second_derivative_uniform(base, spot_range)
        vega = (v_up - v_dn) / (2.0 * d_vol) / 100.0  # per 1% vol
        rho = (r_up - r_dn) / (2.0 * d_rate) / 100.0  # per 1% rate

        greeks_by_dte[dte] = {
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "rho": rho,
        }
        price_by_dte[dte] = base
        n_done += 1
        if progress_callback:
            progress_callback(n_done / n_total, f"Model Greeks: {n_done}/{n_total} DTE")

    return {
        "spot_range": spot_range,
        "dte_values": dte_values,
        "greeks_by_dte": greeks_by_dte,
        "price_by_dte": price_by_dte,
    }


# ─────────────────────────────────────────────────────────────────────
# MC bump-and-reprice Greeks for structured products
# ─────────────────────────────────────────────────────────────────────


def compute_sp_greeks(
    sp_config: dict,
    model_key: str,
    sim_params: dict,
    n_points: int = 25,
    n_paths: int = 5000,
    n_dte_steps: int = 8,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict:
    """
    Compute Greeks across spot_range x DTE_range for a structured product via MC.

    Returns dict with keys: spot_range, dte_values, greeks_by_dte
    (same format as compute_strategy_greeks_surface).
    """
    from services.pricing_service import _create_model
    from services.simulation_service import get_initial_volatility
    from services.structured_product_service import _build_product

    from backend.core.market import MarketEnvironment
    from backend.engines.structured import StructuredProductMCEngine
    from backend.engines.structured.greeks_grid import crn_greeks_grid

    spot = sim_params.get("spot_price", sim_params.get("spot", 100.0))
    rate = sim_params.get("risk_free_rate", 0.05)
    q = float(sim_params.get("dividend_yield", 0.0))
    sigma = get_initial_volatility(model_key, sim_params)

    product_type = sp_config["product_type"]
    product_params = sp_config["product_params"]
    product = _build_product(product_type, product_params)

    model = _create_model(model_key, sim_params)
    if model is None:
        from backend.models.gbm import GBMModel

        model = GBMModel(sigma=sigma)

    # Distinguish total simulation steps (``n_steps`` across maturity) from
    # annualised ``n_steps_per_year`` so T != 1 keeps max_dte == n_steps.
    if "n_steps_per_year" in sim_params:
        n_steps_per_year = max(1, int(sim_params["n_steps_per_year"]))
        max_dte_days = max(1, round(product.maturity * n_steps_per_year))
    else:
        total_steps = max(1, int(sim_params.get("n_steps", 252)))
        max_dte_days = total_steps
        n_steps_per_year = max(1, round(total_steps / max(float(product.maturity), 1e-6)))

    engine = StructuredProductMCEngine(
        n_paths=n_paths,
        n_steps_per_year=n_steps_per_year,
        seed=42,
    )

    spot_range = np.linspace(spot * 0.70, spot * 1.30, n_points)

    # Minimum DTE must cover at least one observation period (expressed in steps)
    _freq_days = {
        "monthly": max(1, round(n_steps_per_year / 12)),
        "quarterly": max(1, round(n_steps_per_year / 4)),
        "semi_annual": max(1, round(n_steps_per_year / 2)),
        "annual": n_steps_per_year,
    }
    obs_freq = product_params.get("observation_frequency", "quarterly")
    min_dte = _freq_days.get(obs_freq, _freq_days["quarterly"])

    dte_values = [
        d for d in _build_dte_range(max_dte_days, n_dte_steps) if d >= min_dte
    ]
    if not dte_values:
        dte_values = [max_dte_days]

    crn_sig = inspect.signature(crn_greeks_grid).parameters
    crn_supports_q = "dividend_yield" in crn_sig
    is_gbm_model = model_key.lower() == "gbm"

    greeks_by_dte = {}
    for k, dte in enumerate(dte_values):
        t_years = dte * (float(product.maturity) / max_dte_days)
        adjusted_params = {**product_params, "maturity": t_years}
        adjusted_product = _build_product(product_type, adjusted_params)

        if is_gbm_model and crn_supports_q:
            grid = crn_greeks_grid(
                engine,
                adjusted_product,
                model,
                rate,
                spot_range,
                dividend_yield=q,
            )
            greeks_by_dte[dte] = {name: grid[name] for name in DISPLAY_GREEKS}
        elif is_gbm_model and q == 0.0:
            grid = crn_greeks_grid(engine, adjusted_product, model, rate, spot_range)
            greeks_by_dte[dte] = {name: grid[name] for name in DISPLAY_GREEKS}
        else:
            # Non-GBM models or non-zero dividend yield when crn_greeks_grid
            # lacks dividend_yield support: evaluate exact model-aware engine.greeks.
            arrays = {name: np.zeros(len(spot_range), dtype=float) for name in DISPLAY_GREEKS}
            for i, s in enumerate(spot_range):
                res = engine.greeks(
                    adjusted_product,
                    model,
                    MarketEnvironment(spot=float(s), rate=rate, dividend_yield=q),
                )
                for name in DISPLAY_GREEKS:
                    arrays[name][i] = float(getattr(res, name))
            greeks_by_dte[dte] = arrays
        if progress_callback:
            progress_callback(
                (k + 1) / len(dte_values),
                f"MC Greeks: {(k + 1) * n_points}/{n_points * len(dte_values)}",
            )

    return {
        "spot_range": spot_range,
        "dte_values": dte_values,
        "greeks_by_dte": greeks_by_dte,
    }
