"""
Pricing Adapter for Streamlit App

This module provides array-based pricing functions that use the backend architecture.
These functions are specific to the Streamlit app's needs for vectorized calculations.

Performance: Uses Numba-compiled vectorized functions for fast bulk calculations.

Functions available:
- calculate_all_greeks: Calculate all 14 Greeks for a single option
- calculate_pnl_at_expiry_arrays: Calculate portfolio P&L at expiration
- find_breakeven_points: Find breakeven points and max profit/loss
- calculate_portfolio_greeks_3d_dte: 3D Greek surface (spot x DTE)
- calculate_portfolio_greeks_3d_iv: 3D Greek surface (spot x IV)
- calculate_greeks_3d_strike: 3D Greek surface (spot x strike)
- calculate_option_premium: Calculate option premium using Black-Scholes

Author: Thomas Vaudescal
"""

import json
from dataclasses import dataclass

import numpy as np

# Import Numba-optimized functions for performance
from backend.engines.vectorized_bs import (
    calculate_all_greeks as _calculate_all_greeks_numba,
)
from backend.portfolio.greeks_surfaces import (
    calculate_pnl_curve,
)
from backend.portfolio.greeks_surfaces import (
    calculate_portfolio_pnl_at_expiry_arrays as _calculate_pnl_numba,
)
from backend.portfolio.greeks_surfaces import (
    portfolio_greeks_surface_dte as calculate_portfolio_greeks_3d_dte_vectorized,
)
from backend.portfolio.greeks_surfaces import (
    portfolio_greeks_surface_iv as calculate_portfolio_greeks_3d_iv_vectorized,
)
from backend.portfolio.greeks_surfaces import (
    single_option_greeks_surface_strike as calculate_greeks_3d_strike_vectorized,
)

# =============================================================================
# RESULT TYPES
# =============================================================================


@dataclass
class BreakevenResult:
    """Result of breakeven analysis."""

    breakeven_points: list
    max_profit: float
    max_profit_spot: float
    max_loss: float
    max_loss_spot: float


# =============================================================================
# PREMIUM CALCULATION
# =============================================================================


def calculate_option_premium(
    spot: float,
    strike: float,
    dte_days: int,
    risk_free_rate: float,
    volatility: float,
    option_type: str,  # 'call' or 'put'
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate option premium using Black-Scholes.

    Args:
        spot: Current spot price
        strike: Strike price
        dte_days: Days to expiration
        risk_free_rate: Risk-free rate (decimal)
        volatility: Implied volatility (decimal)
        option_type: 'call' or 'put'
        dividend_yield: Continuous dividend yield (decimal, default 0.0)

    Returns:
        Option premium per share
    """
    time_to_expiry = dte_days / 365.0
    opt_type_int = 1 if option_type == "call" else 0
    greeks = _calculate_all_greeks_numba(
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        volatility,
        opt_type_int,
        dividend_yield,
    )
    return greeks[0]  # Price is index 0


# =============================================================================
# CORE PRICING FUNCTIONS (Using Numba)
# =============================================================================


def calculate_all_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    volatility: float,
    option_type: int,  # 1 for call, 0 for put
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """
    Calculate all 14 Greeks for a single option.

    Uses Numba-compiled function for performance.

    Returns array of 14 values:
    [price, delta, gamma, vega, theta, rho,
     vanna, volga, charm, veta, speed, zomma, color, ultima]

    Args:
        spot: Current spot price
        strike: Strike price
        time_to_expiry: Time to expiry in years
        risk_free_rate: Risk-free rate (decimal)
        volatility: Implied volatility (decimal)
        option_type: 1 for call, 0 for put
        dividend_yield: Continuous dividend yield (decimal, default 0.0)

    Returns:
        np.ndarray: Array of 14 Greek values
    """
    return _calculate_all_greeks_numba(
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        volatility,
        option_type,
        dividend_yield,
    )


def calculate_pnl_at_expiry_arrays(
    spot: float,
    strikes: np.ndarray,
    option_types: np.ndarray,
    position_types: np.ndarray,
    quantities: np.ndarray,
    premiums: np.ndarray,
    stock_quantity: int,
    stock_entry_price: float,
) -> float:
    """
    Calculate portfolio P&L at expiration for a single spot price.

    Uses Numba-compiled function for performance.

    Args:
        spot: Spot price at expiration
        strikes: Array of strike prices
        option_types: Array of option types (1 for call, 0 for put)
        position_types: Array of position types (1 for long, -1 for short)
        quantities: Array of quantities (already multiplied by contract multiplier)
        premiums: Array of premiums paid
        stock_quantity: Stock quantity (positive for long, negative for short)
        stock_entry_price: Stock entry price

    Returns:
        Total P&L at expiration
    """
    return _calculate_pnl_numba(
        spot,
        strikes,
        option_types,
        position_types,
        quantities,
        premiums,
        float(stock_quantity),
        stock_entry_price,
    )


def find_zero_crossings(
    spots: np.ndarray,
    pnls: np.ndarray,
    *,
    round_decimals: int | None = None,
) -> list[float]:
    """Find spot prices where a finite P&L curve crosses zero.

    Handles both strict sign changes between adjacent nodes AND exact/near-zero
    grid nodes (``abs(pnls[i]) <= tol``) whose finite non-zero neighbors have
    opposite signs. Never crosses across NaN gaps or flat-zero boundaries.
    """
    n = len(pnls)
    if n == 0:
        return []
    finite_mask = np.isfinite(pnls)
    scale = float(np.max(np.abs(pnls[finite_mask]))) if finite_mask.any() else 0.0
    tol = max(1e-12, 1e-12 * scale)

    breakevens: list[float] = []
    i = 0
    while i < n:
        yi = pnls[i]
        if not np.isfinite(yi):
            i += 1
            continue
        if abs(yi) <= tol:
            start = i
            while (
                i + 1 < n
                and np.isfinite(pnls[i + 1])
                and abs(pnls[i + 1]) <= tol
            ):
                i += 1
            end = i
            left_ok = start > 0 and np.isfinite(pnls[start - 1])
            right_ok = end + 1 < n and np.isfinite(pnls[end + 1])
            if left_ok and right_ok and pnls[start - 1] * pnls[end + 1] < 0:
                bp = 0.5 * (float(spots[start]) + float(spots[end]))
                breakevens.append(
                    round(bp, round_decimals) if round_decimals is not None else bp
                )
            i += 1
            continue
        if (
            i + 1 < n
            and np.isfinite(pnls[i + 1])
            and abs(pnls[i + 1]) > tol
            and yi * pnls[i + 1] < 0
        ):
            ratio = abs(yi) / (abs(yi) + abs(pnls[i + 1]))
            bp = float(spots[i] + ratio * (spots[i + 1] - spots[i]))
            breakevens.append(
                round(bp, round_decimals) if round_decimals is not None else bp
            )
        i += 1
    return breakevens


def find_breakeven_points(
    strikes: np.ndarray,
    option_types: np.ndarray,
    position_types: np.ndarray,
    quantities: np.ndarray,
    premiums: np.ndarray,
    stock_quantity: int,
    stock_entry_price: float,
    min_spot: float,
    max_spot: float,
    n_points: int,
) -> BreakevenResult | None:
    """
    Find breakeven points and max profit/loss for a portfolio.

    Uses vectorized Numba function for P&L curve calculation.

    Args:
        strikes: Array of strike prices
        option_types: Array of option types (1 for call, 0 for put)
        position_types: Array of position types (1 for long, -1 for short)
        quantities: Array of quantities
        premiums: Array of premiums
        stock_quantity: Stock quantity
        stock_entry_price: Stock entry price
        min_spot: Minimum spot for search
        max_spot: Maximum spot for search
        n_points: Number of points for search

    Returns:
        BreakevenResult or None if no positions
    """
    if len(strikes) == 0 and stock_quantity == 0:
        return None

    # Generate spot range
    spots = np.linspace(min_spot, max_spot, n_points)

    # Calculate P&L curve (vectorized)
    pnls = calculate_pnl_curve(
        spots,
        strikes,
        option_types,
        position_types,
        quantities,
        premiums,
        float(stock_quantity),
        stock_entry_price,
    )

    # Find breakeven points (strict sign changes + exact grid-node zeros)
    breakeven_points = find_zero_crossings(spots, pnls, round_decimals=2)

    # Find max profit and max loss
    max_profit_idx = np.argmax(pnls)
    min_profit_idx = np.argmin(pnls)

    return BreakevenResult(
        breakeven_points=breakeven_points,
        max_profit=pnls[max_profit_idx],
        max_profit_spot=spots[max_profit_idx],
        max_loss=pnls[min_profit_idx],
        max_loss_spot=spots[min_profit_idx],
    )


# =============================================================================
# 3D SURFACE CALCULATIONS (Using Numba Vectorized Functions)
# =============================================================================


def _split_vanilla_exotic(options: list) -> tuple[list, list, list, list]:
    """Split options into vanilla and exotic lists with their indices.

    Returns:
        (vanilla_options, vanilla_indices, exotic_options, exotic_indices)
    """
    vanilla_opts, vanilla_idx = [], []
    exotic_opts, exotic_idx = [], []
    for i, opt in enumerate(options):
        if opt.get("instrument_class", "vanilla") != "vanilla":
            exotic_opts.append(opt)
            exotic_idx.append(i)
        else:
            vanilla_opts.append(opt)
            vanilla_idx.append(i)
    return vanilla_opts, vanilla_idx, exotic_opts, exotic_idx


# Greek-result indices (matching calculate_exotic_all_greeks) that the parallel
# exotic_greeks_surface kernel produces. Higher-order Greeks (vanna, volga, ...,
# indices >= 6) are not computed by that kernel and keep the per-cell path.
_FIRST_ORDER_GREEK_KEYS = ("price", "delta", "gamma", "vega", "theta", "rho")

# Exotic types whose first-order Greeks the surface kernel reproduces exactly.
# chooser/power/gap depend on an extra1 parameter (choice_time / exponent /
# trigger) which the per-cell path resolves through instrument defaults — they
# stay on the per-cell path to preserve identical behaviour.
_SURFACE_SAFE_EXOTIC_TYPES = frozenset(
    {
        "barrier",
        "asian",
        "digital",
        "lookback_floating",
        "lookback_fixed",
        "asset_or_nothing",
    }
)


def _exotic_greeks_surface_dte(
    exotic_options: list,
    spot_range: np.ndarray,
    dte_range: np.ndarray,
    risk_free_rate: float,
    base_iv: float,
    greek_index: int,
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """Calculate 3D surface for exotic legs varying spot and DTE.

    First-order Greeks (price/delta/gamma/vega/theta/rho, indices 0-5) are
    computed with the parallel ``exotic_greeks_surface`` kernel (one ``prange``
    sweep over the spot range per DTE) for the surface-safe types, and with the
    batched ``calculate_exotic_first_order_grid`` (one call for the whole
    spot x DTE grid) for every other type. Higher-order Greeks (indices >= 6)
    keep the original per-cell evaluation.
    """
    from services.exotic_pricing_adapter import (
        calculate_exotic_all_greeks,
        calculate_exotic_first_order_grid,
        calculate_exotic_greeks_surface,
        haug_factory_params,
    )

    result = np.zeros((len(spot_range), len(dte_range)))
    use_surface = greek_index < len(_FIRST_ORDER_GREEK_KEYS)
    greek_key = _FIRST_ORDER_GREEK_KEYS[greek_index] if use_surface else ""
    for opt in exotic_options:
        opt_type_int = 1 if opt["option_type"] == "call" else 0
        is_call = opt_type_int == 1
        pos_sign = 1 if opt["position_type"] == "long" else -1
        signed_qty = opt["quantity"] * 100 * pos_sign

        if use_surface and opt["instrument_class"] in _SURFACE_SAFE_EXOTIC_TYPES:
            for j, dte in enumerate(dte_range):
                surf = calculate_exotic_greeks_surface(
                    opt["instrument_class"],
                    spot_range,
                    opt["strike"],
                    dte / 365.0,
                    risk_free_rate,
                    base_iv,
                    is_call,
                    barrier=opt.get("barrier", 0.0),
                    is_knock_in=opt.get("is_knock_in", False),
                    is_up=opt.get("is_up", True),
                    rebate=opt.get("rebate", 0.0),
                    payout=opt.get("payout", 1.0),
                    dividend_yield=dividend_yield,
                )
                result[:, j] += surf[greek_key] * signed_qty
        elif use_surface:
            grid = calculate_exotic_first_order_grid(
                spot_range,
                opt["strike"],
                np.asarray(dte_range, dtype=np.float64) / 365.0,
                np.full(len(dte_range), base_iv),
                risk_free_rate,
                opt_type_int,
                opt["instrument_class"],
                barrier=opt.get("barrier", 0.0),
                is_up=opt.get("is_up", True),
                is_knock_in=opt.get("is_knock_in", False),
                rebate=opt.get("rebate", 0.0),
                payout=opt.get("payout", 1.0),
                extra1=opt.get("extra1", 0.0),
                cap=opt.get("cap", 0.0),
                dividend_yield=dividend_yield,
                params=haug_factory_params(opt),
            )
            result += grid[:, :, greek_index] * signed_qty
        else:
            params = haug_factory_params(opt)
            for i, spot in enumerate(spot_range):
                for j, dte in enumerate(dte_range):
                    greeks = calculate_exotic_all_greeks(
                        spot,
                        opt["strike"],
                        dte / 365.0,
                        risk_free_rate,
                        base_iv,
                        opt_type_int,
                        exotic_type=opt["instrument_class"],
                        barrier=opt.get("barrier", 0.0),
                        is_up=opt.get("is_up", True),
                        is_knock_in=opt.get("is_knock_in", False),
                        rebate=opt.get("rebate", 0.0),
                        payout=opt.get("payout", 1.0),
                        extra1=opt.get("extra1", 0.0),
                        cap=opt.get("cap", 0.0),
                        dividend_yield=dividend_yield,
                        params=params,
                    )
                    result[i, j] += greeks[greek_index] * signed_qty
    return result


def _exotic_greeks_surface_iv(
    exotic_options: list,
    spot_range: np.ndarray,
    iv_range: np.ndarray,
    risk_free_rate: float,
    base_dte: float,
    greek_index: int,
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """Calculate 3D surface for exotic legs varying spot and IV.

    First-order Greeks use the parallel ``exotic_greeks_surface`` kernel (one
    ``prange`` sweep over spot per IV) for the surface-safe types and the
    batched ``calculate_exotic_first_order_grid`` for the others; higher-order
    Greeks keep the per-cell path.
    """
    from services.exotic_pricing_adapter import (
        calculate_exotic_all_greeks,
        calculate_exotic_first_order_grid,
        calculate_exotic_greeks_surface,
        haug_factory_params,
    )

    t = base_dte / 365.0
    result = np.zeros((len(spot_range), len(iv_range)))
    use_surface = greek_index < len(_FIRST_ORDER_GREEK_KEYS)
    greek_key = _FIRST_ORDER_GREEK_KEYS[greek_index] if use_surface else ""
    for opt in exotic_options:
        opt_type_int = 1 if opt["option_type"] == "call" else 0
        is_call = opt_type_int == 1
        pos_sign = 1 if opt["position_type"] == "long" else -1
        signed_qty = opt["quantity"] * 100 * pos_sign

        if use_surface and opt["instrument_class"] in _SURFACE_SAFE_EXOTIC_TYPES:
            for j, iv in enumerate(iv_range):
                surf = calculate_exotic_greeks_surface(
                    opt["instrument_class"],
                    spot_range,
                    opt["strike"],
                    t,
                    risk_free_rate,
                    iv,
                    is_call,
                    barrier=opt.get("barrier", 0.0),
                    is_knock_in=opt.get("is_knock_in", False),
                    is_up=opt.get("is_up", True),
                    rebate=opt.get("rebate", 0.0),
                    payout=opt.get("payout", 1.0),
                    dividend_yield=dividend_yield,
                )
                result[:, j] += surf[greek_key] * signed_qty
        elif use_surface:
            grid = calculate_exotic_first_order_grid(
                spot_range,
                opt["strike"],
                np.full(len(iv_range), t),
                iv_range,
                risk_free_rate,
                opt_type_int,
                opt["instrument_class"],
                barrier=opt.get("barrier", 0.0),
                is_up=opt.get("is_up", True),
                is_knock_in=opt.get("is_knock_in", False),
                rebate=opt.get("rebate", 0.0),
                payout=opt.get("payout", 1.0),
                extra1=opt.get("extra1", 0.0),
                cap=opt.get("cap", 0.0),
                dividend_yield=dividend_yield,
                params=haug_factory_params(opt),
            )
            result += grid[:, :, greek_index] * signed_qty
        else:
            params = haug_factory_params(opt)
            for i, spot in enumerate(spot_range):
                for j, iv in enumerate(iv_range):
                    greeks = calculate_exotic_all_greeks(
                        spot,
                        opt["strike"],
                        t,
                        risk_free_rate,
                        iv,
                        opt_type_int,
                        exotic_type=opt["instrument_class"],
                        barrier=opt.get("barrier", 0.0),
                        is_up=opt.get("is_up", True),
                        is_knock_in=opt.get("is_knock_in", False),
                        rebate=opt.get("rebate", 0.0),
                        payout=opt.get("payout", 1.0),
                        extra1=opt.get("extra1", 0.0),
                        cap=opt.get("cap", 0.0),
                        dividend_yield=dividend_yield,
                        params=params,
                    )
                    result[i, j] += greeks[greek_index] * signed_qty
    return result


def calculate_portfolio_greeks_3d_dte(
    portfolio_json: str,
    spot_range: np.ndarray,
    dte_range: np.ndarray,
    risk_free_rate: float,
    base_iv: float,
    greek_index: int = 1,  # Default to delta
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """
    Calculate 3D Greek surface varying spot and DTE.

    Uses Numba for vanilla legs and Python loop for exotic legs.

    Args:
        portfolio_json: JSON string of portfolio
        spot_range: Array of spot prices
        dte_range: Array of DTEs (days)
        risk_free_rate: Risk-free rate
        base_iv: Base implied volatility (decimal)
        greek_index: Index of Greek to calculate (1=delta, 2=gamma, etc.)
        dividend_yield: Continuous dividend yield (decimal, default 0.0)

    Returns:
        2D array of Greek values [len(spot_range), len(dte_range)]
    """
    portfolio_data = json.loads(portfolio_json)

    if not portfolio_data.get("options") and not portfolio_data.get("stock"):
        return np.zeros((len(spot_range), len(dte_range)))

    options = portfolio_data.get("options", [])
    vanilla_opts, _, exotic_opts, _ = _split_vanilla_exotic(options)

    result = np.zeros((len(spot_range), len(dte_range)))

    # Vanilla legs: fast Numba path
    if vanilla_opts:
        strikes = np.array([pos["strike"] for pos in vanilla_opts])
        option_types = np.array(
            [1 if pos["option_type"] == "call" else 0 for pos in vanilla_opts]
        )
        position_types = np.array(
            [1 if pos["position_type"] == "long" else -1 for pos in vanilla_opts]
        )
        quantities = np.array([pos["quantity"] * 100 for pos in vanilla_opts])

        result += calculate_portfolio_greeks_3d_dte_vectorized(
            strikes,
            option_types,
            position_types,
            quantities,
            spot_range,
            dte_range,
            risk_free_rate,
            base_iv,
            greek_index,
            dividend_yield,
        )

    # Exotic legs: Python loop
    if exotic_opts:
        result += _exotic_greeks_surface_dte(
            exotic_opts,
            spot_range,
            dte_range,
            risk_free_rate,
            base_iv,
            greek_index,
            dividend_yield,
        )

    # Add stock contribution (only affects delta)
    if portfolio_data.get("stock") and greek_index == 1:
        stock = portfolio_data["stock"]
        stock_qty = stock["quantity"] * (1 if stock["position_type"] == "long" else -1)
        result += stock_qty

    return result


def calculate_portfolio_greeks_3d_iv(
    portfolio_json: str,
    spot_range: np.ndarray,
    iv_range: np.ndarray,
    risk_free_rate: float,
    base_dte: float,
    greek_index: int = 1,  # Default to delta
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """
    Calculate 3D Greek surface varying spot and IV.

    Uses Numba for vanilla legs and Python loop for exotic legs.

    Args:
        portfolio_json: JSON string of portfolio
        spot_range: Array of spot prices
        iv_range: Array of IVs (decimal)
        risk_free_rate: Risk-free rate
        base_dte: Base DTE (days)
        greek_index: Index of Greek to calculate
        dividend_yield: Continuous dividend yield (decimal, default 0.0)

    Returns:
        2D array of Greek values [len(spot_range), len(iv_range)]
    """
    portfolio_data = json.loads(portfolio_json)

    if not portfolio_data.get("options") and not portfolio_data.get("stock"):
        return np.zeros((len(spot_range), len(iv_range)))

    options = portfolio_data.get("options", [])
    vanilla_opts, _, exotic_opts, _ = _split_vanilla_exotic(options)

    result = np.zeros((len(spot_range), len(iv_range)))

    # Vanilla legs: fast Numba path
    if vanilla_opts:
        strikes = np.array([pos["strike"] for pos in vanilla_opts])
        option_types = np.array(
            [1 if pos["option_type"] == "call" else 0 for pos in vanilla_opts]
        )
        position_types = np.array(
            [1 if pos["position_type"] == "long" else -1 for pos in vanilla_opts]
        )
        quantities = np.array([pos["quantity"] * 100 for pos in vanilla_opts])

        result += calculate_portfolio_greeks_3d_iv_vectorized(
            strikes,
            option_types,
            position_types,
            quantities,
            spot_range,
            iv_range,
            risk_free_rate,
            base_dte,
            greek_index,
            dividend_yield,
        )

    # Exotic legs: Python loop
    if exotic_opts:
        result += _exotic_greeks_surface_iv(
            exotic_opts,
            spot_range,
            iv_range,
            risk_free_rate,
            base_dte,
            greek_index,
            dividend_yield,
        )

    # Add stock contribution (only affects delta)
    if portfolio_data.get("stock") and greek_index == 1:
        stock = portfolio_data["stock"]
        stock_qty = stock["quantity"] * (1 if stock["position_type"] == "long" else -1)
        result += stock_qty

    return result


def calculate_greeks_3d_strike(
    portfolio_json: str,
    spot_range: np.ndarray,
    strike_range: np.ndarray,
    risk_free_rate: float,
    base_iv: float,
    base_dte: float,
    greek_index: int = 1,
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """
    Calculate 3D Greek surface varying spot and strike for single option.

    Uses Numba-compiled parallel function for performance.

    Args:
        portfolio_json: JSON string (contains single option parameters)
        spot_range: Array of spot prices
        strike_range: Array of strikes
        risk_free_rate: Risk-free rate
        base_iv: Base IV (decimal)
        base_dte: Base DTE (days)
        greek_index: Index of Greek to calculate
        dividend_yield: Continuous dividend yield (decimal, default 0.0)

    Returns:
        2D array of Greek values
    """
    portfolio_data = json.loads(portfolio_json)

    if not portfolio_data.get("options"):
        return np.zeros((len(spot_range), len(strike_range)))

    # Get option parameters from first option in portfolio
    pos = portfolio_data["options"][0]
    option_type = 1 if pos["option_type"] == "call" else 0
    position_type = 1 if pos["position_type"] == "long" else -1
    quantity = pos["quantity"] * 100

    # Use vectorized Numba function
    return calculate_greeks_3d_strike_vectorized(
        spot_range,
        strike_range,
        base_dte,
        risk_free_rate,
        base_iv,
        option_type,
        position_type,
        quantity,
        greek_index,
        dividend_yield,
    )
