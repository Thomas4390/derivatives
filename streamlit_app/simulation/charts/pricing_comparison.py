"""
Pricing Comparison — Plotly-native animated MC convergence.

Two-panel chart: MC price convergence (top) + error convergence (bottom),
both animated with Play/Pause and scenario slider.
All data is pre-computed, then rendered via Plotly frames.
"""

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from services.pricing_service import (
    price_exotic_from_terminals,
    price_from_terminals,
    price_with_analytical,
)
from services.simulation_service import _extract_model_params
from utils.chart_helpers import spread_annotations

from backend.simulation.factory import create_simulator

logger = logging.getLogger(__name__)

# Lazy-loaded exotic pricing for reference prices
_calculate_exotic_price = None


def _get_exotic_price_fn():
    """Lazy-load calculate_exotic_price on first use."""
    global _calculate_exotic_price
    if _calculate_exotic_price is None:
        import importlib.util
        from pathlib import Path

        _adapter_path = (
            Path(__file__).parent.parent.parent
            / "options_greeks"
            / "services"
            / "exotic_pricing_adapter.py"
        )
        _spec = importlib.util.spec_from_file_location(
            "exotic_pricing_adapter_charts", _adapter_path
        )
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _calculate_exotic_price = _mod.calculate_exotic_price
    return _calculate_exotic_price


from config.chart_theme import (
    AXIS_LABEL as _AXIS_LABEL,
    AXIS_STYLE as _AXIS_STYLE,
    LEGEND_COLOR as _LEGEND_COLOR,
    PAPER_BG as _PAPER_BG,
    PLOT_BG as _PLOT_BG,
    TICK_COLOR as _TICK_COLOR,
)

# ── Color palette ──────────────────────────────────────────────────────────
_THEORY_LINE = "rgba(255,255,255,0.20)"
_REF_LINE = "rgba(255, 215, 0, 0.50)"

LEG_COLORS = ["#60a5fa", "#34d399", "#fb923c", "#f472b6", "#a78bfa", "#fbbf24"]
LEG_FILLS = [
    "rgba(96,165,250,0.12)",
    "rgba(52,211,153,0.12)",
    "rgba(251,146,60,0.12)",
    "rgba(244,114,182,0.12)",
    "rgba(167,139,250,0.12)",
    "rgba(251,191,36,0.12)",
]


def _build_n_paths_grid(max_n: int) -> list:
    """Build a logarithmically-spaced grid ending at max_n."""
    base = [100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000]
    grid = [n for n in base if n < max_n]
    grid.append(max_n)
    # Ensure at least 4 points
    if len(grid) < 4:
        grid = sorted(
            {max(50, max_n // 8), max(100, max_n // 4), max(200, max_n // 2), max_n}
        )
    return grid


# ═══════════════════════════════════════════════════════════════════════════
# Leg helpers
# ═══════════════════════════════════════════════════════════════════════════


def extract_legs(position_arrays: dict, default_spot: float) -> list[dict]:
    """Extract option legs from position_arrays. Falls back to ATM call."""
    strikes = position_arrays.get("strikes", [])
    exotic_metadata = position_arrays.get("exotic_metadata", [])
    if len(strikes) == 0:
        return [
            {
                "strike": round(default_spot),
                "is_call": True,
                "direction": 1,
                "quantity": 1.0,
                "premium": 0.0,
                "instrument_class": "vanilla",
                "exotic_params": None,
            }
        ]
    legs = []
    for i in range(len(strikes)):
        meta = exotic_metadata[i] if i < len(exotic_metadata) else None
        inst_class = meta["instrument_class"] if meta else "vanilla"
        legs.append(
            {
                "strike": float(strikes[i]),
                "is_call": int(position_arrays["option_types"][i]) == 1,
                "direction": int(position_arrays["position_types"][i]),
                "quantity": float(position_arrays["quantities"][i]),
                "premium": float(position_arrays["premiums"][i]),
                "instrument_class": inst_class,
                "exotic_params": meta,
            }
        )
    return legs


# ═══════════════════════════════════════════════════════════════════════════
# Structured product helpers
# ═══════════════════════════════════════════════════════════════════════════


def compute_cpn_analytical_reference(
    sp_config: dict,
    spot: float,
    r: float,
    sigma: float,
    dividend_yield: float = 0.0,
) -> float | None:
    """Analytical fair value for CPN under GBM: Bond floor + Call Spread (BS)."""
    from backend.utils.math import bs_price

    params = sp_config.get("product_params", {})
    T = params.get("maturity", 1.0)
    notional = params.get("notional", 1000.0)
    protection = params.get("protection_level", 1.0)
    participation = params.get("participation_rate", 1.0)
    cap = params.get("cap")

    try:
        bond_floor = protection * notional * np.exp(-r * T)

        c_atm = bs_price(
            spot, spot, T, r, sigma, is_call=True, dividend_yield=dividend_yield
        )
        if cap is not None and cap > 0:
            c_cap = bs_price(
                spot,
                cap * spot,
                T,
                r,
                sigma,
                is_call=True,
                dividend_yield=dividend_yield,
            )
        else:
            c_cap = 0.0

        call_spread_value = participation * (notional / spot) * (c_atm - c_cap)
        return bond_floor + call_spread_value
    except Exception:
        return None


def render_sp_summary(
    sp_config: dict, ref_price: float | None, ref_method: str | None
) -> None:
    """Compact table summarizing the structured product being priced."""
    params = sp_config.get("product_params", {})
    product_type = sp_config.get("product_type", "unknown")

    rows = [
        {"Parameter": "Product Type", "Value": product_type.replace("_", " ").title()},
        {"Parameter": "Notional", "Value": f"${params.get('notional', 1000):,.0f}"},
        {"Parameter": "Maturity", "Value": f"{params.get('maturity', 1.0):.1f}Y"},
    ]

    if product_type == "cpn":
        rows.append(
            {
                "Parameter": "Participation",
                "Value": f"{params.get('participation_rate', 1.0):.0%}",
            }
        )
        rows.append(
            {
                "Parameter": "Protection",
                "Value": f"{params.get('protection_level', 1.0):.0%}",
            }
        )
        cap = params.get("cap")
        if cap:
            rows.append({"Parameter": "Cap", "Value": f"{cap:.0%}"})
    elif product_type == "reverse_convertible":
        rows.append(
            {"Parameter": "Coupon", "Value": f"{params.get('coupon_rate', 0.0):.1%}"}
        )
        rows.append(
            {"Parameter": "Barrier", "Value": f"{params.get('barrier', 0.0):.0%}"}
        )
    elif product_type == "autocallable":
        rows.append(
            {"Parameter": "Coupon", "Value": f"{params.get('coupon_rate', 0.0):.1%}"}
        )
        rows.append(
            {
                "Parameter": "Autocall Trigger",
                "Value": f"{params.get('autocall_trigger', 0.0):.0%}",
            }
        )
        rows.append(
            {"Parameter": "KI Barrier", "Value": f"{params.get('ki_barrier', 0.0):.0%}"}
        )

    if ref_price is not None:
        rows.append(
            {
                "Parameter": "Reference Price",
                "Value": f"${ref_price:.2f} ({ref_method})",
            }
        )
    else:
        rows.append(
            {"Parameter": "Reference Price", "Value": "MC only (no closed-form)"}
        )

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def compute_reference_prices(
    model_key: str,
    params: dict,
    legs: list,
    T: float,
    spot: float,
    r: float,
) -> None:
    """Compute and attach reference price to each leg (in-place)."""
    from services.consistent_pricing import (
        METHOD_MERTON_SERIES,
        _fft_validated_price,
        _merton_exact_price,
    )

    q = float(params.get("dividend_yield", 0.0))

    for leg in legs:
        leg["ref_price"] = None
        leg["ref_method"] = None

        # Exotic legs: use exotic analytic pricing (GBM only)
        if leg.get("instrument_class", "vanilla") != "vanilla":
            if model_key.lower() == "gbm":
                try:
                    meta = leg.get("exotic_params", {}) or {}
                    sigma = params.get("sigma", 0.20)
                    # Build extra1
                    inst = leg["instrument_class"]
                    extra1 = 0.0
                    if inst == "chooser":
                        extra1 = meta.get("choice_time_pct", 0.5) * T
                    elif inst in ("power", "powered", "capped_power"):
                        extra1 = meta.get("power_n", 2.0)
                    elif inst == "gap":
                        extra1 = meta.get("gap_trigger", leg["strike"])
                    ref = _get_exotic_price_fn()(
                        exotic_type=inst,
                        spot=spot,
                        strike=leg["strike"],
                        maturity=T,
                        rate=r,
                        sigma=sigma,
                        is_call=leg["is_call"],
                        barrier=meta.get("barrier", 0.0),
                        is_knock_in=meta.get("is_knock_in", False),
                        is_up=meta.get("is_up", True),
                        rebate=meta.get("rebate", 0.0),
                        payout=meta.get("payout", 1.0),
                        extra1=extra1,
                        dividend_yield=q,
                        cap=float(meta.get("cap", 0.0)),
                        params=meta.get("params"),
                    )
                    if ref is not None and np.isfinite(ref):
                        leg["ref_price"] = float(ref)
                        leg["ref_method"] = "Exotic Analytic"
                except Exception as e:
                    logger.warning(f"Exotic analytic pricing failed for {inst}: {e}")
            continue

        ana = price_with_analytical(
            model_key, params, leg["strike"], T, spot, r, leg["is_call"]
        )
        if ana is not None:
            leg["ref_price"] = ana["price"]
            leg["ref_method"] = "Black-Scholes"
            continue

        fft = _fft_validated_price(
            model_key, params, spot, r, q, leg["strike"], T, leg["is_call"]
        )
        if fft is not None:
            leg["ref_price"] = fft
            leg["ref_method"] = "FFT (Carr-Madan)"
        elif model_key.lower() == "merton":
            leg["ref_price"] = _merton_exact_price(
                spot=spot,
                strike=leg["strike"],
                maturity=T,
                rate=r,
                q=q,
                sigma=float(params.get("sigma", 0.20)),
                lam=float(params.get("lam", 0.5)),
                alpha_j=float(params.get("alpha_j", -0.1)),
                sigma_j=float(params.get("sigma_j", 0.2)),
                is_call=leg["is_call"],
            )
            leg["ref_method"] = METHOD_MERTON_SERIES


def _leg_label(leg: dict) -> str:
    if leg.get("instrument_class") == "structured_product":
        return "SP Fair Value (PV)"
    pos = "Long" if leg["direction"] == 1 else "Short"
    typ = "C" if leg["is_call"] else "P"
    inst = leg.get("instrument_class", "vanilla")
    if inst != "vanilla":
        return f"{pos} {inst.replace('_', ' ').title()} {typ} K={leg['strike']:.0f}"
    return f"{pos} {typ} K={leg['strike']:.0f}"


def render_legs_summary(legs: list) -> None:
    """Read-only table showing the legs being priced."""
    rows = []
    for i, leg in enumerate(legs):
        inst = leg.get("instrument_class", "vanilla")
        rows.append(
            {
                "#": i + 1,
                "Instrument": inst.replace("_", " ").title()
                if inst != "vanilla"
                else "Vanilla",
                "Type": "Call" if leg["is_call"] else "Put",
                "Strike": f"${leg['strike']:.1f}",
                "Position": "Long" if leg["direction"] == 1 else "Short",
                "Qty": int(leg["quantity"]),
                "Reference": f"${leg['ref_price']:.2f}"
                if leg.get("ref_price")
                else "MC only",
                "Method": leg.get("ref_method") or "\u2014",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# Pre-computation
# ═══════════════════════════════════════════════════════════════════════════


def _price_path_dependent_exotic_mc(
    paths: np.ndarray,
    leg: dict,
    time_to_maturity: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """Price a path-dependent exotic leg on full simulated paths."""
    from scipy import stats
    from services.simulation_runner import _path_payoffs

    base_meta = dict(leg.get("exotic_params") or leg)
    base_meta.setdefault("instrument_class", leg.get("instrument_class", "vanilla"))
    base_meta.setdefault("option_type", "call" if leg.get("is_call", True) else "put")
    base_meta.setdefault("strike", leg.get("strike", 0.0))
    base_meta["r"] = risk_free_rate
    base_meta["q"] = dividend_yield
    base_meta["maturity"] = time_to_maturity

    payoffs = _path_payoffs(paths, base_meta, paths.shape[1] - 1)
    discounted = payoffs * np.exp(-risk_free_rate * time_to_maturity)

    n_paths = len(discounted)
    price = float(np.mean(discounted))
    std = float(np.std(discounted, ddof=1)) if n_paths > 1 else 0.0
    std_error = std / np.sqrt(max(n_paths, 1))
    z = float(stats.norm.ppf((1.0 + confidence_level) / 2.0))
    return {
        "price": price,
        "std_error": std_error,
        "confidence_interval": (price - z * std_error, price + z * std_error),
        "n_paths": n_paths,
    }


def precompute_convergence(
    model_key: str,
    params: dict,
    legs: list,
    T: float,
    spot: float,
    r: float,
    n_steps: int = 252,
    max_n: int = 50_000,
    seed: int = 42,
) -> dict:
    """Run all MC simulations at once and return the full convergence data.

    Uses risk-neutral drift ``r - q`` (while discounting payoffs at ``r``) and
    automatically runs full-path simulation whenever any leg is path-dependent
    (barrier, asian, lookback, chooser, Haug barriers).
    """
    from services.simulation_runner import _PATH_DEPENDENT_CLASSES

    n_paths_grid = _build_n_paths_grid(max_n)
    q = float(params.get("dividend_yield", 0.0))
    rn_drift = r - q

    model_params = _extract_model_params(model_key, params)

    from services.custom_model_service import get_custom_model_class, is_custom_model

    if is_custom_model(model_key):
        cls = get_custom_model_class()
        instance = cls(**model_params)
        from backend.simulation.models.generic_euler import GenericEulerSimulator

        simulator = GenericEulerSimulator(instance)
    else:
        simulator = create_simulator(model_key, rng="rust", **model_params)

    has_ref = any(leg.get("ref_price") is not None for leg in legs)
    needs_full_paths = any(
        leg.get("instrument_class", "vanilla") in _PATH_DEPENDENT_CLASSES
        for leg in legs
    )

    acc = {
        i: {"prices": [], "errors": [], "se": [], "ci_lo": [], "ci_hi": []}
        for i in range(len(legs))
    }

    for n_paths in n_paths_grid:
        if needs_full_paths:
            sim_res = simulator.simulate_paths(
                s0=spot,
                mu=rn_drift,
                t=T,
                n_paths=n_paths,
                n_steps=n_steps,
                seed=seed,
            )
            paths = sim_res.price_paths
            terminal = sim_res.terminal_prices
        else:
            paths = None
            terminal = simulator.simulate_terminal(
                s0=spot,
                mu=rn_drift,
                t=T,
                n_paths=n_paths,
                n_steps=n_steps,
                seed=seed,
            )

        for i, leg in enumerate(legs):
            inst = leg.get("instrument_class", "vanilla")
            if inst in _PATH_DEPENDENT_CLASSES and paths is not None:
                mc = _price_path_dependent_exotic_mc(paths, leg, T, r, q)
            elif inst != "vanilla":
                mc = price_exotic_from_terminals(terminal, leg, T, r)
            else:
                mc = price_from_terminals(terminal, leg["strike"], T, r, leg["is_call"])
            acc[i]["prices"].append(mc["price"])
            acc[i]["se"].append(mc["std_error"])
            acc[i]["ci_lo"].append(mc["confidence_interval"][0])
            acc[i]["ci_hi"].append(mc["confidence_interval"][1])
            ref = leg.get("ref_price")
            acc[i]["errors"].append(
                abs(mc["price"] - ref) if ref is not None else mc["std_error"]
            )

    return {
        "n_done": n_paths_grid,
        "acc": acc,
        "legs": legs,
        "has_ref": has_ref,
    }


def precompute_sp_convergence(
    model_key: str,
    params: dict,
    sp_config: dict,
    spot: float,
    r: float,
    n_steps: int = 252,
    max_n: int = 25_000,
    seed: int = 42,
) -> dict:
    """Run MC convergence for a structured product (path-dependent, Q-measure)."""
    from backend.engines.structured import StructuredProductMCEngine
    from services.structured_product_service import _build_product

    n_paths_grid = _build_n_paths_grid(max_n)
    q = float(params.get("dividend_yield", 0.0))
    rn_drift = r - q

    # Build simulator
    model_params = _extract_model_params(model_key, params)
    from services.custom_model_service import get_custom_model_class, is_custom_model

    if is_custom_model(model_key):
        cls = get_custom_model_class()
        instance = cls(**model_params)
        from backend.simulation.models.generic_euler import GenericEulerSimulator

        simulator = GenericEulerSimulator(instance)
    else:
        simulator = create_simulator(model_key, rng="rust", **model_params)

    # Build product
    product_type = sp_config["product_type"]
    product_params = sp_config["product_params"]
    product = _build_product(product_type, product_params)

    T = product_params["maturity"]

    # Reference price (CPN + GBM only)
    ref_price, ref_method = None, None
    if product_type == "cpn" and model_key.lower() == "gbm":
        sigma = params.get("sigma", 0.20)
        ref_price = compute_cpn_analytical_reference(
            sp_config, spot, r, sigma, dividend_yield=q
        )
        if ref_price is not None:
            ref_method = "Bond + Call Spread (BS)"

    acc = {0: {"prices": [], "errors": [], "se": [], "ci_lo": [], "ci_hi": []}}

    for n_paths in n_paths_grid:
        sim_result = simulator.simulate_paths(
            s0=spot,
            mu=rn_drift,
            t=T,
            n_paths=n_paths,
            n_steps=n_steps,
            seed=seed,
        )
        paths = sim_result.price_paths
        time_grid = sim_result.time_grid

        # Map observation schedule
        schedule = product.observation_schedule
        obs_indices = StructuredProductMCEngine._map_obs_to_grid(schedule, time_grid)

        obs_times = time_grid[obs_indices]
        discount_factors = np.exp(-r * obs_times)
        prev_times = np.concatenate([[0.0], obs_times[:-1]])
        obs_dt = obs_times - prev_times
        df_terminal = float(np.exp(-r * T))

        components = product.evaluate_paths(
            paths,
            obs_indices,
            discount_factors,
            obs_dt,
            df_terminal,
            s0_reference=spot,
        )
        pv = components["pv"]

        mean_pv = float(np.mean(pv))
        std_err = float(np.std(pv) / np.sqrt(n_paths))
        ci_lo = mean_pv - 1.96 * std_err
        ci_hi = mean_pv + 1.96 * std_err

        acc[0]["prices"].append(mean_pv)
        acc[0]["se"].append(std_err)
        acc[0]["ci_lo"].append(ci_lo)
        acc[0]["ci_hi"].append(ci_hi)
        acc[0]["errors"].append(abs(mean_pv - ref_price) if ref_price else std_err)

    leg = {
        "strike": 0,
        "is_call": True,
        "direction": 1,
        "quantity": 1.0,
        "premium": 0.0,
        "instrument_class": "structured_product",
        "exotic_params": None,
        "ref_price": ref_price,
        "ref_method": ref_method,
    }

    return {
        "n_done": n_paths_grid,
        "acc": acc,
        "legs": [leg],
        "has_ref": ref_price is not None,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Plotly-native animated two-panel chart
# ═══════════════════════════════════════════════════════════════════════════


def render_animated_convergence_chart(conv: dict) -> None:
    """Two-panel Plotly animation: MC price (top) + error (bottom).

    Trace order (must match between initial traces and frame data):
      Row 1 — price panel:
        [0 .. n_legs-1]              price lines
        [n_legs + 2*i]               CI upper for leg i
        [n_legs + 2*i + 1]           CI lower for leg i  (fill="tonexty")
      Row 2 — error panel:
        [3*n_legs .. 4*n_legs-1]     error lines
        [4*n_legs]                   O(1/√N) theory line
      Total: 4*n_legs + 1
    """
    legs = conv["legs"]
    n_all = conv["n_done"]
    acc = conv["acc"]
    has_ref = conv["has_ref"]
    n_frames = len(n_all)
    n_legs = len(legs)

    # ── Compute fixed y-axis ranges from all data ─────────────────────
    all_ci_lo, all_ci_hi, all_prices = [], [], []
    for i in range(n_legs):
        all_prices.extend(acc[i]["prices"])
        all_ci_lo.extend(acc[i]["ci_lo"])
        all_ci_hi.extend(acc[i]["ci_hi"])
        ref = legs[i].get("ref_price")
        if ref is not None:
            all_prices.append(ref)

    price_min = min(all_ci_lo) if all_ci_lo else min(all_prices)
    price_max = max(all_ci_hi) if all_ci_hi else max(all_prices)
    price_pad = (price_max - price_min) * 0.12 if price_max > price_min else 0.5
    price_range = [price_min - price_pad, price_max + price_pad]

    all_errors = []
    for i in range(n_legs):
        all_errors.extend(acc[i]["errors"])
    err_max = max(all_errors) if all_errors else 1.0
    err_range = [0, err_max * 1.15]

    c_fit = acc[0]["errors"][0] * np.sqrt(n_all[0])
    x_range = [np.log10(n_all[0]) - 0.15, np.log10(n_all[-1]) + 0.15]

    # ── Create subplots ───────────────────────────────────────────────
    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.10,
        subplot_titles=["MC Price Convergence", "Pricing Error Convergence"],
    )

    # ── Row 1: Price lines [0 .. n_legs-1] (initialised on FULL curve) ──
    for i, leg in enumerate(legs):
        c = LEG_COLORS[i % len(LEG_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=n_all,
                y=acc[i]["prices"],
                mode="lines+markers",
                line=dict(width=2.5, color=c),
                marker=dict(size=6, color=c, symbol="circle"),
                name=_leg_label(leg),
                legendgroup=f"leg{i}",
                hovertemplate=(
                    f"<b>{_leg_label(leg)}</b><br>"
                    "<b>N Paths:</b> %{x:,.0f}<br>"
                    "<b>MC Price:</b> $%{y:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    # Row 1: CI bands — interleaved upper/lower per leg [n_legs .. 3*n_legs-1]
    for i in range(n_legs):
        fill_c = LEG_FILLS[i % len(LEG_FILLS)]
        # CI upper (invisible boundary)
        fig.add_trace(
            go.Scatter(
                x=n_all,
                y=acc[i]["ci_hi"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                legendgroup=f"leg{i}",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        # CI lower (fill to the CI upper immediately above)
        fig.add_trace(
            go.Scatter(
                x=n_all,
                y=acc[i]["ci_lo"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=fill_c,
                showlegend=False,
                legendgroup=f"leg{i}",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    # ── Row 2: Error lines [3*n_legs .. 4*n_legs-1] ──────────────────
    for i, leg in enumerate(legs):
        c = LEG_COLORS[i % len(LEG_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=n_all,
                y=acc[i]["errors"],
                mode="lines+markers",
                line=dict(width=2.5, color=c),
                marker=dict(size=6, color=c, symbol="circle"),
                legendgroup=f"leg{i}",
                showlegend=False,
                hovertemplate=(
                    f"<b>{_leg_label(leg)}</b><br>"
                    "<b>N Paths:</b> %{x:,.0f}<br>"
                    f"<b>{'|Error|' if has_ref else 'Std Error'}:</b> $%{{y:.2f}}"
                    "<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )

    # Row 2: Theory line [4*n_legs] (full curve matching initial active frame)
    if n_frames >= 2:
        n_sm_init = np.linspace(n_all[0], n_all[-1], 120)
        th_init = c_fit / np.sqrt(n_sm_init)
    else:
        n_sm_init = np.array([n_all[0]])
        th_init = np.array([c_fit / np.sqrt(n_all[0])])
    fig.add_trace(
        go.Scatter(
            x=n_sm_init.tolist(),
            y=th_init.tolist(),
            mode="lines",
            line=dict(width=1.5, color=_THEORY_LINE, dash="dot"),
            name="O(1/\u221aN)",
            showlegend=True,
        ),
        row=2,
        col=1,
    )

    # ── Reference price hlines (layout shapes — persist across frames)
    for i, leg in enumerate(legs):
        ref = leg.get("ref_price")
        if ref is not None:
            c = LEG_COLORS[i % len(LEG_COLORS)]
            fig.add_hline(
                y=ref,
                row=1,
                col=1,
                line_dash="dash",
                line_color=c,
                line_width=1.2,
                opacity=0.6,
                annotation_text=f"Ref {_leg_label(leg)}: ${ref:.2f}",
                annotation_font_size=9,
                annotation_font_color=c,
                annotation_position="top right",
            )

    # ── Build frames ──────────────────────────────────────────────────
    frames = []
    for k in range(n_frames):
        n_sub = n_all[: k + 1]
        fdata = []

        # Row 1: price lines
        for i in range(n_legs):
            c = LEG_COLORS[i % len(LEG_COLORS)]
            fdata.append(
                go.Scatter(
                    x=n_sub,
                    y=acc[i]["prices"][: k + 1],
                    mode="lines+markers",
                    line=dict(width=2.5, color=c),
                    marker=dict(size=6, color=c, symbol="circle"),
                    xaxis="x",
                    yaxis="y",
                )
            )

        # Row 1: CI bands (interleaved upper/lower per leg)
        for i in range(n_legs):
            fill_c = LEG_FILLS[i % len(LEG_FILLS)]
            # CI upper
            fdata.append(
                go.Scatter(
                    x=n_sub,
                    y=acc[i]["ci_hi"][: k + 1],
                    mode="lines",
                    line=dict(width=0),
                    xaxis="x",
                    yaxis="y",
                )
            )
            # CI lower (fill to upper)
            fdata.append(
                go.Scatter(
                    x=n_sub,
                    y=acc[i]["ci_lo"][: k + 1],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor=fill_c,
                    xaxis="x",
                    yaxis="y",
                )
            )

        # Row 2: error lines
        for i in range(n_legs):
            c = LEG_COLORS[i % len(LEG_COLORS)]
            fdata.append(
                go.Scatter(
                    x=n_sub,
                    y=acc[i]["errors"][: k + 1],
                    mode="lines+markers",
                    line=dict(width=2.5, color=c),
                    marker=dict(size=6, color=c, symbol="circle"),
                    xaxis="x2",
                    yaxis="y2",
                )
            )

        # Row 2: theory line
        if k >= 1:
            n_sm = np.linspace(n_all[0], n_all[k], 120)
            th = c_fit / np.sqrt(n_sm)
        else:
            n_sm = np.array([n_all[0]])
            th = np.array([c_fit / np.sqrt(n_all[0])])

        fdata.append(
            go.Scatter(
                x=n_sm.tolist(),
                y=th.tolist(),
                mode="lines",
                line=dict(width=1.5, color=_THEORY_LINE, dash="dot"),
                xaxis="x2",
                yaxis="y2",
            )
        )

        frames.append(go.Frame(data=fdata, name=f"{n_all[k]:,}"))

    fig.frames = frames

    # ── Animation controls ────────────────────────────────────────────
    slider_steps = [
        dict(
            args=[
                [f"{n:,}"],
                {
                    "frame": {"duration": 400, "redraw": True},
                    "mode": "immediate",
                    "transition": {"duration": 250},
                },
            ],
            label=f"{n:,}",
            method="animate",
        )
        for n in n_all
    ]

    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                showactive=False,
                y=1.0,
                x=0.0,
                xanchor="left",
                yanchor="bottom",
                pad=dict(b=12),
                buttons=[
                    dict(
                        label="\u25b6  Play",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": 500, "redraw": True},
                                "fromcurrent": False,
                                "transition": {
                                    "duration": 300,
                                    "easing": "cubic-in-out",
                                },
                            },
                        ],
                    ),
                    dict(
                        label="\u275a\u275a  Pause",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "next",
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                ],
                font=dict(color=_AXIS_LABEL, size=12),
                bgcolor="rgba(255,255,255,0.08)",
                bordercolor="rgba(255,255,255,0.25)",
            )
        ],
        sliders=[
            dict(
                active=max(n_frames - 1, 0),
                steps=slider_steps,
                x=0.0,
                len=1.0,
                y=0.0,
                xanchor="left",
                yanchor="top",
                pad=dict(t=52),
                currentvalue=dict(
                    prefix="N = ",
                    visible=True,
                    xanchor="center",
                    font=dict(size=13, color=_AXIS_LABEL),
                ),
                font=dict(size=9, color=_TICK_COLOR),
                tickcolor="rgba(255,255,255,0.3)",
                bordercolor="rgba(255,255,255,0.15)",
                bgcolor="rgba(255,255,255,0.05)",
            )
        ],
    )

    # ── Layout ────────────────────────────────────────────────────────
    fig.update_layout(
        height=750,
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=_LEGEND_COLOR),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(t=75, b=135, l=65, r=20),
    )

    # Subplot title styling
    for ann in fig.layout.annotations:
        ann.font = dict(size=12, color=_AXIS_LABEL)

    # Row 1 axes (price)
    fig.update_xaxes(
        type="log",
        title="",
        range=x_range,
        **_AXIS_STYLE,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title="MC Price ($)",
        range=price_range,
        tickprefix="$",
        tickformat=",.2f",
        hoverformat=",.2f",
        **_AXIS_STYLE,
        row=1,
        col=1,
    )

    # Row 2 axes (error)
    fig.update_xaxes(
        type="log",
        title="Number of Scenarios (log scale)",
        range=x_range,
        **_AXIS_STYLE,
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title="|Error| ($)" if has_ref else "Std Error ($)",
        range=err_range,
        tickprefix="$",
        tickformat=",.2f",
        hoverformat=",.2f",
        **_AXIS_STYLE,
        row=2,
        col=1,
    )

    spread_annotations(fig)
    st.plotly_chart(fig, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════
# Final summary table
# ═══════════════════════════════════════════════════════════════════════════


def render_final_table(conv: dict) -> None:
    """Summary table with per-leg MC price vs reference at max N."""
    legs = conv["legs"]
    acc = conv["acc"]
    max_n = conv["n_done"][-1]
    rows = []
    for i, leg in enumerate(legs):
        mc = acc[i]["prices"][-1]
        se = acc[i]["se"][-1]
        ref = leg.get("ref_price")
        err = abs(mc - ref) if ref else None
        rows.append(
            {
                "Leg": _leg_label(leg),
                f"MC Price ({max_n:,})": f"${mc:.2f}",
                "Std Error": f"${se:.2f}",
                "Reference": f"${ref:.2f}" if ref else "\u2014",
                "|Error|": f"${err:.2f}" if err is not None else "\u2014",
                "Error (%)": f"{err / ref * 100:.2f}%"
                if err is not None and ref
                else "\u2014",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
