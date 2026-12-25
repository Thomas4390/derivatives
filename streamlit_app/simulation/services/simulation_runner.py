"""
Simulation Runner Service for Monte Carlo Simulation Explorer.

Provides P&L calculation from simulation results.
Vanilla legs run through Numba; exotic legs through the batched path kernels
of :mod:`backend.engines.path_payoffs` (Rust when installed, Numba otherwise),
one call per leg instead of one Python call per path.
"""

from __future__ import annotations

import time as time_module
from collections.abc import Callable
from typing import Any

import numpy as np

from backend.engines import path_payoffs as pp
from backend.portfolio.pnl import (
    calculate_portfolio_pnl_vectorized,
    calculate_portfolio_pnl_with_stock,
    compute_payoff_curve,
    compute_risk_metrics,
)
from backend.simulation.base import SimulationResult
from backend.utils.constants.constraints import NUMBA_EPS_MATURITY
from backend.utils.logging import get_logger

from streamlit_app.simulation.utils.exotic_loader import (
    get_exotic_payoff_fn as _get_exotic_payoff_fn,
)
from streamlit_app.simulation.utils.exotic_loader import (
    get_exotic_payoff_vec_fn as _get_exotic_payoff_vec_fn,
)

logger = get_logger(__name__)

_INF = float("inf")
_EXPIRY_EPS = NUMBA_EPS_MATURITY  # remaining maturity below which a leg pays its payoff


def has_exotic_legs(position_arrays: dict) -> bool:
    """Check if any legs are exotic."""
    exotic_metadata = position_arrays.get("exotic_metadata", [])
    return any(m["instrument_class"] != "vanilla" for m in exotic_metadata)


_PATH_DEPENDENT_CLASSES = {
    "barrier",
    "asian",
    "lookback_floating",
    "lookback_fixed",
    "chooser",
    # Haug advanced barriers — monitored on the realised path:
    "double_barrier",
    "discrete_barrier",
    "partial_barrier",
    "binary_barrier",
}
_HAUG_BARRIERS = (
    "double_barrier",
    "discrete_barrier",
    "partial_barrier",
    "binary_barrier",
)
_HAUG_TERMINAL_EXOTICS = (
    "powered",
    "capped_power",
    "log_contract",
    "log_option",
    "supershare",
)


def _monitor_columns(n: int, m: int) -> np.ndarray | None:
    """Columns of ``m`` evenly spaced discrete monitoring dates over ``n`` observations.

    Endpoints (inception + expiry) are always included; ``m >= n-1`` (or
    non-positive) means continuous monitoring and returns ``None``. NumPy's
    half-to-even rounding decides the index, once, here.
    """
    if m <= 0 or m >= n - 1:
        return None
    return np.linspace(0, n - 1, m + 1).round().astype(np.int64)


def _up_down(level: float, is_up: bool) -> tuple[float, float]:
    """``(down, up)`` breach levels of a one-sided barrier."""
    return (-_INF, level) if is_up else (level, _INF)


def _path_payoffs(paths: np.ndarray, meta: dict, hi: int) -> np.ndarray:
    """Per-share payoff of a path-dependent leg on every row of ``paths[:, :hi+1]``.

    The payoff date is column ``hi``. Unknown classes pay 0.
    """
    inst = meta.get("instrument_class", "vanilla")
    is_call = meta.get("option_type") == "call"
    strike = float(meta.get("strike", 0.0))
    params = meta.get("params", {}) or {}
    n = hi + 1

    def knock(down: float, up: float, is_ki: bool, **window: Any) -> np.ndarray:
        p = (down, up, float(is_ki))
        return pp.terminal_payoffs(paths, pp.KNOCK, is_call, strike, p, hi=hi, **window)

    # ── Haug advanced barriers (continuous / discrete / partial-time / binary) ──
    if inst == "double_barrier":
        lower = float(params.get("lower", 0.8 * strike))
        upper = float(params.get("upper", 1.2 * strike))
        is_ki = bool(params.get("is_knock_in", meta.get("is_knock_in", False)))
        return knock(lower, upper, is_ki)

    if inst == "discrete_barrier":
        bar = float(params.get("barrier", 1.1 * strike))
        is_up = bool(params.get("is_up", meta.get("is_up", True)))
        is_ki = bool(params.get("is_knock_in", meta.get("is_knock_in", False)))
        mon = _monitor_columns(n, int(params.get("monitoring_points", 252)))
        return knock(*_up_down(bar, is_up), is_ki, monitor=mon)

    if inst == "partial_barrier":
        # Heynen-Kat partial-time knock-OUT: the barrier is live only over a window
        # — type A / B1 monitor the early window [0, t1], type B2 the late [t1, T].
        bar = float(params.get("barrier", 1.1 * strike))
        btype = str(params.get("barrier_type", "out_B1"))
        t1 = float(params.get("t1", 0.5 * float(meta.get("maturity", 1.0))))
        maturity = float(meta.get("maturity", 1.0))
        frac = min(max(t1 / maturity, 0.0), 1.0) if maturity > 0 else 1.0
        cut = round(frac * (n - 1))
        lo, w_hi = (cut, hi) if btype.endswith("B2") else (0, cut)
        return knock(*_up_down(bar, "up" in btype), False, lo=lo, w_hi=w_hi)

    if inst == "binary_barrier":
        from streamlit_app.simulation.utils.exotic_loader import get_binary_parse_map

        bar = float(params.get("barrier", 1.1 * strike))
        cash = float(params.get("cash", 10.0))
        btype = int(params.get("binary_type", 13))
        is_down, is_in, is_asset, gate = get_binary_parse_map().get(
            btype, (False, True, False, "none")
        )
        down, up = _up_down(bar, not is_down)
        gate_code = {"call": 1.0, "put": 2.0}.get(gate, 0.0)
        p = (down, up, float(is_in), float(is_asset), gate_code, cash)
        return pp.terminal_payoffs(paths, pp.BINARY, is_call, strike, p, hi=hi)

    if inst == "barrier":
        barrier = float(meta.get("barrier", 0.0))
        is_up = bool(meta.get("is_up", True))
        return knock(*_up_down(barrier, is_up), bool(meta.get("is_knock_in", False)))

    if inst in ("asian", "lookback_floating", "lookback_fixed"):
        code = {"asian": pp.ASIAN, "lookback_floating": pp.LOOKBACK_FLOATING}.get(
            inst, pp.LOOKBACK_FIXED
        )
        return pp.terminal_payoffs(paths, code, is_call, strike, hi=hi)

    if inst == "chooser":
        choice_pct = float(meta.get("choice_time_pct", 0.5))
        step_tc = max(1, min(int(choice_pct * hi), hi - 1))
        r = float(meta.get("r", 0.0))
        q = float(meta.get("q", meta.get("dividend_yield", 0.0)))
        maturity = float(meta.get("maturity", 1.0))
        t_c = choice_pct * maturity
        threshold = strike * np.exp(-(r - q) * (maturity - t_c))
        p = (float(step_tc), float(threshold))
        return pp.terminal_payoffs(paths, pp.CHOOSER, True, strike, p, hi=hi)

    return np.zeros(paths.shape[0])


def _path_dependent_payoff(price_path: np.ndarray, meta: dict) -> float:
    """Compute per-share payoff for path-dependent exotics using the full path."""
    row = np.asarray(price_path, dtype=np.float64).reshape(1, -1)
    return float(_path_payoffs(row, meta, row.shape[1] - 1)[0])


def _registry_price_alive(
    inst: str,
    spot: float,
    strike: float,
    tau: float,
    rate: float,
    sigma: float,
    is_call: bool,
    meta: dict,
    q: float = 0.0,
) -> float:
    """Registry closed-form value of a Haug exotic at the remaining maturity ``tau``.

    Re-prices fresh (same approximation as the basic barrier's mid-life value);
    always returns a finite float (non-negative except ``log_contract``).
    """
    from streamlit_app.simulation.utils.exotic_loader import get_exotic_price_fn

    extra1 = (
        float(meta.get("power_n", 0.0) or 0.0)
        if inst in ("powered", "capped_power")
        else 0.0
    )
    try:
        px = get_exotic_price_fn()(
            exotic_type=inst,
            spot=spot,
            strike=strike,
            maturity=tau,
            rate=rate,
            sigma=sigma,
            is_call=is_call,
            extra1=extra1,
            dividend_yield=q,
            cap=float(meta.get("cap", 0.0)),
            params=meta.get("params"),
        )
        if not np.isfinite(px):
            return 0.0
        return float(px) if inst == "log_contract" else max(float(px), 0.0)
    except Exception:
        logger.warning(
            "Registry pricing failed for %s at spot=%.4f tau=%.4f",
            inst,
            spot,
            tau,
            exc_info=True,
        )
        return 0.0


def _registry_price_fn(
    inst: str,
    strike: float,
    tau: float,
    rate: float,
    sigma: float,
    is_call: bool,
    meta: dict,
    q: float,
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Spots -> prices, equal to :func:`_registry_price_alive` for one leg.

    Builds the instrument, model and registry adapter once (they depend on the
    leg and ``tau``, not on the spot), mirroring ``_price_via_registry``. Double,
    discrete and binary barriers then run one batched Numba call, the others
    the registry closure per spot (an exception gives NaN). Returns ``None``
    when the leg does not route through the registry. Raises when the
    instrument cannot be built (the per-path call would then return 0 everywhere).
    """
    from backend.core.market import MarketEnvironment
    from backend.engines.exotic import ExoticAnalyticEngine, lookup
    from backend.models.gbm import GBMModel

    from streamlit_app.simulation.utils.exotic_loader import _load_adapter

    adapter = _load_adapter()
    if inst in adapter.EXOTIC_TYPE_MAP:
        return None
    params = meta.get("params")
    kwargs: dict = dict(params) if params else {}
    kwargs = adapter._resolve_pct_markers(kwargs, tau)
    if inst in ("powered", "capped_power"):
        power_n = float(meta.get("power_n", 0.0) or 0.0)
        if power_n > 0:
            kwargs.setdefault("power_n", power_n)
    cap = float(meta.get("cap", 0.0))
    if cap and cap > 0:
        kwargs.setdefault("cap", cap)
    instrument = adapter._create_exotic_instrument(inst, strike, tau, is_call, **kwargs)
    model = GBMModel(sigma=sigma)
    spec = lookup(instrument)
    if spec is None or not ExoticAnalyticEngine().can_price(instrument, model):
        return None
    # The Haug adapters read only the dividend yield from the market.
    market = MarketEnvironment(spot=max(strike, 1.0), rate=rate, dividend_yield=q)
    price = spec.adapter(instrument, model, market)
    vol, maturity, r = model.sigma, instrument.maturity, market.rate

    def one(s: float) -> float:
        try:
            return float(price(s, vol, maturity, r))
        except Exception:
            logger.debug(
                "Registry scalar price failed for %s at spot=%.4f",
                inst,
                s,
                exc_info=True,
            )
            return float("nan")

    def prices(spots: np.ndarray) -> np.ndarray:
        try:
            batch = pp.haug_barrier_prices(
                instrument, spots, sigma=vol, rate=r, q=market.dividend_yield
            )
        except Exception:  # keep the per-path contract: fall back to scalar loop
            logger.debug(
                "Batched Haug barrier pricing failed for %s; falling back to scalar",
                inst,
                exc_info=True,
            )
            batch = None
        if batch is not None:
            return batch
        return np.array([one(float(s)) for s in spots], dtype=np.float64)

    return prices


def _registry_values(
    inst: str,
    spots: np.ndarray,
    alive: np.ndarray,
    strike: float,
    tau: float,
    rate: float,
    sigma: float,
    is_call: bool,
    meta: dict,
    q: float,
) -> np.ndarray:
    """Registry value on ``alive`` paths, 0 elsewhere (finite; signed for log_contract)."""
    out = np.zeros(spots.shape[0])
    idx = np.flatnonzero(alive)
    if idx.size == 0:
        return out
    try:
        price = _registry_price_fn(inst, strike, tau, rate, sigma, is_call, meta, q)
    except Exception:
        logger.warning(
            "Failed to build registry pricer for %s (strike=%.4f tau=%.4f)",
            inst,
            strike,
            tau,
            exc_info=True,
        )
        return out  # the instrument cannot be built: every path prices 0
    if price is None:
        for i in idx:
            out[i] = _registry_price_alive(
                inst, float(spots[i]), strike, tau, rate, sigma, is_call, meta, q
            )
        return out
    # MarketEnvironment rejects a spot <= 0: the per-path call priced it 0.
    idx = idx[spots[idx] > 0.0]
    if idx.size == 0:
        return out
    px = price(np.asarray(spots[idx], dtype=np.float64))
    if inst == "log_contract":
        out[idx] = np.where(np.isfinite(px), px, 0.0)
    else:
        out[idx] = np.where(np.isfinite(px), np.maximum(px, 0.0), 0.0)
    return out


def _haug_mtm(
    inst: str,
    paths: np.ndarray,
    step: int,
    meta: dict,
    strike: float,
    tau: float,
    rate: float,
    sigma: float,
    is_call: bool,
    q: float,
) -> np.ndarray:
    """Haug barrier value at ``step``: exact path payoff at expiry, else the
    registry closed form, zeroed once a knock-OUT barrier has breached so far.

    Knock-in types (and partial/binary, whose in-out semantics resolve at
    expiry) stay alive mid-life.
    """
    if tau < _EXPIRY_EPS:
        return _path_payoffs(paths, meta, step)
    p = meta.get("params", {}) or {}
    alive = np.ones(paths.shape[0], dtype=bool)
    if inst == "double_barrier" and not bool(p.get("is_knock_in", False)):
        lower = float(p.get("lower", 0.8 * strike))
        upper = float(p.get("upper", 1.2 * strike))
        alive = ~pp.breached(paths, lo=0, hi=step, down=lower, up=upper)
    elif inst == "discrete_barrier" and not bool(p.get("is_knock_in", False)):
        bar = float(p.get("barrier", 1.1 * strike))
        down, up = _up_down(bar, bool(p.get("is_up", True)))
        # Monitoring schedule is defined over the FULL path length (paths.shape[1]),
        # not the truncated prefix ``step + 1``; only dates <= step have elapsed.
        full_mon = _monitor_columns(paths.shape[1], int(p.get("monitoring_points", 252)))
        if full_mon is None:
            alive = ~pp.breached(paths, lo=0, hi=step, down=down, up=up, monitor=None)
        else:
            mon = full_mon[full_mon <= step]
            if mon.size > 0:
                alive = ~pp.breached(paths, lo=0, hi=step, down=down, up=up, monitor=mon)
    spots = paths[:, step]
    return _registry_values(
        inst, spots, alive, strike, tau, rate, sigma, is_call, meta, q
    )


def _calculate_hybrid_pnl(
    terminal_prices: np.ndarray,
    position_arrays: dict,
    multiplier: float = 100.0,
    price_paths: np.ndarray | None = None,
) -> np.ndarray:
    """Hybrid P&L: Numba for vanilla legs, batched path kernels for exotic legs."""
    exotic_metadata = position_arrays.get("exotic_metadata", [])
    vanilla_idx = [
        i for i, m in enumerate(exotic_metadata) if m["instrument_class"] == "vanilla"
    ]
    exotic_idx = [
        i for i, m in enumerate(exotic_metadata) if m["instrument_class"] != "vanilla"
    ]

    # Vanilla via Numba (existing vectorized path)
    if vanilla_idx:
        v_idx = np.array(vanilla_idx)
        pnl = calculate_portfolio_pnl_vectorized(
            terminal_prices,
            position_arrays["strikes"][v_idx],
            position_arrays["option_types"][v_idx],
            position_arrays["position_types"][v_idx],
            position_arrays["quantities"][v_idx],
            position_arrays["premiums"][v_idx],
            multiplier,
        )
    else:
        pnl = np.zeros(len(terminal_prices))

    for j in exotic_idx:
        meta = exotic_metadata[j]
        premium = float(position_arrays["premiums"][j])
        direction = float(position_arrays["position_types"][j])
        qty = float(position_arrays["quantities"][j])
        is_path_dep = meta.get("instrument_class") in _PATH_DEPENDENT_CLASSES

        if is_path_dep and price_paths is not None:
            payoff = _path_payoffs(price_paths, meta, price_paths.shape[1] - 1)
        else:
            spots = np.asarray(terminal_prices, dtype=np.float64)
            payoff = _get_exotic_payoff_vec_fn()(spots, meta)
        pnl += direction * (payoff - premium) * qty * multiplier

    # Stock P&L
    stock_qty = position_arrays.get("stock_quantity", 0.0)
    if stock_qty != 0.0:
        stock_entry = position_arrays.get("stock_entry_price", 0.0)
        pnl += stock_qty * (terminal_prices - stock_entry)

    return pnl


def _exotic_mtm_values(
    paths: np.ndarray,
    step_idx: int,
    meta: dict,
    strike: float,
    is_call: bool,
    tau: float,
    rate: float,
    sigma: float,
    q: float,
    time_to_expiry: float,
) -> np.ndarray:
    """Per-share value of one exotic leg on every path at ``step_idx``."""
    inst = meta.get("instrument_class", "vanilla")
    n_steps = paths.shape[1] - 1
    dt = time_to_expiry / n_steps if n_steps > 0 else 0.0
    market = {"step": step_idx, "tau": tau, "rate": rate, "q": q, "sigma": sigma}

    def closed_form(code: int, params: tuple[float, ...] = ()) -> np.ndarray:
        return pp.mtm_values(paths, code, is_call, strike, params, **market)

    if inst == "barrier":
        is_up = bool(meta.get("is_up", True))
        is_ki = bool(meta.get("is_knock_in", False))
        return closed_form(pp.BARRIER, (float(meta.get("barrier", 0.0)), is_up, is_ki))
    if inst == "lookback_floating":
        return closed_form(pp.LOOKBACK_FLOATING)
    if inst == "lookback_fixed":
        return closed_form(pp.LOOKBACK_FIXED)
    if inst == "chooser":
        choice_pct = float(meta.get("choice_time_pct", 0.5))
        t_c_total = choice_pct * time_to_expiry
        elapsed = step_idx * dt
        # Choice made: the path at the choice step picks the leg.
        choice_step = max(1, min(int(choice_pct * n_steps), n_steps - 1))
        r_local = float(meta.get("r", rate))
        q_local = float(meta.get("q", q))
        threshold = strike * np.exp(-(r_local - q_local) * (time_to_expiry - t_c_total))
        made = elapsed >= t_c_total
        params = (
            float(made),
            float(choice_step),
            float(threshold),
            t_c_total - elapsed,
        )
        return closed_form(pp.CHOOSER, params)
    if inst == "digital":
        return closed_form(pp.DIGITAL, (float(meta.get("payout", 1.0)),))
    if inst == "asset_or_nothing":
        return closed_form(pp.ASSET_OR_NOTHING)
    if inst == "power":
        return closed_form(pp.POWER, (float(meta.get("power_n", 2.0)),))
    if inst == "gap":
        return closed_form(pp.GAP, (float(meta.get("gap_trigger", strike)),))
    if inst == "asian":
        # Running geometric average from the path observed so far. Note:
        # asian_geometric_price assumes a *fresh* averaging period, unsuitable
        # once part of the window has elapsed: BS on the running average is the
        # pragmatic approximation here.
        return closed_form(pp.ASIAN)
    if inst in _HAUG_BARRIERS:
        return _haug_mtm(
            inst, paths, step_idx, meta, strike, tau, rate, sigma, is_call, q
        )
    if inst in _HAUG_TERMINAL_EXOTICS:
        spots = np.asarray(paths[:, step_idx], dtype=np.float64)
        if tau < _EXPIRY_EPS:
            return np.asarray(_get_exotic_payoff_vec_fn()(spots, meta), dtype=np.float64)
        alive = np.ones(paths.shape[0], dtype=bool)
        return _registry_values(
            inst, spots, alive, strike, tau, rate, sigma, is_call, meta, q
        )
    return np.zeros(paths.shape[0])  # unknown exotic: no value


def compute_mtm_pnl_at_step(
    paths: np.ndarray,
    step_idx: int,
    position_arrays: dict,
    rate: float,
    sigma: float,
    time_to_expiry: float,
    multiplier: float = 100.0,
    sigmas: np.ndarray | None = None,
    q: float = 0.0,
) -> np.ndarray:
    """Compute mark-to-market P&L at an intermediate time step.

    For vanilla legs, uses vectorised Black-Scholes repricing (intrinsic at
    expiry).  For path-dependent exotics, inspects the path history up to
    ``step_idx`` so that, e.g., a knocked-out barrier has value 0.

    Pass ``sigmas`` (see :func:`utils.leg_vols.per_leg_implied_vols`) whenever the
    premiums were struck by a non-Black-Scholes engine: repricing the whole book
    at a single flat ``sigma`` offsets the curve by the model error, so a freshly
    opened position shows a non-zero P&L at inception.

    Parameters
    ----------
    paths : np.ndarray
        Shape ``(n_paths, n_steps+1)`` simulated price paths.
    step_idx : int
        Time step index to evaluate at (0 = inception, ``n_steps`` = expiry).
    position_arrays : dict
        Portfolio leg arrays (strikes, option_types, position_types,
        quantities, premiums, exotic_metadata, stock_quantity,
        stock_entry_price).
    rate : float
        Risk-free rate (annualised).
    sigma : float
        Volatility (annualised) — the fallback when ``sigmas`` is omitted.
    time_to_expiry : float
        Total time to expiry in years (T).
    multiplier : float
        Contract multiplier (default 100).
    sigmas : np.ndarray, optional
        Per-leg volatility, shape ``(n_legs,)``. When given, leg ``j`` is
        revalued at ``sigmas[j]`` instead of the shared ``sigma``.
    q : float
        Continuous dividend yield, carried into every repricing formula.

    Returns
    -------
    np.ndarray
        Shape ``(n_paths,)`` P&L per path at the given step.
    """
    # ── lazy import (heavy / Numba-compiled) ───────────────────────────
    from backend.utils.math.black_scholes import bs_price_batch

    n_paths = paths.shape[0]
    n_steps = paths.shape[1] - 1
    dt = time_to_expiry / n_steps if n_steps > 0 else 0.0
    tau = time_to_expiry - step_idx * dt  # remaining time
    spot_at_step = paths[:, step_idx]  # (n_paths,)

    exotic_metadata = position_arrays.get("exotic_metadata", [])
    strikes = position_arrays["strikes"]
    option_types = position_arrays["option_types"]
    position_types = position_arrays["position_types"]
    quantities = position_arrays["quantities"]
    premiums = position_arrays["premiums"]

    pnl = np.zeros(n_paths)

    for j, meta in enumerate(exotic_metadata):
        inst = meta.get("instrument_class", "vanilla")
        K = float(strikes[j])
        direction = float(position_types[j])
        qty = float(quantities[j])
        premium = float(premiums[j])
        is_call = option_types[j] == 1.0
        # Per-leg vol when the caller backed one out of the leg's own premium,
        # otherwise the shared flat vol.
        sig = float(sigmas[j]) if sigmas is not None and j < len(sigmas) else sigma

        if inst == "vanilla":
            if tau < _EXPIRY_EPS:
                values = np.where(
                    is_call,
                    np.maximum(spot_at_step - K, 0.0),
                    np.maximum(K - spot_at_step, 0.0),
                )
            else:
                values = bs_price_batch(spot_at_step, K, tau, rate, sig, is_call, q)
        else:
            # Path-dependent & other exotics: one batched call per leg.
            values = _exotic_mtm_values(
                paths,
                step_idx,
                meta,
                K,
                bool(is_call),
                tau,
                rate,
                sig,
                q,
                time_to_expiry,
            )
        pnl += direction * (values - premium) * qty * multiplier

    # ── Stock leg ──────────────────────────────────────────────────────
    stock_qty = position_arrays.get("stock_quantity", 0.0)
    if stock_qty != 0.0:
        stock_entry = position_arrays.get("stock_entry_price", 0.0)
        pnl += stock_qty * (spot_at_step - stock_entry)

    return pnl


def compute_hybrid_payoff_curve(
    spot_range: np.ndarray,
    position_arrays: dict,
    multiplier: float = 100.0,
) -> np.ndarray:
    """Hybrid payoff curve: Numba for vanilla, Python for exotic legs."""
    exotic_metadata = position_arrays.get("exotic_metadata", [])
    vanilla_idx = [
        i for i, m in enumerate(exotic_metadata) if m["instrument_class"] == "vanilla"
    ]
    exotic_idx = [
        i for i, m in enumerate(exotic_metadata) if m["instrument_class"] != "vanilla"
    ]

    # Vanilla via Numba compute_payoff_curve
    if vanilla_idx:
        v_idx = np.array(vanilla_idx)
        payoff = compute_payoff_curve(
            spot_range,
            position_arrays["strikes"][v_idx],
            position_arrays["option_types"][v_idx],
            position_arrays["position_types"][v_idx],
            position_arrays["quantities"][v_idx],
            position_arrays["premiums"][v_idx],
            0.0,
            0.0,  # no stock in payoff curve (handled separately)
        )
    else:
        payoff = np.zeros(len(spot_range))

    # Exotic legs
    exotic_payoff_fn = _get_exotic_payoff_fn()
    for j in exotic_idx:
        meta = exotic_metadata[j]
        premium = float(position_arrays["premiums"][j])
        direction = float(position_arrays["position_types"][j])
        qty = float(position_arrays["quantities"][j])
        for i, spot in enumerate(spot_range):
            exotic_payoff = exotic_payoff_fn(float(spot), meta)
            payoff[i] += direction * (exotic_payoff - premium) * qty * multiplier

    # Stock component
    stock_qty = position_arrays.get("stock_quantity", 0.0)
    if stock_qty != 0.0:
        stock_entry = position_arrays.get("stock_entry_price", 0.0)
        payoff += stock_qty * (spot_range - stock_entry)

    return payoff


def calculate_pnl_from_paths(
    price_result: SimulationResult, params: dict[str, Any]
) -> dict[str, Any] | None:
    """
    Calculate portfolio P&L from existing price simulation result.

    Uses terminal prices from the simulation to compute P&L for all
    option positions and optional stock position. Automatically selects
    hybrid (Numba+Python) path when exotic legs are present.

    Parameters
    ----------
    price_result : SimulationResult
        Result from price simulation containing paths
    params : dict
        Parameters including position_arrays with:
        - strikes: np.ndarray
        - option_types: np.ndarray (1=call, -1=put)
        - position_types: np.ndarray (1=long, -1=short)
        - quantities: np.ndarray
        - premiums: np.ndarray
        - stock_quantity: float
        - stock_entry_price: float
        - exotic_metadata: list[dict] (optional)

    Returns
    -------
    dict or None
        Dictionary containing:
        - terminal_prices: np.ndarray
        - pnl_values: np.ndarray
        - risk_metrics: RiskMetrics
        - computation_time: float
        - num_paths: int
        Returns None if no positions are defined.
    """
    position_arrays = params.get("position_arrays", {})

    if len(position_arrays.get("strikes", [])) == 0:
        return None

    start_time = time_module.perf_counter()

    # Use terminal prices from the simulation result
    terminal_prices = price_result.terminal_prices

    # Check for exotic legs — use hybrid path (pass full paths for path-dependent)
    if has_exotic_legs(position_arrays):
        pnl_values = _calculate_hybrid_pnl(
            terminal_prices,
            position_arrays,
            price_paths=price_result.price_paths,
        )
    else:
        stock_qty = position_arrays.get("stock_quantity", 0.0)
        stock_entry = position_arrays.get("stock_entry_price", 0.0)

        if stock_qty != 0.0:
            pnl_values = calculate_portfolio_pnl_with_stock(
                terminal_prices,
                position_arrays["strikes"],
                position_arrays["option_types"],
                position_arrays["position_types"],
                position_arrays["quantities"],
                position_arrays["premiums"],
                stock_qty,
                stock_entry,
                multiplier=100.0,
            )
        else:
            pnl_values = calculate_portfolio_pnl_vectorized(
                terminal_prices,
                position_arrays["strikes"],
                position_arrays["option_types"],
                position_arrays["position_types"],
                position_arrays["quantities"],
                position_arrays["premiums"],
                multiplier=100.0,
            )

    risk_metrics = compute_risk_metrics(pnl_values)
    computation_time = time_module.perf_counter() - start_time

    return {
        "terminal_prices": terminal_prices,
        "pnl_values": pnl_values,
        "risk_metrics": risk_metrics,
        "computation_time": computation_time,
        "num_paths": len(terminal_prices),
    }
