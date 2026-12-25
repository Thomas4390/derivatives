"""
Surfaces service of the replication app (Task 15b)
==================================================

Pure service (no Streamlit) behind two of the three pedagogical 3D surfaces.
The third, the combined stress of the hedged book, is
``services.backtest.stress_grid``.

Note value V(S, τ)
------------------
Value of the note, in % of the notional, against the spot ``S`` (in % of the
fixing ``S0``) and the remaining time ``τ``. Hypotheses, stated in the app:

- barriers, coupon barrier, autocall trigger and cap stay fixed relative to the
  **original** fixing ``S0``,
- the note is alive and not knocked in, with no unpaid memory coupon: only the
  remaining observation dates ``t_k > T - τ`` count. A date falling exactly on
  ``T - τ`` is past.

Engine: ``backend.accel`` (Rust, Numba fallback) through
``price_note_spot_ladder(..., fixing=market.spot)``. Notes with a continuously
monitored knock-in barrier and daily GARCH models (Heston-Nandi, NGARCH-Q) run
on the daily pricing grid (``PRICING_STEPS_PER_YEAR = 252``), matching the
Pricer tab without Broadie-Glasserman-Kou discretisation bias. Discrete,
maturity-only and capital-protected notes under continuous-time models use
``SURFACE_STEPS_PER_YEAR`` (48 steps per year), so every node ``τ = k / 48``
and every remaining observation date fall on grid steps. Each path starts at
``S`` against the original fixing ``S0`` on common random numbers across the
whole grid: under continuous monitoring, starting at ``S <= KI`` activates the
knock-in barrier immediately, whereas under discrete or maturity monitoring
the barrier is only checked on future observation dates. The Rust kernel
compiles nothing per shape, so no grid padding is needed (the padded grid of
ruling R34 exists for the JAX Greeks only).

Implied volatility surface
--------------------------
The quotes of the synthetic market, as they are: 9 strikes (60 % to 140 %) by
20 maturities (0,25 to 5 years), already computed by COS on the Heston truth.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

from backend.accel import (
    ENGINE,
    design_surface_grid,
    price_note_spot_ladder,
    spot_paths,
)
from backend.accel.note_spec import note_spec_from_product
from backend.hedging import kernel_model
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    ISSUER_FUNDING_SPREAD_DEFAULT,
    PRICING_STEPS_PER_YEAR,
    SURFACE_N_PATHS,
    SURFACE_N_SPOTS,
    SURFACE_N_TAUS,
    SURFACE_SEED,
    SURFACE_SPOT_MAX,
    SURFACE_SPOT_MIN,
    SURFACE_STEPS_PER_YEAR,
)
from backend.utils.constants.time import OBSERVATION_PERIODS
from backend.utils.logging import get_logger
from streamlit_app.replication.services.pricing import MODEL_NAMES, calibrate_models
from streamlit_app.replication.services.termsheet import TermSheet, effective_frequency

logger = get_logger(__name__)

__all__ = [
    "DesignSurface",
    "NoteSurface",
    "VolSurface",
    "design_surface",
    "implied_vol_surface",
    "note_value_surface",
    "surface_spots",
    "surface_tau_steps",
]


@dataclasses.dataclass(frozen=True)
class NoteSurface:
    """Note value on a spot × remaining-time grid.

    Attributes
    ----------
    spots : np.ndarray
        Spot as a fraction of the fixing ``S0``, shape ``(n_s,)``.
    taus : np.ndarray
        Remaining time in years, increasing, shape ``(n_t,)``.
    value : np.ndarray
        Note value in % of the notional, shape ``(n_t, n_s)``.
    std_error : np.ndarray
        Monte-Carlo standard error of ``value``, in points of %.
    n_paths : int
        Paths per grid point (the same normals everywhere).
    steps_per_year : int
        Simulation grid: 252 under GARCH models or continuous-barrier notes, else 48.
    model : str
        One of ``MODEL_NAMES``.
    elapsed_s : float
        Wall time of the grid.
    """

    spots: np.ndarray
    taus: np.ndarray
    value: np.ndarray
    std_error: np.ndarray
    n_paths: int
    steps_per_year: int
    model: str
    elapsed_s: float = 0.0


@dataclasses.dataclass(frozen=True)
class VolSurface:
    """Implied volatility quotes, rows = maturities, columns = strikes.

    Attributes
    ----------
    strikes_pct : np.ndarray
        Strikes in % of the spot.
    maturities : np.ndarray
        Maturities in years.
    iv_pct : np.ndarray
        Implied volatility in %, shape ``(n_T, n_K)``.
    """

    strikes_pct: np.ndarray
    maturities: np.ndarray
    iv_pct: np.ndarray


# Kernel families that step one trading day (``backend.hedging.backtest.kernel_model``).
_DAILY_FAMILIES: frozenset[str] = frozenset({"heston_nandi", "ngarch_q"})


def _surface_steps_per_year(ts: TermSheet, kernel_name: str) -> int:
    """Daily grid (252/yr) for GARCH models and continuous-barrier notes, else 48/yr."""
    if kernel_name in _DAILY_FAMILIES or (
        ts.kind != "capital_protected" and ts.barrier_monitoring == "continuous"
    ):
        return PRICING_STEPS_PER_YEAR
    return SURFACE_STEPS_PER_YEAR


def surface_spots(ts: TermSheet | None = None) -> np.ndarray:
    """Spot axis of V(S, τ), as fractions of ``S0`` (expanded for CPN caps)."""
    hi = float(SURFACE_SPOT_MAX)
    if ts is not None and ts.kind == "capital_protected" and ts.cap is not None:
        hi = max(hi, float(ts.cap) + 0.15)
    return np.linspace(SURFACE_SPOT_MIN, hi, SURFACE_N_SPOTS)


def surface_tau_steps(
    maturity: float, steps_per_year: int = SURFACE_STEPS_PER_YEAR
) -> np.ndarray:
    """Grid steps ``k`` of the τ nodes (``τ = k / steps_per_year``).

    From one step to the whole maturity, at most ``SURFACE_N_TAUS`` nodes.
    """
    n_full = max(1, round(steps_per_year * maturity))
    nodes = np.round(np.linspace(1, n_full, SURFACE_N_TAUS)).astype(np.int64)
    return np.unique(nodes)


def note_value_surface(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    *,
    n_paths: int = SURFACE_N_PATHS,
    seed: int = SURFACE_SEED,
) -> NoteSurface:
    """V(S, τ) of a valid term sheet under ``model_name`` (module docstring)."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu «\u00a0{model_name}\u00a0» (valeurs admises\u202f: "
            f"{', '.join(MODEL_NAMES)})."
        )
    start = time.perf_counter()
    km = kernel_model(calibrate_models(market, ts.maturity)[model_name])
    name = km[0]
    spy = _surface_steps_per_year(ts, name)
    n_full = max(1, round(spy * ts.maturity))
    dt = ts.maturity / n_full
    full = note_spec_from_product(ts.build_note(), n_full, market.rate)
    spots = surface_spots(ts)
    ks = surface_tau_steps(ts.maturity, spy)
    spot_levels = market.spot * spots

    value = np.empty((ks.size, spots.size))
    se = np.empty_like(value)
    for i, k in enumerate(ks):
        elapsed = n_full - int(k)
        steps = full.obs_steps[full.obs_steps > elapsed] - elapsed
        spec = dataclasses.replace(
            full,
            obs_steps=steps.astype(np.int64),
            obs_df=np.exp(-market.rate * steps * dt),
            first_call_step=max(0, full.first_call_step - elapsed),
        )
        m_i, se_i = price_note_spot_ladder(
            spec,
            km,
            spot_levels,
            market.rate,
            market.dividend_yield,
            float(k * dt),
            int(k),
            n_paths,
            seed,
            z=None,
            fixing=market.spot,
        )
        value[i, :] = m_i
        se[i, :] = se_i
    scale = 100.0 / ts.notional
    elapsed_s = time.perf_counter() - start
    logger.debug(
        "V(S, tau) %s %s: %dx%d on %d paths (%s), %.2f s",
        ts.kind,
        model_name,
        ks.size,
        spots.size,
        n_paths,
        ENGINE,
        elapsed_s,
    )
    return NoteSurface(
        spots=spots,
        taus=ks * dt,
        value=scale * value,
        std_error=scale * se,
        n_paths=n_paths,
        steps_per_year=spy,
        model=model_name,
        elapsed_s=elapsed_s,
    )


@dataclasses.dataclass(frozen=True)
class DesignSurface:
    """Structuring trade-off surface on two contract parameters (common paths).

    - Phoenix: ``fair coupon (%)`` over ``(KI barrier %, autocall trigger %)``
      at fixed target margin and funding spread.
    - Reverse Convertible: ``fair coupon (%)`` over ``(KI barrier %, target margin %)``.
    - Capital Protected: ``estimated value (% of notional)`` over
      ``(participation %, cap %)``.

    ``values`` has shape ``(y_values.size, x_values.size)`` (rows = y, cols = x).
    """

    kind: str
    x_values: np.ndarray
    y_values: np.ndarray
    values: np.ndarray
    x_label: str
    y_label: str
    z_label: str
    x_short: str
    y_short: str
    z_short: str
    current_x: float
    current_y: float | None
    current_z: float | None
    model: str
    funding_spread: float
    target_margin: float
    n_paths: int
    elapsed_s: float = 0.0


def implied_vol_surface(market: SyntheticMarket) -> VolSurface:
    """The market's implied volatility quotes, in % (no interpolation)."""
    return VolSurface(
        strikes_pct=100.0 * np.asarray(market.strikes) / market.spot,
        maturities=np.asarray(market.maturities, dtype=np.float64).copy(),
        iv_pct=100.0 * np.asarray(market.ivs),
    )


def _axis_including(base: np.ndarray, val: float, lo: float, hi: float) -> np.ndarray:
    """Expand a percentage grid cleanly if the active contract sits outside it."""
    v = float(np.clip(val, lo, hi))
    if base[0] <= v <= base[-1]:
        return base
    step = float(base[1] - base[0])
    start = min(float(base[0]), math.floor(v / step) * step)
    stop = max(float(base[-1]), math.ceil(v / step) * step)
    start, stop = max(lo, start), min(hi, stop)
    return np.linspace(start, stop, base.size)


def _phoenix_fair_coupon(
    levels: np.ndarray,
    obs_steps: np.ndarray,
    obs_df: np.ndarray,
    mat_df: float,
    per_obs_unit: float,
    *,
    ki: float,
    trig: float,
    cb: float,
    memory: bool,
    monitoring: str,
    first_call_step: int,
    target_val: float,
) -> float:
    """Vectorised funded fair annual coupon (%) for one Phoenix (ki, trig)."""
    n_paths, n_obs = levels.shape[0], obs_steps.size
    obs_lv = levels[:, obs_steps]
    callable_obs = obs_steps >= first_call_step
    called_any = (obs_lv >= trig) & callable_obs[None, :]
    has_call = np.any(called_any, axis=1)
    first_call = np.argmax(called_any, axis=1)
    stop_obs = np.where(has_call, first_call, n_obs - 1)

    if monitoring == "maturity":
        min_to_stop = levels[:, -1]
    elif monitoring == "continuous":
        run_min = np.minimum.accumulate(levels[:, 1:], axis=1)
        stop_step = np.where(has_call, obs_steps[stop_obs] - 1, run_min.shape[1] - 1)
        min_to_stop = run_min[np.arange(n_paths), stop_step]
    else:
        run_min_obs = np.minimum.accumulate(obs_lv, axis=1)
        min_to_stop = run_min_obs[np.arange(n_paths), stop_obs]
    ki_hit = min_to_stop <= ki

    s_mat = levels[:, -1]
    mat_cap = np.where(ki_hit & (s_mat < 1.0), 100.0 * s_mat, 100.0) * mat_df
    cap_pv = np.where(has_call, 100.0 * obs_df[stop_obs], mat_cap)

    unit_pv = np.zeros(n_paths, dtype=np.float64)
    unpaid = np.zeros(n_paths, dtype=np.float64)
    for j in range(n_obs):
        alive = j <= stop_obs
        pay = alive & (obs_lv[:, j] >= cb)
        if memory:
            unit_pv += np.where(
                pay, (1.0 + unpaid) * per_obs_unit * 100.0 * obs_df[j], 0.0
            )
            unpaid = np.where(pay, 0.0, np.where(alive, unpaid + 1.0, unpaid))
        else:
            unit_pv += np.where(pay, per_obs_unit * 100.0 * obs_df[j], 0.0)

    leg = float(unit_pv.mean())
    if leg <= 1e-12:
        return float("nan")
    rate_pct = 100.0 * (target_val - float(cap_pv.mean())) / leg
    return rate_pct if rate_pct >= 0.0 else float("nan")


_KI_MODE_IDS: dict[str, int] = {"continuous": 0, "discrete": 1, "maturity": 2}


def design_surface(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    *,
    funding_spread: float = ISSUER_FUNDING_SPREAD_DEFAULT,
    target_margin: float = 0.02,
    n_paths: int = SURFACE_N_PATHS,
    seed: int = SURFACE_SEED,
) -> DesignSurface:
    """3D structuring trade-off surface (Rayon-parallel Rust kernel, NumPy fallback)."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu «\u00a0{model_name}\u00a0» (valeurs admises\u202f: "
            f"{', '.join(MODEL_NAMES)})."
        )
    start = time.perf_counter()
    km = kernel_model(calibrate_models(market, ts.maturity)[model_name])
    name = km[0]
    spy = _surface_steps_per_year(ts, name)
    n_steps = max(1, round(spy * ts.maturity))
    spec = note_spec_from_product(ts.build_note(), n_steps, market.rate)
    time_grid = np.linspace(0.0, ts.maturity, n_steps + 1)
    funded_rate = market.rate + funding_spread
    obs_df = np.exp(-funded_rate * time_grid[spec.obs_steps])
    mat_df = math.exp(-funded_rate * ts.maturity)
    per_obs_unit = float(
        OBSERVATION_PERIODS[effective_frequency(ts.maturity, ts.observation_frequency)]
    )
    monitoring = ts.barrier_monitoring
    ki_mode = _KI_MODE_IDS[monitoring]

    def _rust_grid(xs: np.ndarray, ys: np.ndarray) -> np.ndarray | None:
        return design_surface_grid(
            spec.kind_id,
            spec.obs_steps,
            obs_df,
            mat_df,
            per_obs_unit,
            km,
            market.rate,
            market.dividend_yield,
            ts.maturity,
            n_steps,
            n_paths,
            seed,
            xs,
            ys,
            ts.coupon_barrier,
            ts.memory_coupon,
            ki_mode,
            spec.first_call_step,
            spec.decrement_mode,
            spec.decrement_rate,
            target_margin,
            ts.protection_level,
        )

    def _rust_point(
        grid_arr: np.ndarray,
        xs_arr: np.ndarray,
        ys_arr: np.ndarray,
        cx: float,
        cy: float,
    ) -> float:
        """Reuse ``grid[iy, ix]`` when ``(cx, cy)`` is already on the grid to avoid a 2nd MC run."""
        ix_hits = np.flatnonzero(np.abs(xs_arr - cx) <= 1e-12)
        iy_hits = np.flatnonzero(np.abs(ys_arr - cy) <= 1e-12)
        if ix_hits.size > 0 and iy_hits.size > 0:
            return float(grid_arr[int(iy_hits[0]), int(ix_hits[0])])
        cur_grid = _rust_grid(np.array([cx]), np.array([cy]))
        return float(cur_grid[0, 0]) if cur_grid is not None else float("nan")

    if ts.kind == "phoenix":
        xs = _axis_including(
            np.arange(50.0, 90.0, 5.0), 100.0 * ts.ki_barrier, 35.0, 100.0
        )
        ys = _axis_including(
            np.arange(85.0, 120.0, 5.0), 100.0 * ts.autocall_trigger, 75.0, 130.0
        )
        grid = _rust_grid(xs, ys)
        if grid is not None:
            cur_z = _rust_point(
                grid, xs, ys, 100.0 * ts.ki_barrier, 100.0 * ts.autocall_trigger
            )
        else:
            _, spots = spot_paths(
                spec,
                km,
                market.spot,
                market.rate,
                market.dividend_yield,
                ts.maturity,
                n_steps,
                n_paths,
                seed,
            )
            levels = spots / market.spot
            target_val = 100.0 * (1.0 - target_margin)
            grid = np.full((ys.size, xs.size), np.nan, dtype=np.float64)
            cb = ts.coupon_barrier
            for iy, trig_pct in enumerate(ys):
                trig = float(trig_pct) / 100.0
                if trig < cb - 1e-9:
                    continue
                for ix, ki_pct in enumerate(xs):
                    ki = float(ki_pct) / 100.0
                    if ki > cb + 1e-9 or ki > trig + 1e-9:
                        continue
                    grid[iy, ix] = _phoenix_fair_coupon(
                        levels,
                        spec.obs_steps,
                        obs_df,
                        mat_df,
                        per_obs_unit,
                        ki=ki,
                        trig=trig,
                        cb=cb,
                        memory=ts.memory_coupon,
                        monitoring=monitoring,
                        first_call_step=spec.first_call_step,
                        target_val=target_val,
                    )
            cur_z = _phoenix_fair_coupon(
                levels,
                spec.obs_steps,
                obs_df,
                mat_df,
                per_obs_unit,
                ki=ts.ki_barrier,
                trig=ts.autocall_trigger,
                cb=ts.coupon_barrier,
                memory=ts.memory_coupon,
                monitoring=monitoring,
                first_call_step=spec.first_call_step,
                target_val=target_val,
            )
        return DesignSurface(
            kind=ts.kind,
            x_values=xs,
            y_values=ys,
            values=grid,
            x_label="Barrière KI (% du fixing)",
            y_label="Seuil de rappel (% du fixing)",
            z_label="Coupon équitable (%)",
            x_short="Barrière KI (%)",
            y_short="Rappel (%)",
            z_short="Coupon (%)",
            current_x=100.0 * ts.ki_barrier,
            current_y=100.0 * ts.autocall_trigger,
            current_z=cur_z if math.isfinite(cur_z) else None,
            model=model_name,
            funding_spread=funding_spread,
            target_margin=target_margin,
            n_paths=n_paths,
            elapsed_s=time.perf_counter() - start,
        )

    if ts.kind == "reverse_convertible":
        xs = _axis_including(
            np.arange(50.0, 95.0, 5.0), 100.0 * ts.ki_barrier, 35.0, 100.0
        )
        ys = _axis_including(np.arange(0.0, 7.0, 1.0), 100.0 * target_margin, 0.0, 10.0)
        grid = _rust_grid(xs, ys)
        if grid is not None:
            cur_z = _rust_point(
                grid, xs, ys, 100.0 * ts.ki_barrier, 100.0 * target_margin
            )
        else:
            _, spots = spot_paths(
                spec,
                km,
                market.spot,
                market.rate,
                market.dividend_yield,
                ts.maturity,
                n_steps,
                n_paths,
                seed,
            )
            levels = spots / market.spot
            s_mat = levels[:, -1]
            if monitoring == "maturity":
                min_path = s_mat
            elif monitoring == "continuous":
                min_path = np.min(levels[:, 1:], axis=1)
            else:
                min_path = np.min(levels[:, spec.obs_steps], axis=1)
            leg = float(np.sum(per_obs_unit * 100.0 * obs_df))
            grid = np.full((ys.size, xs.size), np.nan, dtype=np.float64)
            cap_by_ki = np.empty(xs.size, dtype=np.float64)
            for ix, ki_pct in enumerate(xs):
                ki = float(ki_pct) / 100.0
                ki_hit = min_path <= ki
                cap_by_ki[ix] = float(
                    np.mean(np.where(ki_hit & (s_mat < 1.0), 100.0 * s_mat, 100.0))
                    * mat_df
                )
            for iy, m_pct in enumerate(ys):
                target_val = 100.0 - float(m_pct)
                rate = 100.0 * (target_val - cap_by_ki) / leg
                grid[iy, :] = np.where(rate >= 0.0, rate, np.nan)
            cur_ki_hit = min_path <= ts.ki_barrier
            cur_cap = float(
                np.mean(np.where(cur_ki_hit & (s_mat < 1.0), 100.0 * s_mat, 100.0))
                * mat_df
            )
            cur_z = 100.0 * (100.0 * (1.0 - target_margin) - cur_cap) / leg
        return DesignSurface(
            kind=ts.kind,
            x_values=xs,
            y_values=ys,
            values=grid,
            x_label="Barrière KI (% du fixing)",
            y_label="Marge visée (% du nominal)",
            z_label="Coupon équitable (%)",
            x_short="Barrière KI (%)",
            y_short="Marge (%)",
            z_short="Coupon (%)",
            current_x=100.0 * ts.ki_barrier,
            current_y=100.0 * target_margin,
            current_z=cur_z if math.isfinite(cur_z) and cur_z >= 0.0 else None,
            model=model_name,
            funding_spread=funding_spread,
            target_margin=target_margin,
            n_paths=n_paths,
            elapsed_s=time.perf_counter() - start,
        )

    # Capital protected note: estimated value (% of notional) over (participation %, cap %).
    cur_part = 100.0 * ts.participation_rate
    cur_cap = 100.0 * ts.cap if ts.cap is not None else None
    xs = _axis_including(np.arange(40.0, 170.0, 20.0), cur_part, 20.0, 250.0)
    ys = _axis_including(
        np.arange(115.0, 185.0, 10.0),
        cur_cap if cur_cap is not None else 140.0,
        105.0,
        250.0,
    )
    grid = _rust_grid(xs, ys)
    if grid is not None:
        if cur_cap is not None:
            cur_z_val = _rust_point(grid, xs, ys, cur_part, cur_cap)
            cur_z = cur_z_val if math.isfinite(cur_z_val) else None
        else:
            cur_z = None
    else:
        _, spots = spot_paths(
            spec,
            km,
            market.spot,
            market.rate,
            market.dividend_yield,
            ts.maturity,
            n_steps,
            n_paths,
            seed,
        )
        levels = spots / market.spot
        upside = np.maximum(levels[:, -1] - 1.0, 0.0)
        prot_pv = 100.0 * ts.protection_level * mat_df
        grid = np.empty((ys.size, xs.size), dtype=np.float64)
        for iy, cap_pct in enumerate(ys):
            capped_mean = float(
                np.mean(np.minimum(upside, float(cap_pct) / 100.0 - 1.0))
            )
            grid[iy, :] = prot_pv + xs * capped_mean * mat_df
        cur_z = None
        if cur_cap is not None:
            cur_mean = float(np.mean(np.minimum(upside, ts.cap - 1.0)))
            cur_z = prot_pv + cur_part * cur_mean * mat_df
    return DesignSurface(
        kind=ts.kind,
        x_values=xs,
        y_values=ys,
        values=grid,
        x_label="Participation (%)",
        y_label="Plafond (% du fixing)",
        z_label="Valeur estimée (% du nominal)",
        x_short="Participation (%)",
        y_short="Plafond (%)",
        z_short="Valeur (%)",
        current_x=cur_part,
        current_y=cur_cap,
        current_z=cur_z,
        model=model_name,
        funding_spread=funding_spread,
        target_margin=target_margin,
        n_paths=n_paths,
        elapsed_s=time.perf_counter() - start,
    )
