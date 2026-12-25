"""
Structured-Product Greeks Grids
===============================

Bump-and-reprice Greeks of a structured product over a ladder of spots, with
one Monte-Carlo simulation per bump instead of one per (spot, bump) cell.

Why it is exact
---------------
Every simulator used by the apps is homogeneous in the spot: a path started
at ``s`` is ``s`` times the path started at 1 (GBM from ``z`` computes
``s0 * exp(cumsum)``, GBM and Heston chains multiply ``s`` by a level-free
factor). So the engine simulates each bump scenario (base, vol up/down, rate
up/down, theta) once at unit spot and rescales it to every spot.

- From an explicit ``z`` (``StructuredProductMCEngine.greeks``) the rescaled
  paths are bit-identical to the per-cell ones, so the Greeks match exactly.
- From a reseeded simulator (options_greeks adapter) the unit-spot chain
  differs from the spot-started chain by rounding only (about 1e-13).

Compact paths
-------------
The payoffs of the app products read only the observation columns, the
terminal value, the start value and "does any step cross a level" tests. A
path row is therefore reduced to ``[start, min, max, obs..., terminal]``. Any
crossing test on the full row gives the same answer on this row (``min`` and
``max`` carry it), so the product's own ``evaluate_paths`` runs unchanged on
it. ``COMPACT_SAFE`` lists the classes checked this way. Other products keep
full paths.

The reduction runs on the Rust kernel ``structured_compact_paths`` when the
wheel is installed, else on its Numba twin.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
from functools import lru_cache

import numba as nb
import numpy as np
from numba import prange

from backend.core.market import MarketEnvironment
from backend.core.result_types import PricingCapability
from backend.core.structured_product import ObservationSchedule, StructuredProduct
from backend.engines.structured.engine import (
    StructuredProductMCEngine,
    shift_schedule_for_theta,
)
from backend.instruments.structured.products import (
    Autocallable,
    CapitalProtectedNote,
    PhoenixAutocallable,
    ReverseConvertible,
    SharkNote,
    SnowballAutocallable,
    TwinWin,
)
from backend.models.gbm import GBMModel
from backend.models.vol_bump import create_vol_bumped_pair
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.simulation.models.gbm import _draw_innovations
from backend.utils.constants.monte_carlo import (
    DEFAULT_RATE_BUMP,
    DEFAULT_SPOT_BUMP,
    DEFAULT_VOL_BUMP,
)
from backend.utils.constants.time import CALENDAR_DAYS_PER_YEAR
from backend.utils.logging import get_logger

logger = get_logger(__name__)

# Products whose payoff reads only start, observations, terminal and
# any-step crossing tests (checked kernel by kernel, pinned by parity tests).
COMPACT_SAFE: tuple[type, ...] = (
    Autocallable,
    PhoenixAutocallable,
    SnowballAutocallable,
    ReverseConvertible,
    TwinWin,
    CapitalProtectedNote,
    SharkNote,
)

_N_HEAD = 3  # start, min, max
# Rows of one stacked ladder evaluation (spots x paths): bounds the scratch memory.
_MAX_STACKED_ROWS = 1_000_000


# =============================================================================
# Compact path summary
# =============================================================================


@nb.njit(parallel=True, cache=True)
def _compact_paths_numba(paths: np.ndarray, obs_indices: np.ndarray) -> np.ndarray:
    """Rows ``[start, min, max, paths[obs]..., terminal]`` in one pass per path."""
    n_paths, n_cols = paths.shape
    n_obs = obs_indices.shape[0]
    out = np.empty((n_paths, _N_HEAD + n_obs + 1), dtype=np.float64)
    for i in prange(n_paths):
        lo = paths[i, 0]
        hi = paths[i, 0]
        for j in range(1, n_cols):
            v = paths[i, j]
            lo = min(lo, v)
            hi = max(hi, v)
        out[i, 0] = paths[i, 0]
        out[i, 1] = lo
        out[i, 2] = hi
        for k in range(n_obs):
            out[i, _N_HEAD + k] = paths[i, obs_indices[k]]
        out[i, _N_HEAD + n_obs] = paths[i, n_cols - 1]
    return out


def compact_paths(
    paths: np.ndarray, obs_indices: np.ndarray, time_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reduce full paths to ``[start, min, max, obs..., terminal]`` per row.

    Returns
    -------
    compact : np.ndarray
        Shape ``(n_paths, 3 + n_obs + 1)``.
    compact_obs : np.ndarray
        Observation columns in ``compact``.
    compact_time_grid : np.ndarray
        Times aligned with the columns of ``compact`` (``time_grid[obs]`` on
        the observation columns, so components that read obs times agree).
    """
    obs = np.ascontiguousarray(obs_indices, dtype=np.int64)
    rs = _rust_kernels()
    if rs is not None:
        compact = rs.structured_compact_paths(_f64(paths), obs)
    else:
        compact = _compact_paths_numba(_f64(paths), obs)
    n_obs = obs.shape[0]
    compact_obs = np.arange(_N_HEAD, _N_HEAD + n_obs, dtype=np.int64)
    t0 = time_grid[0]
    compact_tg = np.concatenate([[t0, t0, t0], time_grid[obs], [time_grid[-1]]])
    return compact, compact_obs, compact_tg


# =============================================================================
# GBM: shared draw, compact rows straight from the noise
# =============================================================================


@lru_cache(maxsize=2)
def _cached_draw(seed: int, n_paths: int, n_steps: int, antithetic: bool) -> np.ndarray:
    """The draw ``GBMSimulator.simulate_paths(seed=seed)`` makes, made once.

    Base, vol and rate scenarios (and every IV of a DTE) share it.
    """
    z = _draw_innovations(np.random.default_rng(seed), n_paths, n_steps, antithetic)
    z.flags.writeable = False
    return z


@nb.njit(parallel=True, cache=True, fastmath=True)
def _gbm_compact_numba(
    s0: float,
    mu: float,
    sigma: float,
    t: float,
    n_out: int,
    n_steps: int,
    z: np.ndarray,
    obs_indices: np.ndarray,
) -> np.ndarray:
    """Compact rows of the GBM kernel's paths (same recursion, mirrored rows)."""
    dt = t / n_steps
    drift = (mu - 0.5 * sigma * sigma) * dt
    diffusion = sigma * np.sqrt(dt)
    n_base = z.shape[0]
    n_obs = obs_indices.shape[0]
    out = np.empty((n_out, _N_HEAD + n_obs + 1), dtype=np.float64)
    for i in prange(n_out):
        if i >= n_base:
            mirror = True
            row = np.int64(i) - n_base
        else:
            mirror = False
            row = np.int64(i)
        path = np.empty(n_steps + 1, dtype=np.float64)
        path[0] = s0
        for j in range(n_steps):
            zz = z[row, j]
            if mirror:
                zz = -zz
            path[j + 1] = path[j] * np.exp(drift + diffusion * zz)
        lo = path[0]
        hi = path[0]
        for j in range(1, n_steps + 1):
            lo = min(lo, path[j])
            hi = max(hi, path[j])
        out[i, 0] = path[0]
        out[i, 1] = lo
        out[i, 2] = hi
        for k in range(n_obs):
            out[i, _N_HEAD + k] = path[obs_indices[k]]
        out[i, _N_HEAD + n_obs] = path[n_steps]
    return out


def gbm_unit_compact(
    sigma: float,
    mu: float,
    t: float,
    n_paths: int,
    n_steps: int,
    seed: int,
    antithetic: bool,
    obs_indices: np.ndarray,
) -> np.ndarray:
    """
    Compact rows of ``GBMSimulator(sigma, antithetic).simulate_paths(s0=1, mu,
    t, n_paths, n_steps, seed)`` without building the full path matrix.

    The draw is cached per ``(seed, n_paths, n_steps, antithetic)``.
    """
    if antithetic and n_paths % 2 != 0:
        n_paths = max(n_paths - 1, 2)  # the simulator's even-paths rule
    z = _cached_draw(int(seed), int(n_paths), int(n_steps), bool(antithetic))
    obs = np.ascontiguousarray(obs_indices, dtype=np.int64)
    rs = _rust_kernels()
    kernel = rs.structured_gbm_compact if rs is not None else _gbm_compact_numba
    return kernel(
        1.0, float(mu), float(sigma), float(t), int(n_paths), int(n_steps), z, obs
    )


# =============================================================================
# Unit-spot scenario
# =============================================================================


@dataclass(frozen=True)
class UnitPaths:
    """One bump scenario simulated at unit spot, ready to rescale to any spot."""

    paths: np.ndarray
    obs_indices: np.ndarray
    time_grid: np.ndarray
    discount_factors: np.ndarray
    obs_dt: np.ndarray
    df_terminal: float


def build_unit_paths(
    engine: StructuredProductMCEngine,
    product: StructuredProduct,
    model: object,
    market: MarketEnvironment,
    z_matrix: np.ndarray | None = None,
    schedule_override: ObservationSchedule | None = None,
    obs_dt_override: np.ndarray | None = None,
    n_steps_override: int | None = None,
) -> UnitPaths:
    """Simulate ``product`` under ``market`` at spot 1 (same draws as the engine).

    A seeded GBM without ``z_matrix`` takes the fused route: shared draw,
    compact rows built in-kernel. Everything else runs the engine's simulator.
    """
    fused = (
        z_matrix is None
        and type(model) is GBMModel
        and engine.seed is not None
        and isinstance(product, COMPACT_SAFE)
        and (_rust_kernels() is None or getattr(engine, "rng", "numpy") == "numpy")
    )
    if fused:
        n_steps = (
            max(1, int(n_steps_override))
            if n_steps_override is not None
            else max(1, int(product.maturity * engine.n_steps_per_year))
        )
        time_grid = np.linspace(0, product.maturity, n_steps + 1)
    else:
        sim = engine._simulate(
            product,
            model,
            market.with_spot(1.0),
            z_matrix=z_matrix,
            n_steps_override=n_steps_override,
        )
        paths, time_grid = sim.price_paths, sim.time_grid
    schedule = (
        schedule_override
        if schedule_override is not None
        else product.observation_schedule
    )
    obs = engine._map_obs_to_grid(schedule, time_grid)
    obs_times = time_grid[obs]
    dfs = engine._get_discount_factors(market, obs_times)
    if obs_dt_override is not None:
        obs_dt = np.asarray(obs_dt_override, dtype=np.float64)
    else:
        obs_dt = obs_times - np.concatenate([[0.0], obs_times[:-1]])
    df_t = engine._get_discount_factor(market, product.maturity)
    if fused:
        mu = market.rate - market.dividend_yield
        paths = gbm_unit_compact(
            model.sigma,
            mu,
            product.maturity,
            engine.n_paths,
            n_steps,
            engine.seed,
            engine.antithetic,
            obs,
        )
        n_obs = len(obs)
        t0 = time_grid[0]
        time_grid = np.concatenate([[t0, t0, t0], time_grid[obs], [time_grid[-1]]])
        obs = np.arange(_N_HEAD, _N_HEAD + n_obs, dtype=np.int64)
    elif isinstance(product, COMPACT_SAFE):
        paths, obs, time_grid = compact_paths(paths, obs, time_grid)
    return UnitPaths(paths, obs, time_grid, dfs, obs_dt, df_t)


def price_on_unit_paths(
    engine: StructuredProductMCEngine,
    product: StructuredProduct,
    unit: UnitPaths,
    spot: float,
    s0_reference: float,
) -> float:
    """Mean PV at ``spot``: the engine's ``price_structured(...).price``."""
    res = _evaluate(engine, product, unit, spot * unit.paths, s0_reference)
    return _mean_pv(product, unit, res, 0, unit.paths.shape[0])


def _evaluate(
    engine, product, unit: UnitPaths, paths: np.ndarray, s0_reference: float
) -> dict:
    args = (
        paths,
        unit.obs_indices,
        unit.discount_factors,
        unit.obs_dt,
        unit.df_terminal,
    )
    res = product.evaluate_paths(*args, s0_reference=s0_reference)
    if res is None:
        res = engine._price_generic(
            product,
            paths,
            unit.time_grid,
            unit.obs_indices,
            unit.discount_factors,
            unit.obs_dt,
            unit.df_terminal,
            s0_reference=s0_reference,
        )
    return res


@nb.njit(cache=True, fastmath=True)
def _block_means(pv: np.ndarray, n_blocks: int, n: int) -> np.ndarray:
    """Mean of each length-``n`` block of ``pv``: the sum loop of
    ``aggregate_result_stats`` without its percentile pass."""
    out = np.empty(n_blocks)
    inv_n = 1.0 / n
    for b in range(n_blocks):
        acc = 0.0
        for i in range(b * n, (b + 1) * n):
            acc += pv[i]
        out[b] = acc * inv_n
    return out


def _mean_pv(product, unit: UnitPaths, res: dict, lo: int, hi: int) -> float:
    return float(_block_means(np.ascontiguousarray(res["pv"][lo:hi]), 1, hi - lo)[0])


def _price_ladder(engine, product, unit: UnitPaths, spots, s0_refs) -> np.ndarray:
    """Mean PV at every spot. A shared reference stacks the spots into one call.

    Each path's PV depends on its own row only, so a stacked evaluation gives
    the per-spot PVs unchanged (generic products: the price ignores the pooled
    autocall probability).
    """
    spots = np.asarray(spots, dtype=np.float64)
    refs = np.asarray(s0_refs, dtype=np.float64)
    n_paths = unit.paths.shape[0]
    if not np.all(refs == refs[0]) or n_paths == 0:
        return np.array(
            [
                price_on_unit_paths(engine, product, unit, float(s), float(r))
                for s, r in zip(spots, refs)
            ]
        )
    out = np.empty(len(spots))
    chunk = max(1, _MAX_STACKED_ROWS // n_paths)
    for a in range(0, len(spots), chunk):
        block = spots[a : a + chunk]
        stacked = (block[:, None, None] * unit.paths[None, :, :]).reshape(
            -1, unit.paths.shape[1]
        )
        res = _evaluate(engine, product, unit, stacked, float(refs[0]))
        pv = np.ascontiguousarray(res["pv"], dtype=np.float64)
        out[a : a + len(block)] = _block_means(pv, len(block), n_paths)
    return out


# =============================================================================
# engine.greeks over a spot ladder (simulation app)
# =============================================================================


def crn_greeks_grid(
    engine: StructuredProductMCEngine,
    product: StructuredProduct,
    model: object,
    rate: float,
    spots: np.ndarray,
    spot_bump: float = DEFAULT_SPOT_BUMP,
    rate_bump: float = DEFAULT_RATE_BUMP,
    vol_bump: float = DEFAULT_VOL_BUMP,
    dividend_yield: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    ``engine.greeks(product, model, MarketEnvironment(spot=s, rate=rate,
    dividend_yield=dividend_yield))`` for every ``s`` in ``spots``, from 6
    unit-spot simulations instead of 8 per spot.

    Uses shared ``z`` CRN draws for GBM (bit-identical to ``engine.greeks``)
    and a deterministic seed on the actual stochastic model simulator for
    non-GBM models (Heston, Bates, Merton, GARCH) so their true dynamics are
    preserved rather than collapsing to GBM.

    Returns
    -------
    dict
        ``price``, ``delta``, ``gamma``, ``vega``, ``theta``, ``rho``, each of
        shape ``(len(spots),)``.
    """
    spots = np.asarray(spots, dtype=np.float64)
    market = MarketEnvironment(spot=1.0, rate=rate, dividend_yield=dividend_yield)
    seed = engine.seed if engine.seed is not None else 42
    supported = getattr(model, "supported_engines", ())
    use_gbm_z = PricingCapability.ANALYTICAL in supported
    z: np.ndarray | None = None
    if use_gbm_z:
        n_steps = max(1, int(product.maturity * engine.n_steps_per_year))
        half = engine.n_paths // 2 if engine.antithetic else engine.n_paths
        z = np.random.default_rng(seed).standard_normal((half, n_steps))

    prev_seed = engine.seed
    if not use_gbm_z and engine.seed is None:
        engine.seed = seed

    try:
        base = build_unit_paths(engine, product, model, market, z)
        h_s = spots * spot_bump
        up_spots = np.array(
            [
                MarketEnvironment(
                    spot=s, rate=rate, dividend_yield=dividend_yield
                ).bump_spot(h).spot
                for s, h in zip(spots, h_s)
            ]
        )
        dn_spots = np.array(
            [
                MarketEnvironment(
                    spot=s, rate=rate, dividend_yield=dividend_yield
                ).bump_spot(-h).spot
                for s, h in zip(spots, h_s)
            ]
        )
        v0 = _price_ladder(engine, product, base, spots, spots)
        v_up = _price_ladder(engine, product, base, up_spots, spots)
        v_dn = _price_ladder(engine, product, base, dn_spots, spots)

        r_up = build_unit_paths(engine, product, model, market.bump_rate(rate_bump), z)
        r_dn = build_unit_paths(engine, product, model, market.bump_rate(-rate_bump), z)
        rho = (
            (
                _price_ladder(engine, product, r_up, spots, spots)
                - _price_ladder(engine, product, r_dn, spots, spots)
            )
            / (2 * rate_bump)
            / 100
        )

        vega = np.zeros_like(spots)
        model_up, model_dn = create_vol_bumped_pair(model, vol_bump)
        if model_up is not None and model_dn is not None:
            p_up = _price_ladder(
                engine,
                product,
                build_unit_paths(engine, product, model_up, market, z),
                spots,
                spots,
            )
            p_dn = _price_ladder(
                engine,
                product,
                build_unit_paths(engine, product, model_dn, market, z),
                spots,
                spots,
            )
            vega = (p_up - p_dn) / (2 * vol_bump) / 100
        else:
            logger.warning(
                "Cannot compute vega for model %s: vol bump unsupported", model.name
            )

        theta = _crn_theta(engine, product, model, market, z, spots, v0)
    finally:
        engine.seed = prev_seed

    return {
        "price": v0,
        "delta": (v_up - v_dn) / (2 * h_s),
        "gamma": (v_up - 2 * v0 + v_dn) / (h_s**2),
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def _crn_theta(engine, product, model, market, z, spots, v0) -> np.ndarray:
    """``engine._compute_theta`` for every spot (1 calendar day, shifted obs)."""
    dt = 1.0 / CALENDAR_DAYS_PER_YEAR
    new_mat = product.maturity - dt
    if new_mat < 2 * dt:
        return np.zeros_like(spots)
    shifted = shift_schedule_for_theta(product, dt)
    if shifted is None:
        return np.zeros_like(spots)
    if not (is_dataclass(product) and hasattr(product, "maturity_")):
        return np.zeros_like(spots)
    shifted_schedule, shifted_obs_dt = shifted
    new_product = replace(product, maturity_=new_mat)
    base_steps = (
        z.shape[1]
        if z is not None
        else max(1, int(product.maturity * engine.n_steps_per_year))
    )
    unit = build_unit_paths(
        engine,
        new_product,
        model,
        market,
        z,
        schedule_override=shifted_schedule,
        obs_dt_override=shifted_obs_dt,
        n_steps_override=base_steps,
    )
    return _price_ladder(engine, new_product, unit, spots, spots) - v0


# =============================================================================
# options_greeks spot ladder (reseeded model simulator)
# =============================================================================


def spot_ladder_greeks(
    engine: StructuredProductMCEngine,
    product: StructuredProduct,
    model: object,
    market: MarketEnvironment,
    spots: np.ndarray,
    s0_ref: float,
    model_up: object | None,
    model_down: object | None,
    h_r: float,
    theta_product: StructuredProduct | None,
    spot_bump: float = DEFAULT_SPOT_BUMP,
    vol_bump: float = DEFAULT_VOL_BUMP,
) -> dict[str, np.ndarray]:
    """
    Fair value, price, delta, vega, rho and theta over ``spots`` with a fixed
    reference ``s0_ref``, as the options_greeks per-cell loop computed them,
    from at most 6 unit-spot simulations (each reseeded with ``engine.seed``).

    With ``engine.seed`` set, prices match the per-cell loop to rounding
    (about 1e-13 relative). With ``engine.seed=None`` the per-cell loop drew
    fresh noise for every price, the ladder shares one draw per scenario: the
    two agree statistically and the ladder's Greeks carry less noise.
    """
    spots = np.asarray(spots, dtype=np.float64)
    refs = np.full_like(spots, s0_ref)
    h = spots * spot_bump
    up_spots = np.array(
        [market.with_spot(s).bump_spot(x).spot for s, x in zip(spots, h)]
    )
    dn_spots = np.array(
        [market.with_spot(s).bump_spot(-x).spot for s, x in zip(spots, h)]
    )

    base = build_unit_paths(engine, product, model, market)
    price = _price_ladder(engine, product, base, spots, refs)
    delta = (
        _price_ladder(engine, product, base, up_spots, refs)
        - _price_ladder(engine, product, base, dn_spots, refs)
    ) / (2 * h)

    vega = np.zeros_like(spots)
    if model_up is not None and model_down is not None:
        u = build_unit_paths(engine, product, model_up, market)
        d = build_unit_paths(engine, product, model_down, market)
        vega = (
            (
                _price_ladder(engine, product, u, spots, refs)
                - _price_ladder(engine, product, d, spots, refs)
            )
            / (2 * vol_bump)
            / 100
        )

    ru = build_unit_paths(engine, product, model, market.bump_rate(h_r))
    rd = build_unit_paths(engine, product, model, market.bump_rate(-h_r))
    rho = (
        (
            _price_ladder(engine, product, ru, spots, refs)
            - _price_ladder(engine, product, rd, spots, refs)
        )
        / (2 * h_r)
        / 100
    )

    theta = np.zeros_like(spots)
    if theta_product is not None:
        dt_bump = product.maturity - theta_product.maturity
        if dt_bump > 0.0:
            shifted = shift_schedule_for_theta(product, dt_bump)
            if shifted is not None:
                shifted_schedule, shifted_obs_dt = shifted
                base_steps = max(1, int(product.maturity * engine.n_steps_per_year))
                tu = build_unit_paths(
                    engine,
                    theta_product,
                    model,
                    market,
                    schedule_override=shifted_schedule,
                    obs_dt_override=shifted_obs_dt,
                    n_steps_override=base_steps,
                )
                theta = (
                    _price_ladder(engine, theta_product, tu, spots, refs) - price
                ) / (dt_bump * CALENDAR_DAYS_PER_YEAR)

    return {
        "fair_value": price / product.notional * 100,
        "price": price,
        "delta": delta,
        "vega": vega,
        "rho": rho,
        "theta": theta,
    }


__all__ = [
    "COMPACT_SAFE",
    "UnitPaths",
    "build_unit_paths",
    "compact_paths",
    "crn_greeks_grid",
    "gbm_unit_compact",
    "price_on_unit_paths",
    "spot_ladder_greeks",
]
