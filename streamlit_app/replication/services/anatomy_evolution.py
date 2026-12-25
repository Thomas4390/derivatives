"""
Dynamic anatomy evolution service for the « Structurer » tab
============================================================

Pure service (no Streamlit): computes the time- and spot-dependent disaggregated
building blocks of a structured note from inception (``t = 0``) to exact
maturity settlement (``t = T``), conditioned on a non-anticipative mid-life
state scenario adapted to the note kind, barrier monitoring, memory coupon and
cap clauses.

Outputs feed all three views of Chart 1 (« Anatomie et valeur de la note »)
from a single cached tensor:

- ``Équation en briques``: 3-panel mark-to-market curves across spot ``S``
  evolving from ``t = 0`` to the exact terminal payoff at ``t = T``,
- ``Cascade émetteur``: time-animated disaggregated waterfall at the chosen
  current spot ``S_t``, distinguishing inception issuer margin from mid-life
  distance to par,
- ``Balance financement``: time-animated Sources vs Uses balance at ``S_t``.

Exact identities (in % of notional)
-----------------------------------
At every finite cell ``(ti, si)``:

- ``zero_coupon[ti] + sum(option_legs[k][ti, si]) + coupons[ti, si]
  == replication_cost[ti, si]``,
- ``replication_cost[ti, si] - funding[ti, si] == estimated_value[ti, si]``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

from backend.accel import ENGINE, anatomy_bricks_grid
from backend.accel.note_spec import note_spec_from_product
from backend.hedging import kernel_model
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    ANATOMY_ANIM_MAX_INTERIOR_FRAMES,
    ANATOMY_ANIM_N_PATHS,
    ANATOMY_ANIM_SEED,
    ANATOMY_ANIM_SPOT_MAX_PCT,
    ANATOMY_ANIM_SPOT_MIN_PCT,
    ANATOMY_ANIM_SPOT_STEP_PCT,
    ISSUER_FUNDING_SPREAD_DEFAULT,
    PRICING_STEPS_PER_YEAR,
)
from backend.utils.logging import get_logger
from backend.utils.math.black_scholes import bs_price_batch
from streamlit_app.replication.services.greeks_3d import (
    GreeksScenario,
    animation_elapsed_steps,
    scenario_by_key,
    scenarios_for,
)
from streamlit_app.replication.services.models import calibrated_model
from streamlit_app.replication.services.pricing import (
    MODEL_NAMES,
    IssuerView,
    PriceResult,
)
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "AnatomyEvolution",
    "anatomy_evolution",
    "anatomy_spots_for",
    "anchor_inception",
    "calendar_status_at",
    "default_spot_pct",
    "frame_bricks",
    "initial_frame_index",
    "is_inception_frame",
    "nearest_spot_index",
    "scenario_by_key",
    "scenarios_for",
    "selectable_spots_for_sheet",
]

_ANCHOR_SPOT_BANDWIDTH_PCT: float = 15.0


@dataclasses.dataclass(frozen=True)
class AnatomyEvolution:
    """Time- and spot-resolved disaggregated bricks of a note under one scenario.

    All monetary tensors are expressed in ``% du nominal``.
    Points strictly inconsistent with a continuous intact knock-in barrier
    (``S <= KI``) are stored as ``NaN``.
    """

    term_sheet: TermSheet
    base_term_sheet: TermSheet
    scenario: GreeksScenario
    model: str
    funding_spread: float
    rate: float
    times: np.ndarray
    taus: np.ndarray
    missed_per_time: np.ndarray
    spots_pct: np.ndarray
    selectable_spots_pct: np.ndarray
    option_keys: tuple[str, ...]
    zero_coupon: np.ndarray
    coupons: np.ndarray
    option_legs: dict[str, np.ndarray]
    replication_cost: np.ndarray
    funding: np.ndarray
    estimated_value: np.ndarray
    initial_margin: float
    n_paths: int
    steps_per_year: int
    engine: str
    elapsed_s: float = 0.0
    obs_times: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    first_call_time: float = 0.0


def _option_keys_for(ts: TermSheet) -> tuple[str, ...]:
    if ts.kind == "phoenix":
        return ("Rappel anticipé", "Put KI vendu")
    if ts.kind == "reverse_convertible":
        return ("Put KI vendu",)
    if ts.cap is not None:
        return ("Call acheté", "Call plafond vendu")
    return ("Call acheté",)


def _merge_sorted(values: list[float], tol: float = 1e-4) -> np.ndarray:
    """Deduplicate sorted floats within ``tol``."""
    ordered = sorted(values)
    out: list[float] = []
    for v in ordered:
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return np.array(out, dtype=np.float64)


def selectable_spots_for_sheet(ts: TermSheet) -> np.ndarray:
    """Return clean slider stops across ``[20 %, 180 %]`` (step 5 %) plus thresholds.

    Unfiltered by ``mask_below_ki`` so a sidebar spot slider stays stable when
    switching scenarios.
    """
    lo = float(ANATOMY_ANIM_SPOT_MIN_PCT)
    hi = float(ANATOMY_ANIM_SPOT_MAX_PCT)
    step = float(ANATOMY_ANIM_SPOT_STEP_PCT)
    base = list(np.arange(lo, hi + 1e-9, step, dtype=np.float64))

    thresholds: list[float] = []
    if ts.kind != "capital_protected":
        thresholds.append(round(100.0 * float(ts.ki_barrier), 4))
    if ts.kind == "phoenix":
        thresholds.append(round(100.0 * float(ts.coupon_barrier), 4))
        thresholds.append(round(100.0 * float(ts.autocall_trigger), 4))
    if ts.kind == "capital_protected" and ts.cap is not None:
        thresholds.append(round(100.0 * float(ts.cap), 4))
    thresholds = [v for v in thresholds if lo <= v <= hi]
    return _merge_sorted(base + thresholds)


def anatomy_spots_for(
    ts: TermSheet, scenario: GreeksScenario
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(spots_pct, selectable_spots_pct)`` in ``% of S0``.

    ``spots_pct`` spans ``[20 %, 180 %]`` (step 5 %) plus exact contract
    thresholds and tight discontinuity edge knots so maturity cliffs render
    crisply. ``selectable_spots_pct`` exposes clean slider stops filtered to
    spots consistent with ``scenario``.
    """
    lo = float(ANATOMY_ANIM_SPOT_MIN_PCT)
    hi = float(ANATOMY_ANIM_SPOT_MAX_PCT)
    clean_all = selectable_spots_for_sheet(ts)
    if scenario.mask_below_ki and ts.kind != "capital_protected":
        ki_pct = 100.0 * float(ts.ki_barrier)
        selectable = clean_all[clean_all > ki_pct + 1e-6]
        if selectable.size == 0:
            selectable = np.array([hi], dtype=np.float64)
    else:
        selectable = clean_all

    # Extra edge knots around barrier/coupon discontinuities for sharp t -> T cliffs.
    edges: list[float] = []
    if ts.kind != "capital_protected":
        ki_pct = 100.0 * float(ts.ki_barrier)
        if lo <= ki_pct + 0.5 <= hi:
            edges.append(round(ki_pct + 0.5, 4))
    if ts.kind == "phoenix":
        cb_pct = 100.0 * float(ts.coupon_barrier)
        ac_pct = 100.0 * float(ts.autocall_trigger)
        if lo <= cb_pct - 0.5 <= hi:
            edges.append(round(cb_pct - 0.5, 4))
        if lo <= ac_pct - 0.5 <= hi:
            edges.append(round(ac_pct - 0.5, 4))

    full_candidates = list(clean_all)
    for edge in edges:
        if all(abs(edge - existing) > 0.35 for existing in full_candidates):
            full_candidates.append(edge)
    spots_pct = _merge_sorted(full_candidates)
    return spots_pct, selectable


def default_spot_pct(evo: AnatomyEvolution) -> float:
    """Default current spot ``S_t`` (100 % when valid, else smallest valid >= 100 %)."""
    sel = evo.selectable_spots_pct
    if sel.size == 0:
        return 100.0
    hits = sel[np.abs(sel - 100.0) <= 1e-6]
    if hits.size > 0:
        return float(hits[0])
    above = sel[sel >= 100.0 - 1e-6]
    if above.size > 0:
        return float(above[0])
    return float(sel[-1])


def nearest_spot_index(evo: AnatomyEvolution, spot_pct: float) -> int:
    """Index into ``evo.spots_pct`` closest to ``spot_pct``."""
    return int(np.argmin(np.abs(evo.spots_pct - float(spot_pct))))


def initial_frame_index(evo: AnatomyEvolution) -> int:
    """Opening frame index: peak memory for memory scenarios, first valid
    mid-life frame for ``ki_hit0``, else 0 (``t = 0``)."""
    if evo.scenario.missed_cap > 0 and np.any(evo.missed_per_time > 0):
        # Pick the first frame reaching the scenario's peak memory load before maturity.
        interior = (
            evo.missed_per_time[:-1] if evo.times.size > 1 else evo.missed_per_time
        )
        if np.any(interior > 0):
            return int(np.argmax(interior))
        return int(np.argmax(evo.missed_per_time))
    if evo.scenario.ki_hit0:
        n = int(evo.times.size)
        fallback = 1 if n > 2 else 0
        if evo.term_sheet.barrier_monitoring == "discrete" and evo.obs_times.size > 0:
            t1 = float(evo.obs_times[0])
            for ti in range(1, n - 1):
                if float(evo.times[ti]) >= t1 - 1e-9:
                    return ti
        return fallback
    return 0


def calendar_status_at(evo: AnatomyEvolution, ti: int) -> str:
    """Short French calendar status label (<= 20 chars) for frame ``ti``."""
    n = int(evo.times.size)
    if n == 0:
        return ""
    idx = int(ti) + n if ti < 0 else int(ti)
    if idx <= 0:
        return "comparatif théorique" if evo.scenario.ki_hit0 else "émission"
    if idx >= n - 1:
        return "échéance"
    if (
        evo.term_sheet.kind in ("phoenix", "reverse_convertible")
        and evo.obs_times.size > 0
    ):
        t = float(evo.times[idx])
        if (
            evo.term_sheet.kind == "phoenix"
            and evo.first_call_time > 0.0
            and t < evo.first_call_time - 1e-9
        ):
            return "non-rappelable"
        future = evo.obs_times[evo.obs_times > t + 1e-9]
        if future.size > 0:
            days = max(1, round(float(future[0] - t) * float(evo.steps_per_year)))
            if days <= 7:
                return f"constat dans {days} j"
        if bool(np.any(np.abs(evo.obs_times - t) <= 1e-9)):
            return "après constat"
    return ""


def is_inception_frame(evo: AnatomyEvolution, ti: int, spot_idx: int) -> bool:
    """True iff ``(ti, spot_idx)`` is the exact inception state (t = 0, S = 100 %, base)."""
    return (
        ti == 0
        and abs(float(evo.spots_pct[spot_idx]) - 100.0) <= 1e-6
        and not evo.scenario.ki_hit0
        and evo.scenario.missed_cap == 0
        and not evo.scenario.uncapped_override
    )


def frame_bricks(
    evo: AnatomyEvolution, ti: int, spot_idx: int
) -> tuple[dict[str, float], dict[str, float], float]:
    """Return ``(bricks, option_bricks, funding)`` in % of notional at ``(ti, spot_idx)``."""
    zero = float(evo.zero_coupon[ti])
    cpn = float(evo.coupons[ti, spot_idx])
    opt_bricks = {k: float(evo.option_legs[k][ti, spot_idx]) for k in evo.option_keys}
    opt_total = sum(opt_bricks.values())
    fund = float(evo.funding[ti, spot_idx])
    est = float(evo.estimated_value[ti, spot_idx])
    bricks = {
        "Zéro-coupon": zero,
        "Coupons": cpn,
        "Options": opt_total,
        "Marge émetteur": 100.0 - est,
    }
    return bricks, opt_bricks, fund


def _terminal_frame(
    ts: TermSheet,
    scenario: GreeksScenario,
    spots_pct: np.ndarray,
    coupon_per_obs: float,
    missed_t: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact deterministic settlement frame at ``t = T^-`` (τ = 0), in % of notional.

    Returns ``(zero, pv_rf, cpn_rf, opt1_rf, opt2_rf, pv_fd)``.
    Matches the kernel's exact event order at maturity: coupon, then maturity
    autocall (when ``T >= first_call_time`` and ``S_T >= autocall``), then
    knock-in redemption.
    """
    levels = spots_pct / 100.0
    n_s = levels.size
    zeros = np.zeros(n_s, dtype=np.float64)

    if ts.kind == "capital_protected":
        zc = 100.0 * float(ts.protection_level)
        p = float(ts.participation_rate)
        opt1 = 100.0 * p * np.maximum(levels - 1.0, 0.0)
        opt2 = (
            -100.0 * p * np.maximum(levels - float(ts.cap), 0.0)
            if ts.cap is not None
            else zeros.copy()
        )
        pv = zc + opt1 + opt2
        return zc, pv, zeros.copy(), opt1, opt2, pv.copy()

    zc = 100.0
    cpn_amt = 100.0 * float(coupon_per_obs)
    ki = float(ts.ki_barrier)

    if ts.kind == "reverse_convertible":
        cpn = np.full(n_s, cpn_amt, dtype=np.float64)
        if scenario.ki_hit0:
            hit = np.ones(n_s, dtype=bool)
        elif ts.barrier_monitoring in ("maturity", "discrete"):
            hit = levels <= ki + 1e-12
        else:
            # Continuous intact: S <= KI will be masked NaN; S > KI is intact.
            hit = np.zeros(n_s, dtype=bool)
        red = np.where(hit, 100.0 * np.minimum(levels, 1.0), 100.0)
        opt1 = red - zc
        pv = cpn + red
        return zc, pv, cpn, opt1, zeros.copy(), pv.copy()

    # Phoenix Autocallable
    cb = float(ts.coupon_barrier)
    ac = float(ts.autocall_trigger)
    pay_cpn = levels >= cb - 1e-12
    mult = (1 + missed_t) if ts.memory_coupon else 1
    cpn = np.where(pay_cpn, mult * cpn_amt, 0.0)

    # At t = T, no strictly-early call exists (opt1 = 0), but a maturity
    # autocall still redeems at par (even if autocall_trigger < 1.0 and ki_hit0).
    mat_called = (ts.maturity >= ts.first_call_time - 1e-9) & (levels >= ac - 1e-12)
    if scenario.ki_hit0:
        hit = ~mat_called
    elif ts.barrier_monitoring in ("maturity", "discrete"):
        hit = (~mat_called) & (levels <= ki + 1e-12)
    else:
        hit = np.zeros(n_s, dtype=bool)
    red = np.where(hit, 100.0 * np.minimum(levels, 1.0), 100.0)
    opt1 = zeros.copy()
    opt2 = red - zc
    pv = cpn + red
    return zc, pv, cpn, opt1, opt2, pv.copy()


def _cpn_gbm_closed_form(
    eff_ts: TermSheet,
    spots_pct: np.ndarray,
    taus_int: np.ndarray,
    zc_int: np.ndarray,
    *,
    rate: float,
    q_eff: float,
    sigma: float,
    funding_spread: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Black-Scholes bricks for a GBM Capital Protected Note (in % of notional)."""
    n_int = taus_int.size
    n_spot = spots_pct.size
    part = float(eff_ts.participation_rate)
    spot_grid = spots_pct[None, :]
    tau_grid = taus_int[:, None]

    call_atm = bs_price_batch(
        spot_grid, 100.0, tau_grid, rate, sigma, True, q_eff
    ).reshape(n_int, n_spot)
    opt1 = part * call_atm

    if eff_ts.cap is not None:
        cap_strike = 100.0 * float(eff_ts.cap)
        call_cap = bs_price_batch(
            spot_grid, cap_strike, tau_grid, rate, sigma, True, q_eff
        ).reshape(n_int, n_spot)
        opt2 = -part * call_cap
    else:
        opt2 = np.zeros((n_int, n_spot), dtype=np.float64)

    cpn = np.zeros((n_int, n_spot), dtype=np.float64)
    pv_rf = zc_int[:, None] + opt1 + opt2
    pv_fd = pv_rf * np.exp(-funding_spread * taus_int)[:, None]
    return pv_rf, cpn, opt1, opt2, pv_fd


def anatomy_evolution(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    scenario_key: str | None = None,
    *,
    funding_spread: float = ISSUER_FUNDING_SPREAD_DEFAULT,
    n_paths: int = ANATOMY_ANIM_N_PATHS,
    seed: int = ANATOMY_ANIM_SEED,
    max_interior_frames: int = ANATOMY_ANIM_MAX_INTERIOR_FRAMES,
) -> AnatomyEvolution:
    """Compute time- and spot-resolved disaggregated note bricks for one scenario."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu «\u00a0{model_name}\u00a0» (valeurs admises\u202f: "
            f"{', '.join(MODEL_NAMES)})."
        )
    if not (math.isfinite(funding_spread) and funding_spread >= 0.0):
        raise ValueError(
            f"Spread de financement invalide ({funding_spread})\u202f: il doit être "
            "positif ou nul."
        )

    start = time.perf_counter()
    scenario = scenario_by_key(ts, scenario_key)
    eff_ts = (
        dataclasses.replace(ts, cap=None)
        if (scenario.uncapped_override and ts.kind == "capital_protected")
        else ts
    )
    T = float(eff_ts.maturity)
    model = calibrated_model(model_name, market, T=T)
    km = kernel_model(model)
    spy = PRICING_STEPS_PER_YEAR
    n_steps = max(1, round(spy * T))
    dt = T / n_steps
    spec = note_spec_from_product(eff_ts.build_note(), n_steps, market.rate)

    spots_pct, selectable_spots = anatomy_spots_for(eff_ts, scenario)
    spots_abs = (spots_pct / 100.0) * float(market.spot)

    elapsed_int = animation_elapsed_steps(
        eff_ts,
        spec.obs_steps,
        spec.first_call_step,
        n_steps,
        spy,
        max_frames=max_interior_frames,
    )
    if scenario.missed_cap > 0:
        missed_int = np.array(
            [
                min(scenario.missed_cap, int(np.sum(spec.obs_steps <= e)))
                for e in elapsed_int
            ],
            dtype=np.int64,
        )
        n_before_mat = int(np.sum(spec.obs_steps < n_steps))
        missed_mat = min(scenario.missed_cap, n_before_mat)
    else:
        missed_int = np.zeros(elapsed_int.size, dtype=np.int64)
        missed_mat = 0

    times_int = elapsed_int.astype(np.float64) * dt
    taus_int = T - times_int
    zc_level = (
        float(eff_ts.protection_level) if eff_ts.kind == "capital_protected" else 1.0
    )
    zc_int = 100.0 * zc_level * np.exp(-float(market.rate) * taus_int)

    n_even = max(2, int(n_paths) - int(n_paths) % 2)
    use_cpn_bs = (
        eff_ts.kind == "capital_protected"
        and model_name == "GBM"
        and eff_ts.decrement_mode in ("none", "percent")
    )
    if use_cpn_bs:
        q_eff = (
            float(market.dividend_yield)
            if eff_ts.decrement_mode == "none"
            else float(eff_ts.decrement_rate)
        )
        pv_rf_int, cpn_int, opt1_int, opt2_int, pv_fd_int = _cpn_gbm_closed_form(
            eff_ts,
            spots_pct,
            taus_int,
            zc_int,
            rate=float(market.rate),
            q_eff=q_eff,
            sigma=float(km[1][0]),
            funding_spread=float(funding_spread),
        )
    else:
        raw = anatomy_bricks_grid(
            spec,
            km,
            spots_abs,
            elapsed_int,
            missed_int,
            float(market.rate),
            float(market.dividend_yield),
            float(funding_spread),
            T,
            n_steps,
            n_even,
            int(seed),
            antithetic=True,
            fixing=float(market.spot),
            ki_hit0=scenario.ki_hit0,
        )
        scale = 100.0 / float(eff_ts.notional)
        raw_pct = scale * raw  # (n_int, n_spot, 5)
        pv_rf_int = raw_pct[:, :, 0]
        cpn_int = raw_pct[:, :, 1]
        opt1_int = raw_pct[:, :, 2]
        opt2_int = raw_pct[:, :, 3]
        pv_fd_int = raw_pct[:, :, 4]

    zc_t, pv_t, cpn_t, opt1_t, opt2_t, fd_t = _terminal_frame(
        eff_ts, scenario, spots_pct, spec.coupon_per_obs, missed_mat
    )

    times = np.append(times_int, T)
    taus = np.append(taus_int, 0.0)
    missed = np.append(missed_int, missed_mat)
    zero_coupon = np.append(zc_int, zc_t)

    pv_rf = np.vstack([pv_rf_int, pv_t[None, :]])
    coupons = np.vstack([cpn_int, cpn_t[None, :]])
    opt1 = np.vstack([opt1_int, opt1_t[None, :]])
    opt2 = np.vstack([opt2_int, opt2_t[None, :]])
    pv_fd = np.vstack([pv_fd_int, fd_t[None, :]])
    funding = pv_rf - pv_fd

    opt_keys = _option_keys_for(eff_ts)
    if len(opt_keys) == 2:
        option_legs = {opt_keys[0]: opt1, opt_keys[1]: opt2}
    else:
        option_legs = {opt_keys[0]: opt1}

    # Mask spots strictly inconsistent with a continuous intact KI barrier (S <= KI).
    if scenario.mask_below_ki and eff_ts.kind != "capital_protected":
        ki_pct = 100.0 * float(eff_ts.ki_barrier)
        invalid = spots_pct <= ki_pct + 1e-9
        if np.any(invalid):
            pv_rf[:, invalid] = np.nan
            coupons[:, invalid] = np.nan
            funding[:, invalid] = np.nan
            pv_fd[:, invalid] = np.nan
            for arr in option_legs.values():
                arr[:, invalid] = np.nan

    # Estimate initial margin at (t = 0, S = 100 %) when finite.
    i100 = int(np.argmin(np.abs(spots_pct - 100.0)))
    init_est = (
        float(pv_fd[0, i100])
        if np.isfinite(pv_fd[0, i100])
        else float(np.nanmean(pv_fd[0]))
    )
    initial_margin = 100.0 - init_est

    obs_times = spec.obs_steps.astype(np.float64) * dt
    if eff_ts.kind == "phoenix" and spec.first_call_step > 0:
        first_call_time = float(min(spec.first_call_step, n_steps)) * dt
    else:
        first_call_time = 0.0
    engine = "closed_form" if use_cpn_bs else ENGINE
    elapsed_s = time.perf_counter() - start
    logger.debug(
        "anatomy_evolution %s/%s (%s): %dx%d on %d paths (%s) in %.3f s",
        eff_ts.kind,
        scenario.key,
        model_name,
        times.size,
        spots_pct.size,
        n_even,
        engine,
        elapsed_s,
    )
    return AnatomyEvolution(
        term_sheet=eff_ts,
        base_term_sheet=ts,
        scenario=scenario,
        model=model_name,
        funding_spread=float(funding_spread),
        rate=float(market.rate),
        times=times,
        taus=taus,
        missed_per_time=missed,
        spots_pct=spots_pct,
        selectable_spots_pct=selectable_spots,
        option_keys=opt_keys,
        zero_coupon=zero_coupon,
        coupons=coupons,
        option_legs=option_legs,
        replication_cost=pv_rf,
        funding=funding,
        estimated_value=pv_fd,
        initial_margin=initial_margin,
        n_paths=n_even,
        steps_per_year=spy,
        engine=engine,
        elapsed_s=elapsed_s,
        obs_times=obs_times,
        first_call_time=first_call_time,
    )


_NONPOS_OPTION_KEYS: frozenset[str] = frozenset({"Put KI vendu", "Call plafond vendu"})
_NONNEG_OPTION_KEYS: frozenset[str] = frozenset({"Call acheté"})


def _clamp_option_leg(key: str, values: np.ndarray, *, rate: float) -> np.ndarray:
    """Preserve the no-arbitrage sign of option brick ``key`` after anchoring."""
    if key in _NONPOS_OPTION_KEYS:
        return np.minimum(values, 0.0)
    if key in _NONNEG_OPTION_KEYS:
        return np.maximum(values, 0.0)
    if key == "Rappel anticipé":
        return np.maximum(values, 0.0) if rate >= 0.0 else np.minimum(values, 0.0)
    return values


def anchor_inception(
    evo: AnatomyEvolution,
    result: PriceResult,
    view: IssuerView,
) -> AnatomyEvolution:
    """Smoothly anchor ``t = 0`` around ``S = 100 %`` to headline ``result`` & ``view``.

    Applies a Gaussian-weighted additive shift
    ``w(S) = exp(-0.5 * ((S - 100) / 15)**2)`` across finite spots at ``ti = 0``
    so ``(t = 0, S = 100 %)`` matches the headline KPI strip identically without
    creating a slope kink, while preserving no-arbitrage leg signs and exact
    accounting identities across every finite cell. Exact closed-form
    Black-Scholes evolutions (``engine == "closed_form"``) are left untouched
    so Monte-Carlo noise never corrupts analytical curves. Memory scenarios
    with zero missed coupons at ``t = 0`` are anchored identically to the base
    scenario at ``ti = 0`` while leaving ``ti >= 1`` untouched.
    """
    if evo.engine == "closed_form":
        return evo

    scale = 100.0 / float(evo.base_term_sheet.notional)
    init_margin = scale * float(view.issuer_margin)
    if (
        evo.scenario.ki_hit0
        or evo.scenario.uncapped_override
        or (evo.times.size > 0 and int(evo.missed_per_time[0]) > 0)
    ):
        return dataclasses.replace(evo, initial_margin=init_margin)

    i100 = nearest_spot_index(evo, 100.0)
    if abs(float(evo.spots_pct[i100]) - 100.0) > 1e-6 or not np.isfinite(
        evo.estimated_value[0, i100]
    ):
        return dataclasses.replace(evo, initial_margin=init_margin)

    zc = evo.zero_coupon.copy()
    cpn = evo.coupons.copy()
    legs = {k: arr.copy() for k, arr in evo.option_legs.items()}
    cost = evo.replication_cost.copy()
    fund = evo.funding.copy()
    est = evo.estimated_value.copy()

    finite = np.isfinite(est[0])
    w = np.exp(-0.5 * ((evo.spots_pct - 100.0) / _ANCHOR_SPOT_BANDWIDTH_PCT) ** 2)
    w[i100] = 1.0
    w_fin = w[finite]

    zc[0] = scale * float(result.bricks["Zéro-coupon"])

    target_cpn = scale * float(result.bricks["Coupons"])
    delta_cpn = target_cpn - float(cpn[0, i100])
    cpn[0, finite] = np.maximum(cpn[0, finite] + delta_cpn * w_fin, 0.0)

    if result.option_bricks and all(k in result.option_bricks for k in evo.option_keys):
        for k in evo.option_keys:
            target_leg = scale * float(result.option_bricks[k])
            delta_leg = target_leg - float(legs[k][0, i100])
            legs[k][0, finite] = _clamp_option_leg(
                k, legs[k][0, finite] + delta_leg * w_fin, rate=evo.rate
            )
    elif len(evo.option_keys) == 1:
        k0 = evo.option_keys[0]
        target_leg = scale * float(result.bricks["Options"])
        delta_leg = target_leg - float(legs[k0][0, i100])
        legs[k0][0, finite] = _clamp_option_leg(
            k0, legs[k0][0, finite] + delta_leg * w_fin, rate=evo.rate
        )

    target_fund = scale * float(view.funding_benefit)
    delta_fund = target_fund - float(fund[0, i100])
    shifted_fund = fund[0, finite] + delta_fund * w_fin
    fund[0, finite] = (
        np.maximum(shifted_fund, 0.0) if evo.funding_spread >= 0.0 else shifted_fund
    )

    opt_sum_0 = np.zeros(int(np.count_nonzero(finite)), dtype=np.float64)
    for k in evo.option_keys:
        opt_sum_0 += legs[k][0, finite]
    cost[0, finite] = zc[0] + cpn[0, finite] + opt_sum_0
    est[0, finite] = cost[0, finite] - fund[0, finite]

    return dataclasses.replace(
        evo,
        zero_coupon=zc,
        coupons=cpn,
        option_legs=legs,
        replication_cost=cost,
        funding=fund,
        estimated_value=est,
        initial_margin=init_margin,
    )
