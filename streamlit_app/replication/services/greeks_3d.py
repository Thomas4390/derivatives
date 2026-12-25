"""
Animated 3D scenario Greeks service for the « Mesurer » tab
===========================================================

Pure service (no Streamlit): computes animated 3D surfaces
``(Spot % of S0, parallel vol shock Δσ in vol pts) -> Value / Delta / Gamma / Vega``
played over elapsed time ``t`` (from inception toward maturity), conditioned on
a non-anticipative mid-life state scenario adapted to each structured product:

- **Phoenix Autocallable**:
  - continuous / discrete barrier: KI intact vs. KI already hit, plus memory-loaded
    counterparts when ``memory_coupon=True`` (accumulating up to ``missed_cap``
    unpaid coupons as observation dates elapse),
  - European barrier (``barrier_monitoring == "maturity"``): single KI regime
    (barrier only checked at maturity), plus memory-loaded when ``memory_coupon=True``.
- **Reverse Convertible**:
  - continuous / discrete barrier: KI intact (short Down-and-In Put) vs. KI already
    hit (degenerates into a short ATM vanilla Put),
  - European barrier: single regime before maturity.
- **Capital Protected Note** (European, no path-dependent state):
  - active note, plus an optional uncapped (naked Call) comparison when ``cap`` is
    set to isolate the Gamma/Vega sign flip induced by the sold Call at the cap.

Engine
------
Calls the batch kernel ``backend.accel.spot_vol_value_grid`` (Rayon-parallel Rust
with an identical Numba twin), computing the full ``(n_time, n_vol, n_spot)``
discounted value tensor in one CRN pass. Delta, Gamma and Vega are obtained by
central finite differences on that grid with zero extra Monte-Carlo runs.

Units
-----
Stored in the note's sign (investor viewpoint):
- ``values``: % of notional,
- ``delta``: % of notional per 1 % of initial spot (per spot point),
- ``gamma``: % of notional per (1 % of initial spot)²,
- ``vega``: % of notional per vol point (1 % parallel implied-vol shift).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Sequence

import numpy as np

from backend.accel import ENGINE, spot_vol_value_grid
from backend.accel.note_spec import note_spec_from_product
from backend.hedging import kernel_model, vol_shifted
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    GREEKS_3D_DVOL_MAX_PTS,
    GREEKS_3D_DVOL_MIN_PTS,
    GREEKS_3D_DVOL_STEP_PTS,
    GREEKS_3D_MAX_FRAMES,
    GREEKS_3D_N_PATHS,
    GREEKS_3D_SEED,
    GREEKS_3D_SPOT_STEP_PCT,
    GREEKS_3D_STEPS_PER_YEAR,
    PRICING_STEPS_PER_YEAR,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.services.models import calibrated_model
from streamlit_app.replication.services.pricing import MODEL_NAMES
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "Greeks3DSurface",
    "GreeksScenario",
    "animation_elapsed_steps",
    "greeks_3d_surface",
    "scenario_by_key",
    "scenarios_for",
    "spot_axis_for",
    "vol_shock_axis",
]

_DAILY_FAMILIES: frozenset[str] = frozenset({"heston_nandi", "ngarch_q"})


@dataclasses.dataclass(frozen=True)
class GreeksScenario:
    """One non-anticipative mid-life state scenario of a structured note."""

    key: str
    label: str
    short_label: str
    description: str
    ki_hit0: bool = False
    missed_cap: int = 0
    mask_below_ki: bool = False
    uncapped_override: bool = False


@dataclasses.dataclass(frozen=True)
class Greeks3DSurface:
    """Animated 3D Greeks tensor on ``(time, dvol, spot)`` for one scenario.

    Attributes
    ----------
    scenario : GreeksScenario
        Active non-anticipative state scenario.
    times : np.ndarray
        Elapsed time ``t`` in years, strictly increasing, shape ``(n_time,)``.
    taus : np.ndarray
        Remaining time ``T - t`` in years, decreasing, shape ``(n_time,)``.
    missed_per_time : np.ndarray
        Coupons held in memory at each frame, shape ``(n_time,)``.
    dvol_pts : np.ndarray
        Parallel volatility shock in vol points, shape ``(n_vol,)``.
    spots_pct : np.ndarray
        Spot level in % of the initial fixing ``S0``, shape ``(n_spot,)``.
    values, delta, gamma, vega : np.ndarray
        Grids of shape ``(n_time, n_vol, n_spot)`` in display units and in the
        note's sign (investor). Points inconsistent with a continuous intact
        barrier (``S <= KI``) are ``NaN``.
    model : str
        One of ``MODEL_NAMES``.
    n_paths : int
        Antithetic Monte-Carlo paths used for the whole tensor.
    steps_per_year : int
        Simulation grid resolution (252 for daily GARCH, 48 otherwise).
    engine : str
        Active kernel engine (``"rust"`` or ``"numba"``).
    elapsed_s : float
        Wall time of the computation.
    """

    scenario: GreeksScenario
    times: np.ndarray
    taus: np.ndarray
    missed_per_time: np.ndarray
    dvol_pts: np.ndarray
    spots_pct: np.ndarray
    values: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    model: str
    n_paths: int
    steps_per_year: int
    engine: str
    elapsed_s: float = 0.0


def _plural_coupons(k: int) -> str:
    return "1 coupon" if k == 1 else f"{k} coupons"


def scenarios_for(ts: TermSheet) -> tuple[GreeksScenario, ...]:
    """Valid mid-life state scenarios for ``ts``, adapted to every product kind."""
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            return (
                GreeksScenario(
                    key="active",
                    label="Note active (avec plafond)",
                    short_label="Avec plafond",
                    description=(
                        "Produit européen sans barrière activante : les Greeks "
                        "reflètent le call spread entre 100 % et le plafond."
                    ),
                ),
                GreeksScenario(
                    key="uncapped",
                    label="Comparatif sans plafond (Call nu)",
                    short_label="Sans plafond",
                    description=(
                        "Même note sans le plafond : le gamma et le vega restent "
                        "de même signe partout, sans retournement à la hausse."
                    ),
                    uncapped_override=True,
                ),
            )
        return (
            GreeksScenario(
                key="active",
                label="Note active (sans plafond)",
                short_label="Note active",
                description=(
                    "Produit européen sans barrière activante ni plafond : les "
                    "Greeks sont ceux d’un call à la monnaie porté par la participation."
                ),
            ),
        )

    note = ts.build_note()
    n_obs = len(note.observation_schedule.times)
    is_continuous = ts.barrier_monitoring == "continuous"
    is_european = ts.barrier_monitoring == "maturity"

    if ts.kind == "reverse_convertible":
        if is_european:
            return (
                GreeksScenario(
                    key="european",
                    label="Barrière européenne (à l’échéance)",
                    short_label="Barrière européenne",
                    description=(
                        "Barrière observée uniquement à maturité : aucun état "
                        "«\u00a0déjà touchée\u00a0» n’existe avant l’échéance."
                    ),
                ),
            )
        return (
            GreeksScenario(
                key="ki_intact",
                label="Barrière KI intacte",
                short_label="KI intacte",
                description=(
                    "Put activant (down-and-in) encore intact : la falaise, "
                    "le pic de gamma et l’inversion de vega se concentrent sur la barrière."
                ),
                ki_hit0=False,
                mask_below_ki=is_continuous,
            ),
            GreeksScenario(
                key="ki_hit",
                label="Barrière KI déjà touchée",
                short_label="KI touchée",
                description=(
                    "Barrière déjà franchie : la note dégénère en put vanille "
                    "à la monnaie (100 %), la falaise sur la barrière disparaît."
                ),
                ki_hit0=True,
                mask_below_ki=False,
            ),
        )

    # Phoenix Autocallable
    mem_cap = min(3, max(1, n_obs // 2)) if (ts.memory_coupon and n_obs >= 2) else 0
    mem_txt = _plural_coupons(mem_cap)

    if is_european:
        out = [
            GreeksScenario(
                key="european",
                label="Barrière européenne (à l’échéance)",
                short_label="Barrière européenne",
                description=(
                    "Barrière KI vérifiée uniquement à maturité : les Greeks "
                    "combinent l’effet rappel, les coupons et la barrière finale."
                ),
            )
        ]
        if mem_cap > 0:
            out.append(
                GreeksScenario(
                    key="memory_loaded",
                    label=f"Mémoire chargée (jusqu’à {mem_txt})",
                    short_label=f"Mémoire ({mem_txt})",
                    description=(
                        f"Accumule jusqu’à {mem_txt} en mémoire au fil des dates "
                        "d’observation : le saut digital au seuil de coupon amplifie "
                        "delta, gamma et vega."
                    ),
                    missed_cap=mem_cap,
                )
            )
        return tuple(out)

    out = [
        GreeksScenario(
            key="ki_intact",
            label="Barrière KI intacte",
            short_label="KI intacte",
            description=(
                "Note vivante et barrière KI intacte : double non-linéarité "
                "entre la falaise KI en bas et le rappel anticipé en haut."
            ),
            ki_hit0=False,
            mask_below_ki=is_continuous,
        ),
        GreeksScenario(
            key="ki_hit",
            label="Barrière KI déjà touchée",
            short_label="KI touchée",
            description=(
                "Barrière KI déjà franchie : la protection conditionnelle "
                "disparaît et laisse un put vanille à 100 %, couplé aux coupons "
                "et au rappel."
            ),
            ki_hit0=True,
            mask_below_ki=False,
        ),
    ]
    if mem_cap > 0:
        out.append(
            GreeksScenario(
                key="memory_loaded",
                label=f"KI intacte + mémoire ({mem_txt})",
                short_label="KI intacte + mém.",
                description=(
                    f"Barrière intacte avec jusqu’à {mem_txt} accumulés en mémoire : "
                    "la sensibilité autour du seuil de coupon est démultipliée."
                ),
                ki_hit0=False,
                missed_cap=mem_cap,
                mask_below_ki=is_continuous,
            )
        )
        out.append(
            GreeksScenario(
                key="ki_hit_memory",
                label=f"KI touchée + mémoire ({mem_txt})",
                short_label="KI touchée + mém.",
                description=(
                    f"Barrière déjà touchée et jusqu’à {mem_txt} en mémoire : "
                    "exposition actions pleine sur le capital et fort levier "
                    "digital autour du seuil de coupon."
                ),
                ki_hit0=True,
                missed_cap=mem_cap,
                mask_below_ki=False,
            )
        )
    return tuple(out)


def scenario_by_key(ts: TermSheet, key: str | None) -> GreeksScenario:
    """Resolve ``key`` against ``scenarios_for(ts)``, defaulting to the first."""
    opts = scenarios_for(ts)
    if key is not None:
        for sc in opts:
            if sc.key == key:
                return sc
    return opts[0]


def spot_axis_for(
    ts: TermSheet, *, step_pct: float = GREEKS_3D_SPOT_STEP_PCT
) -> np.ndarray:
    """Displayed spot axis (% of S0), covering barriers, autocall and cap."""
    step = float(step_pct)
    if ts.kind == "capital_protected":
        lo = 50.0
        hi_target = (
            max(150.0, 100.0 * float(ts.cap) + 20.0) if ts.cap is not None else 160.0
        )
    elif ts.kind == "phoenix":
        lo = min(50.0, max(30.0, 100.0 * float(ts.ki_barrier) - 15.0))
        hi_target = max(130.0, 100.0 * float(ts.autocall_trigger) + 20.0)
    else:
        lo = min(50.0, max(30.0, 100.0 * float(ts.ki_barrier) - 15.0))
        hi_target = 130.0
    lo_grid = step * np.floor(lo / step)
    hi_grid = step * np.ceil(hi_target / step)
    n_pts = round((hi_grid - lo_grid) / step) + 1
    return np.linspace(lo_grid, hi_grid, n_pts, dtype=np.float64)


def vol_shock_axis(
    *,
    lo_pts: float = GREEKS_3D_DVOL_MIN_PTS,
    hi_pts: float = GREEKS_3D_DVOL_MAX_PTS,
    step_pts: float = GREEKS_3D_DVOL_STEP_PTS,
) -> np.ndarray:
    """Displayed parallel vol-shock axis in vol points (always includes 0)."""
    n_pts = round((hi_pts - lo_pts) / step_pts) + 1
    return np.linspace(float(lo_pts), float(hi_pts), n_pts, dtype=np.float64)


def animation_elapsed_steps(
    ts: TermSheet,
    obs_steps: np.ndarray,
    first_call_step: int,
    n_steps: int,
    steps_per_year: int,
    *,
    max_frames: int = GREEKS_3D_MAX_FRAMES,
) -> np.ndarray:
    """Strategic elapsed-step grid ``0 <= e < n_steps`` for time playback.

    Always includes inception ``0``, transitions around ``first_call_step`` when
    non-zero, points just before/after key observation dates, and tightened
    frames near maturity (3 months, 1 month and ~1 week before ``T``).
    """
    if n_steps <= 1:
        return np.array([0], dtype=np.int64)

    lead = max(1, round(steps_per_year / 48.0))  # ~1 week before an event
    max_e = n_steps - 1
    near_mat = max(0, n_steps - lead)

    anchors: set[int] = {0, near_mat}
    # Tightened approach to maturity: ~3 months and ~1 month remaining.
    for tau_yr in (0.25, 1.0 / 12.0):
        e_tau = n_steps - round(tau_yr * steps_per_year)
        if 0 < e_tau < near_mat:
            anchors.add(int(e_tau))
    # First autocall activation window (non-call period -> callable).
    if ts.kind == "phoenix" and 0 < first_call_step < n_steps:
        anchors.add(int(min(first_call_step, max_e)))
        if first_call_step > lead:
            anchors.add(int(first_call_step - lead))
    # Ensure at least one observation date is passed early (activates memory).
    if obs_steps.size >= 2 and int(obs_steps[0]) < max_e:
        anchors.add(int(obs_steps[0]))
        if int(obs_steps[0]) > lead:
            anchors.add(int(obs_steps[0]) - lead)

    # Regular backbone across [0, near_mat] to keep playback smooth.
    n_backbone = max(4, max_frames - len(anchors))
    backbone = np.round(np.linspace(0, near_mat, n_backbone)).astype(np.int64)
    cand = sorted({int(x) for x in backbone if 0 <= x <= max_e} | anchors)

    if len(cand) <= max_frames:
        return np.array(cand, dtype=np.int64)

    # Thin excess points while keeping mandatory endpoints and key anchors.
    mandatory = {0, near_mat}
    if ts.kind == "phoenix" and 0 < first_call_step < n_steps:
        mandatory.add(int(min(first_call_step, max_e)))
    if obs_steps.size >= 2 and int(obs_steps[0]) < max_e:
        mandatory.add(int(obs_steps[0]))
    rem_budget = max(0, max_frames - len(mandatory))
    others = [c for c in cand if c not in mandatory]
    if rem_budget == 0:
        kept = sorted(mandatory)[:max_frames]
    else:
        idx = np.round(np.linspace(0, len(others) - 1, rem_budget)).astype(int)
        kept = sorted(mandatory | {others[int(i)] for i in idx})
    return np.array(kept, dtype=np.int64)


def greeks_3d_surface(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    scenario_key: str | None = None,
    *,
    spots_pct: Sequence[float] | np.ndarray | None = None,
    dvol_pts: Sequence[float] | np.ndarray | None = None,
    n_paths: int = GREEKS_3D_N_PATHS,
    seed: int = GREEKS_3D_SEED,
    max_frames: int = GREEKS_3D_MAX_FRAMES,
) -> Greeks3DSurface:
    """Compute animated ``(time, dvol, spot)`` Values, Delta, Gamma and Vega."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu «\u00a0{model_name}\u00a0» (valeurs admises\u202f: "
            f"{', '.join(MODEL_NAMES)})."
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
    km_name, _ = kernel_model(model)
    cont_intact = (
        eff_ts.kind != "capital_protected"
        and eff_ts.barrier_monitoring == "continuous"
        and not scenario.ki_hit0
    )
    spy = (
        PRICING_STEPS_PER_YEAR
        if (km_name in _DAILY_FAMILIES or cont_intact)
        else GREEKS_3D_STEPS_PER_YEAR
    )
    n_steps = max(1, round(spy * T))
    dt = T / n_steps
    spec = note_spec_from_product(eff_ts.build_note(), n_steps, market.rate)

    # Display axes + 2-point halo in spot (for h_delta=dx, h_gamma=2*dx) and
    # 1-point halo in vol (for central Vega).
    spots_disp = (
        spot_axis_for(ts)
        if spots_pct is None
        else np.asarray(spots_pct, dtype=np.float64)
    )
    dvol_disp = (
        vol_shock_axis() if dvol_pts is None else np.asarray(dvol_pts, dtype=np.float64)
    )
    if spots_disp.size < 2 or dvol_disp.size < 2:
        raise ValueError("spots_pct and dvol_pts must contain at least two points")

    dx_pct = float(np.median(np.diff(spots_disp)))
    dv_pts = float(np.median(np.diff(dvol_disp)))

    spots_eval_pct = np.concatenate(
        [
            [spots_disp[0] - 2.0 * dx_pct, spots_disp[0] - dx_pct],
            spots_disp,
            [spots_disp[-1] + dx_pct, spots_disp[-1] + 2.0 * dx_pct],
        ]
    )
    spots_eval_pct = np.maximum(spots_eval_pct, 1.0)
    mask_ki = scenario.mask_below_ki and eff_ts.kind != "capital_protected"
    ki_pct = 100.0 * float(eff_ts.ki_barrier) if mask_ki else -math.inf
    probe_disp_j: int | None = None
    probe_pct: float | None = None
    if mask_ki:
        intact_idx = np.flatnonzero(spots_disp > ki_pct + 1e-9)
        if intact_idx.size > 0:
            first_j = int(intact_idx[0])
            if spots_eval_pct[first_j + 1] <= ki_pct + 1e-9:
                probe_disp_j = first_j
                probe_pct = 0.5 * (ki_pct + float(spots_disp[first_j]))
                spots_eval_pct = np.append(spots_eval_pct, probe_pct)
    spots_eval_abs = (spots_eval_pct / 100.0) * float(market.spot)

    dvol_eval_pts = np.concatenate(
        [[dvol_disp[0] - dv_pts], dvol_disp, [dvol_disp[-1] + dv_pts]]
    )
    params_rows = [
        kernel_model(vol_shifted(model, float(dv) / 100.0, ref_maturity=T))[1]
        for dv in dvol_eval_pts
    ]
    params_grid = np.ascontiguousarray(np.vstack(params_rows), dtype=np.float64)

    elapsed = animation_elapsed_steps(
        eff_ts,
        spec.obs_steps,
        spec.first_call_step,
        n_steps,
        spy,
        max_frames=max_frames,
    )
    if scenario.missed_cap > 0:
        missed = np.array(
            [
                min(scenario.missed_cap, int(np.sum(spec.obs_steps <= e)))
                for e in elapsed
            ],
            dtype=np.int64,
        )
    else:
        missed = np.zeros(elapsed.size, dtype=np.int64)

    n_even = max(2, int(n_paths) - int(n_paths) % 2)
    raw_pv = spot_vol_value_grid(
        spec,
        km_name,
        params_grid,
        spots_eval_abs,
        elapsed,
        missed,
        float(market.rate),
        float(market.dividend_yield),
        T,
        n_steps,
        n_even,
        int(seed),
        antithetic=True,
        fixing=float(market.spot),
        ki_hit0=scenario.ki_hit0,
    )

    # Convert PV to % of notional: shape (n_time, n_vol + 2, n_spot + 4 [+ 1 probe]).
    v_pct = (100.0 / float(eff_ts.notional)) * raw_pv
    if probe_disp_j is not None and probe_pct is not None:
        v_probe = v_pct[:, 1:-1, -1]
        v_pct = v_pct[:, :, :-1]
        spots_eval_pct = spots_eval_pct[:-1]
    else:
        v_probe = None

    # Interior values (n_time, n_vol, n_spot).
    v_int = v_pct[:, 1:-1, 2:-2]
    v_mid = v_pct[:, 1:-1, :]
    n_spot = spots_disp.size
    eval_valid = (
        spots_eval_pct > ki_pct + 1e-9
        if mask_ki
        else np.ones(spots_eval_pct.size, dtype=bool)
    )

    # Central Delta with step dx_pct; at the first intact point above a
    # continuous KI barrier, use the interior probe strictly > KI (3-point
    # unequal central difference); at the left spot floor, fall back to a
    # 2nd-order forward stencil.
    s_plus_1 = spots_eval_pct[3:-1]
    s_minus_1 = spots_eval_pct[1:-3]
    span_1 = s_plus_1 - s_minus_1
    delta = np.empty_like(v_int)
    for j in range(n_spot):
        i = j + 2
        if not eval_valid[i]:
            delta[:, :, j] = np.nan
        elif (
            eval_valid[i - 1]
            and spots_eval_pct[i - 1] < spots_eval_pct[i] - 1e-12
            and span_1[j] > 1e-12
        ):
            delta[:, :, j] = (v_mid[:, :, i + 1] - v_mid[:, :, i - 1]) / span_1[j]
        elif j == probe_disp_j and v_probe is not None and probe_pct is not None:
            hl = spots_eval_pct[i] - probe_pct
            hr = spots_eval_pct[i + 1] - spots_eval_pct[i]
            delta[:, :, j] = (
                (hl / (hr * (hl + hr))) * v_mid[:, :, i + 1]
                + ((hr - hl) / (hl * hr)) * v_mid[:, :, i]
                - (hr / (hl * (hl + hr))) * v_probe
            )
        else:
            h1 = spots_eval_pct[i + 1] - spots_eval_pct[i]
            h2 = spots_eval_pct[i + 2] - spots_eval_pct[i]
            if h1 > 1e-12 and h2 > h1 + 1e-12:
                w0 = -(h1 + h2) / (h1 * h2)
                w1 = h2 / (h1 * (h2 - h1))
                w2 = -h1 / (h2 * (h2 - h1))
                delta[:, :, j] = (
                    w0 * v_mid[:, :, i]
                    + w1 * v_mid[:, :, i + 1]
                    + w2 * v_mid[:, :, i + 2]
                )
            elif h1 > 1e-12:
                delta[:, :, j] = (v_mid[:, :, i + 1] - v_mid[:, :, i]) / h1
            else:
                delta[:, :, j] = np.nan

    # Central Gamma with stride 2 (h = 2 * dx_pct) to suppress MC noise by 16x;
    # near a continuous intact KI barrier or left floor, keep every stencil node
    # strictly inside the valid region (stride-1 central, interior KI probe, or
    # forward 3-point).
    s_c = spots_eval_pct[2:-2]
    h_r = spots_eval_pct[4:] - s_c
    h_l = s_c - spots_eval_pct[:-4]
    gamma = np.empty_like(v_int)
    for j in range(n_spot):
        i = j + 2
        if not eval_valid[i]:
            gamma[:, :, j] = np.nan
            continue
        if eval_valid[i - 2] and h_l[j] > 1e-12 and h_r[j] > 1e-12:
            a, b = h_l[j], h_r[j]
            gamma[:, :, j] = (
                2.0
                * (
                    a * v_mid[:, :, i + 2]
                    - (a + b) * v_mid[:, :, i]
                    + b * v_mid[:, :, i - 2]
                )
                / (a * b * (a + b))
            )
        elif (
            eval_valid[i - 1]
            and spots_eval_pct[i] - spots_eval_pct[i - 1] > 1e-12
            and spots_eval_pct[i + 1] - spots_eval_pct[i] > 1e-12
        ):
            a = spots_eval_pct[i] - spots_eval_pct[i - 1]
            b = spots_eval_pct[i + 1] - spots_eval_pct[i]
            gamma[:, :, j] = (
                2.0
                * (
                    a * v_mid[:, :, i + 1]
                    - (a + b) * v_mid[:, :, i]
                    + b * v_mid[:, :, i - 1]
                )
                / (a * b * (a + b))
            )
        elif j == probe_disp_j and v_probe is not None and probe_pct is not None:
            a = spots_eval_pct[i] - probe_pct
            b = spots_eval_pct[i + 1] - spots_eval_pct[i]
            gamma[:, :, j] = (
                2.0
                * (a * v_mid[:, :, i + 1] - (a + b) * v_mid[:, :, i] + b * v_probe)
                / (a * b * (a + b))
            )
        else:
            a = spots_eval_pct[i + 1] - spots_eval_pct[i]
            b = spots_eval_pct[i + 2] - spots_eval_pct[i + 1]
            if a > 1e-12 and b > 1e-12:
                gamma[:, :, j] = (
                    2.0
                    * (
                        a * v_mid[:, :, i + 2]
                        - (a + b) * v_mid[:, :, i + 1]
                        + b * v_mid[:, :, i]
                    )
                    / (a * b * (a + b))
                )
            else:
                gamma[:, :, j] = np.nan

    # Central Vega per vol point (1 % implied-vol shift) on the vol grid.
    dv_span = dvol_eval_pts[2:] - dvol_eval_pts[:-2]
    vega = (v_pct[:, 2:, 2:-2] - v_pct[:, :-2, 2:-2]) / dv_span[None, :, None]

    # Mask points strictly inconsistent with a continuous intact barrier (S <= KI).
    if mask_ki:
        invalid = ~eval_valid[2:-2]
        if np.any(invalid):
            v_int = v_int.copy()
            vega = vega.copy()
            v_int[:, :, invalid] = np.nan
            vega[:, :, invalid] = np.nan

    times = elapsed.astype(np.float64) * dt
    taus = T - times
    elapsed_s = time.perf_counter() - start
    logger.debug(
        "greeks_3d_surface %s/%s (%s): %dx%dx%d on %d paths (%s) in %.3f s",
        ts.kind,
        scenario.key,
        model_name,
        times.size,
        dvol_disp.size,
        spots_disp.size,
        n_even,
        ENGINE,
        elapsed_s,
    )
    return Greeks3DSurface(
        scenario=scenario,
        times=times,
        taus=taus,
        missed_per_time=missed,
        dvol_pts=dvol_disp,
        spots_pct=spots_disp,
        values=v_int,
        delta=delta,
        gamma=gamma,
        vega=vega,
        model=model_name,
        n_paths=n_even,
        steps_per_year=spy,
        engine=ENGINE,
        elapsed_s=elapsed_s,
    )
