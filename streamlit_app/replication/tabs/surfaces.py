"""
Pedagogical 3D surfaces of the Structurer, Mesurer and Backtester tabs
======================================================================

Task 15b. One section per tab, each a full-width surface figure (the 2D
contour twin in the same figure, ``charts/surfaces.py``, a 3D scene needs the
width), its table view, then the reading and the caption side by side. Each figure
shows one point read in clear under it (``plot_chart(..., example=...)``):

- ``note_surface_section`` (Structurer): V(S, τ) of the note under the chosen
  model, cached on the sheet and the model,
- ``vol_surface_section`` (Mesurer): the implied volatility quotes of the
  synthetic market, no computation,
- ``stress_surface_section`` (Backtester): the hedged book under combined spot
  and vol shocks, cached on the stored hedge.

The surfaces are previews on fewer paths than the Pricer (sizes and standard
errors in the captions). They never touch the stage state: display only.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

import numpy as np
import streamlit as st

from backend.hedging import HedgePortfolio
from backend.utils.constants.replication import (
    MODEL_RISK_SURFACE_N_PATHS,
    MODEL_RISK_SURFACE_N_TAUS,
    MODEL_RISK_SURFACE_SEED,
    PRICING_STEPS_PER_YEAR,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.backtest_stress_3d import (
    DYNAMIC_STRESS_3D_FORMATS,
    STRESS_VIEW_BEFORE_AFTER,
    STRESS_VIEW_ISOLATED,
    STRESS_VIEWS,
    dynamic_stress_before_after_3d_figure,
    dynamic_stress_contour_3d_figure,
    dynamic_stress_example,
    dynamic_stress_table,
)
from streamlit_app.replication.charts.greeks3d import (
    GREEK_3D_KEYS,
    GREEK_3D_LABELS,
    GREEKS_3D_FORMATS,
    greek_3d_guide,
    greek_3d_guide_html,
    greeks_3d_example,
    greeks_3d_figure,
    greeks_3d_table,
)
from streamlit_app.replication.charts.greeks3d_compare import (
    COMPARE_VIEWS,
    compare_3d_figure,
    compare_contours_figure,
    compare_diff_figure,
    compare_example,
    compare_metrics,
    compare_reading,
    compare_slices_figure,
    compare_table,
    compare_table_formats,
)
from streamlit_app.replication.charts.model_risk_3d import (
    model_risk_surface_example,
    model_risk_surface_figure,
    model_risk_surface_formats,
    model_risk_surface_reading,
    model_risk_surface_table,
)
from streamlit_app.replication.charts.surfaces import (
    NOTE_SURFACE_FORMATS,
    VOL_SURFACE_FORMATS,
    design_surface_example,
    design_surface_figure,
    design_surface_formats,
    design_surface_table,
    note_surface_example,
    note_surface_figure,
    note_surface_table,
    vol_surface_example,
    vol_surface_figure,
    vol_surface_table,
)
from streamlit_app.replication.components.backtest_pedagogy import (
    render_stress_3d_guide,
)
from streamlit_app.replication.components.barrier_coupon import (
    render_barrier_coupon_box,
)
from streamlit_app.replication.components.chart_help import plot_chart
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_sig,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.components.pedagogy import (
    render_measure_vol_surface_guide,
    render_price_surface_guide,
    render_structure_3d_guide,
)
from streamlit_app.replication.components.predict import reading_line
from streamlit_app.replication.components.stat_strip import Stat, stat_strip
from streamlit_app.replication.components.table_view import table_view
from streamlit_app.replication.config.styles import section_header_html
from streamlit_app.replication.services import (
    backtest,
    greeks_3d,
    model_risk_surface,
    surfaces,
)
from streamlit_app.replication.services import dynamic_stress as dynamic_stress_svc
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.state import fingerprint
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "STRUCTURE_3D_VIEWS",
    "model_risk_surface_section",
    "spot_greeks_3d_block",
    "stress_surface_section",
    "structure_3d_section",
    "vol_surface_section",
]

STRUCTURE_3D_VALUE = "Valeur V(S, τ)"
STRUCTURE_3D_DESIGN = "Compromis de structuration"
STRUCTURE_3D_VIEWS: tuple[str, str] = (STRUCTURE_3D_VALUE, STRUCTURE_3D_DESIGN)


@st.cache_data(show_spinner=False, max_entries=32)
def _design_surface(
    key: str,
    _ts: TermSheet,
    model: str,
    spread_bp: float,
    margin_pct: float,
) -> surfaces.DesignSurface:
    """3D structuring trade-off surface, memoised on sheet, model, spread and margin."""
    del key
    return surfaces.design_surface(
        _ts,
        get_market(),
        model,
        funding_spread=spread_bp / 1e4,
        target_margin=margin_pct / 100.0,
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _note_surface(key: str, _ts: TermSheet, model: str) -> surfaces.NoteSurface:
    """V(S, τ), memoised on ``key`` (fingerprint of the sheet and the model)."""
    del key
    return surfaces.note_value_surface(_ts, get_market(), model)


@st.cache_data(show_spinner=False, max_entries=32)
def _stress_grid(
    key: str, _ts: TermSheet, _hp: HedgePortfolio, model: str
) -> backtest.StressGrid:
    """Combined stress, memoised on ``key`` (sheet, model and hedge content)."""
    del key
    return backtest.stress_grid(_ts, get_market(), _hp, model)


@st.cache_data(show_spinner=False, max_entries=32)
def _dynamic_stress_grid(
    key: str,
    _ts: TermSheet,
    _hp: HedgePortfolio,
    model: str,
    ki_hit0: bool = False,
) -> dynamic_stress_svc.DynamicStressGrid:
    """Time-animated combined stress memoised on sheet, model, hedge and KI state."""
    del key
    return dynamic_stress_svc.dynamic_stress_grid(
        _ts, get_market(), _hp, model, ki_hit0=ki_hit0
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _spot_greeks_3d(
    key: str, _ts: TermSheet, model: str, scenario_key: str
) -> greeks_3d.Greeks3DSurface:
    """Animated 3D scenario Greeks memoised on (sheet, model, scenario)."""
    del key
    return greeks_3d.greeks_3d_surface(_ts, get_market(), model, scenario_key)


@st.cache_resource(show_spinner=False)
def _coupled_z_master(n_paths: int, n_steps: int, seed: int) -> np.ndarray:
    """Shared antithetic 4-channel normal matrix cached per maturity."""
    return model_risk_surface.coupled_normals(n_paths, n_steps, seed)


@st.cache_data(show_spinner=False, max_entries=128)
def _model_risk_grid(key: str, _ts: TermSheet, model: str) -> np.ndarray:
    """Single-model daily-grid ``V(τ, S)`` memoised on ``(sheet, model)``."""
    del key
    T = float(_ts.maturity)
    n_steps = max(1, round(PRICING_STEPS_PER_YEAR * T))
    spots_pct = model_risk_surface.model_risk_spots_pct(_ts)
    elapsed_steps, _ = model_risk_surface.model_risk_taus(
        T, n_steps, max_taus=MODEL_RISK_SURFACE_N_TAUS
    )
    z_master = _coupled_z_master(
        MODEL_RISK_SURFACE_N_PATHS, n_steps, MODEL_RISK_SURFACE_SEED
    )
    return model_risk_surface.evaluate_model_grid(
        _ts,
        get_market(),
        model,
        spots_pct,
        elapsed_steps,
        z_master,
        seed=MODEL_RISK_SURFACE_SEED,
    )


def _pct(value: float, decimals: int = 0) -> str:
    return f"{fr_num(value, decimals)}{NNBSP}%"


def _chart(fig, key: str, table, formats: dict[str, str], example: str) -> None:
    plot_chart(fig, key=key, example=example, **viz.STREAMLIT_CHART_KWARGS)
    table_view(table, formats=formats)


# --- Structurer ---------------------------------------------------------------------


def _note_reading(ts: TermSheet) -> str:
    if ts.kind == "capital_protected":
        return (
            "Loin de l’échéance, le plancher est la protection actualisée. Quand τ "
            f"tend vers 0, la surface rejoint le profil à maturité : plat à "
            f"{_pct(100 * ts.protection_level)} sous S₀, puis la participation."
        )
    return (
        "Quand τ tend vers 0, la pente se concentre sur la barrière KI "
        f"({_pct(100 * ts.ki_barrier)} de S₀) et devient une falaise : c’est là "
        "que le delta et le gamma du desk explosent."
    )


def _design_reading(ts: TermSheet) -> str:
    if ts.kind == "phoenix":
        return (
            "Abaisser la barrière KI protège davantage le capital mais réduit la "
            "valeur du put vendu, donc le coupon finançable. Déplacer le seuil de "
            "rappel change la durée de vie espérée et le nombre de coupons payés."
        )
    if ts.kind == "reverse_convertible":
        return (
            "Plus la barrière KI est basse, moins le put vendu rapporte, ce qui "
            "abaisse le coupon équitable. Une marge émetteur plus élevée se paie "
            "directement par une baisse de coupon."
        )
    return (
        "La valeur estimée monte avec la participation et le plafond, mais se "
        "tasse dès que le plafond s’éloigne car la probabilité d’atteindre les "
        "hausses extrêmes diminue."
    )


def structure_3d_section(
    ts: TermSheet, model: str, spread_bp: float, margin_pct: float | None
) -> None:
    """Opening 3D Hero of Structurer: V(S, τ) by default or 3D design trade-off."""
    st.markdown(
        section_header_html("🏔️", "Relief 3D de la note · Valeur et structuration"),
        unsafe_allow_html=True,
    )
    with st.expander("⚙️ Paramètres d’affichage 3D", expanded=False):
        view = str(
            st.segmented_control(
                "Surface 3D affichée",
                list(STRUCTURE_3D_VIEWS),
                default=STRUCTURE_3D_VALUE,
                key="structure_3d_view",
                label_visibility="collapsed",
                help=(
                    "Valeur V(S, τ) selon le spot et le temps restant par défaut, "
                    "ou compromis de structuration 3D entre deux clauses du term sheet."
                ),
            )
            or STRUCTURE_3D_VALUE
        )
    if view == STRUCTURE_3D_DESIGN:
        eff_margin = 2.0 if margin_pct is None else float(margin_pct)
        key = f"{fingerprint(ts, model)}|{spread_bp:.1f}|{eff_margin:.2f}"
        with st.spinner(f"Surface de structuration sous {model}…"):
            surf = _design_surface(key, ts, model, spread_bp, eff_margin)
        _chart(
            design_surface_figure(surf),
            "structure_surface_chart",
            design_surface_table(surf),
            design_surface_formats(surf),
            design_surface_example(surf),
        )
        with st.container(key="rep_surface_text_structure_surface"):
            reading_line(_design_reading(ts))
            has_diamond = surf.current_y is not None and surf.current_z is not None
            diamond_note = (
                " Le losange marque le term sheet actuel." if has_diamond else ""
            )
            st.caption(
                f"Grille évaluée sur {fr_num(surf.n_paths, 0)} trajectoires communes "
                f"({model}, spread {fr_num(spread_bp, 0)} pb).{diamond_note}"
            )
        render_barrier_coupon_box(surf)
    else:
        with st.spinner(f"Surface V(S, τ) sous {model}…"):
            surf = _note_surface(fingerprint(ts, model), ts, model)
        _chart(
            note_surface_figure(surf, ts),
            "structure_surface_chart",
            note_surface_table(surf),
            NOTE_SURFACE_FORMATS,
            note_surface_example(surf, ts),
        )
        with st.container(key="rep_surface_text_structure_surface"):
            reading_line(_note_reading(ts))
            if ts.kind == "capital_protected" or ts.barrier_monitoring == "maturity":
                state_note = "Note vivante, niveaux fixés en\u202f% du S₀ d’origine."
            elif ts.barrier_monitoring == "continuous":
                state_note = (
                    "Note vivante, barrière activée dès S ≤ KI, niveaux fixés "
                    "en\u202f% du S₀ d’origine."
                )
            else:
                state_note = (
                    "Note vivante, jamais touchée, niveaux fixés "
                    "en\u202f% du S₀ d’origine."
                )
            st.caption(
                f"Aperçu {model}, {fr_num(surf.n_paths, 0)} trajectoires, mêmes tirages "
                f"pour tous les points (erreur type au plus "
                f"{fr_num(float(surf.std_error.max()), 2)} pt). {state_note}"
            )
    render_structure_3d_guide(ts)


# --- Pricer -------------------------------------------------------------------------

_MR_MODE_PAIR = "Paire (B − A)"
_MR_MODE_DISP = "Dispersion (max − min)"
_MR_PREV_PAIR_KEY = "_price_model_risk_prev_pair"


def _on_model_risk_b_change() -> None:
    """Keep pair distinct by swapping A to the previous B when B == A."""
    new_b = st.session_state.get("price_model_risk_b")
    cur_a = st.session_state.get("price_model_risk_a")
    if new_b == cur_a:
        prev_b, _ = st.session_state.get(_MR_PREV_PAIR_KEY, (None, None))
        if prev_b and prev_b != new_b:
            st.session_state["price_model_risk_a"] = prev_b


def _on_model_risk_a_change() -> None:
    """Keep pair distinct by swapping B to the previous A when A == B."""
    new_a = st.session_state.get("price_model_risk_a")
    cur_b = st.session_state.get("price_model_risk_b")
    if new_a == cur_b:
        _, prev_a = st.session_state.get(_MR_PREV_PAIR_KEY, (None, None))
        if prev_a and prev_a != new_a:
            st.session_state["price_model_risk_b"] = prev_a


_ANCHOR_SPOT_SIGMA_PCT = 12.0
_ANCHOR_TAU_SIGMA_FRAC = 0.30


def _anchor_inception(
    surf: model_risk_surface.ModelRiskSurface,
    header_prices: Mapping[str, float] | None,
) -> model_risk_surface.ModelRiskSurface:
    """Smoothly anchor ``(S0 = 100 %, τ = T)`` to the headline prices without a kink.

    Each model's MC sampling offset at inception is blended over a smooth 2D
    Gaussian neighbourhood around ``(100 %, T)`` (weight 1 at inception, 0 at
    short maturity and far from S₀), then ``diff`` is recomputed from the
    anchored grids so pair antisymmetry and dispersion bounds stay exact.
    """
    if not header_prices:
        return surf
    it0 = int(np.argmax(surf.taus))
    is0 = int(np.argmin(np.abs(surf.spots_pct - 100.0)))
    t_max = float(surf.taus[it0])
    s0_grid = float(surf.spots_pct[is0])
    w_s = np.exp(-0.5 * ((surf.spots_pct - s0_grid) / _ANCHOR_SPOT_SIGMA_PCT) ** 2)
    if t_max > 0.0:
        tau_frac = np.clip(surf.taus / t_max, 0.0, 1.0)
        w_t = tau_frac * np.exp(-0.5 * ((1.0 - tau_frac) / _ANCHOR_TAU_SIGMA_FRAC) ** 2)
    else:
        w_t = np.ones_like(surf.taus)
    weights = np.outer(w_t, w_s)
    weights[it0, is0] = 1.0

    vals = {m: arr.copy() for m, arr in surf.values_by_model.items()}
    updated = False
    for m, arr in vals.items():
        if m in header_prices:
            offset = float(header_prices[m]) - float(arr[it0, is0])
            if offset != 0.0:
                arr += offset * weights
                arr[it0, is0] = float(header_prices[m])
            updated = True
    if not updated:
        return surf
    if surf.mode == "pair" and surf.model_b in vals and surf.model_a in vals:
        diff = vals[surf.model_b] - vals[surf.model_a]
    else:
        stack = np.stack([vals[m] for m in surf.models], axis=0)
        diff = np.max(stack, axis=0) - np.min(stack, axis=0)
    return dataclasses.replace(surf, values_by_model=vals, diff=diff)


def model_risk_surface_section(
    ts: TermSheet,
    ts_key: str,
    models: Sequence[str],
    *,
    header_prices: Mapping[str, float] | None = None,
) -> None:
    """3D model-risk surface ΔV(S, τ) = V_B − V_A or multi-model dispersion."""
    unique = tuple(dict.fromkeys(models))
    if len(unique) < 2:
        return
    st.markdown(
        section_header_html("🧭", "Surface de risque de modèle 3D"),
        unsafe_allow_html=True,
    )
    def_b, def_a = model_risk_surface.default_model_pair(unique)
    if len(unique) > 2:
        mode_choice = (
            st.segmented_control(
                "Lecture du risque de modèle",
                [_MR_MODE_PAIR, _MR_MODE_DISP],
                default=_MR_MODE_PAIR,
                key="price_model_risk_mode",
                label_visibility="collapsed",
                help=(
                    "Écart signé entre deux modèles (B − A) ou dispersion "
                    "totale (max − min) sur tous les modèles actifs."
                ),
            )
            or _MR_MODE_PAIR
        )
    else:
        mode_choice = _MR_MODE_PAIR

    model_b: str | None = None
    model_a: str | None = None
    if mode_choice == _MR_MODE_PAIR:
        mode: model_risk_surface.ModelRiskMode = "pair"
        prev_b, prev_a = st.session_state.get(_MR_PREV_PAIR_KEY, (None, None))
        if st.session_state.get("price_model_risk_b") not in unique:
            st.session_state["price_model_risk_b"] = (
                prev_b if prev_b in unique else def_b
            )
        cur_b = st.session_state["price_model_risk_b"]
        if (
            st.session_state.get("price_model_risk_a") not in unique
            or st.session_state.get("price_model_risk_a") == cur_b
        ):
            candidates = (prev_a, prev_b, def_a, *unique)
            st.session_state["price_model_risk_a"] = next(
                m for m in candidates if m in unique and m != cur_b
            )
        col_b, col_a = st.columns(2)
        with col_b:
            model_b = str(
                st.selectbox(
                    "Modèle B",
                    list(unique),
                    key="price_model_risk_b",
                    on_change=_on_model_risk_b_change,
                    help="Modèle évalué au numérateur de l’écart B − A.",
                )
            )
        with col_a:
            model_a = str(
                st.selectbox(
                    "Modèle A (référence)",
                    list(unique),
                    key="price_model_risk_a",
                    on_change=_on_model_risk_a_change,
                    help="Modèle de référence soustrait dans B − A.",
                )
            )
        st.session_state[_MR_PREV_PAIR_KEY] = (model_b, model_a)
        needed = (model_a, model_b)
        spinner_txt = f"Surface de risque de modèle ({model_b} − {model_a})…"
    else:
        mode = "dispersion"
        needed = unique
        spinner_txt = f"Dispersion 3D sur {len(unique)} modèles…"

    with st.spinner(spinner_txt):
        grids = {m: _model_risk_grid(f"{ts_key}|{m}", ts, m) for m in needed}
        surf = model_risk_surface.model_risk_surface(
            ts,
            get_market(),
            unique,
            mode=mode,
            model_b=model_b,
            model_a=model_a,
            precomputed=grids,
        )
        surf = _anchor_inception(surf, header_prices)

    plot_chart(
        model_risk_surface_figure(surf, ts),
        key="price_model_risk_surface_chart",
        example=model_risk_surface_example(surf),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    reading_line(model_risk_surface_reading(surf, ts))
    table_view(
        model_risk_surface_table(surf),
        formats=model_risk_surface_formats(surf),
    )
    engine_txt = "Rust" if surf.engine == "rust" else "Numba"
    st.caption(
        f"Grille spot × τ sur {fr_num(surf.n_paths, 0)} trajectoires "
        f"antithétiques couplées (CRN, {surf.steps_per_year} pas par an, "
        f"moteur {engine_txt}). Le point t = 0 correspond au prix affiché en "
        "tête d’onglet."
    )
    render_price_surface_guide(ts)


# --- Mesurer ------------------------------------------------------------------------


_MODE_SINGLE = "Un scénario"
_MODE_COMPARE = "Comparer des scénarios"


def _dvol_label(dv: float) -> str:
    if abs(dv) < 1e-9:
        return "0 pt (vol marché)"
    return f"{fr_signed(dv, 0)} {'pt' if abs(dv) == 1.0 else 'pts'}"


def _render_compare_strip(
    ref: greeks_3d.Greeks3DSurface,
    other: greeks_3d.Greeks3DSurface,
    greek: str,
    *,
    sign: float,
) -> None:
    """Compact 3-card KPI strip summarising the divergence ``other − ref``."""
    m = compare_metrics(ref, other, greek, sign=sign)
    if m.n_common_cells == 0:
        return
    peak_txt = fr_sig(m.signed_peak_diff, 2)
    if m.signed_peak_diff > 0 and not peak_txt.startswith("+"):
        peak_txt = "+" + peak_txt
    peak_coords = (
        f"À t = {fr_years(round(m.peak_time, 2))}, "
        f"S = {fr_trim(m.peak_spot_pct, 1)}{NNBSP}%, "
        f"Δσ = {'0 pt' if abs(m.peak_dvol_pts) < 1e-9 else fr_signed(m.peak_dvol_pts, 0) + ' pts'}."
    )
    atm_val = (
        f"{fr_signed(m.atm_diff_init, m.decimals)}{NNBSP}{m.unit}"
        if math.isfinite(m.atm_diff_init)
        else "n. d."
    )
    pair_tag = f"{other.scenario.short_label} − {ref.scenario.short_label}"
    stat_strip(
        [
            Stat(
                f"Écart max ({pair_tag})"
                if len(pair_tag) <= 22
                else "Écart maximal (B − A)",
                f"{peak_txt}{NNBSP}{m.unit}",
                help=(
                    f"Plus grand écart absolu ({pair_tag}) sur toute l’animation. "
                    f"{peak_coords}"
                ),
            ),
            Stat(
                "Écart moyen absolu",
                f"{fr_sig(m.mean_abs_diff, 2)}{NNBSP}{m.unit}",
                help=(
                    f"Moyenne de |{pair_tag}| sur les {fr_num(m.n_common_cells, 0)} "
                    "cellules du domaine commun."
                ),
            ),
            Stat(
                "Écart à la monnaie (Δσ = 0)",
                atm_val,
                help=(
                    f"Différence ({pair_tag}) à S = "
                    f"{fr_trim(m.atm_spot_pct, 0)}{NNBSP}%, t = "
                    f"{fr_years(round(m.init_time, 2))} et Δσ = 0 pt. Domaine commun"
                    f"{NNBSP}: {fr_trim(m.common_spot_lo, 1)} à "
                    f"{fr_trim(m.common_spot_hi, 1)}{NNBSP}%."
                ),
            ),
        ]
    )


def spot_greeks_3d_block(
    ts: TermSheet,
    ts_key: str,
    model: str,
    *,
    sign: float,
    sign_text: str,
    actor: str,
    key_prefix: str,
    chart_key: str,
    compare_chart_key: str | None = None,
) -> None:
    """Animated 3D scenario Greeks surface (single or multi-scenario compare)."""
    scenarios = greeks_3d.scenarios_for(ts)
    by_key = {sc.key: sc for sc in scenarios}
    sc_keys = [sc.key for sc in scenarios]
    can_compare = len(scenarios) >= 2

    mode_key = key_prefix + "spot_greeks_3d_mode"
    greek_key = key_prefix + "spot_greeks_3d_greek"

    if can_compare:
        col_mode, col_gr = st.columns([2, 3], vertical_alignment="bottom")
        with col_mode:
            mode = str(
                st.segmented_control(
                    "Mode d’analyse",
                    [_MODE_SINGLE, _MODE_COMPARE],
                    default=_MODE_SINGLE,
                    key=mode_key,
                    help=(
                        "Explorez un scénario seul ou comparez plusieurs scénarios "
                        "en parallèle sur le même Greek et la même échelle."
                    ),
                )
                or _MODE_SINGLE
            )
        with col_gr:
            greek = str(
                st.segmented_control(
                    "Sensibilité affichée",
                    list(GREEK_3D_KEYS),
                    format_func=GREEK_3D_LABELS.__getitem__,
                    default="delta",
                    key=greek_key,
                    help="Toutes les sensibilités partagent le même tenseur mis en cache.",
                )
                or "delta"
            )
    else:
        mode = _MODE_SINGLE
        col_sc_only, col_gr_only = st.columns([3, 2], vertical_alignment="bottom")
        with col_sc_only:
            st.caption(f"Scénario unique{NNBSP}: {scenarios[0].label}.")
        with col_gr_only:
            greek = str(
                st.segmented_control(
                    "Sensibilité affichée",
                    list(GREEK_3D_KEYS),
                    format_func=GREEK_3D_LABELS.__getitem__,
                    default="delta",
                    key=greek_key,
                    help="Toutes les sensibilités partagent le même tenseur mis en cache.",
                )
                or "delta"
            )

    if mode == _MODE_SINGLE:
        sc_widget_key = key_prefix + "spot_greeks_3d_scenario"
        if st.session_state.get(sc_widget_key) not in by_key:
            st.session_state[sc_widget_key] = sc_keys[0]
        if can_compare:
            scenario_key = str(
                st.selectbox(
                    "Scénario d’état de la note",
                    sc_keys,
                    format_func=lambda k: by_key[k].label,
                    key=sc_widget_key,
                    help=(
                        "État acquis en cours de vie, non anticipatif. "
                        "Seul le scénario choisi est calculé."
                    ),
                )
            )
        else:
            scenario_key = sc_keys[0]

        cache_key = f"{ts_key}|{model}|{scenario_key}"
        with st.spinner(
            f"Relief 3D animé ({by_key[scenario_key].short_label}) sous {model}…"
        ):
            surf = _spot_greeks_3d(cache_key, ts, model, scenario_key)

        guide = greek_3d_guide(surf, ts, greek, actor=actor, sign=sign)
        st.markdown(greek_3d_guide_html(guide), unsafe_allow_html=True)

        plot_chart(
            greeks_3d_figure(surf, ts, greek, sign=sign, sign_text=sign_text),
            key=chart_key,
            example=greeks_3d_example(surf, greek, sign=sign, actor=actor),
            **viz.STREAMLIT_CHART_KWARGS,
        )
        table_view(greeks_3d_table(surf, sign=sign), formats=GREEKS_3D_FORMATS)
        engine_txt = "Rust" if surf.engine == "rust" else "Numba"
        if model in {"Heston", "Merton", "Bates", "Heston-Nandi"}:
            params_note = (
                f"Valeurs en {sign_text}, à paramètres calibrés figés "
                "(les cartes KPI en tête incluent la ré-calibration sticky-strike)."
            )
        else:
            params_note = f"Valeurs en {sign_text}, à paramètres calibrés figés."
        st.caption(
            f"Surface spot × Δσ animée sur {surf.times.size} instants "
            f"({fr_num(surf.n_paths, 0)} trajectoires antithétiques, {model}, "
            f"grille à {surf.steps_per_year} pas par an, moteur {engine_txt}). "
            f"{params_note}"
        )
        return

    # --- Multi-scenario comparison mode -----------------------------------------
    ms_key = key_prefix + "spot_greeks_3d_compare_scenarios"
    if ms_key not in st.session_state:
        st.session_state[ms_key] = sc_keys[:2]
    else:
        valid_sel = [k for k in st.session_state[ms_key] if k in by_key]
        if valid_sel != list(st.session_state[ms_key]):
            st.session_state[ms_key] = valid_sel if valid_sel else sc_keys[:2]

    selected_keys = [
        str(k)
        for k in st.multiselect(
            "Scénarios à comparer (le 1er sert de référence A)",
            options=sc_keys,
            format_func=lambda k: by_key[k].label,
            key=ms_key,
            help=(
                "Sélectionnez de 2 à 4 scénarios. Le premier sert de "
                "référence A pour les écarts (B − A)."
            ),
        )
    ]
    cmp_view = str(
        st.segmented_control(
            "Vue comparative",
            list(COMPARE_VIEWS),
            default=COMPARE_VIEWS[0],
            key=key_prefix + "spot_greeks_3d_compare_view",
            help=(
                "Reliefs 3D ou cartes 2D sur la même échelle, surface d’écart "
                "(B − A), ou coupes 2D superposées selon le spot."
            ),
        )
        or COMPARE_VIEWS[0]
    )

    if len(selected_keys) < 2:
        st.info("Sélectionnez au moins deux scénarios pour afficher la comparaison.")
        return

    surfs: list[greeks_3d.Greeks3DSurface] = []
    labels_short = ", ".join(by_key[k].short_label for k in selected_keys)
    with st.spinner(f"Comparaison ({labels_short}) sous {model}…"):
        for sk in selected_keys:
            surfs.append(_spot_greeks_3d(f"{ts_key}|{model}|{sk}", ts, model, sk))

    # Optional secondary controls for Écart (when > 2 scenarios) or Coupes 2D (Δσ).
    target_idx = 1
    dvol_idx: int | None = None
    if cmp_view == "Écart (B − A)" and len(surfs) > 2:
        target_keys = selected_keys[1:]
        tgt_widget_key = key_prefix + "spot_greeks_3d_diff_target"
        if st.session_state.get(tgt_widget_key) not in target_keys:
            st.session_state[tgt_widget_key] = target_keys[0]
        chosen_tgt = str(
            st.selectbox(
                f"Scénario B comparé à la référence A ({surfs[0].scenario.short_label})",
                options=target_keys,
                format_func=lambda k: by_key[k].label,
                key=tgt_widget_key,
            )
        )
        target_idx = selected_keys.index(chosen_tgt)
    elif cmp_view == "Coupes 2D":
        dvol_opts = list(range(surfs[0].dvol_pts.size))
        iv0 = int(min(dvol_opts, key=lambda idx: abs(float(surfs[0].dvol_pts[idx]))))
        dvol_key = key_prefix + "spot_greeks_3d_slice_dvol"
        if st.session_state.get(dvol_key) not in dvol_opts:
            st.session_state[dvol_key] = iv0
        dvol_idx = int(
            st.select_slider(
                "Choc de volatilité Δσ de la coupe",
                options=dvol_opts,
                format_func=lambda idx: _dvol_label(float(surfs[0].dvol_pts[idx])),
                key=dvol_key,
                help="Choisissez le régime de volatilité de la coupe superposée.",
            )
        )

    ref_surf, target_surf = surfs[0], surfs[target_idx]
    guide = greek_3d_guide(ref_surf, ts, greek, actor=actor, sign=sign)
    cmp_note = compare_reading(surfs, ts, greek)
    st.markdown(
        greek_3d_guide_html(guide, extra_note=cmp_note),
        unsafe_allow_html=True,
    )
    _render_compare_strip(ref_surf, target_surf, greek, sign=sign)

    if cmp_view == "Reliefs 3D":
        fig = compare_3d_figure(surfs, ts, greek, sign=sign, sign_text=sign_text)
    elif cmp_view == "Cartes 2D":
        fig = compare_contours_figure(surfs, ts, greek, sign=sign, sign_text=sign_text)
    elif cmp_view == "Écart (B − A)":
        fig = compare_diff_figure(
            ref_surf, target_surf, ts, greek, sign=sign, sign_text=sign_text
        )
    else:
        fig = compare_slices_figure(
            surfs,
            ts,
            greek,
            dvol_idx=dvol_idx,
            sign=sign,
            sign_text=sign_text,
        )

    plot_chart(
        fig,
        key=compare_chart_key or (chart_key + "_compare"),
        example=compare_example(ref_surf, target_surf, greek, sign=sign, actor=actor),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    table_view(
        compare_table(surfs, greek, sign=sign),
        formats=compare_table_formats(surfs, greek),
    )
    engine_txt = "Rust" if ref_surf.engine == "rust" else "Numba"
    st.caption(
        f"Comparaison CRN synchronisée sur {ref_surf.times.size} instants "
        f"({fr_num(ref_surf.n_paths, 0)} trajectoires antithétiques communes, "
        f"{model}, grille à {ref_surf.steps_per_year} pas par an, moteur {engine_txt}). "
        f"Valeurs en {sign_text}."
    )


def vol_surface_section(model: str, maturity: float) -> None:
    """The implied volatility quotes of the market, read against ``model``."""
    st.markdown(
        section_header_html("🌊", "Surface de volatilité implicite du marché"),
        unsafe_allow_html=True,
    )
    market = get_market()
    vs = surfaces.implied_vol_surface(market)
    _chart(
        vol_surface_figure(vs, model),
        "measure_vol_surface_chart",
        vol_surface_table(vs),
        VOL_SURFACE_FORMATS,
        vol_surface_example(vs),
    )
    with st.container(key="rep_surface_text_measure_vol_surface"):
        if model == "GBM":
            sigma = 100.0 * market.atm_vol(maturity)
            view = (
                f"GBM calibre un plan plat à σ = {_pct(sigma, 1)} pour le "
                "pricing, et découpe son vega par intervalle de maturité sans "
                "voir le skew en strike."
            )
        else:
            view = f"{model}, calibré sur toute la surface, en reproduit la forme."
        reading_line(
            "Les strikes bas portent plus de vol, surtout aux courtes échéances "
            "(le skew). " + view
        )
        st.caption(
            "Cotations du marché synthétique : 9 strikes de 60 à 140\u202f% du spot, "
            "20 échéances de 0,25 à 5 ans."
        )
    render_measure_vol_surface_guide(model)


# --- Backtester ---------------------------------------------------------------------


_KI_INTACT_LABEL = "Barrière KI intacte"
_KI_HIT_LABEL = "Barrière KI déjà touchée"


def _pnl_tone(value: float) -> str:
    if value > 0.05:
        return "gain"
    if value < -0.05:
        return "loss"
    return "neutral"


def stress_surface_section(
    ts: TermSheet,
    hp: HedgePortfolio,
    model: str,
    hedge_key: str,
    *,
    ts_key: str | None = None,
    shocks: dict[str, float] | None = None,
) -> None:
    """Opening 3D stress hero: time-animated Before / After reliefs + live scenario."""
    from streamlit_app.replication.tabs.backtest_studies import (
        DEFAULT_SHOCKS,
        isolated_stress_data,
    )

    active = shocks if shocks is not None else dict(DEFAULT_SHOCKS)
    spot_jump = float(active.get("spot_jump", DEFAULT_SHOCKS["spot_jump"]))
    vol_shock = float(active.get("vol_parallel", DEFAULT_SHOCKS["vol_parallel"]))
    has_ki_regime = (
        ts.kind != "capital_protected" and ts.barrier_monitoring != "maturity"
    )

    st.markdown(
        section_header_html("🏔️", "Stress combiné 3D · Spot × Volatilité"),
        unsafe_allow_html=True,
    )
    with st.expander("⚙️ Paramètres d’affichage du stress", expanded=False):
        view = str(
            st.segmented_control(
                "Vue du stress",
                list(STRESS_VIEWS),
                default=STRESS_VIEW_BEFORE_AFTER,
                key="backtest_stress_view",
                label_visibility="collapsed",
                help=(
                    "Double relief 3D Avant / Après animé dans le temps par "
                    "défaut, relief couvert avec courbes de niveau 2D, ou "
                    "coupes par chocs isolés à t = 0."
                ),
            )
            or STRESS_VIEW_BEFORE_AFTER
        )
        ki_hit0 = False
        if has_ki_regime and view != STRESS_VIEW_ISOLATED:
            ki_choice = str(
                st.segmented_control(
                    "État de la barrière KI",
                    [_KI_INTACT_LABEL, _KI_HIT_LABEL],
                    default=_KI_INTACT_LABEL,
                    key="backtest_stress_ki_regime",
                    help=(
                        "Bascule entre une barrière KI encore intacte et un "
                        "régime où la barrière a déjà été franchie en cours de vie."
                    ),
                )
                or _KI_INTACT_LABEL
            )
            ki_hit0 = ki_choice == _KI_HIT_LABEL

    if view == STRESS_VIEW_ISOLATED:
        fig_iso, ex_iso, tbl_iso, fmt_iso, caption, iso_stats = isolated_stress_data(
            ts, ts_key or fingerprint(ts), hp, model, hedge_key, active
        )
        stat_strip(iso_stats)
        _chart(
            fig_iso,
            "backtest_stress_surface_chart",
            tbl_iso,
            fmt_iso,
            ex_iso,
        )
    else:
        cache_key = f"{hedge_key}|ki={int(ki_hit0)}"
        with st.spinner(f"Stress 3D animé dans le temps sous {model}…"):
            dgrid = _dynamic_stress_grid(cache_key, ts, hp, model, ki_hit0)
        series = dynamic_stress_svc.interpolate_dynamic_stress(
            dgrid, spot_jump, vol_shock
        )
        n0 = float(series.note_pnl[0])
        p0 = float(series.net_pnl[0])
        cush_0 = float(series.cushion[0])
        cush_end = float(series.cushion[-1])
        ti_w = 1 + int(np.argmin(series.net_pnl[1:])) if series.net_pnl.size > 1 else 0
        pw = float(series.net_pnl[ti_w])
        nw = float(series.note_pnl[ti_w])
        tw = fr_years(round(float(dgrid.times[ti_w]), 2))
        aw = int(dgrid.alive_counts[ti_w])
        tot = int(dgrid.total_options)
        n_early = int(dgrid.total_options - int(dgrid.alive_counts[-1]))
        end_t = fr_years(round(float(dgrid.times[-1]), 2))

        stat_strip(
            [
                Stat(
                    "Note seule (t = 0)",
                    f"{fr_signed(n0, 2)}{NNBSP}%",
                    (
                        "Variation instantanée de la position vendeuse du desk "
                        "(−Δ note) au choc actif juste après la mise en place."
                    ),
                    _pnl_tone(n0),
                ),
                Stat(
                    "Net couvert (t = 0)",
                    f"{fr_signed(p0, 2)}{NNBSP}%",
                    (
                        "Résultat net du book couvert à t = 0 "
                        f"(couverture {fr_signed(float(series.hedge_pnl[0]), 2)}{NNBSP}%, "
                        f"amortissement {fr_signed(cush_0, 2)} pt)."
                    ),
                    _pnl_tone(p0),
                ),
                Stat(
                    "Net couvert (pire date)",
                    f"{fr_signed(pw, 2)}{NNBSP}%",
                    (
                        f"Pire tenue au choc actif en cours de vie, atteinte à "
                        f"t = {tw} ({aw}/{tot} options vivantes, note seule "
                        f"{fr_signed(nw, 2)}{NNBSP}%)."
                    ),
                    _pnl_tone(pw),
                ),
                Stat(
                    "Amortissement (t = 0 → fin)",
                    f"{fr_signed(cush_0, 1)} → {fr_signed(cush_end, 1)} pt",
                    (
                        f"Évolution du coussin |Note seule| − |Net couvert| entre "
                        f"t = 0 et t = {end_t} ({n_early}/{tot} options expirant avant T)."
                    ),
                    _pnl_tone(cush_end - cush_0 if abs(cush_end - cush_0) > 0.05 else cush_end),
                ),
            ]
        )

        builder = (
            dynamic_stress_before_after_3d_figure
            if view == STRESS_VIEW_BEFORE_AFTER
            else dynamic_stress_contour_3d_figure
        )
        _chart(
            builder(dgrid, model, spot_jump=spot_jump, vol_shock=vol_shock),
            "backtest_stress_surface_chart",
            dynamic_stress_table(dgrid),
            DYNAMIC_STRESS_3D_FORMATS,
            dynamic_stress_example(dgrid, spot_jump, vol_shock),
        )
        engine_txt = "Rust" if dgrid.engine == "rust" else "Numba"
        ki_note = " Régime barrière KI déjà touchée." if dgrid.ki_hit0 else ""
        caption = (
            f"Stress combiné animé sur {dgrid.times.size} instants sous {model}, "
            f"en{NNBSP}% du nominal ({fr_num(dgrid.n_paths, 0)} trajectoires "
            f"antithétiques CRN, moteur {engine_txt}). Échelle verrouillée sur "
            f"toute l’animation, rouge = perte du desk.{ki_note}"
        )

    with st.container(key="rep_surface_text_backtest_stress_surface"):
        st.caption(caption)
    render_stress_3d_guide(model, ts)
