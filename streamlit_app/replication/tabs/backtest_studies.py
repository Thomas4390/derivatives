"""
Stress table and model-risk matrix of the « Backtester » tab
============================================================

Split from ``tabs/backtest.py`` to keep each module short. The stress reprices
the stored hedge and the note instantly at t = 0 in the build model
(``services.backtest.stress``). Its skew shock maps onto GBM and Heston only,
so under the four other models its slider is disabled and the shock left
out. The model-risk matrix rebuilds one hedge per chosen model (the pair by
default, ``MATRIX_MAX_MODELS`` at most, since it costs N² backtests) with the
default settings and replays each under each model
(``services.backtest.model_risk_matrix``), cached on the term sheet, the mode
and the models only, so a change of the « Couvrir » controls never recomputes
it. Both
are drawn directly by ``tabs/backtest.py``, with the model-risk theory box
under the matrix section.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from backend.hedging import HedgePortfolio
from backend.utils.constants.replication import (
    BACKTEST_N_PATHS,
    STRESS_RHO_MAX,
    STRESS_SKEW_RANGE_PTS,
    STRESS_SPOT_RANGE_PCT,
    STRESS_VOL_RANGE_PTS,
)
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.backtest import (
    MODE_LABELS,
    SHOCK_LABELS,
    STRESS_FORMATS,
    stress_example,
    stress_figure,
    stress_frame,
)
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_signed
from streamlit_app.replication.components.model_picker import model_multiselect
from streamlit_app.replication.components.stat_strip import Stat
from streamlit_app.replication.config.styles import COLORS
from streamlit_app.replication.services import backtest
from streamlit_app.replication.services.models import (
    ALL_MODEL_NAMES,
    DEFAULT_MODEL_PAIR,
)
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "DEFAULT_SHOCKS",
    "MATRIX_MAX_MODELS",
    "SKEW_MODELS",
    "STRESS_PRESETS",
    "STRESS_WIDTHS_PX",
    "book_summary_card",
    "isolated_stress_data",
    "matrix_controls",
    "matrix_models",
    "model_risk",
    "shock_absorption_stat",
    "stress_controls_card",
]

_KEY = "backtest_"
DEFAULT_SHOCKS: dict[str, float] = {
    "vol_parallel": 5.0,
    "skew_steepen": -10.0,
    "spot_jump": -10.0,
}
# (key_suffix, button_label, spot_jump_pct, vol_shock_pts)
STRESS_PRESETS: tuple[tuple[str, str, int, int], ...] = (
    ("crash", "Krach", -20, 10),
    ("rally", "Rallye", 20, -5),
    ("vol", "Vol +8", 0, 8),
    ("neutral", "Neutre", 0, 0),
)
_RHO_TOL = 1e-6
# The skew shock maps onto the GBM and Heston parameters only (backend).
SKEW_MODELS: tuple[str, ...] = ("GBM", "Heston")
# One hedge per model and one replay per pair: the cost grows as N².
MATRIX_MAX_MODELS = 3
_MATRIX_MODELS_KEY = _KEY + "matrix_models"
_MATRIX_INTRO = (
    "Chaque modèle construit sa couverture, rejouée dans le monde de chaque "
    "modèle. Trois modèles au plus, car le calcul croît comme le carré du nombre "
    "de modèles."
)
# Compact pixel widths: every column stays on screen at 1024 px, sidebar open.
STRESS_WIDTHS_PX: dict[str, int] = {
    "Choc": 100,
    "Taille": 60,
    "Δ note": 65,
    "Δ couverture": 95,
    "Net (desk)": 75,
    "Sens": 55,
}


@st.cache_data(show_spinner=False, max_entries=64)
def _stress(
    key: str, _ts: TermSheet, _hp: HedgePortfolio, model: str, shocks: tuple
) -> pd.DataFrame:
    del key
    return backtest.stress(_ts, get_market(), _hp, model, dict(shocks))


@st.cache_data(show_spinner=False, max_entries=64)
def _skew_rho(
    key: str, _ts: TermSheet, model: str, size: float
) -> tuple[float, float] | None:
    del key
    return backtest.skew_rho(_ts, get_market(), model, size)


@st.cache_data(show_spinner=False, max_entries=16)
def _matrix(
    key: str, _ts: TermSheet, mode: str, models: tuple[str, ...]
) -> pd.DataFrame:
    del key
    return backtest.model_risk_matrix(
        _ts,
        get_market(),
        models=models,
        mode=mode,  # type: ignore[arg-type]
    )


def model_risk(ts: TermSheet, ts_key: str, mode: str) -> pd.DataFrame:
    """The cached matrix of ``matrix_models()``, with a spinner (one hedge per
    model and one replay per pair, so N² backtests)."""
    models = matrix_models()
    n = len(models)
    with st.spinner(
        f"Matrice de risque de modèle ({MODE_LABELS[mode].lower()}, {n * n} rejeux)…"
    ):
        return _matrix(ts_key + mode, ts, mode, models)


# --- stress ------------------------------------------------------------------------


def _apply_stress_preset(spot_jump: int, vol_shock: int) -> None:
    """Button callback updating the stress sliders before widget instantiation."""
    st.session_state[_KEY + "shock_spot"] = int(spot_jump)
    st.session_state[_KEY + "shock_vol"] = int(vol_shock)


def _shock_controls(model: str) -> dict[str, float]:
    """The three stress shocks (drawn in the sidebar panel). The skew shock
    maps onto GBM and Heston only, so under the four other models its slider is
    disabled and the shock left out."""
    skew_ok = model in SKEW_MODELS
    spot_key = _KEY + "shock_spot"
    vol_key = _KEY + "shock_vol"
    skew_key = _KEY + "shock_skew"
    st.session_state.setdefault(spot_key, int(DEFAULT_SHOCKS["spot_jump"]))
    st.session_state.setdefault(vol_key, int(DEFAULT_SHOCKS["vol_parallel"]))
    st.session_state.setdefault(skew_key, int(DEFAULT_SHOCKS["skew_steepen"]))
    jump = st.slider(
        "Saut du spot (%)",
        -STRESS_SPOT_RANGE_PCT,
        STRESS_SPOT_RANGE_PCT,
        step=5,
        key=spot_key,
        help="Saut instantané du sous-jacent, en\u202f% du spot.",
    )
    vol = st.slider(
        "Choc de vol (pts)",
        -STRESS_VOL_RANGE_PTS,
        STRESS_VOL_RANGE_PTS,
        key=vol_key,
        help="Choc parallèle de la volatilité implicite, en points.",
    )
    skew = st.slider(
        "Pente du skew (pts)",
        -STRESS_SKEW_RANGE_PTS,
        STRESS_SKEW_RANGE_PTS,
        step=5,
        key=skew_key,
        disabled=not skew_ok,
        help="Points de vol par unité de ln(K/S₀). Négatif = skew plus pentu."
        if skew_ok
        else f"Sans effet sous {model}{NNBSP}: le choc de pente ne se traduit "
        "qu’en paramètres de GBM ou de Heston (ρ).",
    )
    shocks = {"vol_parallel": float(vol), "spot_jump": float(jump)}
    if skew_ok:
        shocks["skew_steepen"] = float(skew)
    return shocks


def stress_controls_card(model: str) -> dict[str, float]:
    """Styled sidebar card with 1-click crisis presets and fine stress sliders."""
    spot_cur = int(
        st.session_state.get(_KEY + "shock_spot", int(DEFAULT_SHOCKS["spot_jump"]))
    )
    vol_cur = int(
        st.session_state.get(_KEY + "shock_vol", int(DEFAULT_SHOCKS["vol_parallel"]))
    )
    badge = f"{spot_cur:+d}{NNBSP}% / {vol_cur:+d} pts"
    active_slug = next(
        (
            slug
            for slug, _, s_val, v_val in STRESS_PRESETS
            if s_val == spot_cur and v_val == vol_cur
        ),
        None,
    )
    if active_slug is not None:
        st.html(
            "<style>"
            f'section[data-testid="stSidebar"] .st-key-backtest_preset_{active_slug} button {{'
            f"background: {COLORS['primary']}!important; color: {viz.WHITE}!important;"
            f"border-color: {COLORS['primary_dark']}!important;"
            "box-shadow: 0 2px 6px rgba(13, 148, 136, 0.24)!important;}"
            "</style>"
        )
    with st.container(key="rep_backtest_cfg_stress"):
        st.markdown(
            '<div class="rep-cfg-head">'
            '<span class="rep-cfg-title">Scénario de stress actif</span>'
            f'<span class="rep-cfg-badge">{badge}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        for row_idx in range(0, len(STRESS_PRESETS), 2):
            c1, c2 = st.columns(2, gap="small", vertical_alignment="bottom")
            for col, (slug, label, s_val, v_val) in zip(
                (c1, c2), STRESS_PRESETS[row_idx : row_idx + 2], strict=True
            ):
                with col:
                    st.button(
                        label,
                        key=_KEY + f"preset_{slug}",
                        width="stretch",
                        help=f"Saut {s_val:+d}{NNBSP}% / vol {v_val:+d} pts",
                        on_click=_apply_stress_preset,
                        args=(s_val, v_val),
                    )
        st.markdown('<div class="rep-cfg-divider"></div>', unsafe_allow_html=True)
        shocks = _shock_controls(model)
    return shocks


def _rho_note(ts: TermSheet, ts_key: str, model: str, skew: float | None) -> str:
    if skew is None:
        return (
            f"Sous {model}, pas de choc de pente{NNBSP}: il ne se traduit qu’en "
            "paramètres de GBM ou de Heston."
        )
    rho = _skew_rho(ts_key + model, ts, model, skew)
    if rho is None:
        return "Sous GBM, la vol plate ne voit pas le skew : Δ note nul."
    before, after = rho
    capped = abs(abs(after) - STRESS_RHO_MAX) < _RHO_TOL
    text = (
        f"Sous Heston, la pente passe par ρ, de {fr_num(before, 3)} à "
        f"{fr_num(after, 3)}, ρ borné à ±{fr_num(STRESS_RHO_MAX, 3)}"
    )
    return text + (", atteint ici." if capped else ".")


_MODE_BADGES: dict[str, str] = {
    "Construction manuelle": "Manuel",
    "Appariement des buckets": "Buckets",
    "Variance minimale": "Variance min.",
}


def book_summary_card(
    model: str,
    mode_label: str,
    n_options: int,
    cost_pct: float,
    underlying_qty: float = 0.0,
) -> None:
    """Compact 2x2 sidebar summary card for the active hedged book from Couvrir."""
    badge_txt = _MODE_BADGES.get(mode_label, mode_label)
    dot_color = (
        viz.color_for(model) if model in viz.ENTITY_COLORS else COLORS["primary"]
    )
    opt_word = "option" if n_options == 1 else "options"
    if abs(underlying_qty) >= 0.005:
        port_txt = f"{n_options} opt. · {fr_signed(underlying_qty, 2)} S"
    else:
        port_txt = f"{n_options} {opt_word}"
    status_html = ""
    if n_options == 0:
        if abs(underlying_qty) >= 0.005:
            msg = "Sans option\u202f: seul le sous-jacent couvre le delta."
        else:
            msg = "Note nue\u202f: aucune couverture active."
        status_html = (
            f'<div class="rep-bt-status rep-bt-status-warn">{html.escape(msg)}</div>'
        )
    with st.container(key="rep_backtest_cfg_book"):
        st.markdown(
            '<div class="rep-cfg-head">'
            '<span class="rep-cfg-title">Book rejoué</span>'
            f'<span class="rep-cfg-badge">{html.escape(badge_txt)}</span>'
            "</div>"
            '<div class="rep-bt-grid">'
            '<div class="rep-bt-tile">'
            '<span class="rep-bt-k">Modèle</span>'
            f'<span class="rep-bt-v"><span class="rep-bt-dot" style="background:{dot_color}"></span>{html.escape(model)}</span>'
            "</div>"
            '<div class="rep-bt-tile">'
            '<span class="rep-bt-k">Portefeuille</span>'
            f'<span class="rep-bt-v rep-bt-v-mono" title="{html.escape(port_txt)}" '
            'style="white-space:normal;overflow:visible;text-overflow:clip;overflow-wrap:break-word;font-size:0.74rem;line-height:1.25">'
            f"{html.escape(port_txt)}</span>"
            "</div>"
            '<div class="rep-bt-tile">'
            '<span class="rep-bt-k">Coût initial</span>'
            f'<span class="rep-bt-v rep-bt-v-mono">{html.escape(fr_num(cost_pct, 2) + NNBSP + "%")}</span>'
            "</div>"
            '<div class="rep-bt-tile">'
            '<span class="rep-bt-k">Trajectoires</span>'
            f'<span class="rep-bt-v rep-bt-v-mono">{html.escape(fr_num(BACKTEST_N_PATHS, 0))}</span>'
            "</div>"
            "</div>"
            f"{status_html}",
            unsafe_allow_html=True,
        )


_ABSORPTION_MIN_SHOCK_PCT = 0.25


def shock_absorption_stat(
    note_pnl: float,
    net_pnl: float,
    *,
    label: str = "Choc absorbé",
    extra_note: str = "",
) -> Stat:
    """Single-figure pedagogical KPI for the share of shock absorbed by the hedge.

    Returns ``(1 - |net| / |note|) * 100 %`` when the bare note moves by at
    least ``_ABSORPTION_MIN_SHOCK_PCT`` (in % of notional), else ``—`` so a
    near-neutral scenario never produces a misleading ratio.
    """
    abs_note = abs(float(note_pnl))
    abs_net = abs(float(net_pnl))
    cushion = abs_note - abs_net
    suffix = f" {extra_note}" if extra_note else ""
    if abs_note < _ABSORPTION_MIN_SHOCK_PCT:
        return Stat(
            label,
            "—",
            (
                f"Impact quasi nul sur la note seule ({fr_signed(note_pnl, 2)}{NNBSP}%)"
                f"{NNBSP}: aucun choc significatif à amortir.{suffix}"
            ),
            "neutral",
        )
    pct = 100.0 * cushion / abs_note
    if pct >= 0.0:
        value = f"{fr_num(pct, 0)}{NNBSP}%"
        tone = "gain" if pct >= 50.0 else "neutral"
        help_txt = (
            f"Part du choc initial absorbée par la couverture "
            f"({fr_num(cushion, 2)} pt neutralisés sur {fr_num(abs_note, 2)} pt).{suffix}"
        )
    else:
        value = f"< −999{NNBSP}%" if pct < -999.0 else f"{fr_signed(pct, 0)}{NNBSP}%"
        tone = "loss"
        help_txt = (
            f"Valeur négative{NNBSP}: la couverture amplifie le choc de "
            f"{fr_num(-cushion, 2)} pt au lieu de l’amortir.{suffix}"
        )
    return Stat(label, value, help_txt, tone)


def isolated_stress_data(
    ts: TermSheet,
    ts_key: str,
    hp: HedgePortfolio,
    model: str,
    hedge_key: str,
    shocks: dict[str, float],
) -> tuple[object, str, pd.DataFrame, dict[str, str], str, list[Stat]]:
    """Build the 1D isolated-shock figure, example, table, caption and KPI strip."""
    with st.spinner("Stress isolé du book…"):
        raw = _stress(hedge_key, ts, hp, model, tuple(sorted(shocks.items())))
    order = {name: i for i, name in enumerate(DEFAULT_SHOCKS)}
    raw = raw.sort_values("shock", key=lambda s: s.map(order)).reset_index(drop=True)
    scale = 100.0 / float(ts.notional) if float(ts.notional) > 0.0 else 1.0
    fig = stress_figure(raw, shocks, model, notional=ts.notional)
    example = stress_example(raw, shocks, notional=ts.notional)
    table = stress_frame(raw, shocks, notional=ts.notional)
    caption = (
        f"Chocs isolés à t = 0 sous {model}, en{NNBSP}% du nominal. "
        f"Net = −Δ note + Δ couverture{NNBSP}: positif, le desk gagne. "
        + _rho_note(ts, ts_key, model, shocks.get("skew_steepen"))
    )
    net = scale * raw.net.to_numpy(dtype=float)
    idx = int(np.argmax(np.abs(net))) if net.size else 0
    dom = SHOCK_LABELS[str(raw.shock.iloc[idx])] if len(raw) else "Choc isolé"
    note_pnl = scale * float(-raw.note_value_change.iloc[idx]) if len(raw) else 0.0
    hedge_pnl = scale * float(raw.hedge_value_change.iloc[idx]) if len(raw) else 0.0
    net_pnl = float(net[idx]) if net.size else 0.0
    note_tone = (
        "gain" if note_pnl > 0.05 else ("loss" if note_pnl < -0.05 else "neutral")
    )
    net_tone = "gain" if net_pnl > 0.05 else ("loss" if net_pnl < -0.05 else "neutral")
    iso_stats = [
        Stat(
            f"Note seule ({dom.lower()})",
            f"{fr_signed(note_pnl, 2)}{NNBSP}%",
            "Variation instantanée de la position vendeuse du desk (−Δ note) sur le choc isolé dominant.",
            note_tone,
        ),
        Stat(
            f"Couverture ({dom.lower()})",
            f"{fr_signed(hedge_pnl, 2)}{NNBSP}%",
            "Contribution instantanée des options et du sous-jacent (+Δ couverture) sur ce choc isolé.",
        ),
        Stat(
            "Net desk (choc dominant)",
            f"{fr_signed(net_pnl, 2)}{NNBSP}%",
            "Résultat net instantané du book couvert (−Δ note + Δ couverture) sur le choc isolé dominant.",
            net_tone,
        ),
        shock_absorption_stat(note_pnl, net_pnl, label="Choc absorbé"),
    ]
    return fig, example, table, STRESS_FORMATS, caption, iso_stats


# --- model-risk helpers (service cache & controls) ---------------------------------


def matrix_models() -> tuple[str, ...]:
    """Models of the matrix, as picked (``ALL_MODEL_NAMES`` order), else the pair."""
    picked = st.session_state.get(_MATRIX_MODELS_KEY) or ()
    chosen = tuple(m for m in ALL_MODEL_NAMES if m in picked)
    return chosen or tuple(DEFAULT_MODEL_PAIR)


def matrix_controls() -> str:
    """Mode and models of the matrix hedges."""
    mode = st.radio(
        "Couverture de la matrice",
        list(MODE_LABELS),
        format_func=MODE_LABELS.__getitem__,
        key=_KEY + "matrix_mode",
        horizontal=True,
    )
    model_multiselect(
        "Modèles de la matrice",
        key=_MATRIX_MODELS_KEY,
        intro=_MATRIX_INTRO,
        max_models=MATRIX_MAX_MODELS,
    )
    return str(mode)
