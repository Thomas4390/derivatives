"""
Onglet « Structurer »
=====================

Interactive term sheet (six presets), then one purpose per section:

- how the note lives (``tabs/journeys.py``): one typical path per outcome,
  animated with its story and ledger, the N paths coloured by outcome (N in
  the sidebar), and the capital at maturity split into bond and option,
- the note seen by the investor: one stat strip (life, return, capital loss)
  and where the note ends (a call at each date, par or a loss at maturity),
  the call probability by date behind « Approfondir »,
- value and decomposition: one stat strip, the target-margin solver on one
  line with its « Appliquer ce coupon » button, the issuer cascade from the
  bricks to the issue price (the redemption profile lives in the first
  section, under the simulated payoffs),
- the note value surface V(S, τ) (``tabs/surfaces.py``) behind « Approfondir »,
- the model-risk reading, the chosen model against GBM (Heston when GBM is
  chosen), on the prices the tab already computed.

Each chart carries an example that reads one of its points in numbers. The
tab asks no question: each reading is a computed sentence shown directly.

The stage stores the valid ``TermSheet`` with ``fingerprint(ts)``. The pricing
model and the funding spread chosen here only drive this tab's figures and stay
out of the hash, so switching them never marks the later stages stale. An
invalid term sheet is never stored: its French messages are shown and the
stage keeps the last valid sheet.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import html
from typing import Any

import numpy as np
import streamlit as st

from backend.utils.constants.replication import (
    ISSUER_FUNDING_SPREAD_DEFAULT,
    ISSUER_FUNDING_SPREAD_MAX_BP,
    ISSUER_FUNDING_SPREAD_STEP_BP,
    PRICER_DEFAULT_PATHS,
    PRICING_Z_95,
    STRUCTURE_PREVIEW_PATHS,
    TERMSHEET_MAX_MATURITY,
)
from backend.utils.constants.time import OBSERVATION_PERIODS
from backend.utils.logging import get_logger
from streamlit_app.i18n.catalog_replication import REPLICATION_FR_TO_EN
from streamlit_app.replication.charts.anatomy_compare import (
    ANATOMY_COMPARE_TABLE_FORMATS,
    ANATOMY_COMPARE_VIEWS,
    anatomy_compare_bricks_figure,
    anatomy_compare_curves_figure,
    anatomy_compare_example,
    anatomy_compare_table,
    anatomy_compare_trajectory_figure,
)
from streamlit_app.replication.charts.anatomy_dynamic import (
    ANATOMY_TABLE_FORMATS,
    BALANCE_TABLE_FORMATS,
    TIME_TRAJECTORY_TABLE_FORMATS,
    WATERFALL_TABLE_FORMATS,
    anatomy_animated_example,
    anatomy_animated_figure,
    anatomy_animated_table,
    anatomy_time_trajectory_example,
    anatomy_time_trajectory_figure,
    anatomy_time_trajectory_table,
    funding_balance_animated_example,
    funding_balance_animated_figure,
    funding_balance_animated_table,
    issuer_waterfall_animated_example,
    issuer_waterfall_animated_figure,
    issuer_waterfall_animated_table,
)
from streamlit_app.replication.charts.viz import STREAMLIT_CHART_KWARGS
from streamlit_app.replication.components.chart_help import plot_chart
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.components.model_picker import model_select
from streamlit_app.replication.components.pedagogy import (
    render_structure_overview,
    render_structure_value_guide,
)
from streamlit_app.replication.components.predict import reading_line
from streamlit_app.replication.components.sidebar import (
    SUMMARY,
    active_note_card,
    panel,
    panel_note,
)
from streamlit_app.replication.components.stat_strip import (
    Stat,
    stat_strip,
)
from streamlit_app.replication.components.table_view import table_view
from streamlit_app.replication.components.theory import theory_box
from streamlit_app.replication.config.styles import section_header_html
from streamlit_app.replication.services import pricing
from streamlit_app.replication.services.anatomy_evolution import (
    AnatomyEvolution,
    anatomy_evolution,
    anchor_inception,
    scenarios_for,
    selectable_spots_for_sheet,
)
from streamlit_app.replication.services.investor import (
    InvestorView,
    investor_view,
)
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.state import ReplicationState, fingerprint
from streamlit_app.replication.services.termsheet import (
    ALL_PRESETS,
    BARRIER_MONITORINGS,
    DECREMENT_MODES,
    REAL_NOTES,
    TermSheet,
    effective_frequency,
)
from streamlit_app.replication.tabs.journeys import journeys_section
from streamlit_app.replication.tabs.surfaces import structure_3d_section

logger = get_logger(__name__)

__all__ = ["FREQUENCY_LABELS", "render"]

FREQUENCY_LABELS: dict[str, str] = {
    "monthly": "mensuelle",
    "quarterly": "trimestrielle",
    "semi_annual": "semestrielle",
    "annual": "annuelle",
}
MONITORING_LABELS: dict[str, str] = {
    "continuous": "Continue (chaque jour)",
    "discrete": "Aux dates d’observation",
    "maturity": "À l’échéance (européenne)",
}
DECREMENT_LABELS: dict[str, str] = {
    "none": "Standard (sans décrément)",
    "percent": "Décrément en pourcentage (AR)",
    "points": "Décrément en points fixes (AR)",
}
KIND_LABELS: dict[str, str] = {
    "phoenix": "Coupon conditionnel, rappel anticipé, capital exposé sous la barrière KI.",
    "reverse_convertible": "Coupon fixe, capital exposé si la barrière KI est touchée.",
    "capital_protected": "Nominal rendu à maturité, plus une participation plafonnée.",
}

_KEY = "structure_"
_PRESET_KEY = _KEY + "preset"
_ACTIVE_PRESET_STORE = _KEY + "active_preset"
_MODEL_KEY = _KEY + "model"
_SPREAD_KEY = _KEY + "funding_spread_bp"
_COUPON_KEY = _KEY + "coupon_rate"
_MARGIN_KEY = _KEY + "target_margin"
# Non-widget mirror of the margin: Streamlit drops the state of a widget that is
# not rendered in a run (invalid sheet, capital protected note).
_MARGIN_STORE = _KEY + "target_margin_value"
_DEFAULT_MARGIN_PCT = 2.0
VALUE_VIEW_ANATOMY = "Équation en briques"
VALUE_VIEW_WATERFALL = "Cascade émetteur"
VALUE_VIEW_BALANCE = "Balance financement"
VALUE_VIEW_TRAJECTORY = "Trajectoire temporelle"
VALUE_VIEWS: tuple[str, str, str, str] = (
    VALUE_VIEW_ANATOMY,
    VALUE_VIEW_WATERFALL,
    VALUE_VIEW_BALANCE,
    VALUE_VIEW_TRAJECTORY,
)
ANATOMY_MODE_SINGLE = "Un scénario"
ANATOMY_MODE_COMPARE = "Comparer"
ANATOMY_MODES: tuple[str, str] = (ANATOMY_MODE_SINGLE, ANATOMY_MODE_COMPARE)
_ANATOMY_MODE_KEY = _KEY + "anatomy_mode"
_SCENARIO_KEY = _KEY + "anatomy_scenario"
_COMPARE_SCENARIOS_KEY = _KEY + "anatomy_compare_scenarios"
_COMPARE_VIEW_KEY = _KEY + "anatomy_compare_view"
_SPOT_KEY = _KEY + "anatomy_spot_pct"


@dataclasses.dataclass(frozen=True)
class _PctField:
    label: str
    low: float
    high: float
    step: float
    help: str


_PCT_FIELDS: dict[str, _PctField] = {
    "coupon_rate": _PctField(
        "Coupon annuel (%)",
        0.0,
        50.0,
        0.25,
        "Taux annuel, versé au prorata de la période.",
    ),
    "autocall_trigger": _PctField(
        "Rappel (% spot)",
        50.0,
        150.0,
        1.0,
        "La note est remboursée par anticipation si le sous-jacent finit une date "
        "d’observation au-dessus de ce seuil.",
    ),
    "coupon_barrier": _PctField(
        "Seuil coupon (% spot)",
        0.0,
        150.0,
        1.0,
        "Le coupon de la date est versé si le sous-jacent est au-dessus de ce niveau.",
    ),
    "ki_barrier": _PctField(
        "Barrière KI (% spot)",
        1.0,
        100.0,
        1.0,
        "Sous cette barrière, le put down-and-in vendu par l’investisseur s’active.",
    ),
    "participation_rate": _PctField(
        "Participation (%)",
        0.0,
        300.0,
        5.0,
        "Part de la hausse du sous-jacent reversée à maturité, jusqu’au plafond.",
    ),
}
_FIELDS_BY_KIND: dict[str, tuple[str, ...]] = {
    "phoenix": (
        "coupon_rate",
        "autocall_trigger",
        "coupon_barrier",
        "ki_barrier",
        "memory_coupon",
    ),
    "reverse_convertible": ("coupon_rate", "ki_barrier"),
    "capital_protected": ("participation_rate",),
}


# --- term sheet widgets ----------------------------------------------------------


def _resolve_preset_key(raw: str) -> str | None:
    """Resolve a canonical FR or translated EN preset label to ``ALL_PRESETS``."""
    if raw in ALL_PRESETS:
        return raw
    for key in ALL_PRESETS:
        if REPLICATION_FR_TO_EN.translate(key) == raw:
            return key
    return None


def _load_preset() -> None:
    """Write the selected preset into the widget keys (preset ``on_change``)."""
    raw = st.session_state.get(_PRESET_KEY)
    if raw is None:
        return
    canonical = _resolve_preset_key(str(raw))
    if canonical is None:
        return
    if raw != canonical:
        st.session_state[_PRESET_KEY] = canonical
    if (
        canonical == st.session_state.get(_ACTIVE_PRESET_STORE)
        and (_KEY + "maturity") in st.session_state
    ):
        return
    ts = ALL_PRESETS[canonical]
    st.session_state[_KEY + "maturity"] = ts.maturity
    st.session_state[_KEY + "frequency"] = ts.observation_frequency
    st.session_state[_KEY + "monitoring"] = ts.barrier_monitoring
    st.session_state[_KEY + "memory_coupon"] = ts.memory_coupon
    st.session_state[_KEY + "first_call_time"] = ts.first_call_time
    st.session_state[_KEY + "decrement_mode"] = ts.decrement_mode
    st.session_state[_KEY + "decrement_rate"] = round(100.0 * ts.decrement_rate, 6)
    for name in _PCT_FIELDS:
        st.session_state[_KEY + name] = round(100.0 * getattr(ts, name), 6)
    st.session_state[_ACTIVE_PRESET_STORE] = canonical


def _term_sheet_inputs(preset: TermSheet, spot: float) -> TermSheet:
    """Draw the editable fields of ``preset`` (sidebar, two per row) and return
    the edited sheet."""
    fields = _FIELDS_BY_KIND[preset.kind]
    if preset.kind == "capital_protected":
        maturity = st.number_input(
            "Maturité (ans)",
            min_value=0.25,
            max_value=float(TERMSHEET_MAX_MATURITY),
            step=0.25,
            format="%.2f",
            key=_KEY + "maturity",
            help="Grille trimestrielle, de 0,25 à 5 ans, comme la surface de volatilité.",
        )
        frequency = preset.observation_frequency
    else:
        left, right = st.columns([0.92, 1.28], vertical_alignment="bottom")
        with left:
            maturity = st.number_input(
                "Maturité (ans)",
                min_value=0.25,
                max_value=float(TERMSHEET_MAX_MATURITY),
                step=0.25,
                format="%.2f",
                key=_KEY + "maturity",
                help="Grille trimestrielle, de 0,25 à 5 ans, comme la surface de volatilité.",
            )
        with right:
            frequency = st.selectbox(
                "Observation",
                list(OBSERVATION_PERIODS),
                format_func=FREQUENCY_LABELS.__getitem__,
                key=_KEY + "frequency",
                help="Fréquence des dates d’observation (coupon, rappel).",
            )
    values: dict[str, object] = {}
    numeric = [name for name in fields if name != "memory_coupon"]
    for i in range(0, len(numeric), 2):
        for col, name in zip(
            st.columns(2, vertical_alignment="bottom"),
            numeric[i : i + 2],
            strict=False,
        ):
            spec = _PCT_FIELDS[name]
            with col:
                pct = st.number_input(
                    spec.label,
                    min_value=spec.low,
                    max_value=spec.high,
                    step=spec.step,
                    format="%.2f",
                    key=_KEY + name,
                    help=spec.help,
                )
            values[name] = round(float(pct), 6) / 100.0
    if preset.kind == "phoenix":
        if _KEY + "first_call_time" not in st.session_state:
            st.session_state[_KEY + "first_call_time"] = preset.first_call_time
        values["first_call_time"] = float(
            st.number_input(
                "Premier rappel (ans)",
                min_value=0.0,
                max_value=float(TERMSHEET_MAX_MATURITY),
                step=0.25,
                format="%.2f",
                key=_KEY + "first_call_time",
                help="Période initiale sans rappel anticipé (0\u202f: rappel possible "
                "dès la première date d’observation).",
            )
        )
    if preset.kind != "capital_protected":
        values["barrier_monitoring"] = str(
            st.selectbox(
                "Suivi barrière KI",
                list(BARRIER_MONITORINGS),
                format_func=MONITORING_LABELS.__getitem__,
                key=_KEY + "monitoring",
                help="Continue : chaque jour. Dates d’observation : aux dates "
                "de coupon. Échéance : barrière européenne (standard BNC).",
            )
        )
    if "memory_coupon" in fields:
        values["memory_coupon"] = st.toggle(
            "Coupon à mémoire",
            key=_KEY + "memory_coupon",
            help="Un coupon manqué est rattrapé à la première date où la "
            "barrière de coupon est franchie.",
        )
    if _KEY + "decrement_mode" not in st.session_state:
        st.session_state[_KEY + "decrement_mode"] = preset.decrement_mode
    with st.expander("Indice AR et décrément", expanded=False):
        dec_mode = str(
            st.selectbox(
                "Indice / Décrément AR",
                list(DECREMENT_MODES),
                format_func=DECREMENT_LABELS.__getitem__,
                key=_KEY + "decrement_mode",
                help="Un indice à rendement ajusté (AR) réinvestit les dividendes puis "
                "soustrait un décrément fixe annuel, en pourcentage ou en points fixes.",
            )
        )
        values["decrement_mode"] = dec_mode
        if dec_mode != "none":
            if _KEY + "decrement_rate" not in st.session_state:
                st.session_state[_KEY + "decrement_rate"] = round(
                    100.0 * preset.decrement_rate, 6
                )
            dec_pct = st.number_input(
                "Décrément annuel (%)",
                min_value=0.0,
                max_value=25.0,
                step=0.25,
                format="%.2f",
                key=_KEY + "decrement_rate",
                help="Déduction annuelle de l’indice AR, exprimée en\u202f% du niveau "
                "courant (pourcentage) ou en\u202f% du spot initial S₀ (points fixes).",
            )
            values["decrement_rate"] = round(float(dec_pct) / 100.0, 8)
        else:
            values["decrement_rate"] = 0.0
    panel_note(f"Spot initial {fr_num(spot)}, fixé par le marché synthétique.")
    return dataclasses.replace(
        preset,
        maturity=float(maturity),
        observation_frequency=str(frequency),
        **values,
    )


def _frequency_note(ts: TermSheet) -> None:
    """One line in the panel when the maturity forces a coarser frequency."""
    requested = ts.observation_frequency
    try:
        effective = effective_frequency(ts.maturity, requested)
    except ValueError:
        return
    if effective != requested:
        panel_note(
            f"Fréquence effective {FREQUENCY_LABELS[effective]} (demandée\u202f: "
            f"{FREQUENCY_LABELS[requested]})\u202f: une seule date, à maturité."
        )


# --- cached computations -------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=64)
def _price(key: str, _ts: TermSheet, model: str) -> pricing.PriceResult:
    """Preview price (R31, ``STRUCTURE_PREVIEW_PATHS``), memoised on ``key``
    (fingerprint of the sheet)."""
    del key
    return pricing.price(_ts, get_market(), model, STRUCTURE_PREVIEW_PATHS)


@st.cache_data(show_spinner=False, max_entries=64)
def _issuer(
    key: str, _ts: TermSheet, model: str, spread_bp: float
) -> pricing.IssuerView:
    """Issuer view of the preview (same paths as ``_price``), memoised on
    ``key``, the model and the funding spread."""
    del key
    return pricing.issuer_view(
        _ts, get_market(), model, spread_bp / 1e4, STRUCTURE_PREVIEW_PATHS
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _investor(key: str, _ts: TermSheet, model: str) -> InvestorView:
    """Investor view of the preview (same paths as ``_price``)."""
    del key
    return investor_view(_ts, get_market(), model, STRUCTURE_PREVIEW_PATHS)


@st.cache_data(show_spinner=False, max_entries=64)
def _anatomy_evo(
    key: str,
    _ts: TermSheet,
    model: str,
    scenario_key: str,
    spread_bp: float,
) -> AnatomyEvolution:
    """Dynamic anatomy evolution cached on sheet, model, scenario and spread."""
    del key
    return anatomy_evolution(
        _ts,
        get_market(),
        model,
        scenario_key,
        funding_spread=spread_bp / 1e4,
    )


# --- investor ---------------------------------------------------------------------------


def _plot(fig, key: str, example: str) -> None:
    """``plot_chart`` with the app's chart options and the example line."""
    plot_chart(fig, key=key, example=example, **STREAMLIT_CHART_KWARGS)


def _loss_reading(ts: TermSheet, inv: InvestorView) -> str:
    """One reading line: the measure, the capital loss and the barrier."""
    measure = (
        f"Sous la mesure risque neutre ({inv.model}, {fr_num(inv.n_paths, 0)} "
        "trajectoires, l’indice croît au taux sans risque)"
    )
    if ts.kind == "capital_protected":
        if ts.protection_level >= 1.0 - 1e-9 and inv.loss_probability <= 0.0:
            return (
                f"{measure}, aucune trajectoire ne perd de capital\u202f: la note "
                f"rend {fr_pct(ts.protection_level, 0)} du nominal à "
                "l’échéance. Le risque se loge dans le rendement, pas dans le "
                "capital."
            )
        max_loss = max(0.0, 1.0 - ts.protection_level)
        return (
            f"{measure}, {fr_pct(inv.loss_probability, 1)} des trajectoires "
            f"perdent du capital\u202f: le plancher garanti est limité à "
            f"{fr_pct(ts.protection_level, 0)} du nominal (perte maximale de "
            f"{fr_pct(max_loss, 0)} à l’échéance)."
        )
    called = (
        # The sum of the dated calls, as in the outcome chart's title.
        f" La note est rappelée dans {fr_pct(float(inv.call_prob_by_date.sum()), 1)}"
        " des cas, "
        "souvent avant que la barrière ne compte."
        if ts.kind == "phoenix"
        else " Cette note n’a pas de rappel anticipé et vit jusqu’à l’échéance."
    )
    if ts.barrier_monitoring == "maturity":
        trigger_txt = (
            f"l’indice finit à ou sous la barrière de {fr_pct(ts.ki_barrier, 0)} "
            "à l’échéance."
        )
    elif ts.barrier_monitoring == "discrete":
        trigger_txt = (
            f"l’indice passe sous la barrière de {fr_pct(ts.ki_barrier, 0)} "
            "à une date d’observation et finit sous son niveau initial."
        )
    else:
        trigger_txt = (
            f"l’indice touche la barrière de {fr_pct(ts.ki_barrier, 0)} "
            "et finit sous son niveau initial."
        )
    return (
        f"{measure}, {fr_pct(inv.loss_probability, 1)} des trajectoires perdent "
        f"du capital\u202f: {trigger_txt}" + called
    )


def _investor_stats(inv: InvestorView) -> list[Stat]:
    """Life, return, loss probability and size: the investor's four figures."""
    loss = inv.mean_loss_given_loss
    tone = "loss" if inv.loss_probability > 0.0 else "neutral"
    return [
        Stat(
            "Durée de vie espérée",
            fr_years(round(inv.expected_life, 2)),
            help="Durée moyenne de la note jusqu’au rappel anticipé ou à l’échéance.",
        ),
        Stat(
            "Rendement annuel moyen",
            fr_pct(inv.mean_annual_return, 2),
            help="Moyenne, sur les trajectoires, du rendement annualisé simple : "
            "(coupons + remboursement) / nominal − 1, divisé par la durée de vie. "
            "Non actualisé, sous la mesure risque neutre, une hypothèse prudente "
            "pour un indice actions dont la dérive réelle porte une prime de risque.",
        ),
        Stat(
            "Probabilité de perte",
            fr_pct(inv.loss_probability, 1),
            help="Probabilité que le capital remboursé soit inférieur au nominal, "
            "coupons non compris.",
            tone=tone,
        ),
        Stat(
            "Perte moyenne si perte",
            "aucune" if not np.isfinite(loss) else fr_pct(loss, 1),
            help="Perte moyenne de capital, en\u202f% du nominal, sur les seules "
            "trajectoires qui perdent.",
            tone=tone,
        ),
    ]


def _fair_coupon_cap_warning(fair_rate: float) -> str | None:
    """Explicit French warning when the solved coupon exceeds the input cap."""
    field = _PCT_FIELDS["coupon_rate"]
    if 100.0 * fair_rate > field.high + 1e-9:
        return (
            f"Le coupon équitable ({fr_pct(fair_rate, 2)}) dépasse le plafond "
            f"de saisie ({fr_num(field.high, 0)}{NNBSP}%). La marge visée ne "
            "peut pas être atteinte dans cette borne."
        )
    return None


def _value_stats(
    view: pricing.IssuerView,
    ts: TermSheet,
    *,
    fair_rate: float | None = None,
    margin_pct: float | None = None,
) -> list[Stat]:
    """Estimated value, margin, fair coupon, replication cost, funding and CI."""
    scale = 100.0 / float(ts.notional)
    est_pct = scale * view.estimated_value
    margin_val_pct = scale * view.issuer_margin
    rf_pct = scale * view.risk_free_value
    funding_pct = scale * view.funding_benefit
    se_pct = scale * view.estimated_std_error
    spread_bp = 1e4 * view.funding_spread
    stats = [
        Stat(
            "Valeur estimée",
            fr_num(est_pct) + NNBSP + "%",
            help="Flux de la note actualisés au taux de financement de l’émetteur "
            f"(taux sans risque + {fr_num(spread_bp, 0)} pb), en\u202f% du nominal. "
            "C’est la valeur estimée que l’ACVM (Avis 44-305) exige en page "
            f"couverture. Aperçu {view.model} à {fr_num(view.n_paths, 0)} "
            "trajectoires.",
        ),
        Stat(
            "Marge émetteur",
            fr_num(margin_val_pct) + NNBSP + "%",
            help="Prix d’émission − valeur estimée, en\u202f% du nominal. Elle paie "
            "la distribution, la couverture et le profit de l’émetteur. Négative, "
            "la note vaut plus que son prix.",
        ),
    ]
    if fair_rate is not None and margin_pct is not None:
        target = 100.0 - margin_pct
        cap_note = ""
        field = _PCT_FIELDS["coupon_rate"]
        if 100.0 * fair_rate > field.high + 1e-9:
            cap_note = (
                f" Dépasse le plafond de saisie ({fr_num(field.high, 0)}{NNBSP}%)."
            )
        stats.append(
            Stat(
                "Coupon équitable",
                fr_pct(fair_rate, 2),
                help=f"{fr_signed(100 * (fair_rate - ts.coupon_rate), 2)} pt par "
                f"rapport au coupon saisi. Taux annuel sous {view.model} qui "
                f"donne une valeur estimée de {fr_num(target)}{NNBSP}% (marge "
                f"visée de {fr_num(margin_pct, 2)}\u202f%, réglée dans le panneau "
                f"latéral).{cap_note}",
            )
        )
    stats.extend(
        [
            Stat(
                "Coût de réplication",
                fr_num(rf_pct) + NNBSP + "%",
                help="Valeur des briques actualisées au taux sans risque, en\u202f% du "
                "nominal : ce que coûte la note au desk qui la réplique.",
            ),
            Stat(
                "Financement",
                fr_signed(-funding_pct) + " pt",
                help="Ajustement négatif appliqué au coût de réplication pour "
                "obtenir la valeur estimée (actualisation au taux sans risque "
                f"+ {fr_num(spread_bp, 0)}{NNBSP}pb), en points de\u202f% du nominal. "
                "Cet écart réduit la valeur estimée et augmente d’autant la marge "
                "de l’émetteur.",
            ),
            Stat(
                "IC à 95 %",
                f"± {fr_num(PRICING_Z_95 * se_pct)} pt",
                help="Demi-largeur de l’intervalle de confiance à 95 % de la valeur "
                "estimée, 1,96 erreur type, en points de\u202f% du nominal.",
            ),
        ]
    )
    return stats


def _apply_coupon(rate: float) -> None:
    """Write the solved coupon into the coupon field (button ``on_click``)."""
    field = _PCT_FIELDS["coupon_rate"]
    st.session_state[_COUPON_KEY] = round(
        min(max(100.0 * rate, field.low), field.high), 2
    )


def _margin_input() -> float:
    """Target issuer margin in % of notional (drawn in the sidebar panel)."""
    if _MARGIN_KEY not in st.session_state:
        st.session_state[_MARGIN_KEY] = st.session_state.get(
            _MARGIN_STORE, _DEFAULT_MARGIN_PCT
        )

    def _remember() -> None:
        st.session_state[_MARGIN_STORE] = st.session_state[_MARGIN_KEY]

    return float(
        st.number_input(
            "Marge visée (% du nominal)",
            min_value=0.0,
            max_value=20.0,
            step=0.25,
            format="%.2f",
            key=_MARGIN_KEY,
            on_change=_remember,
            help="Part du prix d’émission que l’émetteur garde : distribution, "
            "couverture et profit. Le structureur la fixe, puis cherche le coupon.",
        )
    )


def _solve_fair_coupon(
    ts: TermSheet, view: pricing.IssuerView, margin_pct: float | None
) -> tuple[float | None, str | None]:
    """Return ``(fair_rate, error_message)`` for the sidebar target margin."""
    if ts.kind == "capital_protected" or margin_pct is None:
        return None, None
    try:
        return pricing.fair_coupon_from_view(ts, view, margin_pct / 100.0), None
    except ValueError as exc:
        return None, str(exc)


def _anatomy_sample_txt(evo: AnatomyEvolution) -> str:
    """Short French description of the simulation engine and sample size."""
    if evo.engine == "rust":
        return (
            f"{fr_num(evo.n_paths, 0)} trajectoires antithétiques, "
            f"{evo.model}, moteur Rust"
        )
    if evo.engine == "numba":
        return (
            f"{fr_num(evo.n_paths, 0)} trajectoires antithétiques, "
            f"{evo.model}, moteur Numba"
        )
    return f"formule fermée Black-Scholes, {evo.model}"


def _clamp_effective_spot(
    ts: TermSheet,
    spot_pct: float,
    evos: list[AnatomyEvolution],
    *,
    compare: bool,
) -> float:
    """Clamp ``spot_pct`` strictly above KI when a continuous intact barrier masks it."""
    if ts.kind == "capital_protected":
        return spot_pct
    masked = next((e for e in evos if e.scenario.mask_below_ki), None)
    ki_pct = 100.0 * float(ts.ki_barrier)
    if (
        masked is None
        or spot_pct > ki_pct + 1e-9
        or masked.selectable_spots_pct.size == 0
    ):
        return spot_pct
    effective = float(masked.selectable_spots_pct[0])
    if compare:
        st.caption(
            f"Spot courant Sₜ = {fr_trim(spot_pct, 1)}{NNBSP}% ≤ KI "
            f"({fr_pct(ts.ki_barrier, 0)}) exclu pour le scénario barrière "
            f"continue non touchée{NNBSP}: comparaison recalée à Sₜ = "
            f"{fr_trim(effective, 1)}{NNBSP}%."
        )
    else:
        st.caption(
            f"Spot courant Sₜ = {fr_trim(spot_pct, 1)}{NNBSP}% ≤ KI "
            f"({fr_pct(ts.ki_barrier, 0)}) exclu sous barrière continue "
            f"non touchée{NNBSP}: lecture recalée à Sₜ = "
            f"{fr_trim(effective, 1)}{NNBSP}%."
        )
    return effective


def _render_single_anatomy(
    ts: TermSheet,
    key: str,
    result: pricing.PriceResult,
    view: pricing.IssuerView,
    scenarios: tuple[Any, ...],
    spot_pct: float,
) -> None:
    """Single-scenario mode: scenario picker + 4 switchable anatomy views."""
    by_key = {sc.key: sc for sc in scenarios}
    sc_keys = [sc.key for sc in scenarios]
    if st.session_state.get(_SCENARIO_KEY) not in by_key:
        st.session_state[_SCENARIO_KEY] = sc_keys[0]

    if len(scenarios) >= 2:
        scenario_key = str(
            st.selectbox(
                "Scénario d’état de la note",
                sc_keys,
                format_func=lambda k: by_key[k].label,
                key=_SCENARIO_KEY,
                help=(
                    "État acquis en cours de vie, adapté au type de note "
                    "et au suivi de barrière."
                ),
            )
        )
    else:
        scenario_key = sc_keys[0]
        st.caption(f"Scénario unique{NNBSP}: {scenarios[0].label}.")

    active_sc = by_key[scenario_key]
    st.caption(active_sc.description)

    chart_view = str(
        st.segmented_control(
            "Vue de la décomposition",
            list(VALUE_VIEWS),
            default=VALUE_VIEW_ANATOMY,
            key=_KEY + "value_view",
            label_visibility="collapsed",
            help=(
                "Équation visuelle en trois briques, cascade émetteur désagrégée, "
                "balance sources et emplois, ou trajectoire complète dans le temps "
                "au spot courant Sₜ."
            ),
        )
        or VALUE_VIEW_ANATOMY
    )

    spread_bp = 1e4 * view.funding_spread
    evo_key = f"{key}|{view.model}|{scenario_key}|{spread_bp:.1f}"
    with st.spinner(
        f"Évolution de l’anatomie ({active_sc.short_label}) sous {view.model}…"
    ):
        evo = anchor_inception(
            _anatomy_evo(evo_key, ts, view.model, scenario_key, spread_bp),
            result,
            view,
        )
        ref_evo: AnatomyEvolution | None = None
        if scenario_key != sc_keys[0] and chart_view == VALUE_VIEW_ANATOMY:
            ref_key = f"{key}|{view.model}|{sc_keys[0]}|{spread_bp:.1f}"
            ref_evo = anchor_inception(
                _anatomy_evo(ref_key, ts, view.model, sc_keys[0], spread_bp),
                result,
                view,
            )

    effective_spot = _clamp_effective_spot(ts, spot_pct, [evo], compare=False)

    if chart_view == VALUE_VIEW_WATERFALL:
        _plot(
            issuer_waterfall_animated_figure(evo, effective_spot),
            _KEY + "waterfall_chart",
            issuer_waterfall_animated_example(evo, effective_spot),
        )
        table_view(
            issuer_waterfall_animated_table(evo, effective_spot),
            formats=WATERFALL_TABLE_FORMATS,
        )
    elif chart_view == VALUE_VIEW_BALANCE:
        _plot(
            funding_balance_animated_figure(evo, effective_spot),
            _KEY + "waterfall_chart",
            funding_balance_animated_example(evo, effective_spot),
        )
        table_view(
            funding_balance_animated_table(evo, effective_spot),
            formats=BALANCE_TABLE_FORMATS,
        )
    elif chart_view == VALUE_VIEW_TRAJECTORY:
        _plot(
            anatomy_time_trajectory_figure(evo, effective_spot),
            _KEY + "waterfall_chart",
            anatomy_time_trajectory_example(evo, effective_spot),
        )
        table_view(
            anatomy_time_trajectory_table(evo, effective_spot),
            formats=TIME_TRAJECTORY_TABLE_FORMATS,
        )
    else:
        _plot(
            anatomy_animated_figure(evo, effective_spot, reference_evo=ref_evo),
            _KEY + "waterfall_chart",
            anatomy_animated_example(evo, effective_spot),
        )
        table_view(
            anatomy_animated_table(evo, effective_spot),
            formats=ANATOMY_TABLE_FORMATS,
        )

    sample_txt = _anatomy_sample_txt(evo)
    if chart_view == VALUE_VIEW_TRAJECTORY:
        st.caption(
            f"Trajectoire complète sur {evo.times.size} instants à Sₜ = "
            f"{fr_trim(effective_spot, 1)}{NNBSP}% ({sample_txt}). "
            "Réglez Sₜ dans le panneau latéral pour explorer un autre niveau."
        )
    else:
        st.caption(
            f"Évolution sur {evo.times.size} instants ({sample_txt}). "
            "Utilisez ▶ Lecture ou le curseur pour animer de l’émission à l’échéance."
        )


def _render_compare_anatomy(
    ts: TermSheet,
    key: str,
    result: pricing.PriceResult,
    view: pricing.IssuerView,
    scenarios: tuple[Any, ...],
    spot_pct: float,
) -> None:
    """Multi-scenario comparison mode: 2+ scenarios on curves, bricks or timeline."""
    by_key = {sc.key: sc for sc in scenarios}
    sc_keys = [sc.key for sc in scenarios]

    if _COMPARE_SCENARIOS_KEY not in st.session_state:
        st.session_state[_COMPARE_SCENARIOS_KEY] = sc_keys[:2]
    else:
        raw_sel = list(st.session_state[_COMPARE_SCENARIOS_KEY])
        valid_sel = [k for k in raw_sel if k in by_key]
        if valid_sel != raw_sel:
            st.session_state[_COMPARE_SCENARIOS_KEY] = (
                valid_sel if len(valid_sel) >= 2 else sc_keys[:2]
            )

    chosen_keys = [
        str(k)
        for k in st.multiselect(
            "Scénarios à comparer",
            sc_keys,
            format_func=lambda k: by_key[k].label,
            key=_COMPARE_SCENARIOS_KEY,
            help=(
                "Choisissez au moins deux scénarios. Le premier sert de "
                "référence pour les écarts."
            ),
        )
    ]

    compare_view = str(
        st.segmented_control(
            "Vue comparative",
            list(ANATOMY_COMPARE_VIEWS),
            default=ANATOMY_COMPARE_VIEWS[0],
            key=_COMPARE_VIEW_KEY,
            label_visibility="collapsed",
            help=(
                "Courbes de valeur estimée et écart au scénario de référence, "
                "briques comparées côte à côte à Sₜ, ou trajectoires temporelles "
                "superposées."
            ),
        )
        or ANATOMY_COMPARE_VIEWS[0]
    )

    if len(chosen_keys) < 2:
        st.info("Sélectionnez au moins deux scénarios pour afficher la comparaison.")
        return

    spread_bp = 1e4 * view.funding_spread
    labels_short = ", ".join(by_key[k].short_label for k in chosen_keys)
    with st.spinner(f"Comparaison ({labels_short}) sous {view.model}…"):
        evos = [
            anchor_inception(
                _anatomy_evo(
                    f"{key}|{view.model}|{sc_k}|{spread_bp:.1f}",
                    ts,
                    view.model,
                    sc_k,
                    spread_bp,
                ),
                result,
                view,
            )
            for sc_k in chosen_keys
        ]

    effective_spot = _clamp_effective_spot(ts, spot_pct, evos, compare=True)

    if compare_view == ANATOMY_COMPARE_VIEWS[1]:
        cmp_fig = anatomy_compare_bricks_figure(evos, effective_spot)
    elif compare_view == ANATOMY_COMPARE_VIEWS[2]:
        cmp_fig = anatomy_compare_trajectory_figure(evos, effective_spot)
    else:
        cmp_fig = anatomy_compare_curves_figure(evos, effective_spot)

    _plot(
        cmp_fig,
        _KEY + "waterfall_chart",
        anatomy_compare_example(evos, effective_spot),
    )
    table_view(
        anatomy_compare_table(evos, effective_spot),
        formats=ANATOMY_COMPARE_TABLE_FORMATS,
    )

    ref_evo0 = evos[0]
    sample_txt = _anatomy_sample_txt(ref_evo0)
    if compare_view == ANATOMY_COMPARE_VIEWS[2]:
        st.caption(
            f"Comparaison temporelle de {len(evos)} scénarios à Sₜ = "
            f"{fr_trim(effective_spot, 1)}{NNBSP}% ({sample_txt}). "
            "Le premier scénario sélectionné sert de référence pour les écarts."
        )
    else:
        st.caption(
            f"Comparaison animée de {len(evos)} scénarios sur "
            f"{ref_evo0.times.size} instants ({sample_txt}). "
            "Le premier scénario sélectionné sert de référence pour les écarts."
        )


def _anatomy_and_value_section(
    ts: TermSheet,
    key: str,
    result: pricing.PriceResult,
    view: pricing.IssuerView,
    inv: InvestorView,
    *,
    spot_pct: float = 100.0,
    fair_rate: float | None = None,
    fair_error: str | None = None,
    margin_pct: float | None = None,
) -> None:
    """Chart 1: dynamic anatomy equation, cascade, balance, timeline & scenario compare."""
    st.markdown(
        section_header_html("🧱", "Anatomie et valeur de la note"),
        unsafe_allow_html=True,
    )
    # Non-duplicated detail stats: the top strip already carries Valeur estimée,
    # Marge émetteur, Coupon équitable (or Coût de réplication), Durée de vie
    # espérée and Probabilité de perte.
    val_all = _value_stats(view, ts, fair_rate=fair_rate, margin_pct=margin_pct)
    inv_all = _investor_stats(inv)
    detail_stats = val_all[3:] + [inv_all[1], inv_all[3]]
    stat_strip(detail_stats)
    if ts.kind == "capital_protected":
        st.caption(
            "Cette note ne verse pas de coupon : la marge se règle par la "
            "participation."
        )
    elif fair_error:
        st.warning(fair_error)

    scenarios = scenarios_for(ts)
    if len(scenarios) >= 2:
        anatomy_mode = str(
            st.segmented_control(
                "Mode d’analyse",
                list(ANATOMY_MODES),
                default=ANATOMY_MODE_SINGLE,
                key=_ANATOMY_MODE_KEY,
                label_visibility="collapsed",
                help=(
                    "Explorez un scénario seul sur quatre vues ou comparez "
                    "plusieurs scénarios côte à côte."
                ),
            )
            or ANATOMY_MODE_SINGLE
        )
    else:
        anatomy_mode = ANATOMY_MODE_SINGLE

    if anatomy_mode == ANATOMY_MODE_COMPARE:
        _render_compare_anatomy(ts, key, result, view, scenarios, spot_pct)
    else:
        _render_single_anatomy(ts, key, result, view, scenarios, spot_pct)

    render_structure_value_guide(ts)


# What carries the skew of each calibrated model, for the model-risk reading.
_SKEW_SOURCES: dict[str, str] = {
    "Heston": "la corrélation négative entre spot et vol",
    "Bates": "la corrélation entre spot et vol et les sauts",
    "Merton": "les sauts à la baisse",
    "Heston-Nandi": "l’effet de levier du GARCH",
    "NGARCH-Q": "l’effet de levier du GARCH",
}


def _model_risk_reading(
    ts: TermSheet,
    gbm: float,
    heston: float,
    model: str = "Heston",
    *,
    spread_bp: float | None = None,
) -> str:
    """Reading of the ``model`` against GBM gap (``heston`` is the note under
    ``model``, Heston by default): the investor sells the low put."""
    gap = heston - gbm
    if abs(gap) < 0.5:
        move = "bouge de moins de 0,5 pt"
    else:
        move = "monte" if gap > 0 else "baisse"
    basis = (
        f" (valeur estimée, spread de {fr_num(spread_bp, 0)}{NNBSP}pb)"
        if spread_bp is not None
        else ""
    )
    values = (
        f"Sous {model}, calibré sur le skew, la note vaut {fr_num(heston)} %, "
        f"contre {fr_num(gbm)} % sous GBM à la vol ATM{basis}. Sa valeur {move} "
        f"({fr_signed(gap)} pt)."
    )
    if ts.kind == "capital_protected":
        call_desc = "un call plafonné" if ts.cap is not None else "un call acheté"
        return (
            values + f" Cette note ne vend pas de put bas. L’investisseur achète "
            f"{call_desc}, dont le prix dépend de la vol au-dessus du spot "
            "et de sa structure par terme plus que du skew."
        )
    put_desc = (
        "ce put KI à maturité"
        if ts.barrier_monitoring == "maturity"
        else "ce put down-and-in"
    )
    source = _SKEW_SOURCES.get(model)
    text = (
        values
        + (f" Le skew, porté ici par {source}," if source else " Le skew")
        + f" rend le put bas plus cher qu’une vol plate à la monnaie. L’investisseur "
        f"vend {put_desc}, il en porte donc le coût."
    )
    if move != "baisse":
        text += (
            " Ici d’autres effets compensent, comme le rappel anticipé et la "
            "structure par terme de la vol."
        )
    return text


def _model_risk(
    ts: TermSheet,
    key: str,
    model: str,
    spread_bp: float = 1e4 * ISSUER_FUNDING_SPREAD_DEFAULT,
) -> None:
    """The chosen model against GBM on the same sheet, read in words. Both
    estimated values use the tab's active funding spread so the section stays
    reconciled with the headline « Valeur estimée » KPI."""
    other = "Heston" if model == "GBM" else model
    st.markdown(
        section_header_html("⚖️", f"Risque de modèle, {other} contre GBM"),
        unsafe_allow_html=True,
    )
    scale = 100.0 / float(ts.notional)
    gbm = scale * _issuer(key, ts, "GBM", spread_bp).estimated_value
    value = scale * _issuer(key, ts, other, spread_bp).estimated_value
    reading_line(_model_risk_reading(ts, gbm, value, other, spread_bp=spread_bp))


def _pedagogy(
    ts: TermSheet | None,
    model: str,
    spread_bp: float = 1e4 * ISSUER_FUNDING_SPREAD_DEFAULT,
) -> None:
    """Model-risk reading (on ``ts``, the last valid sheet) and theory box."""
    if isinstance(ts, TermSheet):
        _model_risk(ts, fingerprint(ts), model, spread_bp)
    st.markdown(
        section_header_html("📘", "Fondements théoriques de la structuration"),
        unsafe_allow_html=True,
    )
    theory_box("decomposition")


# --- entry point ------------------------------------------------------------------------


def _funding_input() -> float:
    """Issuer funding spread, in basis points (sidebar)."""
    if _SPREAD_KEY not in st.session_state:
        st.session_state[_SPREAD_KEY] = round(1e4 * ISSUER_FUNDING_SPREAD_DEFAULT)
    spread_bp = st.number_input(
        "Spread de financement de l’émetteur (pb)",
        min_value=0,
        max_value=ISSUER_FUNDING_SPREAD_MAX_BP,
        step=ISSUER_FUNDING_SPREAD_STEP_BP,
        key=_SPREAD_KEY,
        help="Écart entre le taux auquel l’émetteur emprunte et le taux sans "
        "risque. La note est une dette de l’émetteur : il actualise ses flux à "
        "ce taux, ce qui donne la valeur estimée, plus basse que le coût de "
        "réplication. 100 pb par défaut.",
    )
    return float(spread_bp)


def _spot_input(ts: TermSheet) -> float:
    """Current spot level ``S_t`` in % of ``S_0`` (sidebar exploration card)."""
    spot_options = [float(s) for s in selectable_spots_for_sheet(ts)]
    default_spot = (
        100.0
        if 100.0 in spot_options
        else next((s for s in spot_options if s >= 100.0), spot_options[-1])
    )
    cur_spot = st.session_state.get(_SPOT_KEY)
    if cur_spot not in spot_options:
        if (
            isinstance(cur_spot, (int, float))
            and not isinstance(cur_spot, bool)
            and spot_options
        ):
            st.session_state[_SPOT_KEY] = min(
                spot_options, key=lambda s: abs(s - float(cur_spot))
            )
        else:
            st.session_state[_SPOT_KEY] = default_spot
    spot_pct = float(
        st.select_slider(
            "Spot courant Sₜ (% de S₀)",
            options=spot_options,
            format_func=lambda s: f"{fr_trim(float(s), 1)}{NNBSP}%",
            key=_SPOT_KEY,
            help=(
                "Niveau de spot courant retenu pour la cascade, la balance, "
                "la trajectoire temporelle et la comparaison de scénarios "
                "(sans recalcul Monte-Carlo)."
            ),
        )
    )
    panel_note("Fixe Sₜ pour les quatre vues et la comparaison, sans recalcul.")
    return spot_pct


def _product_panel(
    spot: float,
) -> tuple[Any, str, float, float | None, TermSheet, float]:
    """Sidebar « Produit et modèle » grouped into four clean cards."""
    box = panel("structure")
    with box:
        with st.container(key="rep_structure_cfg_product"):
            cur_preset = _resolve_preset_key(
                str(st.session_state.get(_PRESET_KEY, ""))
            ) or next(iter(ALL_PRESETS))
            cur_real = REAL_NOTES.get(cur_preset)
            badge_html = (
                f'<span class="rep-cfg-badge">{html.escape(cur_real.code)}</span>'
                if cur_real is not None
                else ""
            )
            st.markdown(
                '<div class="rep-cfg-head">'
                '<span class="rep-cfg-title">Note et modèle d’aperçu</span>'
                f"{badge_html}"
                "</div>",
                unsafe_allow_html=True,
            )
            preset_name = st.selectbox(
                "Préréglage",
                list(ALL_PRESETS),
                key=_PRESET_KEY,
                on_change=_load_preset,
            )
            preset_key = _resolve_preset_key(str(preset_name)) or next(
                iter(ALL_PRESETS)
            )
            if _KEY + "maturity" not in st.session_state:
                _load_preset()
            if _ACTIVE_PRESET_STORE not in st.session_state:
                st.session_state[_ACTIVE_PRESET_STORE] = preset_key
            preset = ALL_PRESETS[preset_key]
            panel_note(KIND_LABELS[preset.kind])
            real = REAL_NOTES.get(preset_key)
            if real is not None:
                panel_note(
                    f"Termes du billet BNC {real.code} (sous-jacent : "
                    f"{real.underlying}), rejoués sur le marché synthétique. Le prix "
                    f"affiché n’est pas celui du billet. {real.gaps}"
                )
            model = model_select(
                "Modèle de pricing",
                key=_MODEL_KEY,
                default="GBM",
                intro="Ne change que les figures de « Structurer », pas le term sheet.",
            )

        with st.container(key="rep_structure_cfg_sheet"):
            st.markdown(
                '<div class="rep-cfg-head">'
                '<span class="rep-cfg-title">Clauses du term sheet</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            ts = _term_sheet_inputs(preset, spot)
            _frequency_note(ts)

        margin_card = st.container(key="rep_structure_cfg_margin")
        with margin_card:
            st.markdown(
                '<div class="rep-cfg-head">'
                '<span class="rep-cfg-title">Financement et marge</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            spread_bp = _funding_input()
            margin_pct = None if preset.kind == "capital_protected" else _margin_input()

        with st.container(key="rep_structure_cfg_spot"):
            st.markdown(
                '<div class="rep-cfg-head">'
                '<span class="rep-cfg-title">Spot courant et exploration</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            spot_pct = _spot_input(ts)

    with panel(SUMMARY):
        active_note_card(preset_key, ts)
    return margin_card, str(model), spread_bp, margin_pct, ts, spot_pct


def render(state: ReplicationState) -> None:
    """Render the « Structurer » tab (3 pedagogical charts, anatomy first)."""
    market = get_market()
    margin_card, model, spread_bp, margin_pct, ts, spot_pct = _product_panel(
        market.spot
    )
    errors = ts.validate()
    if errors:
        state.mark_invalid("structure", errors)
        for message in errors:
            st.error(message)
        st.caption(
            "Rien n’est recalculé tant que le term sheet est invalide. Les étapes "
            "suivantes restent sur le dernier term sheet valide."
        )
        _pedagogy(state.get("structure"), model, spread_bp)
        return

    key = fingerprint(ts)
    state.put("structure", ts, key)

    with st.spinner("Pricing Monte-Carlo de la note…"):
        result = _price(key, ts, model)
        view = _issuer(key, ts, model, spread_bp)
        investor = _investor(key, ts, model)

    fair_rate, fair_error = _solve_fair_coupon(ts, view, margin_pct)
    if fair_rate is not None:
        with margin_card:
            field = _PCT_FIELDS["coupon_rate"]
            clamped_fair = round(min(max(100.0 * fair_rate, field.low), field.high), 2)
            cap_warning = _fair_coupon_cap_warning(fair_rate)
            panel_note(
                f"Coupon équitable pour cette marge\u202f: {fr_pct(fair_rate, 2)}."
            )
            if cap_warning is not None:
                st.warning(cap_warning)
            btn_label = (
                f"Appliquer le plafond ({fr_num(field.high, 0)}{NNBSP}%)"
                if cap_warning is not None
                else "Appliquer ce coupon"
            )
            btn_help = (
                f"Plafonne le coupon saisi à {fr_num(field.high, 0)}{NNBSP}%, "
                "en dessous du coupon équitable calculé."
                if cap_warning is not None
                else "Écrit ce coupon, arrondi au centième de point, dans le term "
                "sheet ci-dessus."
            )
            st.button(
                btn_label,
                key=_KEY + "apply_coupon",
                on_click=_apply_coupon,
                args=(fair_rate,),
                disabled=clamped_fair == round(100.0 * ts.coupon_rate, 2),
                help=btn_help,
                width="stretch",
            )

    render_structure_overview(ts)

    # Top executive overview: five unique figures immediately on one balanced row.
    val_stats = _value_stats(view, ts, fair_rate=fair_rate, margin_pct=margin_pct)
    inv_stats = _investor_stats(investor)
    summary_stats = val_stats[:3] + [inv_stats[0], inv_stats[2]]
    stat_strip(summary_stats)
    st.caption(
        f"Aperçu {view.model} à {fr_num(view.n_paths, 0)} trajectoires. L’onglet "
        f"« Pricer » price la note à {fr_num(PRICER_DEFAULT_PATHS, 0)} "
        "trajectoires."
    )

    _anatomy_and_value_section(
        ts,
        key,
        result,
        view,
        investor,
        spot_pct=spot_pct,
        fair_rate=fair_rate,
        fair_error=fair_error,
        margin_pct=margin_pct,
    )
    journeys_section(
        ts,
        model,
        key,
        investor,
        loss_reading=_loss_reading(ts, investor),
    )
    structure_3d_section(ts, model, spread_bp, margin_pct)
    _pedagogy(ts, model, spread_bp)
    logger.debug(
        "structure tab: %s %s %.4f, estimated %.4f",
        ts.kind,
        model,
        result.price,
        view.estimated_value,
    )
