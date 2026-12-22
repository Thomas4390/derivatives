"""
Onglet « Pricer »
=================

Prices of the structured term sheet under each model compared (pills of
``model_picker``, all six models by default) with their 95 %
intervals and the model-risk gap, on one stat strip, then the Monte-Carlo
convergence chart and the model-risk attribution chart. Every chart reads
one of its points in clear under it (``example=``).

Staleness
---------
Every tab runs on every Streamlit rerun, so a Pricer that always recomputed
would never be stale. The tab therefore prices automatically only while its
stored result is missing or still backed by the Structurer. After a change of
the term sheet it shows the « à recalculer » banner and a « Recalculer »
button, and the stepper says so. An invalid term sheet keeps the prices of the
last valid one under the invalid-sheet banner. After « Recalculer » the
tab stores the new prices and reruns, so the banner disappears at once.

The term sheet comes from the state (``state.get("structure")``), never from
the Structurer widgets. Its ``inputs_hash`` covers only what later stages
consume (the models, ``STAGE_HASH``): the number of paths and the toggles are
display controls and never make a later stage stale. Every heavy call goes through
``st.cache_data`` keyed on the sheet fingerprint, the model, the sizes and the
techniques.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import html
import math
import time
from collections.abc import Sequence

import pandas as pd
import streamlit as st

from backend.utils.constants.replication import (
    PRICER_DEFAULT_PATHS,
    PRICING_SOBOL_MAX_PATHS,
    PRICING_STEPS_PER_YEAR,
    PRICING_Z_95,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.price import (
    ATTRIBUTION_FORMATS,
    TOGGLE_LABELS,
    attribution_example,
    attribution_figure,
    attribution_table,
    convergence_example,
    convergence_figure,
    convergence_table,
)
from streamlit_app.replication.components.chart_help import plot_chart
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_signed,
)
from streamlit_app.replication.components.model_picker import model_names, model_pills
from streamlit_app.replication.components.pedagogy import (
    render_price_attribution_guide,
    render_price_convergence_guide,
    render_price_overview,
)
from streamlit_app.replication.components.sidebar import panel, panel_note
from streamlit_app.replication.components.stat_strip import (
    Stat,
    stat_strip_html,
)
from streamlit_app.replication.components.stepper import render_stale_banner
from streamlit_app.replication.components.table_view import table_view
from streamlit_app.replication.components.theory import theory_box
from streamlit_app.replication.config.styles import (
    METRIC_LABEL_MAX_CHARS,
    section_header_html,
)
from streamlit_app.replication.services import pricing
from streamlit_app.replication.services.models import ALL_MODEL_NAMES
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.state import ReplicationState, fingerprint
from streamlit_app.replication.services.termsheet import TermSheet
from streamlit_app.replication.tabs.surfaces import model_risk_surface_section

logger = get_logger(__name__)

__all__ = [
    "RISK_FREE_CAPTION",
    "STAGE_HASH",
    "PricerResult",
    "price_stats",
    "render",
]

_KEY = "price_"
_N_PATHS_KEY = _KEY + "n_paths"
PATH_CHOICES: tuple[int, ...] = (16_384, 65_536, 262_144)
DEFAULT_N_PATHS = PRICER_DEFAULT_PATHS
# Hash of the stage's own inputs that later stages consume. The sheet is
# chained upstream. Paths, toggles and the models compared are display
# controls: Mesurer reads only the sheet, so the hash never moves with them.
STAGE_HASH = fingerprint("price", pricing.MODEL_NAMES)
_MODELS_KEY = _KEY + "models"
_MODELS_INTRO = (
    "Modèles comparés sur la note : les prix, l’écart entre le plus cher et "
    "le moins cher, et la convergence."
)
CONVERGENCE_SIZES: tuple[int, ...] = (1_024, 4_096, 16_384, 65_536)
RISK_FREE_CAPTION = (
    "Prix au taux sans risque : le coût de réplication du desk, sans le "
    "financement de l’émetteur (voir Structurer)."
)
_TOGGLE_HELP: dict[str, str] = {
    "antithetic": "Chaque trajectoire est appariée à son miroir −Z.",
    "sobol": "Suite quasi-aléatoire brouillée (16 réplications), "
    f"{'exécutée par le moteur Rust' if pricing.ENGINE == 'rust' else 'tirage des normales en Python'}, "
    f"plafonnée à {fr_num(PRICING_SOBOL_MAX_PATHS, 0)} trajectoires.",
    "control_variate": "Le sous-jacent actualisé à la date d’arrêt, d’espérance "
    "connue S0, corrige l’estimateur.",
}


@dataclasses.dataclass(frozen=True)
class PricerResult:
    """Value stored for the « price » stage: the sheet and the prices shown."""

    term_sheet: TermSheet
    n_paths: int
    methods: tuple[str, ...]
    results: dict[str, pricing.PriceResult]


# --- cached computations ---------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=128)
def _price(
    key: str, _ts: TermSheet, model: str, n_paths: int, methods: tuple[str, ...]
) -> pricing.PriceResult:
    """``pricing.price`` memoised on (sheet fingerprint, model, size, techniques)."""
    del key
    return pricing.price(_ts, get_market(), model, n_paths, frozenset(methods))


@st.cache_data(show_spinner=False, max_entries=64)
def _convergence(
    key: str, _ts: TermSheet, model: str, methods: tuple[str, ...]
) -> pd.DataFrame:
    del key
    return pricing.convergence_curve(
        _ts, get_market(), model, CONVERGENCE_SIZES, frozenset(methods)
    )


# --- sections ----------------------------------------------------------------------


def _controls(
    *, disable_control_variate: bool = False
) -> tuple[tuple[str, ...], int, tuple[str, ...]]:
    """Models, number of paths and techniques, in the sidebar panel « Pricer »."""
    with panel("price"), st.container(key="rep_price_cfg_models"):
        selected_now = st.session_state.get(_MODELS_KEY) or ALL_MODEL_NAMES
        n_sel = len(selected_now) if selected_now else len(ALL_MODEL_NAMES)
        st.markdown(
            '<div class="rep-cfg-head">'
            '<span class="rep-cfg-title">Modèles et Monte-Carlo</span>'
            f'<span class="rep-cfg-badge">{n_sel} mod.</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        models = model_pills(
            "Modèles",
            key=_MODELS_KEY,
            intro=_MODELS_INTRO,
            default=ALL_MODEL_NAMES,
        )
        st.markdown('<div class="rep-cfg-divider"></div>', unsafe_allow_html=True)
        n_paths = st.select_slider(
            "Trajectoires",
            options=list(PATH_CHOICES),
            value=DEFAULT_N_PATHS,
            format_func=lambda n: fr_num(n, 0),
            key=_N_PATHS_KEY,
            help="Nombre de trajectoires des prix affichés.",
        )
        methods: list[str] = []
        for name, label in TOGGLE_LABELS.items():
            disabled = disable_control_variate and name == "control_variate"
            help_txt = (
                "Désactivée sur décrément en points (indice non martingale)."
                if disabled
                else _TOGGLE_HELP[name]
            )
            on = st.toggle(
                label, key=_KEY + name, help=help_txt, disabled=disabled
            )
            if on and not disabled:
                methods.append(name)
        panel_note(
            f"Grille de {PRICING_STEPS_PER_YEAR} pas par an. Avec Sobol, plafond de "
            f"{fr_num(PRICING_SOBOL_MAX_PATHS, 0)} trajectoires."
        )
    return models, int(n_paths), tuple(sorted(methods))


def _price_stat(res: pricing.PriceResult, notional: float = 100.0) -> Stat:
    scale = 100.0 / float(notional)
    price_pct = res.price * scale
    half = PRICING_Z_95 * res.std_error * scale
    return Stat(
        f"Prix {res.model}",
        f"{fr_num(price_pct)}{NNBSP}% ± {fr_num(half)} pt",
        help=f"Valeur Monte-Carlo de la note en{NNBSP}% du nominal, sous {res.model}. "
        f"IC à 95{NNBSP}%{NNBSP}: [{fr_num(price_pct - half)} à "
        f"{fr_num(price_pct + half)}]. {fr_num(res.n_paths, 0)} trajectoires, "
        f"{fr_num(res.elapsed_s, 3)} s.",
    )


def price_stats(results: Sequence[pricing.PriceResult], notional: float) -> list[Stat]:
    """Strip of the prices: each model's price ± its 95 % half-width, then the
    model gap, dearest minus cheapest, in % of the nominal and in combined
    standard errors (with two models: the former Heston − GBM tile, unsigned)."""
    stats = [_price_stat(res, notional) for res in results]
    if len(results) < 2:
        return stats
    hi = max(results, key=lambda r: r.price)
    lo = min(results, key=lambda r: r.price)
    gap = hi.price - lo.price
    se = math.hypot(hi.std_error, lo.std_error)
    if se > 0.0:
        z_txt = fr_num(gap / se, 1)
    elif abs(gap) <= 1e-12:
        z_txt = fr_num(0.0, 1)
    else:
        z_txt = "∞"
    gap_label = f"Écart {hi.model} − {lo.model}"
    if len(gap_label) > METRIC_LABEL_MAX_CHARS:
        gap_label = "Écart entre modèles"
    stats.append(
        Stat(
            gap_label,
            f"{fr_signed(100.0 * gap / notional)}{NNBSP}% · {z_txt} erreurs types",
            help=f"Prix {hi.model} − prix {lo.model} (le plus cher et le moins cher), "
            f"en{NNBSP}% du nominal, puis divisé par l’erreur type combinée. C’est le "
            f"risque de modèle{NNBSP}: même note, mêmes cotations, des dynamiques "
            "calibrées différentes. Au-delà de 2 erreurs types, l’écart n’est pas "
            "du bruit.",
        )
    )
    return stats


def _prices_section(ts: TermSheet, results: dict[str, pricing.PriceResult]) -> None:
    all_stats = price_stats(list(results.values()), ts.notional)
    if len(results) >= 2:
        model_cards, spread = all_stats[:-1], all_stats[-1]
        banner = (
            f'<div class="rep-spread-banner" title="{html.escape(spread.help)}">'
            f'<span class="rep-spread-label">{html.escape(spread.label)}</span>'
            f'<span class="rep-spread-value">{html.escape(spread.value)}</span>'
            "</div>"
        )
        st.markdown(banner + stat_strip_html(model_cards), unsafe_allow_html=True)
    else:
        st.markdown(stat_strip_html(all_stats), unsafe_allow_html=True)
    n_paths = max(res.n_paths for res in results.values())
    st.caption(
        f"En{NNBSP}% du nominal, ± demi-largeur de l’IC à 95{NNBSP}%, "
        f"{fr_num(n_paths, 0)} trajectoires. {RISK_FREE_CAPTION}"
    )


def _convergence_section(
    ts: TermSheet, ts_key: str, models: tuple[str, ...], methods: tuple[str, ...]
) -> None:
    """The chart that shows the models differ: price ± interval against N."""
    st.markdown(section_header_html("📉", "Convergence"), unsafe_allow_html=True)
    with st.spinner("Courbes de convergence…"):
        curves = {m: _convergence(ts_key, ts, m, methods) for m in models}
    plot_chart(
        convergence_figure(curves, notional=ts.notional),
        key=_KEY + "convergence_chart",
        example=convergence_example(curves, notional=ts.notional),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    table_view(convergence_table(curves, notional=ts.notional), decimals=4)
    active = ", ".join(TOGGLE_LABELS[m] for m in methods) or "aucune"
    st.caption(f"Techniques actives{NNBSP}: {active}.")
    render_price_convergence_guide()


def _attribution_section(
    ts: TermSheet, results: dict[str, pricing.PriceResult]
) -> None:
    """Model-risk attribution by brick (Options and Coupons) vs baseline."""
    if len(results) < 2:
        return
    st.markdown(
        section_header_html("🧱", "Attribution du risque de modèle"),
        unsafe_allow_html=True,
    )
    plot_chart(
        attribution_figure(results, ts.notional),
        key=_KEY + "attribution_chart",
        example=attribution_example(results, ts.notional),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    table_view(
        attribution_table(results, ts.notional),
        formats=ATTRIBUTION_FORMATS,
    )
    render_price_attribution_guide(ts)


# --- entry point --------------------------------------------------------------------


def render(state: ReplicationState) -> None:
    """Render the « Pricer » tab."""
    st.markdown(
        section_header_html("💶", "Prix de la note selon le modèle"),
        unsafe_allow_html=True,
    )
    ts = state.get("structure")
    models, n_requested, methods = _controls(
        disable_control_variate=(
            isinstance(ts, TermSheet) and ts.decrement_mode == "points"
        )
    )
    if not isinstance(ts, TermSheet):
        st.info("Définissez d’abord une note valide dans l’onglet « Structurer ».")
        return
    recompute = False
    if state.stale_reason("price") == "chain":
        render_stale_banner(state, "price")
        if not st.button(
            "Recalculer sur le term sheet actuel",
            key=_KEY + "recompute",
            type="primary",
        ):
            return
        recompute = True

    n_paths = n_requested
    if "sobol" in methods:
        n_paths = min(n_requested, PRICING_SOBOL_MAX_PATHS)
    ts_key = fingerprint(ts)
    start = time.perf_counter()
    with st.spinner(f"Pricing Monte-Carlo sous {model_names(models)}…"):
        results = {m: _price(ts_key, ts, m, n_paths, methods) for m in models}
    # The display controls stay out of the hash: later stages consume the
    # sheet (chained upstream), never the models shown, the paths or toggles.
    state.put("price", PricerResult(ts, n_paths, methods, results), STAGE_HASH)
    if recompute:
        st.rerun()  # redraw without the banner and the button
    render_stale_banner(state, "price")  # invalid sheet: last valid prices
    render_price_overview(len(results))
    _prices_section(ts, results)
    header_prices = {
        m: 100.0 * res.price / float(ts.notional) for m, res in results.items()
    }
    model_risk_surface_section(
        ts, ts_key, tuple(results), header_prices=header_prices
    )
    _convergence_section(ts, ts_key, models, methods)
    _attribution_section(ts, results)
    st.markdown(
        section_header_html("📘", "Fondements théoriques du pricing"),
        unsafe_allow_html=True,
    )
    theory_box("monte_carlo")
    theory_box("variance_reduction")
    logger.debug("price tab rendered in %.3f s", time.perf_counter() - start)
