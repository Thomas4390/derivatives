"""
Onglet « Mesurer »
==================

Greeks of the priced note under one of the six models (``model_picker``),
with their standard errors and method tags, the vega by bucket (K×T heatmap
under Heston, Merton, Bates and Heston-Nandi, forward-vol bars under GBM, a
warning and the single parallel vega under NGARCH-Q), and the rank of
what the model sees.

All analytical sections stay directly visible on the page: the 5-card Greeks
KPI strip (with its full table collapsed in ``Voir les données``), the spot
Greeks profile (Delta, Gamma, Vega across spot), the vega by bucket, the vega
by strike before and after the shock, and the market's implied volatility
surface. Display controls sit in collapsed ``⚙️ Paramètres d’affichage``
expanders above their charts, and every chart reads one of its points in an
« Exemple » line under it.

Lazy start
----------
``st.tabs`` has no visit event: every tab body runs on every rerun, app start
included. The Heston calibration Jacobian costs about 8 s once per market,
so the tab computes nothing until the student clicks « Calculer les
sensibilités » (``measure_start``). From then on, in this session, it computes
automatically while the chain is intact. The Jacobian is held in
``st.cache_resource`` (``heston_jacobian``) behind an explicit spinner.

Staleness and stage hash
------------------------
The term sheet comes from the stored Pricer result, the upstream value that
``state.put`` chains. After an upstream change the tab shows the « à
recalculer » banner. It offers « Recalculer » only once the Pricer is itself
up to date, otherwise a ``put`` on a stale Pricer would stay stale. The
``inputs_hash`` covers what Couvrir consumes: the model and the smoothing width
of the Greeks.

Point of view
-------------
The stored sensitivities stay in the note's sign. The Greeks, the vega
buckets and the vega by strike are multiplied by ``note_sign()`` at display
time only, so the sidebar toggle never touches the cache or the stage hash.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd
import streamlit as st

from backend.utils.constants.replication import (
    PRICING_STEPS_PER_YEAR,
    SENS_N_PATHS,
    SENS_SMOOTHING_EPS,
    SENS_STEPS_PER_YEAR,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.buckets3d import (
    bucket_example,
    bucket_surface_figure,
)
from streamlit_app.replication.charts.measure import (
    GBM_BUCKET_FORMATS,
    GREEK_LABELS,
    GREEKS_FORMATS,
    HEATMAP_FORMATS,
    VEGA_SHIFT_FORMATS,
    gbm_bucket_example,
    gbm_bucket_figure,
    gbm_bucket_table,
    greek_reading,
    greeks_frame,
    heatmap_figure,
    heatmap_table,
    significance,
    vega_shift_example,
    vega_shift_figure,
)
from streamlit_app.replication.components.chart_help import plot_chart
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_sig,
    fr_signed,
)
from streamlit_app.replication.components.model_picker import model_select
from streamlit_app.replication.components.pedagogy import (
    render_measure_buckets_guide,
    render_measure_overview,
)
from streamlit_app.replication.components.predict import predict_first, reading_line
from streamlit_app.replication.components.sidebar import panel, panel_note
from streamlit_app.replication.components.stat_strip import Stat, stat_strip
from streamlit_app.replication.components.stepper import render_stale_banner
from streamlit_app.replication.components.table_view import table_view
from streamlit_app.replication.components.theory import theory_box
from streamlit_app.replication.components.view_toggle import (
    FORWARD,
    MAP,
    PARALLEL,
    RELIEF,
    SHOCK,
    bucket_view,
)
from streamlit_app.replication.components.viewpoint import (
    note_sign,
    sign_label,
    viewpoint,
)
from streamlit_app.replication.config.styles import section_header_html
from streamlit_app.replication.services import _sens_heston, sensitivities
from streamlit_app.replication.services._sens_common import (
    METHOD_AAD,
    METHOD_FD_OF_AAD,
    METHOD_HESTON_TOTAL,
    METHOD_HESTON_VEGA,
    METHOD_KERNEL_FD,
    METHOD_KERNEL_PARALLEL,
    METHOD_KERNEL_TOTAL,
    METHOD_KERNEL_VEGA,
    METHOD_PDE,
)
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.state import ReplicationState, fingerprint
from streamlit_app.replication.services.termsheet import TermSheet
from streamlit_app.replication.tabs.price import PricerResult
from streamlit_app.replication.tabs.surfaces import (
    spot_greeks_3d_block,
    vol_surface_section,
)

logger = get_logger(__name__)

__all__ = [
    "METHOD_SHORT",
    "MeasureResult",
    "desk_vega_reading",
    "heston_jacobian",
    "predict_shock",
    "predict_why",
    "render",
    "stage_hash",
]

_KEY = "measure_"
_STARTED = _KEY + "started"
# R35: the default market's Jacobian is shipped, so this spinner only shows
# when another market recomputes it, 29.98 s cold on 2 threads (task-16 report).
JACOBIAN_SECONDS = 30
JACOBIAN_SPINNER = (
    "Calcul du jacobien de calibration pour ce marché (≈ "
    f"{JACOBIAN_SECONDS} s sur deux cœurs, une seule fois par serveur)…"
)
# Formats of the revealed before/after table (components.table_view presets).
REVEAL_FORMATS: dict[str, str] = VEGA_SHIFT_FORMATS
PREDICT_MODEL = "Heston"
PREDICT_OPTIONS: tuple[str, ...] = (
    "Vers des strikes plus hauts",
    "Vers des strikes plus bas",
    "Il ne bouge pas",
)
_KI_KINDS = ("phoenix", "reverse_convertible")  # the KI-barrier shock
_CENTRE_TOL = 0.5  # strike points: below this the vega has not moved
# Short form of each method tag for the table, the full text goes in the caption.
METHOD_SHORT: dict[str, str] = {
    METHOD_AAD: "AAD",
    METHOD_FD_OF_AAD: "DF du delta AAD",
    METHOD_PDE: "EDP de pricing",
    METHOD_HESTON_TOTAL: "AAD + DF + implicite",
    METHOD_HESTON_VEGA: "DF + implicite",
    METHOD_KERNEL_FD: "DF sur le noyau",
    METHOD_KERNEL_TOTAL: "DF + jacobien",
    METHOD_KERNEL_VEGA: "DF (θ) + jacobien",
    METHOD_KERNEL_PARALLEL: "DF, choc parallèle",
}
_MODEL_INTRO = (
    "Vega par cotation K×T sous Heston, Merton, Bates et Heston-Nandi, par le "
    "jacobien de leur calibration. Sous GBM, vega par intervalle de maturité "
    "(vol forward). Sous NGARCH-Q, un seul vega, celui d’un choc parallèle."
)


@dataclasses.dataclass(frozen=True)
class MeasureResult:
    """Value stored for the « measure » stage."""

    term_sheet: TermSheet
    model: str
    eps: float
    sens: sensitivities.Sensitivities


def stage_hash(model: str, eps: float = SENS_SMOOTHING_EPS) -> str:
    """What Couvrir consumes from this stage: the model and the payoff smoothing."""
    return fingerprint("measure", model, float(eps))


# --- cached computations ---------------------------------------------------------


@st.cache_resource(show_spinner=JACOBIAN_SPINNER)
def heston_jacobian() -> _sens_heston.CalibrationJacobian:
    """The Heston calibration Jacobian of the shared market, once per process."""
    return _sens_heston.calibration_jacobian(get_market())


@st.cache_data(show_spinner=False, max_entries=64)
def _sensitivities(
    key: str, _ts: TermSheet, model: str, eps: float
) -> sensitivities.Sensitivities:
    """``sensitivities.compute`` memoised on (sheet fingerprint, model, eps)."""
    del key
    if model == "Heston":
        heston_jacobian()
    return sensitivities.compute(_ts, get_market(), model, eps=eps)


# --- sections ----------------------------------------------------------------------


def _model_control() -> str:
    """Model of the Greeks, inside a styled card in the sidebar « Mesurer »."""
    with panel("measure"):
        cur = str(st.session_state.get(_KEY + "model", "Heston"))
        with st.container(key="rep_measure_cfg_model"):
            st.markdown(
                '<div class="rep-cfg-head">'
                '<span class="rep-cfg-title">Modèle des sensibilités</span>'
                f'<span class="rep-cfg-badge">{cur}</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            model = model_select(
                "Modèle des Greeks",
                key=_KEY + "model",
                intro=_MODEL_INTRO,
            )
            steps_py = (
                SENS_STEPS_PER_YEAR
                if str(model) in ("GBM", "Heston")
                else PRICING_STEPS_PER_YEAR
            )
            grid_note = (
                "Grille plus grossière que celle du pricing\u202f: aucun prix ici."
                if steps_py == SENS_STEPS_PER_YEAR
                else "Grille journalière du noyau (aucun prix ici)."
            )
            panel_note(
                f"{fr_num(SENS_N_PATHS, 0)} trajectoires, {steps_py} pas par an. "
                f"{grid_note}"
            )
    return str(model)


def _start_gate(ts: TermSheet, model: str) -> None:
    """Welcoming pedagogical gate before the first Greeks & Jacobian run."""
    st.markdown(
        section_header_html("📐", "Mesurer les sensibilités de la note"),
        unsafe_allow_html=True,
    )
    render_measure_overview(ts)
    with st.container(key="rep_measure_gate"):
        st.markdown(
            '<div class="rep-empty-gate">'
            '<div class="rep-pedagogy-title">Prêt à calculer les sensibilités sous '
            f"{model}</div>"
            '<p class="rep-pedagogy-def">'
            "Le calcul produit les cinq Greeks locaux, la surface 3D animée des "
            "sensibilités, les buckets de vega K × T (transmis à l’onglet Couvrir) "
            "et la surface de volatilité implicite. Le jacobien de calibration "
            "est mis en cache dès le premier lancement."
            "</p></div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "AAD, différences finies sur normales communes ou EDP, selon le Greek."
        )
        st.button(
            "Calculer les sensibilités",
            key=_KEY + "start",
            type="primary",
            on_click=lambda: st.session_state.__setitem__(_STARTED, True),
        )


def _greeks_section(result: MeasureResult) -> None:
    sens = result.sens
    notional = float(result.term_sheet.notional)
    n_scale = 100.0 / notional
    st.markdown(section_header_html("🧮", "Greeks de la note"), unsafe_allow_html=True)
    short = {k: METHOD_SHORT.get(v, v) for k, v in sens.methods.items()}
    sign, actor = note_sign(), _actor()
    cards = []
    for key in ("delta", "gamma", "vega", "theta", "rho"):
        label, scale, unit = GREEK_LABELS[key]
        val = sign * scale * n_scale * sens.greeks[key]
        err = scale * n_scale * sens.greeks_se[key]
        decimals = 4 if key == "gamma" else 3
        badge = significance(val, err)
        reading = greek_reading(key, val, err, actor)
        display_val = fr_signed(val, decimals)
        if badge.level != "good":
            display_val = f"{display_val} ⚠"
        cards.append(
            Stat(
                label,
                display_val,
                help=(
                    f"{unit} · Erreur type{NNBSP}: ± {fr_num(err, decimals)} "
                    f"· {badge.text} ({short[key]}). {reading}"
                ),
            )
        )
    stat_strip(cards)
    table = greeks_frame(
        sens.greeks,
        sens.greeks_se,
        short,
        sign=sign,
        actor=actor,
        notional=notional,
    )
    table_view(table, formats=GREEKS_FORMATS)
    st.caption(
        f"Greeks sous {result.model}. Valeurs en {sign_label()}. Erreur type par "
        "moyennes de lots. "
        "⚠ Non significatif : |valeur| sous deux erreurs types."
    )
    reading_line(desk_vega_reading(result, sign=sign, actor=actor))


def _spot_greeks_section(result: MeasureResult, ts_key: str) -> None:
    st.markdown(
        section_header_html("📈", "Surface 3D animée des Greeks"),
        unsafe_allow_html=True,
    )
    spot_greeks_3d_block(
        result.term_sheet,
        ts_key,
        result.model,
        sign=note_sign(),
        sign_text=sign_label(),
        actor=_actor(),
        key_prefix=_KEY,
        chart_key=_KEY + "spot_greeks_chart",
        compare_chart_key=_KEY + "spot_greeks_compare_chart",
    )


def _actor() -> str:
    """Subject of the « Lecture » sentences for the active point of view."""
    return "le desk" if viewpoint() == "desk" else "l’investisseur"


def desk_vega_reading(
    result: MeasureResult,
    *,
    sign: float | None = None,
    actor: str | None = None,
) -> str:
    """Total vega reading in one sentence, then the peak-vega regime of autocalls.

    Defaults to the desk's sign (``sign=-1.0``, ``actor="le desk"``) when called
    without viewpoint overrides. When called from the tab, follows the active
    viewpoint so Investor mode matches the signed KPI strip directly above.
    """
    eff_sign = -1.0 if sign is None else float(sign)
    eff_actor = (
        ("le desk" if eff_sign < 0.0 else "l’investisseur") if actor is None else actor
    )
    poss = "du desk" if eff_actor == "le desk" else "de l’investisseur"
    label, scale, _ = GREEK_LABELS["vega"]
    n_scale = 100.0 / float(result.term_sheet.notional)
    vega = eff_sign * scale * n_scale * result.sens.greeks["vega"]
    err = scale * n_scale * result.sens.greeks_se["vega"]
    if significance(vega, err).level == "good":
        side = "long" if vega > 0 else "court"
        text = (
            f"Vega total {poss}{NNBSP}: {'+' if vega > 0 else ''}{fr_sig(vega, 2)}"
            f"{NNBSP}% du nominal par point de vol. Au marché actuel, {eff_actor} est "
            f"{side} vega sur cette note."
        )
    else:
        text = (
            f"{label} total {poss} sous deux erreurs types{NNBSP}: le calcul ne dit "
            f"pas si {eff_actor} est long ou court vega."
        )
    if result.term_sheet.kind == "phoenix":
        text += (
            " Sur un autocall, le desk est long vega avant le «\u00a0peak vega\u00a0», puis "
            "court au-delà (Risk.net, 2020, «\u00a0Autocalls hit peak vega\u00a0»). Ce calcul "
            "donne le vega au marché actuel, pas la position du pic."
        )
    return text


def _rank_message(result: MeasureResult) -> None:
    rank, model = result.sens.bucket_rank, result.model
    if result.sens.parallel_vega_only:
        why = (
            f"Sous {model}, sans formule fermée pour bâtir le jacobien de la "
            "calibration, la seule direction est le niveau de la surface."
        )
    elif model == "Heston":
        why = (
            "Le jacobien de la calibration a cinq lignes, une par paramètre, donc "
            "au plus cinq directions, quelle que soit la note."
        )
    elif model == "GBM":
        why = (
            "Sous GBM, une direction par intervalle de maturité jusqu’à "
            "l’échéance, aucune en strike : le skew est invisible."
        )
    else:
        why = (
            f"Le jacobien de la calibration de {model} a une ligne par paramètre, "
            "donc au plus autant de directions que de paramètres, quelle que soit "
            "la note."
        )
    sees = "qu’une seule direction" if rank == 1 else f"que {rank} directions"
    st.info(f"Rang {rank}{NNBSP}: le modèle ne voit {sees} de la surface. {why}")


def _shock_view(
    ts: TermSheet,
    ts_key: str,
    *,
    active_model: str = PREDICT_MODEL,
    has_strike_buckets: bool = False,
) -> None:
    """Render the before/after term-sheet shock strike-vega view in Chart 2."""
    shock = predict_shock(ts)
    if shock is None:
        st.caption("Pas de choc valide sur ce term sheet.")
        return
    shock_model = active_model if has_strike_buckets else PREDICT_MODEL
    shocked, what = shock
    st.caption(f"Choc testé sous {shock_model}{NNBSP}: {what}.")
    question = (
        f"Sous {shock_model}, si l’on porte {what}, où se déplace le vega "
        "par strike\u202f?"
    )

    def answer() -> str:
        with st.spinner("Greeks de la note choquée…"):
            if shock_model == "Heston":
                heston_jacobian()
            _, c0, c1 = _shift_table(ts, shocked, model=shock_model)
        if abs(c1 - c0) < _CENTRE_TOL:
            return PREDICT_OPTIONS[2]
        return PREDICT_OPTIONS[0] if c1 > c0 else PREDICT_OPTIONS[1]

    predict_first(
        question,
        list(PREDICT_OPTIONS),
        answer,
        context_key=ts_key + shock_model,
        why=lambda a: predict_why(ts, a),
    )
    if shock_model == "Heston":
        heston_jacobian()
    table, c0, c1 = _shift_table(ts, shocked, model=shock_model)
    shown = ["Avant le choc", "Après le choc"]
    table[shown] = note_sign() * table[shown]
    levels = table["Strike (% spot)"].to_numpy()
    before = table["Avant le choc"].to_numpy()
    after = table["Après le choc"].to_numpy()
    plot_chart(
        vega_shift_figure(levels, before, after, ts, sign_text=sign_label()),
        key=_KEY + "buckets_chart",
        example=vega_shift_example(levels, before, after),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    table_view(table, formats=REVEAL_FORMATS)
    extra = (
        f" Modèle {shock_model} utilisé car {active_model} n’a pas de buckets par strike."
        if shock_model != active_model
        else f" Modèle {shock_model}."
    )
    st.caption(
        f"Vega par strike ({what}), sommé sur les échéances, en {sign_label()}. Centre du "
        f"|vega|{NNBSP}: {fr_num(c0, 1)} puis {fr_num(c1, 1)} (% du spot).{extra}"
    )


def _buckets_chart(result: MeasureResult, ts_key: str) -> None:
    sens, ts, market = result.sens, result.term_sheet, get_market()
    sign, label = note_sign(), sign_label()
    has_shock = predict_shock(ts) is not None
    if sens.parallel_vega_only:
        opts = [PARALLEL, SHOCK] if has_shock else [PARALLEL]
        with st.expander("⚙️ Paramètres d’affichage des buckets", expanded=False):
            view = bucket_view(_KEY + "bucket_view", options=opts, default=PARALLEL)
        if view == SHOCK and has_shock:
            _shock_view(ts, ts_key, active_model=result.model, has_strike_buckets=False)
        else:
            _parallel_vega(result)
        return

    bucket = sign * np.asarray(sens.bucket_vega, dtype=np.float64)
    grid = bucket.ndim == 2  # K×T quotes, through the calibration Jacobian
    if grid:
        opts = [RELIEF, MAP, SHOCK] if has_shock else [RELIEF, MAP]
        default_view = RELIEF
    else:
        opts = [FORWARD, SHOCK] if has_shock else [FORWARD]
        default_view = FORWARD
    with st.expander("⚙️ Paramètres d’affichage des buckets", expanded=False):
        view = bucket_view(_KEY + "bucket_view", options=opts, default=default_view)

    if view == SHOCK and has_shock:
        _shock_view(ts, ts_key, active_model=result.model, has_strike_buckets=grid)
        return

    notional = float(ts.notional)
    if grid:
        fig = heatmap_figure(
            bucket, sens.bucket_se, market, ts.maturity, label, notional=notional
        )
        if view == RELIEF:
            fig = bucket_surface_figure(
                [("Note", bucket)],
                market,
                fig.layout.title.text,
                fig.layout.title.subtitle.text,
                notional=notional,
            )
        table = heatmap_table(bucket, sens.bucket_se, market, notional=notional)
        example = bucket_example(bucket, market, _actor(), notional=notional)
    else:
        fig = gbm_bucket_figure(
            bucket,
            sens.bucket_se,
            market,
            ts.maturity,
            sign_text=label,
            notional=notional,
        )
        table = gbm_bucket_table(
            bucket, sens.bucket_se, market, ts.maturity, notional=notional
        )
        example = gbm_bucket_example(
            bucket, market, ts.maturity, _actor(), notional=notional
        )
    plot_chart(
        fig,
        key=_KEY + "buckets_chart",
        example=example,
        **viz.STREAMLIT_CHART_KWARGS,
    )
    formats = HEATMAP_FORMATS if grid else GBM_BUCKET_FORMATS
    table_view(table, formats=formats)
    total = sign * 0.01 * (100.0 / notional) * sens.greeks["vega"]
    st.caption(
        f"Somme des buckets = vega total, {fr_num(total, 3)}{NNBSP}% du nominal "
        f"par point de vol, en {label}."
    )


def _parallel_vega(result: MeasureResult) -> None:
    """A model without bucketed vega (NGARCH-Q): the warning, then its one vega."""
    sens, sign = result.sens, note_sign()
    n_scale = 100.0 / float(result.term_sheet.notional)
    st.warning(f"Vega parallèle seulement. {sens.vega_note}")
    vega = sign * 0.01 * n_scale * float(np.sum(sens.bucket_vega))
    err = 0.01 * n_scale * float(np.sum(np.asarray(sens.bucket_se) ** 2) ** 0.5)
    stat_strip(
        [
            Stat(
                "Vega parallèle",
                f"{fr_signed(vega, 3)}{NNBSP}% ± {fr_num(err, 3)} pt",
                help=f"Valeur de la note pour un point de vol de plus sur toute la "
                f"surface, en{NNBSP}% du nominal, en {sign_label()}. ± une erreur type.",
            ),
            Stat(
                "Buckets",
                "aucun",
                help=f"{result.model} n’a pas de découpage du vega par cotation K×T "
                "ni par maturité.",
            ),
        ]
    )


# --- prediction --------------------------------------------------------------------


def predict_shock(ts: TermSheet) -> tuple[TermSheet, str] | None:
    """The shocked sheet of the question and its French wording, or None."""
    if ts.kind in _KI_KINDS:
        for step in (0.10, -0.10):
            level = round(ts.ki_barrier + step, 4)
            shocked = dataclasses.replace(ts, ki_barrier=level)
            if level > 0 and not shocked.validate():
                return shocked, (
                    f"la barrière KI de {fr_pct(ts.ki_barrier, 0)} à {fr_pct(level, 0)}"
                )
        return None
    if ts.cap is not None:
        shocked = dataclasses.replace(ts, cap=round(ts.cap + 0.5, 4))
        what = f"le cap de {fr_pct(ts.cap, 0)} à {fr_pct(shocked.cap, 0)}"
    else:
        # Pure linear participation scaling leaves strike-vega distribution
        # unchanged; adding a cap isolates the short cap-call skew effect.
        shocked = dataclasses.replace(ts, cap=1.40)
        what = f"un plafond à {fr_pct(1.40, 0)} (au lieu de sans plafond)"
    return (shocked, what) if not shocked.validate() else None


def _by_strike(
    sens: sensitivities.Sensitivities, *, notional: float = 100.0
) -> np.ndarray:
    return (0.01 * (100.0 / float(notional))) * np.asarray(sens.bucket_vega).sum(axis=0)


def _centre(by_strike: np.ndarray, levels: np.ndarray) -> float:
    weights = np.abs(by_strike)
    return float((weights * levels).sum() / weights.sum()) if weights.sum() else 0.0


def _shift_table(
    ts: TermSheet, shocked: TermSheet, *, model: str = PREDICT_MODEL
) -> tuple[pd.DataFrame, float, float]:
    market = get_market()
    levels = 100.0 * np.asarray(market.strikes, dtype=np.float64) / market.spot
    notional = float(ts.notional)
    before = _by_strike(
        _sensitivities(fingerprint(ts), ts, model, SENS_SMOOTHING_EPS),
        notional=notional,
    )
    after = _by_strike(
        _sensitivities(fingerprint(shocked), shocked, model, SENS_SMOOTHING_EPS),
        notional=notional,
    )
    table = pd.DataFrame(
        {"Strike (% spot)": levels, "Avant le choc": before, "Après le choc": after}
    )
    return table, _centre(before, levels), _centre(after, levels)


def predict_why(ts: TermSheet, answer: str) -> str:
    """Mechanism of the vega shift, then the direction the computation found.

    Only the KI shock (Phoenix, reverse convertible) names the barrier: part of
    the vega gathers where the note is most sensitive to the vol, near it. The
    centre of |vega| stays dominated by the strikes near the spot, so the text
    quotes the computed direction, not the centres (the caption gives them).
    """
    lead = "Une part du vega se concentre là où la note est la plus sensible à la vol"
    lead += ", près de la barrière KI." if ts.kind in _KI_KINDS else "."
    if answer == PREDICT_OPTIONS[2]:
        found = "Ici, le calcul ne montre pas de déplacement net du vega par strike."
    else:
        side = "hauts" if answer == PREDICT_OPTIONS[0] else "bas"
        found = (
            f"Ici, le calcul déplace le vega par strike vers des strikes plus {side}."
        )
    return f"{lead} {found}"


def _buckets_section(result: MeasureResult, ts_key: str) -> None:
    hdr = (
        "Vega par bucket et choc de plafond"
        if result.term_sheet.kind == "capital_protected"
        else "Vega par bucket et choc de barrière"
    )
    st.markdown(section_header_html("🗺️", hdr), unsafe_allow_html=True)
    _rank_message(result)
    _buckets_chart(result, ts_key)
    render_measure_buckets_guide(result.model, result.term_sheet)


# --- entry point --------------------------------------------------------------------


def render(state: ReplicationState) -> None:
    """Render the « Mesurer » tab (3 visible charts, 3D Greeks Hero first)."""
    model = _model_control()
    price = state.get("price")
    if not isinstance(price, PricerResult):
        st.info("Pricez d’abord la note dans l’onglet « Pricer ».")
        return
    if not st.session_state.get(_STARTED) and state.get("measure") is None:
        _start_gate(price.term_sheet, model)
        return
    recompute = False
    if state.stale_reason("measure") == "chain":
        render_stale_banner(state, "measure")
        if not state.chain_ready("price"):
            verb = "Corrigez" if state.status("price") == "invalid" else "Recalculez"
            st.info(f"{verb} d’abord l’onglet « Pricer », puis revenez ici.")
            return
        if not st.button(
            "Recalculer sur le term sheet actuel",
            key=_KEY + "recompute",
            type="primary",
        ):
            return
        recompute = True

    ts = price.term_sheet
    ts_key = fingerprint(ts)
    start = time.perf_counter()
    if model == "Heston":
        heston_jacobian()
    with st.spinner(f"Greeks et vega par bucket sous {model}…"):
        sens = _sensitivities(ts_key, ts, model, SENS_SMOOTHING_EPS)
    result = MeasureResult(ts, model, SENS_SMOOTHING_EPS, sens)
    state.put("measure", result, stage_hash(model))
    if recompute:
        st.rerun()
    render_stale_banner(state, "measure")  # invalid sheet: last valid Greeks
    render_measure_overview(ts)
    _greeks_section(result)
    _spot_greeks_section(result, ts_key)
    _buckets_section(result, ts_key)
    vol_surface_section(model, ts.maturity)
    st.markdown(
        section_header_html("📘", "Fondements théoriques de la mesure"),
        unsafe_allow_html=True,
    )
    theory_box("bucket_vega")
    theory_box("aad")
    theory_box("vibrato")
    logger.debug("measure tab rendered in %.3f s", time.perf_counter() - start)
