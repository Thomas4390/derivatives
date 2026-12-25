"""
Charts of the « Mesurer » tab
=============================

Pure figure builders (no Streamlit): the Greeks table, the vega buckets (K×T
heatmap under Heston, forward-vol bars under GBM), the AAD against finite
differences benchmark and the digital scene, each with the data frame of its
table-view twin. Chrome, colours and hover text come from ``charts/viz``.

Units
-----
The service returns derivatives per 1.00 of vol and of rate, on a notional of
100. The tab shows vega and rho per point (÷ 100), in % of the notional, the
units a trader reads. Delta is per point of spot (1 % of a spot of 100).

Sign
----
The service values are in the note's sign (the investor's). The builders take
values already multiplied by the viewpoint sign (``components.viewpoint``), or
a ``sign`` keyword for the Greeks table, and never import Streamlit.

Colour decisions (dataviz-spec Ruling R24)
------------------------------------------
- Heatmap: diverging and symmetric around 0, blue negative, red positive, the
  subtitle says so. This is why no method series may be blue on this tab.
- GBM bars: one series, the model, in GBM teal, with ±1 SE error bars.
- Benchmark: « AAD lissé » violet, « différences finies » secondary ink, one
  linear axis, a direct label at each endpoint.
- Digital scene: AAD lissé violet, Vibrato magenta (direct label, relief rule),
  différences finies secondary ink, naïf muted ink, error bars of ±2 SE, and a
  1 px reference line at the Black-Scholes delta.

Examples
--------
Each ``*_example`` builder reads ONE point of its chart (or of the vega shift
table) in a sentence with its numbers, shown under the figure.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    DIGITAL_MATURITY,
    DIGITAL_RATE,
    DIGITAL_SIGMA,
    DIGITAL_SPOT,
    DIGITAL_STRIKE,
)
from backend.utils.constants.time import CALENDAR_DAYS_PER_YEAR
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import legend_right, obs_axis_ticks
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_sig,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.services.sensitivities import SpotGreeksProfile
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "BENCHMARK_FORMATS",
    "DIGITAL_FORMATS",
    "GBM_BUCKET_FORMATS",
    "GREEKS_FORMATS",
    "GREEK_LABELS",
    "HEATMAP_FORMATS",
    "SPOT_GREEKS_FORMATS",
    "VEGA_SHIFT_FORMATS",
    "benchmark_example",
    "benchmark_figure",
    "benchmark_table",
    "digital_analytic_delta",
    "digital_example",
    "digital_figure",
    "digital_table",
    "gbm_bucket_example",
    "gbm_bucket_figure",
    "gbm_bucket_table",
    "greek_reading",
    "greeks_frame",
    "heatmap_figure",
    "heatmap_table",
    "significance",
    "spot_greeks_example",
    "spot_greeks_figure",
    "spot_greeks_table",
    "vega_shift_example",
    "vega_shift_figure",
]

_PER_POINT = 0.01  # per 1.00 of vol or rate -> per point
_VEGA_UNIT = "% nominal / pt de vol"
_SIGNIFICANCE_Z = 2.0

# label, scale applied to the service value, unit
GREEK_LABELS: dict[str, tuple[str, float, str]] = {
    "delta": ("Delta", 1.0, "% nominal / pt de spot"),
    "gamma": ("Gamma", 1.0, "% nominal / pt de spot²"),
    "vega": ("Vega", _PER_POINT, _VEGA_UNIT),
    "rho": ("Rho", _PER_POINT, "% nominal / pt de taux"),
    "theta": ("Thêta", 1.0, "% nominal / an"),
}


# --- Greeks table -------------------------------------------------------------------


def significance(value: float, se: float) -> viz.StatusBadge:
    """✓ Significatif when |value| ≥ 2 SE, ⚠ Non significatif otherwise.

    A zero SE (an exact value) is significant unless the value is zero too.
    """
    if not (math.isfinite(value) and math.isfinite(se)):
        return viz.status_badge("warning", "Non significatif")
    if abs(value) >= _SIGNIFICANCE_Z * se and value != 0.0:
        return viz.status_badge("good", "Significatif")
    return viz.status_badge("warning", "Non significatif")


# What moves, by Greek: the lead of the sentence (the unit of GREEK_LABELS).
_READING_LEADS: dict[str, str] = {
    "delta": f"Si le spot monte de 1{NNBSP}%,",
    "gamma": f"Si le spot bouge de 1{NNBSP}%, à la hausse comme à la baisse,",
    "vega": "Si la vol monte de 1 pt,",
    "rho": "Si les taux montent de 1 pt,",
    "theta": "Chaque jour qui passe, à marché inchangé,",
}


def greek_reading(key: str, value: float, se: float, actor: str) -> str:
    """One French sentence on a Greek in display units, from ``actor``'s side.

    ``value`` and ``se`` are in the units of ``GREEK_LABELS`` and already in the
    actor's sign. Delta is per point of a spot of 100, so per 1 % of the spot.
    Gamma reads as the convexity gain of a 1 % move (½ × gamma, on top of the
    delta), theta per calendar day. Under two SE the sentence says no more.
    """
    if significance(value, se).level != "good":
        label = GREEK_LABELS[key][0]
        return (
            f"{label} sous deux erreurs types{NNBSP}: on ne peut pas conclure "
            "sur son signe."
        )
    amount = value
    if key == "gamma":
        amount = 0.5 * value
    elif key == "theta":
        amount = value / CALENDAR_DAYS_PER_YEAR
    verb = "gagne" if amount > 0 else "perd"
    tail = " en plus de l’effet du delta" if key == "gamma" else ""
    return (
        f"{_READING_LEADS[key]} {actor} {verb} {fr_sig(abs(amount), 2)}{NNBSP}% "
        f"du nominal{tail}."
    )


def _notional_scale(notional: float) -> float:
    """Convert raw currency sensitivities into ``% of notional`` display units."""
    return 100.0 / float(notional)


def greeks_frame(
    greeks: dict[str, float],
    se: dict[str, float],
    methods: dict[str, str],
    sign: float = 1.0,
    actor: str = "l’investisseur",
    *,
    notional: float = 100.0,
) -> pd.DataFrame:
    """One row per Greek: value and SE in display units, status, reading, method, unit.

    ``sign`` turns the note-signed values into the viewpoint's (−1 for the desk),
    ``actor`` names it in the « Lecture » sentence. The SE stays positive.
    ``notional`` normalises raw currency sensitivities into ``% du nominal``.
    """
    n_scale = _notional_scale(notional)
    rows = []
    for key, (label, scale, unit) in GREEK_LABELS.items():
        value = sign * scale * n_scale * greeks[key]
        err = scale * n_scale * se[key]
        rows.append(
            {
                "Greek": label,
                "Valeur": value,
                "Erreur type": err,
                "Statut": significance(value, err).text,
                "Lecture": greek_reading(key, value, err, actor),
                "Méthode": methods[key],
                "Unité": unit,
            }
        )
    return pd.DataFrame(rows)


# --- vega buckets ----------------------------------------------------------------------


def _pct_levels(market: SyntheticMarket) -> np.ndarray:
    return 100.0 * np.asarray(market.strikes, dtype=np.float64) / market.spot


# Per-column formats of the table twins (components.table_view presets).
GREEKS_FORMATS: dict[str, str] = {
    "Valeur": "fixed:4",
    "Erreur type": "fixed:4",
}
SPOT_GREEKS_FORMATS: dict[str, str] = {
    "Spot (% spot)": "trimmed:1",
    "Delta (% / pt)": "fixed:3",
    "Gamma (% / pt²)": "fixed:4",
    "Vega (% / pt)": "fixed:3",
}
VEGA_SHIFT_FORMATS: dict[str, str] = {
    "Strike (% spot)": "integer",
    "Avant le choc": "significant:2",
    "Après le choc": "significant:2",
}
HEATMAP_FORMATS: dict[str, str] = {
    "Échéance (années)": "fixed:2",
    "Strike (% spot)": "integer",
    "Vega (% nominal / pt)": "significant:2",
    "Erreur type": "significant:2",
}
GBM_BUCKET_FORMATS: dict[str, str] = {
    "Vega (% nominal / pt)": "significant:2",
    "Erreur type": "significant:2",
}
BENCHMARK_FORMATS: dict[str, str] = {
    "Buckets": "integer",
    "AAD (ms)": "fixed:1",
    "Diff. finies (ms)": "fixed:1",
    "Diff. finies / AAD (×)": "fixed:2",
    "Écart max (% nominal / vol)": "scientific:3",
}
DIGITAL_FORMATS: dict[str, str] = {
    "Delta": "fixed:5",
    "Erreur type": "significant:2",
    "Écart à l’analytique": "significant:2",
}


def heatmap_table(
    bucket: np.ndarray,
    se: np.ndarray,
    market: SyntheticMarket,
    *,
    notional: float = 100.0,
) -> pd.DataFrame:
    """Long table of the K×T buckets (per vol point) with their SE."""
    factor = _PER_POINT * _notional_scale(notional)
    levels = _pct_levels(market)
    mats = np.asarray(market.maturities, dtype=np.float64)
    tt, kk = np.meshgrid(mats, levels, indexing="ij")
    return pd.DataFrame(
        {
            "Échéance (années)": tt.ravel(),
            "Strike (% spot)": kk.ravel(),
            "Vega (% nominal / pt)": factor * np.asarray(bucket).ravel(),
            "Erreur type": factor * np.asarray(se).ravel(),
        }
    )


def heatmap_figure(
    bucket: np.ndarray,
    se: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
    sign_text: str = "signe de l’investisseur",
    *,
    notional: float = 100.0,
) -> go.Figure:
    """K×T vega heatmap, symmetric diverging scale, SE in the hover.

    ``bucket`` is already in the viewpoint's sign, ``sign_text`` names it in the
    subtitle. The title names the largest |vega|, whatever the sign.
    """
    factor = _PER_POINT * _notional_scale(notional)
    z = factor * np.asarray(bucket, dtype=np.float64)
    err = factor * np.asarray(se, dtype=np.float64)
    levels = _pct_levels(market)
    mats = np.asarray(market.maturities, dtype=np.float64)
    bound = float(np.max(np.abs(z))) or 1.0
    i, j = np.unravel_index(int(np.argmax(np.abs(z))), z.shape)
    title = (
        f"Vega maximal à K = {fr_num(levels[j], 0)}{NNBSP}%, "
        f"T = {fr_years(float(mats[i]))}"
    )
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=levels,
            y=mats,
            customdata=err,
            zmin=-bound,
            zmax=bound,
            hovertemplate=viz.hovertemplate(
                "%{z:.2g}",
                _VEGA_UNIT,
                context=f"K %{{x:.0f}}{NNBSP}% · T %{{y:.2f}} an<br>"
                "erreur type %{customdata:.2g}",
            ),
            **viz.heatmap_style(colorbar_title="Vega<br>% nominal<br>/ pt de vol"),
        )
    )
    layout = viz.base_layout(
        title,
        f"Bleu négatif, rouge positif, {sign_text}",
        "Strike (% du spot)",
        "Échéance (années)",
    )
    layout["xaxis"]["tickvals"] = list(levels)
    layout["yaxis"]["showgrid"] = False
    fig.update_layout(**layout)
    if maturity < mats[-1]:
        viz.add_reference_line(
            fig, y=maturity, label="Échéance de la note", position="top right"
        )
    return fig


def _intervals(market: SyntheticMarket, maturity: float) -> tuple[np.ndarray, int]:
    mats = np.asarray(market.maturities, dtype=np.float64)
    n = int(np.searchsorted(mats, maturity - 1e-9, side="left")) + 1
    return mats, min(n, mats.size)


def _interval_labels(mats: np.ndarray, n: int) -> list[str]:
    edges = np.concatenate([[0.0], mats[:n]])
    return [f"{fr_num(a, 2)}–{fr_num(b, 2)}" for a, b in itertools.pairwise(edges)]


def gbm_bucket_table(
    bucket: np.ndarray,
    se: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
    *,
    notional: float = 100.0,
) -> pd.DataFrame:
    """Forward-vol buckets up to the note maturity, per vol point, with SE."""
    factor = _PER_POINT * _notional_scale(notional)
    mats, n = _intervals(market, maturity)
    return pd.DataFrame(
        {
            "Intervalle (années)": _interval_labels(mats, n),
            "Vega (% nominal / pt)": factor * np.asarray(bucket)[:n],
            "Erreur type": factor * np.asarray(se)[:n],
        }
    )


def _interval_unit(label: str) -> str:
    hi_str = label.split("–")[-1].replace(",", ".")
    try:
        return "an" if float(hi_str) < 2.0 else "ans"
    except ValueError:
        return "ans"


def gbm_bucket_figure(
    bucket: np.ndarray,
    se: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
    sign_text: str = "signe de l’investisseur",
    *,
    notional: float = 100.0,
) -> go.Figure:
    """Bars of the GBM forward-vol buckets with ±1 SE error bars."""
    table = gbm_bucket_table(bucket, se, market, maturity, notional=notional)
    values = table["Vega (% nominal / pt)"].to_numpy()
    k = int(np.argmax(np.abs(values)))
    iv_k = str(table["Intervalle (années)"][k])
    title = f"Vega le plus fort sur {iv_k} {_interval_unit(iv_k)}"
    color = viz.color_for("GBM")
    mats, n = _intervals(market, maturity)
    edges = np.concatenate([[0.0], mats[:n]])
    mids = 0.5 * (edges[:-1] + edges[1:])
    span = float(edges[-1])
    fig = go.Figure(
        go.Bar(
            x=mids,
            y=values,
            width=viz.capped_bar_width(mids, span=span),
            text=table["Intervalle (années)"],
            textposition="none",
            name="GBM",
            marker=viz.bar_marker(color),
            error_y={
                "type": "data",
                "array": table["Erreur type"].to_numpy(),
                "color": viz.INK_SECONDARY,
                "thickness": 1,
                "width": 3,
            },
            customdata=table["Erreur type"].to_numpy(),
            hovertemplate=viz.hovertemplate(
                "%{y:.3f}",
                _VEGA_UNIT,
                context="intervalle %{text} an<br>erreur type %{customdata:.3f}",
            ),
        )
    )
    layout = viz.base_layout(
        title,
        f"Vega en vol forward par intervalle, ± 1 erreur type, {sign_text}",
        "Maturité (années), une barre par intervalle",
        "Vega (% nominal / pt de vol)",
    )
    tickvals, ticktext = obs_axis_ticks(mats[:n], include_zero=True, max_ticks=14)
    layout["xaxis"]["tickmode"] = "array"
    layout["xaxis"]["tickvals"] = tickvals
    layout["xaxis"]["ticktext"] = ticktext
    layout["xaxis"]["range"] = [0.0, span]
    fig.update_layout(**layout)
    return fig


def gbm_bucket_example(
    bucket: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
    actor: str,
    *,
    notional: float = 100.0,
) -> str:
    """The interval of largest |vega| read in one sentence, from ``actor``'s side.

    ``bucket`` is per 1.00 of vol and already in the actor's sign.
    """
    table = gbm_bucket_table(
        bucket, np.zeros_like(bucket), market, maturity, notional=notional
    )
    values = table["Vega (% nominal / pt)"].to_numpy()
    if not np.any(values):
        return (
            "Tous les intervalles valent zéro : la note ne dépend d’aucune vol forward."
        )
    k = int(np.argmax(np.abs(values)))
    value = float(values[k])
    verb = "gagne" if value > 0 else "perd"
    iv_k = str(table["Intervalle (années)"][k])
    return (
        f"L’intervalle {iv_k} {_interval_unit(iv_k)} vaut "
        f"{fr_sig(value, 2)}{NNBSP}% du nominal par point de vol{NNBSP}: si la vol "
        f"forward de cet intervalle monte d’un point, {actor} {verb} "
        f"{fr_sig(abs(value), 2)}{NNBSP}% du nominal."
    )


def vega_shift_example(
    levels: np.ndarray, before: np.ndarray, after: np.ndarray
) -> str:
    """The strike where the vega by strike moves the most under the shock.

    ``before`` and ``after`` are per point of vol, already in the viewpoint's
    sign, ``levels`` the strikes in % of the spot.
    """
    move = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    if not np.any(move):
        return "Le choc ne déplace le vega d’aucun strike."
    k = int(np.argmax(np.abs(move)))
    return (
        f"Au strike {fr_num(float(levels[k]), 0)}{NNBSP}%, le vega passe de "
        f"{fr_sig(float(before[k]), 2)} à {fr_sig(float(after[k]), 2)}{NNBSP}% du "
        "nominal par point de vol, le plus fort déplacement de tous les strikes."
    )


def vega_shift_figure(
    levels: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    ts: TermSheet,
    *,
    sign_text: str = "signe du desk",
) -> go.Figure:
    """Grouped bars of vega by strike before vs. after the term-sheet shock."""
    x = np.asarray(levels, dtype=np.float64)
    b = np.asarray(before, dtype=np.float64)
    a = np.asarray(after, dtype=np.float64)
    fig = go.Figure()
    for name, y, entity in (
        ("Avant le choc", b, "avant"),
        ("Après le choc", a, "après"),
    ):
        fig.add_trace(
            go.Bar(
                x=x,
                y=y,
                name=name,
                marker=viz.bar_marker(viz.color_for(entity)),
                hovertemplate=viz.hovertemplate("%{y:.3f}", _VEGA_UNIT, name=name),
            )
        )
    layout = viz.base_layout(
        f"Vega par strike{NNBSP}: avant vs après choc",
        f"Sommé sur les échéances, {sign_text}",
        "Strike (% du spot)",
        "Vega (% nominal / pt de vol)",
        legend=True,
        hovermode="x unified",
        hover_title=f"<b>strike %{{x:.0f}}{NNBSP}%</b>",
    )
    layout["barmode"] = "group"
    layout["xaxis"]["tickvals"] = list(x)
    legend_right(layout, title="<b>Choc</b>")
    fig.update_layout(**layout)
    if ts.kind in ("phoenix", "reverse_convertible"):
        ki = 100.0 * float(ts.ki_barrier)
        if float(np.min(x)) <= ki <= float(np.max(x)):
            viz.add_reference_line(
                fig,
                x=ki,
                label=f"Barrière KI {fr_num(ki, 0)}{NNBSP}%",
            )
    return fig


# --- spot Greeks profile ---------------------------------------------------------------


def spot_greeks_table(
    profile: SpotGreeksProfile,
    sign: float = 1.0,
    *,
    notional: float | None = None,
) -> pd.DataFrame:
    """Spot profile of Delta, Gamma and Vega in display units."""
    n_scale = _notional_scale(profile.notional if notional is None else notional)
    return pd.DataFrame(
        {
            "Spot (% spot)": np.asarray(profile.spots_pct, dtype=np.float64),
            "Delta (% / pt)": sign
            * n_scale
            * np.asarray(profile.delta, dtype=np.float64),
            "Gamma (% / pt²)": sign
            * n_scale
            * np.asarray(profile.gamma, dtype=np.float64),
            "Vega (% / pt)": (
                _PER_POINT * sign * n_scale * np.asarray(profile.vega, dtype=np.float64)
            ),
        }
    )


def spot_greeks_figure(
    profile: SpotGreeksProfile,
    ts: TermSheet,
    sign: float = 1.0,
    sign_text: str = "signe du desk",
) -> go.Figure:
    """Three stacked spot profiles: Delta(S), Gamma(S) and Vega(S)."""
    n_scale = _notional_scale(ts.notional)
    x = np.asarray(profile.spots_pct, dtype=np.float64)
    d = n_scale * np.asarray(profile.delta, dtype=np.float64)
    g = n_scale * np.asarray(profile.gamma, dtype=np.float64)
    v = n_scale * np.asarray(profile.vega, dtype=np.float64)
    if x.size > 1:
        order = np.argsort(x, kind="stable")
        x, d, g, v = x[order], d[order], g[order], v[order]
    series = (
        (
            "Delta",
            sign * d,
            "% nominal / pt de spot",
            "Delta (% / pt)",
        ),
        (
            "Gamma",
            sign * g,
            "% nominal / pt de spot²",
            "Gamma (% / pt²)",
        ),
        (
            "Vega",
            _PER_POINT * sign * v,
            _VEGA_UNIT,
            "Vega (% / pt vol)",
        ),
    )
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07)
    for row, (name, y, unit, _) in enumerate(series, start=1):
        color = viz.color_for(name)
        fmt = "%{y:.4f}" if name == "Gamma" else "%{y:.3f}"
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=name,
                mode="lines+markers",
                line=viz.line_style(color),
                marker=viz.marker_style(color, size=8),
                hovertemplate=viz.hovertemplate(fmt, unit, name=name),
            ),
            row=row,
            col=1,
        )
    lo, hi = float(np.min(x)), float(np.max(x))
    markers: list[tuple[float, str, str]] = []
    if ts.kind != "capital_protected":
        ki = 100.0 * float(ts.ki_barrier)
        if lo <= ki <= hi:
            markers.append((ki, f"Barrière KI {fr_num(ki, 0)}{NNBSP}%", "top left"))
    if ts.kind == "phoenix":
        ac = 100.0 * float(ts.autocall_trigger)
        if lo <= ac <= hi:
            markers.append(
                (ac, f"Seuil de rappel {fr_num(ac, 0)}{NNBSP}%", "top right")
            )
    for x_val, label, pos in markers:
        for row in (1, 2, 3):
            kw: dict[str, object] = {}
            if row == 1:
                kw = {
                    "annotation_text": label,
                    "annotation_position": pos,
                    "annotation_font": {"color": viz.INK_SECONDARY, "size": 11},
                    "annotation_bgcolor": viz.SURFACE,
                    "annotation_bordercolor": viz.GRID,
                    "annotation_borderwidth": 1,
                    "annotation_borderpad": 2,
                }
            fig.add_vline(
                x=x_val,
                line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dash"},
                layer="below",
                row=row,
                col=1,
                **kw,
            )
    layout = viz.base_layout(
        "Profil des Greeks selon le spot",
        f"Sous {profile.model}, {sign_text}",
        "",
        "",
        height=640,
        legend=True,
        hovermode="x unified",
        hover_title=f"<b>spot %{{x:g}}{NNBSP}%</b>",
    )
    legend_right(layout, title="<b>Sensibilités</b>")
    xaxis = layout.pop("xaxis")
    yaxis = layout.pop("yaxis")
    fig.update_layout(**layout)
    fig.update_xaxes(**xaxis)
    fig.update_xaxes(title={"text": "Spot (% du spot initial)"}, row=3, col=1)
    fig.update_yaxes(**yaxis)
    for row, (_, y_vals, _, y_title) in enumerate(series, start=1):
        y_kw: dict[str, object] = {}
        if row == 1 and y_vals.size:
            y_lo = float(np.nanmin(y_vals))
            y_hi = float(np.nanmax(y_vals))
            span = max(y_hi - y_lo, 0.2)
            # Leave clean top headroom above Delta so KI/Autocall pills never touch the curve.
            y_kw["range"] = [y_lo - 0.12 * span, y_hi + 0.24 * span]
        fig.update_yaxes(
            title={"text": y_title},
            zeroline=True,
            zerolinecolor=viz.BASELINE,
            zerolinewidth=1,
            row=row,
            col=1,
            **y_kw,
        )
    return fig


def spot_greeks_example(
    profile: SpotGreeksProfile,
    sign: float = 1.0,
    actor: str = "le desk",
    *,
    notional: float | None = None,
) -> str:
    """The spot level of largest |Delta| read with its Delta, Gamma and Vega."""
    x = np.asarray(profile.spots_pct, dtype=np.float64)
    if x.size == 0:
        return "Profil vide."
    n_scale = _notional_scale(profile.notional if notional is None else notional)
    d = sign * n_scale * np.asarray(profile.delta, dtype=np.float64)
    g = sign * n_scale * np.asarray(profile.gamma, dtype=np.float64)
    v = _PER_POINT * sign * n_scale * np.asarray(profile.vega, dtype=np.float64)
    k = int(np.argmax(np.abs(d)))
    return (
        f"À S = {fr_trim(float(x[k]), 1)}{NNBSP}% du spot initial, le delta atteint "
        f"{fr_sig(float(d[k]), 2)}{NNBSP}%/pt, le gamma "
        f"{fr_sig(float(g[k]), 2)}{NNBSP}%/pt² et le vega "
        f"{fr_sig(float(v[k]), 2)}{NNBSP}%/pt pour {actor}."
    )


# --- benchmark ---------------------------------------------------------------------------

_AAD, _FD = "AAD lissé", "différences finies"


def benchmark_table(df: pd.DataFrame) -> pd.DataFrame:
    """Times in ms, speed-up and max |AAD − FD| on the smoothed payoff."""
    return pd.DataFrame(
        {
            "Buckets": df.n_buckets.astype(int),
            "AAD (ms)": 1e3 * df.aad_s,
            "Diff. finies (ms)": 1e3 * df.fd_s,
            "Diff. finies / AAD (×)": df.fd_s / df.aad_s,
            "Écart max (% nominal / vol)": df.max_abs_diff,
        }
    )


def benchmark_figure(df: pd.DataFrame) -> go.Figure:
    """AAD and FD time against the number of buckets, one linear axis."""
    n = df.n_buckets.to_numpy()
    wins = (df.fd_s > df.aad_s).to_numpy()
    # First count from which AAD stays ahead for every larger count (stable title).
    tail = np.logical_and.accumulate(wins[::-1])[::-1]
    faster = df.loc[tail, "n_buckets"]
    if faster.empty:
        title = f"Différences finies devant jusqu’à {int(n[-1])}"
    else:
        title = f"AAD plus rapide dès {int(faster.iloc[0])} buckets"
    fig = go.Figure()
    for name, col in ((_AAD, "aad_s"), (_FD, "fd_s")):
        color = viz.color_for(name)
        y = 1e3 * df[col].to_numpy()
        fig.add_trace(
            go.Scatter(
                x=n,
                y=y,
                name=name,
                mode="lines+markers",
                line=viz.line_style(color),
                marker=viz.marker_style(color),
                hovertemplate=viz.hovertemplate("%{y:.1f}", "ms", name=name),
            )
        )
        viz.direct_label(
            fig,
            float(n[-1]),
            float(y[-1]),
            f"{fr_num(float(y[-1]), 0)} ms",
            xanchor="right",
            xshift=-8,
            yshift=6,
        )
    layout = viz.base_layout(
        title,
        "Temps du vega par bucket, à chaud, mêmes normales",
        "Nombre de buckets de vol",
        "Temps (ms)",
        legend=True,
        hovermode="x unified",
        hover_title="<b>%{x} buckets</b>",
    )
    layout["xaxis"]["tickvals"] = list(n)
    layout["yaxis"]["rangemode"] = "tozero"
    legend_right(layout, title="<b>Méthodes</b>")
    fig.update_layout(**layout)
    return fig


def benchmark_example(df: pd.DataFrame) -> str:
    """The largest bucket count of the bench read in one sentence."""
    row = df.loc[df.n_buckets.idxmax()]
    aad, fd = 1e3 * float(row.aad_s), 1e3 * float(row.fd_s)
    ratio = fd / aad if aad > 0 else math.inf
    if ratio >= 1.0:
        tail = f"soit {fr_num(ratio, 1)} fois moins de temps"
    else:
        tail = f"soit {fr_num(1.0 / ratio, 1)} fois plus de temps"
    return (
        f"À {int(row.n_buckets)} buckets, l’AAD calcule tous les vegas en "
        f"{fr_num(aad, 1)} ms, contre {fr_num(fd, 1)} ms pour les différences "
        f"finies, {tail}."
    )


# --- digital scene -----------------------------------------------------------------------

_DIGITAL_NAMES: dict[str, str] = {
    "naïf": "naïf",
    "lissé": _AAD,
    "vibrato": "Vibrato",
    "différences finies": _FD,
}
_DIGITAL_ORDER = ("naïf", "lissé", "vibrato", "différences finies")
_DIGITAL_Z = 2.0


def digital_analytic_delta() -> float:
    """Black-Scholes delta of the cash-or-nothing call of the scene."""
    vol_t = DIGITAL_SIGMA * math.sqrt(DIGITAL_MATURITY)
    d2 = (
        math.log(DIGITAL_SPOT / DIGITAL_STRIKE)
        + (DIGITAL_RATE - 0.5 * DIGITAL_SIGMA**2) * DIGITAL_MATURITY
    ) / vol_t
    return (
        math.exp(-DIGITAL_RATE * DIGITAL_MATURITY)
        * norm.pdf(d2)
        / (DIGITAL_SPOT * vol_t)
    )


def digital_table(df: pd.DataFrame) -> pd.DataFrame:
    """Delta, SE and deviation from the analytic delta, in the scene order."""
    ref = digital_analytic_delta()
    rows = []
    for method in _DIGITAL_ORDER:
        for _, r in df[df.method == method].iterrows():
            label = _DIGITAL_NAMES[method]
            if method == "lissé":
                label += f" (ε = {fr_num(float(r.eps), 3)})"
            rows.append(
                {
                    "Méthode": label,
                    "Delta": r.value,
                    "Erreur type": r.std_error,
                    "Écart à l’analytique": r.value - ref,
                }
            )
    return pd.DataFrame(rows)


_DEV_SCALE = 1e4  # deviations shown in units of 10⁻⁴
_DEV_UNIT = "× 10⁻⁴"


def digital_figure(df: pd.DataFrame) -> go.Figure:
    """Deviation from the Black-Scholes delta, ±2 SE bars, naïf as a note.

    Bias reads as the offset from the 0 line, variance as the bar length. The
    naïf delta (exactly 0, a bias of minus the whole delta) would crush that
    scale, so it is an annotation, never a point.
    """
    ref = digital_analytic_delta()
    fig = go.Figure()
    lows, highs = [0.0], [0.0]
    smooth_title = None
    for method in _DIGITAL_ORDER[1:]:
        rows = df[df.method == method]
        if rows.empty:
            continue
        name = _DIGITAL_NAMES[method]
        color = viz.color_for(name)
        dev = _DEV_SCALE * (rows.value.to_numpy() - ref)
        bar = _DEV_SCALE * _DIGITAL_Z * rows.std_error.to_numpy()
        lows.append(float(np.min(dev - bar)))
        highs.append(float(np.max(dev + bar)))
        label = name
        if method == "lissé":
            eps = fr_num(float(rows.eps.iloc[0]), 3)
            label = f"{name}<br>ε = {eps}"
            significant = abs(dev[0]) > bar[0]
            smooth_title = (
                f"Lissé à ε = {eps}\u202f: biais de {fr_num(dev[0], 1)} {_DEV_UNIT}"
                if significant
                else f"Lissé à ε = {eps}\u202f: biais sous le bruit"
            )
        fig.add_trace(
            go.Scatter(
                x=[label] * len(rows),
                y=dev,
                name=name,
                mode="markers",
                marker=viz.marker_style(color, size=11),
                error_y={
                    "type": "data",
                    "array": bar,
                    "color": color,
                    "thickness": 1.5,
                    "width": 8,
                },
                customdata=_DEV_SCALE * rows.std_error.to_numpy(),
                hovertemplate=viz.hovertemplate(
                    "%{y:.2f}",
                    _DEV_UNIT,
                    context="écart au delta analytique<br>erreur type %{customdata:.2f}",
                    name=name,
                ),
            )
        )
    viz.add_reference_line(
        fig, y=0.0, label="delta analytique", position="bottom right"
    )
    naive = df.loc[df.method == "naïf", "value"]
    if not naive.empty:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.0,
            y=0.0,
            xanchor="left",
            yanchor="bottom",
            showarrow=False,
            text=(
                f"naïf\u202f: {fr_num(float(naive.iloc[0]), 0)}, gradient nul, "
                f"biais {fr_num(float(naive.iloc[0]) - ref, 4)} (hors échelle)"
            ),
            font={"color": viz.INK, "size": 11},
            bgcolor=viz.SURFACE,
        )
    pad = 0.15 * (max(highs) - min(lows)) or 1.0
    layout = viz.base_layout(
        smooth_title or "Écart au delta analytique par méthode",
        "Écart au delta analytique, barres ± 2 erreurs types",
        "Méthode",
        f"Écart au delta analytique ({_DEV_UNIT})",
        legend=True,
    )
    layout["yaxis"]["range"] = [min(lows) - 2 * pad, max(highs) + pad]
    legend_right(layout, title="<b>Méthodes</b>")
    fig.update_layout(**layout)
    return fig


def digital_example(df: pd.DataFrame) -> str:
    """The smoothed point of the digital scene read in one sentence."""
    rows = df[df.method == "lissé"]
    if rows.empty:
        return "Aucun point lissé dans la scène."
    row = rows.iloc[0]
    dev = _DEV_SCALE * (float(row.value) - digital_analytic_delta())
    err = _DEV_SCALE * _DIGITAL_Z * float(row.std_error)
    verdict = (
        "un biais net, plus large que le bruit"
        if abs(dev) > err
        else "un biais caché dans le bruit"
    )
    return (
        f"Lissé à ε = {fr_num(float(row.eps), 3)}, le delta s’écarte de "
        f"{fr_num(dev, 1)} {_DEV_UNIT} du delta analytique, pour des barres de "
        f"± {fr_num(err, 1)} {_DEV_UNIT}{NNBSP}: {verdict}."
    )
