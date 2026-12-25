"""
Diagnostic charts 2 & 3 of the « Couvrir » tab
==============================================

Pure Plotly figure builders (no Streamlit) for ``services.hedge_diagnostics``:

- **Chart 2 (``hedge_greeks_profile_figure``)**: 4-Greek P&L-equivalent balance
  at ``S0`` (Delta, Gamma, Vega, Theta in % of notional, desk sign) stacked over
  a switchable spot profile (Gamma, Delta, Vega, Value).
- **Chart 3 (``hedge_architecture_figure``)**: side-by-side ``K × T`` bubble map
  over the optional 2D note vega backdrop and shield survival staircase over
  ``t in [0, T]``.

Every colour comes strictly from ``charts/viz/tokens.py`` (zero hex literals).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.utils.constants.replication import HEDGE_QTY_ZERO_TOL
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import legend_right, obs_axis_ticks
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.services.hedge_diagnostics import (
    HedgeArchitecture,
    HedgeGreeksDiagnostic,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "ARCH_VIEWS",
    "GREEK_PROFILE_METRICS",
    "HEDGE_ARCH_FORMATS",
    "HEDGE_GREEKS_FORMATS",
    "hedge_architecture_example",
    "hedge_architecture_figure",
    "hedge_architecture_table",
    "hedge_greeks_profile_example",
    "hedge_greeks_profile_figure",
    "hedge_greeks_profile_table",
]

GREEK_PROFILE_METRICS: tuple[str, ...] = ("Gamma", "Delta", "Vega", "Valeur")
ARCH_VIEWS: tuple[str, ...] = ("Architecture & survie", "Frontière coût–résidu")

HEDGE_GREEKS_FORMATS: dict[str, str] = {
    "Spot (% spot)": "trimmed:1",
    "Valeur note (%)": "fixed:2",
    "Valeur couverture (%)": "fixed:2",
    "Delta note (% / pt)": "fixed:3",
    "Delta couverture (% / pt)": "fixed:3",
    "Gamma note (% / pt²)": "fixed:4",
    "Gamma couverture (% / pt²)": "fixed:4",
    "Vega note (% / pt)": "fixed:3",
    "Vega couverture (% / pt)": "fixed:3",
}

HEDGE_ARCH_FORMATS: dict[str, str] = {
    "Strike (% spot)": "integer",
    "Échéance (années)": "trimmed:2",
    "Quantité": "significant:3",
    "Part vega (%)": "percent:1",
    "Coût (%)": "fixed:3",
}

_METRIC_SPEC: dict[str, tuple[str, str, str, str, int, str]] = {
    "Gamma": ("note_gamma", "hedge_gamma", "Gamma (% nominal / pt²)", "%{y:+.4f}", 4, "% / pt²"),
    "Delta": ("note_delta", "hedge_delta", "Delta (% nominal / pt)", "%{y:+.3f}", 3, "% / pt"),
    "Vega": ("note_vega", "hedge_vega", "Vega (% nominal / pt vol)", "%{y:+.3f}", 3, "% / pt"),
    "Valeur": ("note_values", "hedge_values", "Valeur rebasée (% nominal)", "%{y:+.2f}", 2, "% du nominal"),
}

_OPTION_SYMBOL: dict[bool, str] = {True: "circle", False: "diamond"}


def _ki_label(ts: TermSheet, ki_pct: float) -> str:
    base = f"Barrière KI {fr_num(ki_pct, 0)}{NNBSP}%"
    return f"{base} (échéance)" if ts.barrier_monitoring == "maturity" else base


def _spot_markers(ts: TermSheet, lo: float, hi: float) -> list[tuple[float, str, str]]:
    span = max(hi - lo, 1.0)

    def _pos(x_val: float, default: str) -> str:
        if x_val <= lo + 0.22 * span:
            return "top right"
        if x_val >= hi - 0.22 * span:
            return "top left"
        return default

    out: list[tuple[float, str, str]] = []
    if ts.kind == "capital_protected":
        if lo <= 100.0 <= hi:
            out.append((100.0, f"Fixing 100{NNBSP}%", _pos(100.0, "top left")))
        if ts.cap is not None and lo <= (cap_pct := 100.0 * float(ts.cap)) <= hi:
            out.append((cap_pct, f"Plafond {fr_num(cap_pct, 0)}{NNBSP}%", _pos(cap_pct, "top right")))
        return out
    ki = 100.0 * float(ts.ki_barrier)
    if lo <= ki <= hi:
        out.append((ki, _ki_label(ts, ki), _pos(ki, "top right")))
    if ts.kind == "phoenix" and lo <= (ac := 100.0 * float(ts.autocall_trigger)) <= hi:
        out.append((ac, f"Seuil de rappel {fr_num(ac, 0)}{NNBSP}%", _pos(ac, "top right")))
    return out


# --- Chart 2: 4-Greek P&L balance + switchable spot profile ----------------------


def hedge_greeks_profile_table(diag: HedgeGreeksDiagnostic) -> pd.DataFrame:
    """Spot table of rebased value, Delta, Gamma and Vega for note vs. hedge."""
    return pd.DataFrame(
        {
            "Spot (% spot)": np.asarray(diag.spots_pct, dtype=np.float64),
            "Valeur note (%)": np.asarray(diag.note_values, dtype=np.float64),
            "Valeur couverture (%)": np.asarray(diag.hedge_values, dtype=np.float64),
            "Delta note (% / pt)": np.asarray(diag.note_delta, dtype=np.float64),
            "Delta couverture (% / pt)": np.asarray(diag.hedge_delta, dtype=np.float64),
            "Gamma note (% / pt²)": np.asarray(diag.note_gamma, dtype=np.float64),
            "Gamma couverture (% / pt²)": np.asarray(diag.hedge_gamma, dtype=np.float64),
            "Vega note (% / pt)": np.asarray(diag.note_vega, dtype=np.float64),
            "Vega couverture (% / pt)": np.asarray(diag.hedge_vega, dtype=np.float64),
        }
    )


def hedge_greeks_profile_example(
    diag: HedgeGreeksDiagnostic, metric: str = "Gamma", *, sign: float = -1.0
) -> str:
    """Read the largest residual Greek at ``S0`` and the peak spot-profile gap."""
    if metric not in _METRIC_SPEC:
        raise ValueError(f"Unknown metric {metric!r}, expected one of {GREEK_PROFILE_METRICS}")
    mult = -1.0 if sign > 0.0 else 1.0
    top = max(diag.impacts, key=lambda imp: abs(imp.net))
    lead = (
        f"En S₀, le principal résiduel vient de {top.label} "
        f"({fr_signed(mult * top.net, 2)}{NNBSP}% du nominal, note "
        f"{fr_signed(mult * top.note_desk, 2)} contre couverture {fr_signed(mult * top.hedge_desk, 2)})."
    )
    x = np.asarray(diag.spots_pct, dtype=np.float64)
    if x.size == 0:
        return lead
    note_attr, hedge_attr, _, _, dec, unit = _METRIC_SPEC[metric]
    ny = np.asarray(getattr(diag, note_attr), dtype=np.float64)
    hy = np.asarray(getattr(diag, hedge_attr), dtype=np.float64)
    gap = np.abs(hy - ny)
    k = int(np.argmax(gap)) if np.any(gap > 0.0) else int(np.argmin(np.abs(x - 100.0)))
    return (
        f"{lead} Sur le profil {metric}, l’écart culmine à "
        f"S = {fr_trim(float(x[k]), 1)}{NNBSP}% "
        f"({fr_signed(float(ny[k]), dec)} contre {fr_signed(float(hy[k]), dec)}{NNBSP}{unit})."
    )


def hedge_greeks_profile_figure(
    diag: HedgeGreeksDiagnostic,
    ts: TermSheet,
    *,
    metric: str = "Gamma",
    sign: float = -1.0,
) -> go.Figure:
    """Two stacked rows: 4-Greek balance at ``S0`` and switchable spot profile."""
    if metric not in _METRIC_SPEC:
        raise ValueError(f"Unknown metric {metric!r}, expected one of {GREEK_PROFILE_METRICS}")

    mult = -1.0 if sign > 0.0 else 1.0
    sign_txt = "signe de l’investisseur" if sign > 0.0 else "signe du desk"
    note_bar_name = "Note détenue" if sign > 0.0 else "Note vendue"

    note_attr, hedge_attr, y2_title, val_fmt, _, unit = _METRIC_SPEC[metric]
    x = np.asarray(diag.spots_pct, dtype=np.float64)
    ny = np.asarray(getattr(diag, note_attr), dtype=np.float64)
    hy = np.asarray(getattr(diag, hedge_attr), dtype=np.float64)
    if x.size > 1:
        order = np.argsort(x, kind="stable")
        x, ny, hy = x[order], ny[order], hy[order]

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.42, 0.58],
        vertical_spacing=0.14,
        subplot_titles=(
            f"Bilan des 4 Grecs en S₀ (% du nominal, {sign_txt})",
            f"Profil {metric} selon le spot (orientation réplication)",
        ),
    )
    fig.update_annotations(font={"color": viz.INK_SECONDARY, "size": 12})

    cats = [imp.label for imp in diag.impacts]
    custom_bar = [
        [imp.shock_desc, mult * imp.note_desk, mult * imp.hedge_desk, mult * imp.net]
        for imp in diag.impacts
    ]
    bar_series = (
        (note_bar_name, "avant", [mult * imp.note_desk for imp in diag.impacts]),
        ("Couverture", "Position ajoutée", [mult * imp.hedge_desk for imp in diag.impacts]),
        ("Résiduel net", "après", [mult * imp.net for imp in diag.impacts]),
    )
    for idx, (name, entity, vals) in enumerate(bar_series):
        fig.add_trace(
            go.Bar(
                x=cats, y=vals, name=name, legendgroup="bilan",
                legendgrouptitle={"text": "Bilan S₀ (barres)"} if idx == 0 else None,
                marker=viz.bar_marker(viz.color_for(entity)),
                text=[fr_signed(v, 2) for v in vals], textposition="outside",
                textfont={"color": viz.INK_SECONDARY, "size": 10}, cliponaxis=False,
                customdata=custom_bar,
                hovertemplate=viz.hovertemplate(
                    "%{y:+.2f}", "% du nominal",
                    context="%{customdata[0]}<br>Note %{customdata[1]:+.2f} · Couv. %{customdata[2]:+.2f} · Net %{customdata[3]:+.2f}",
                    name=name,
                ),
            ),
            row=1, col=1,
        )

    for idx, (name, y_vals) in enumerate((("Note vendue", ny), ("Couverture construite", hy))):
        color = viz.color_for(name)
        extra: dict[str, object] = {"fill": "tonexty", "fillcolor": viz.fill_color(name, 0.14)} if idx == 1 else {}
        fig.add_trace(
            go.Scatter(
                x=x, y=y_vals, name=name, legendgroup="profil",
                legendgrouptitle={"text": "Profil spot"} if idx == 0 else None,
                mode="lines+markers", line=viz.line_style(color, viz.dash_for(name)),
                marker=viz.marker_style(color, size=7),
                hovertemplate=viz.hovertemplate(val_fmt, unit, context=f"spot %{{x:.1f}}{NNBSP}%", name=name),
                **extra,
            ),
            row=2, col=1,
        )

    lo, hi = (float(np.min(x)), float(np.max(x))) if x.size else (50.0, 130.0)
    markers = _spot_markers(ts, lo, hi)
    strikes = np.asarray(diag.option_strikes_pct, dtype=np.float64)
    in_range = strikes[(strikes >= lo) & (strikes <= hi)] if x.size else np.zeros(0)
    for k_pct in in_range:
        k_val = float(k_pct)
        if not any(abs(k_val - m_x) < 1e-6 for m_x, _, _ in markers):
            fig.add_vline(
                x=k_val, line={"color": viz.BASELINE, "width": 1, "dash": "dot"},
                layer="below", row=2, col=1,
            )
    if in_range.size > 0 and x.size > 0:
        fig.add_trace(
            go.Scatter(
                x=in_range, y=np.interp(in_range, x, hy), mode="markers",
                name="Strikes du book", legendgroup="profil",
                marker=viz.marker_style(viz.INK, size=9, symbol="diamond"),
                hovertemplate=viz.hovertemplate(
                    val_fmt, unit, context=f"strike %{{x:.0f}}{NNBSP}%", name="Strikes du book"
                ),
            ),
            row=2, col=1,
        )

    for x_val, label, pos in markers:
        fig.add_vline(
            x=x_val, line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dash"},
            layer="below", row=2, col=1, annotation_text=label, annotation_position=pos,
            annotation_font={"color": viz.INK_SECONDARY, "size": 11}, annotation_bgcolor=viz.SURFACE,
            annotation_bordercolor=viz.GRID, annotation_borderwidth=1, annotation_borderpad=2,
        )

    layout = viz.base_layout(
        f"Bilan des 4 Grecs et profil {metric.lower()}",
        f"Chocs étalons en S₀ et coupe spot ({diag.model})",
        "", "", height=620, legend=True, hovermode="closest",
    )
    legend_right(layout, title="<b>Séries</b>", right_margin=215)
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    layout["barmode"] = "group"
    fig.update_layout(**layout)
    fig.update_xaxes(**xaxis)
    fig.update_xaxes(title={"text": "Spot (% du spot initial)"}, row=2, col=1)
    fig.update_yaxes(**yaxis)

    b_vals = [
        mult * v
        for i in diag.impacts
        for v in (i.note_desk, i.hedge_desk, i.net)
        if math.isfinite(v)
    ]
    b_lo, b_hi = (min(b_vals + [0.0]), max(b_vals + [0.0])) if b_vals else (-1.0, 1.0)
    b_span = max(b_hi - b_lo, 0.5)
    fig.update_yaxes(
        title={"text": "Impact P&L (% nominal)"},
        zeroline=True, zerolinecolor=viz.BASELINE, zerolinewidth=1,
        range=[b_lo - 0.24 * b_span, b_hi + 0.28 * b_span],
        row=1, col=1,
    )

    p_vals = np.concatenate([ny, hy]) if x.size else np.zeros(0, dtype=np.float64)
    p_fin = p_vals[np.isfinite(p_vals)]
    if p_fin.size:
        p_lo, p_hi = float(np.min(p_fin)), float(np.max(p_fin))
        p_span = max(p_hi - p_lo, 1e-4)
        p_range = [p_lo - 0.12 * p_span, p_hi + 0.26 * p_span]
    else:
        p_range = [-1.0, 1.0]
    fig.update_yaxes(
        title={"text": y2_title},
        zeroline=True, zerolinecolor=viz.BASELINE, zerolinewidth=1,
        range=p_range,
        row=2, col=1,
    )
    return fig


# --- Chart 3: Book architecture (K x T) & shield survival calendar ---------------


def hedge_architecture_table(arch: HedgeArchitecture) -> pd.DataFrame:
    """One row per active option leg with vega share and bid-ask cost."""
    cols = ["Type", "Sens", "Strike (% spot)", "Échéance (années)", "Quantité", "Part vega (%)", "Coût (%)"]
    if not arch.legs:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(
        [
            {
                "Type": "Call" if leg.is_call else "Put",
                "Sens": "Achat" if leg.quantity > 0.0 else "Vente",
                "Strike (% spot)": leg.strike_pct,
                "Échéance (années)": leg.maturity,
                "Quantité": leg.quantity,
                "Part vega (%)": leg.vega_share_pct,
                "Coût (%)": leg.cost,
            }
            for leg in arch.legs
        ]
    )


def hedge_architecture_example(arch: HedgeArchitecture, ts: TermSheet) -> str:
    """Read the dominant option leg and the first survival step of the shield."""
    if not arch.legs:
        return (
            f"Aucune option active dans le book{NNBSP}: le bouclier vega reste "
            f"à 0{NNBSP}% sur toute la vie de la note."
        )
    top = max(arch.legs, key=lambda leg: leg.vega_weight)
    side = "achat" if top.quantity > 0.0 else "vente"
    kind = "call" if top.is_call else "put"
    lead = (
        f"La ligne principale est {side} {kind} K = {fr_num(top.strike_pct, 0)}"
        f"{NNBSP}%, T = {fr_years(top.maturity)} "
        f"({fr_num(top.vega_share_pct, 1)}{NNBSP}% du bouclier)."
    )
    t_first = min(leg.maturity for leg in arch.legs)
    t_last = max(leg.maturity for leg in arch.legs)
    T = float(ts.maturity)
    if t_last < T - 1e-6:
        return (
            f"{lead} Toutes les options expirent au plus tard à "
            f"{fr_years(t_last)}, avant l’échéance finale ({fr_years(T)})."
        )
    if t_first < T - 1e-6 and arch.vega_alive_pct.size >= 2:
        return (
            f"{lead} Dès {fr_years(t_first)}, le bouclier recule à "
            f"{fr_num(float(arch.vega_alive_pct[1]), 0)}{NNBSP}% puis reste actif "
            f"jusqu’à {fr_years(T)}."
        )
    n_opts = len(arch.legs)
    opt_w = "option court" if n_opts == 1 else "options courent"
    return f"{lead} Les {n_opts} {opt_w} jusqu’à l’échéance finale ({fr_years(T)})."


def _arch_title(arch: HedgeArchitecture) -> str:
    if not arch.legs:
        return f"Book vide{NNBSP}: aucune option active"
    n_opts = len(arch.legs)
    opt_w = "option" if n_opts == 1 else "options"
    t_last = max(leg.maturity for leg in arch.legs)
    if t_last < arch.maturity - 1e-6:
        cand = f"{n_opts} {opt_w}, bouclier éteint à {fr_years(t_last)}"
    else:
        final_share = float(arch.vega_alive_pct[-2]) if arch.vega_alive_pct.size >= 2 else 100.0
        cand = f"{n_opts} {opt_w}, {fr_num(final_share, 0)}{NNBSP}% vivant jusqu’à T"
    return cand if viz.visible_length(cand) <= viz.TITLE_MAX_CHARS else f"Architecture du book ({n_opts} {opt_w})"


def _thin_obs_times(obs_times: np.ndarray, max_lines: int = 12) -> np.ndarray:
    if obs_times.size <= max_lines:
        return obs_times
    step = max(1, math.ceil(obs_times.size / max_lines))
    idx = np.unique(np.concatenate([np.arange(0, obs_times.size, step), [obs_times.size - 1]]))
    return np.asarray(obs_times[idx], dtype=np.float64)


def _add_vega_backdrop(
    fig: go.Figure, arch: HedgeArchitecture, *, sign: float = -1.0
) -> None:
    if (
        arch.note_vega_2d is None
        or arch.strikes_pct is None
        or arch.maturities is None
        or arch.note_vega_2d.size == 0
    ):
        return
    z = float(sign) * np.asarray(arch.note_vega_2d, dtype=np.float64)
    bound = float(np.nanmax(np.abs(z))) or 1.0
    common = {
        "z": z, "x": arch.strikes_pct, "y": arch.maturities,
        "colorscale": viz.diverging_colorscale(), "zmid": 0.0,
        "zmin": -bound, "zmax": bound, "opacity": 0.25,
        "showscale": False, "hoverinfo": "skip", "showlegend": False,
    }
    if arch.maturities.size >= 2 and arch.strikes_pct.size >= 2:
        trace: go.BaseTraceType = go.Contour(
            **common, contours={"coloring": "heatmap", "showlines": True},
            line={"color": viz.SURFACE, "width": 0.5},
        )
    else:
        trace = go.Heatmap(**common)
    fig.add_trace(trace, row=1, col=1)


def hedge_architecture_figure(
    arch: HedgeArchitecture, ts: TermSheet, *, sign: float = -1.0
) -> go.Figure:
    """Two side-by-side panels: K x T bubble map and shield survival calendar."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.56, 0.44],
        horizontal_spacing=0.10,
        subplot_titles=("Carte du book (K × T)", "Survie du bouclier dans le temps"),
    )
    fig.update_annotations(font={"color": viz.INK_SECONDARY, "size": 12})
    T = float(arch.maturity)

    _add_vega_backdrop(fig, arch, sign=sign)

    if arch.legs:
        max_w = max(leg.vega_weight for leg in arch.legs) or 1.0
        for side, is_call, label in (
            ("Achat", True, "Achat · Call"),
            ("Achat", False, "Achat · Put"),
            ("Vente", True, "Vente · Call"),
            ("Vente", False, "Vente · Put"),
        ):
            sub = [
                leg for leg in arch.legs
                if ((leg.quantity > 0.0) == (side == "Achat")) and (leg.is_call == is_call)
            ]
            if not sub:
                continue
            marker = {
                **viz.marker_style(viz.color_for(side), symbol=_OPTION_SYMBOL[is_call]),
                "size": [14.0 + 26.0 * math.sqrt(leg.vega_weight / max_w) for leg in sub],
                "sizemode": "diameter",
                "opacity": 0.88,
            }
            fig.add_trace(
                go.Scatter(
                    x=[leg.strike_pct for leg in sub], y=[leg.maturity for leg in sub],
                    mode="markers", name=label, marker=marker, cliponaxis=False,
                    customdata=[[leg.quantity, leg.vega_share_pct, leg.cost] for leg in sub],
                    hovertemplate=viz.hovertemplate(
                        "%{customdata[0]:+.3f}", "contrats",
                        context=f"K %{{x:.0f}}{NNBSP}% · T %{{y:.2f}} an<br>"
                        f"part bouclier %{{customdata[1]:.1f}}{NNBSP}% · coût %{{customdata[2]:.3f}}{NNBSP}%",
                        name=label,
                    ),
                ),
                row=1, col=1,
            )
    else:
        note_txt = (
            "Aucune option (sous-jacent seul)"
            if abs(arch.underlying_qty) > HEDGE_QTY_ZERO_TOL
            else "Aucune option dans le book"
        )
        fig.add_annotation(
            x=0.5, y=0.5, xref="x domain", yref="y domain", text=note_txt,
            showarrow=False, font={"color": viz.INK_SECONDARY, "size": 12}, bgcolor=viz.SURFACE,
        )

    k_vals = (
        [float(v) for v in arch.strikes_pct]
        if (arch.strikes_pct is not None and arch.strikes_pct.size)
        else [60.0, 140.0]
    )
    k_vals.extend(leg.strike_pct for leg in arch.legs)
    lo_k, hi_k = min(k_vals), max(k_vals)
    for x_val, label, pos in _spot_markers(ts, lo_k, hi_k):
        fig.add_vline(
            x=x_val, line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dash"},
            layer="below", row=1, col=1, annotation_text=label, annotation_position=pos,
            annotation_font={"color": viz.INK_SECONDARY, "size": 10}, annotation_bgcolor=viz.SURFACE,
        )
    fig.add_hline(
        y=T, line={"color": viz.INK_SECONDARY, "width": 1, "dash": "solid"},
        layer="below", row=1, col=1, annotation_text=f"Échéance {fr_years(T)}",
        annotation_position="top left", annotation_font={"color": viz.INK_SECONDARY, "size": 10},
        annotation_bgcolor=viz.SURFACE,
    )

    if arch.legs:
        shield_color = viz.color_for("après")
        fig.add_trace(
            go.Scatter(
                x=arch.times, y=arch.vega_alive_pct, mode="lines+markers",
                name="Bouclier vega vivant",
                line={**viz.line_style(shield_color), "shape": "hv"},
                marker=viz.marker_style(shield_color, size=7),
                fill="tozeroy", fillcolor=viz.fill_color("après", 0.14),
                customdata=arch.options_alive,
                hovertemplate=viz.hovertemplate(
                    "%{y:.1f}", "% du bouclier",
                    context="t = %{x:.2f} an<br>%{customdata:.0f} option(s) active(s)",
                    name="Bouclier vega vivant",
                ),
            ),
            row=1, col=2,
        )
        for i in range(arch.times.size - 1):
            n_alive = int(arch.options_alive[i])
            if n_alive <= 0 or (float(arch.times[i + 1] - arch.times[i]) < 0.10 * T and arch.times.size > 3):
                continue
            fig.add_annotation(
                x=0.5 * float(arch.times[i] + arch.times[i + 1]),
                y=float(arch.vega_alive_pct[i]),
                text=f"{n_alive} opt.", showarrow=False, yshift=10,
                font={"color": viz.INK, "size": 10}, bgcolor=viz.SURFACE, row=1, col=2,
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=arch.times, y=arch.vega_alive_pct, mode="lines",
                name="Bouclier vega vivant",
                line={**viz.line_style(viz.INK_MUTED, "dash"), "shape": "hv"},
                hovertemplate=viz.hovertemplate(
                    "%{y:.0f}", "% du bouclier", context="t = %{x:.2f} an<br>0 option active",
                    name="Bouclier vega vivant",
                ),
            ),
            row=1, col=2,
        )
        fig.add_annotation(
            x=0.5, y=0.5, xref="x2 domain", yref="y2 domain", text="Bouclier nul (0 option)",
            showarrow=False, font={"color": viz.INK_SECONDARY, "size": 12}, bgcolor=viz.SURFACE,
        )

    for t_obs in _thin_obs_times(arch.obs_times):
        fig.add_vline(
            x=float(t_obs), line={"color": viz.GRID, "width": 1, "dash": "dot"},
            layer="below", row=1, col=2,
        )
    if ts.kind == "phoenix" and arch.first_call_time > 1e-6:
        t_fc = float(arch.first_call_time)
        fig.add_vrect(
            x0=0.0, x1=t_fc, fillcolor=viz.fill_color(viz.INK_MUTED, 0.07),
            line_width=0, layer="below", row=1, col=2,
        )
        fig.add_vline(
            x=t_fc, line={"color": viz.INK_MUTED, "width": 1.2, "dash": "dash"},
            layer="below", row=1, col=2, annotation_text="1er rappel",
            annotation_position="top left", annotation_font={"color": viz.INK_SECONDARY, "size": 10},
            annotation_bgcolor=viz.SURFACE,
        )

    layout = viz.base_layout(
        _arch_title(arch), f"Carte K × T et survie du bouclier ({arch.model})",
        "", "", height=500, legend=True, hovermode="closest",
    )
    legend_right(layout, title="<b>Book</b>", right_margin=210)
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(**layout)
    fig.update_xaxes(**xaxis)
    fig.update_yaxes(**yaxis)

    fig.update_xaxes(title={"text": "Strike (% du spot)"}, range=[lo_k - 6.0, hi_k + 6.0], row=1, col=1)
    y_src = arch.maturities if (arch.maturities is not None and arch.maturities.size) else arch.obs_times
    y_ticks, y_labels = obs_axis_ticks(y_src, include_zero=False, max_ticks=10)
    fig.update_yaxes(
        title={"text": "Échéance (années)"}, tickmode="array",
        tickvals=y_ticks, ticktext=y_labels, range=[-0.10 * T, 1.16 * T], row=1, col=1,
    )

    t_ticks, t_labels = obs_axis_ticks(
        arch.obs_times, include_zero=True, max_ticks=8, first_call_time=arch.first_call_time
    )
    fig.update_xaxes(
        title={"text": "Temps écoulé t (années)"}, tickmode="array",
        tickvals=t_ticks, ticktext=t_labels, range=[0.0, 1.03 * T], row=1, col=2,
    )
    fig.update_yaxes(
        title={"text": "Bouclier vega vivant (% initial)"},
        range=[0.0, 114.0], tickvals=[0, 25, 50, 75, 100], row=1, col=2,
    )
    return fig
