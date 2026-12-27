"""
Note anatomy and funding-balance charts of the « Structurer » tab
=================================================================

Pure figure builders (no Streamlit) that open the « Structurer » tab with
what the note is made of before showing how it lives over time:

1. ``anatomy_figure``: a 3-panel visual equation aligned on the same final
   underlying scale and y-axis (% of notional):
   ``1. Obligation zéro-coupon`` + ``2. Briques dérivées`` = ``3. Note assemblée``,
   each panel showing both its maturity payoff profile and its exact ``t = 0``
   value in % of notional.
2. ``funding_balance_figure``: a two-column stacked accounting balance at
   ``t = 0`` (``Ce qui finance`` vs ``Ce qui est financé``) showing why the
   issue price plus sold options and issuer funding pay for the bond, coupons
   or upside call, and issuer margin.

Every colour comes from ``charts/viz`` (zero hex literals here).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_pct, fr_signed
from streamlit_app.replication.services.termsheet import (
    PROFILE_HIT,
    PROFILE_INTACT,
    PROFILE_PLAIN,
    TermSheet,
)

__all__ = [
    "OPTION_BRICK_META",
    "anatomy_example",
    "anatomy_figure",
    "anatomy_table",
    "funding_balance_example",
    "funding_balance_figure",
    "funding_balance_table",
    "option_brick_meta",
]

_PCT_NOMINAL = "% du nominal"
_ANATOMY_HEIGHT = 510
_BALANCE_HEIGHT = 480
_SPACING = 0.075
_TICKS_X = [20, 60, 100, 140, 180]

# (short_waterfall_label, full_table_label, economic_role)
OPTION_BRICK_META: dict[str, tuple[str, str, str]] = {
    "Rappel anticipé": (
        "Rappel<br>anticipé",
        "Rappel anticipé (capital)",
        "Avance de remboursement",
    ),
    "Put KI vendu": (
        "Put KI<br>vendu",
        "Put down-and-in vendu",
        "Vendue (finance le coupon)",
    ),
    "Call acheté": (
        "Call<br>acheté",
        "Call ATM acheté",
        "Achetée (participation)",
    ),
    "Call plafond vendu": (
        "Call plafond<br>vendu",
        "Call au plafond vendu",
        "Vendue (finance la hausse)",
    ),
}


def option_brick_meta(
    key: str,
    *,
    barrier_monitoring: str = "continuous",
    ki_hit0: bool = False,
) -> tuple[str, str, str]:
    """Return ``(short_label, full_label, role)`` adapted to monitoring and KI state."""
    if key == "Put KI vendu":
        if ki_hit0:
            return (
                "Put vanille<br>activé",
                "Put vanille activé (ATM vendu)",
                "Vendue (barrière déjà touchée)",
            )
        if barrier_monitoring == "maturity":
            return (
                "Put KI<br>vendu",
                "Put KI à maturité vendu",
                "Vendue (finance le coupon)",
            )
    return OPTION_BRICK_META.get(key, (key, key, "Option"))


def _resolved_options(
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    kind: str,
) -> dict[str, float]:
    """Return disaggregated option bricks, falling back to ``bricks['Options']``."""
    if option_bricks:
        return dict(option_bricks)
    opt = bricks["Options"]
    if kind == "capital_protected":
        return {"Call acheté": opt}
    return {"Put KI vendu": opt}


def _normalize_pct(
    ts: TermSheet,
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Express ``bricks``, ``option_bricks`` and ``funding`` in % of ``ts.notional``."""
    scale = 100.0 / float(ts.notional)
    norm_bricks = {k: scale * float(v) for k, v in bricks.items()}
    norm_opts = (
        {k: scale * float(v) for k, v in option_bricks.items()}
        if option_bricks
        else _resolved_options(norm_bricks, None, ts.kind)
    )
    return norm_bricks, norm_opts, scale * float(funding)


def _panel_titles(
    ts: TermSheet,
    bricks: dict[str, float],
    opt_bricks: dict[str, float],
    funding: float,
) -> tuple[str, str, str]:
    """Two-line subplot headers tying each payoff panel to its ``t = 0`` value."""
    zero = bricks["Zéro-coupon"]
    coupons = bricks["Coupons"]
    cost = zero + coupons + bricks["Options"]
    estimated = cost - funding
    margin = 100.0 - estimated

    t1 = f"<b>1. Obligation zéro-coupon</b><br>t = 0{NNBSP}: {fr_num(zero)}{NNBSP}%"
    if ts.kind == "phoenix":
        early = opt_bricks.get("Rappel anticipé", 0.0)
        put = opt_bricks.get("Put KI vendu", 0.0)
        t2 = (
            "<b>2. Dérivés et coupons</b><br>"
            f"Put {fr_signed(put)}{NNBSP}% · Rappel {fr_signed(early)}{NNBSP}% · "
            f"Cpn {fr_signed(coupons)}{NNBSP}%"
        )
    elif ts.kind == "reverse_convertible":
        put = opt_bricks.get("Put KI vendu", bricks["Options"])
        t2 = (
            "<b>2. Put vendu et coupons</b><br>"
            f"Put {fr_signed(put)}{NNBSP}% · Coupons {fr_signed(coupons)}{NNBSP}%"
        )
    elif "Call plafond vendu" in opt_bricks:
        c_long = opt_bricks["Call acheté"]
        c_short = opt_bricks["Call plafond vendu"]
        t2 = (
            "<b>2. Call spread</b><br>"
            f"Call {fr_signed(c_long)}{NNBSP}% · Plafond {fr_signed(c_short)}{NNBSP}%"
        )
    else:
        c_long = opt_bricks.get("Call acheté", bricks["Options"])
        t2 = f"<b>2. Call acheté</b><br>t = 0{NNBSP}: {fr_signed(c_long)}{NNBSP}%"

    t3 = (
        "<b>3. Note assemblée</b><br>"
        f"Coût {fr_num(cost)}{NNBSP}% · Est. {fr_num(estimated)}{NNBSP}% · "
        f"Marge {fr_num(margin)}{NNBSP}%"
    )
    return t1, t2, t3


def _anatomy_main_title(ts: TermSheet) -> str:
    if ts.kind == "phoenix":
        return "Obligation + Put + Coupons = Phénix"
    if ts.kind == "reverse_convertible":
        return "Obligation + Put + Coupons = Note"
    if ts.cap is not None:
        return "Obligation + Call spread = Note protégée"
    return "Obligation + Call acheté = Note protégée"


def _add_vline_panel(
    fig: go.Figure,
    col: int,
    x_val: float,
    label: str,
    *,
    position: str = "top right",
    dash: str = "dot",
) -> None:
    fig.add_vline(
        x=x_val,
        line={"color": viz.INK_MUTED, "width": 1, "dash": dash},
        layer="below",
        annotation_text=label,
        annotation_position=position,
        annotation_font={"color": viz.INK_SECONDARY, "size": 10},
        annotation_bgcolor=viz.SURFACE,
        row=1,
        col=col,
    )


def _add_panel_label(
    fig: go.Figure,
    col: int,
    x_val: float,
    y_val: float,
    text: str,
    *,
    color: str = viz.INK_SECONDARY,
    xanchor: str = "center",
    yanchor: str = "middle",
    xshift: int = 0,
    yshift: int = 0,
) -> None:
    fig.add_annotation(
        x=x_val,
        y=y_val,
        text=text,
        showarrow=False,
        xanchor=xanchor,
        yanchor=yanchor,
        xshift=xshift,
        yshift=yshift,
        font={"color": color, "size": 10},
        bgcolor=viz.SURFACE,
        row=1,
        col=col,
    )


def anatomy_figure(
    ts: TermSheet,
    levels: np.ndarray,
    profile: dict[str, np.ndarray],
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
    spread_bp: float,
) -> go.Figure:
    """Three-panel visual equation: Bond + Options/Coupons = Assembled note.

    All three panels share the same ``S_T / S_0`` domain and vertical payoff
    scale (% of notional), separated by bold ``+`` and ``=`` operators so the
    student sees both the payoff addition and each brick's ``t = 0`` value.
    """
    x = 100.0 * np.asarray(levels, dtype=np.float64)
    norm_bricks, opt_bricks, norm_funding = _normalize_pct(
        ts, bricks, option_bricks, funding
    )
    titles = _panel_titles(ts, norm_bricks, opt_bricks, norm_funding)
    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        horizontal_spacing=_SPACING,
        subplot_titles=titles,
    )

    # --- Panel 1: Zero-coupon bond ------------------------------------------------
    bond_lvl = 100.0 * ts.protection_level if ts.kind == "capital_protected" else 100.0
    bond_y = np.full_like(x, bond_lvl)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=bond_y,
            mode="lines",
            name="Obligation zéro-coupon",
            showlegend=False,
            line=viz.line_style(viz.DIVERGING_COOL),
            fill="tozeroy",
            fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.12),
            hovertemplate=viz.hovertemplate(
                "%{y:.1f}", _PCT_NOMINAL, name="Zéro-coupon"
            ),
        ),
        row=1,
        col=1,
    )
    bond_tag = "Plancher" if ts.kind == "capital_protected" else "Nominal"
    _add_panel_label(
        fig,
        1,
        100.0,
        bond_lvl,
        f"{bond_tag} {fr_num(bond_lvl, 0)}{NNBSP}%",
        color=viz.DIVERGING_COOL,
        yanchor="bottom",
        yshift=5,
    )

    # --- Panels 2 & 3: Options / Coupons and Assembled note -----------------------
    y_candidates = [0.0, bond_lvl]
    if ts.kind == "capital_protected":
        p = ts.participation_rate
        call_long_y = 100.0 * p * np.maximum(levels - 1.0, 0.0)
        if ts.cap is not None:
            call_short_y = -100.0 * p * np.maximum(levels - ts.cap, 0.0)
            call_net_y = call_long_y + call_short_y
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=call_long_y,
                    mode="lines",
                    name="Call ATM acheté",
                    showlegend=False,
                    line={**viz.line_style(viz.DIVERGING_COOL, "dot"), "width": 1.8},
                    hovertemplate=viz.hovertemplate(
                        "+%{y:.1f}", _PCT_NOMINAL, name="Call acheté"
                    ),
                ),
                row=1,
                col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=call_short_y,
                    mode="lines",
                    name="Call plafond vendu",
                    showlegend=False,
                    line=viz.line_style(viz.DIVERGING_WARM, "dash"),
                    fill="tozeroy",
                    fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.15),
                    hovertemplate=viz.hovertemplate(
                        "%{y:.1f}", _PCT_NOMINAL, name="Call plafond vendu"
                    ),
                ),
                row=1,
                col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=call_net_y,
                    mode="lines",
                    name="Call spread net",
                    showlegend=False,
                    line={**viz.line_style(viz.DIVERGING_COOL), "width": 2.4},
                    fill="tozeroy",
                    fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.16),
                    hovertemplate=viz.hovertemplate(
                        "+%{y:.1f}", _PCT_NOMINAL, name="Call spread net"
                    ),
                ),
                row=1,
                col=2,
            )
            _add_vline_panel(fig, 2, 100.0, "S₀", position="top left")
            _add_vline_panel(
                fig,
                2,
                100.0 * ts.cap,
                f"Plafond {fr_pct(ts.cap, 0)}",
                position="top right",
            )
            _add_panel_label(
                fig,
                2,
                174.0,
                float(call_long_y[-1]),
                "Call acheté",
                color=viz.DIVERGING_COOL,
                xanchor="right",
                yanchor="bottom",
                yshift=3,
            )
            _add_panel_label(
                fig,
                2,
                176.0,
                0.45 * float(call_short_y[-1]),
                "Plafond vendu",
                color=viz.DIVERGING_WARM,
                xanchor="right",
                yanchor="middle",
            )
            y_candidates += [float(call_long_y.max()), float(call_short_y.min())]
        else:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=call_long_y,
                    mode="lines",
                    name="Call ATM acheté",
                    showlegend=False,
                    line={**viz.line_style(viz.DIVERGING_COOL), "width": 2.4},
                    fill="tozeroy",
                    fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.16),
                    hovertemplate=viz.hovertemplate(
                        "+%{y:.1f}", _PCT_NOMINAL, name="Call acheté"
                    ),
                ),
                row=1,
                col=2,
            )
            _add_vline_panel(fig, 2, 100.0, "S₀", position="top left")
            _add_panel_label(
                fig,
                2,
                174.0,
                float(call_long_y[-1]),
                "Call acheté",
                color=viz.DIVERGING_COOL,
                xanchor="right",
                yanchor="bottom",
                yshift=4,
            )
            y_candidates.append(float(call_long_y.max()))

        note_y = np.asarray(profile[PROFILE_PLAIN], dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=note_y,
                mode="lines",
                name="Note protégée",
                showlegend=False,
                line={**viz.line_style(viz.INK), "width": 2.5},
                fill="tozeroy",
                fillcolor=viz.fill_color(viz.INK_MUTED, 0.08),
                hovertemplate=viz.hovertemplate(
                    "%{y:.1f}", _PCT_NOMINAL, name="Note protégée"
                ),
            ),
            row=1,
            col=3,
        )
        _add_vline_panel(fig, 3, 100.0, "S₀", position="top left")
        if ts.cap is not None:
            _add_vline_panel(
                fig,
                3,
                100.0 * ts.cap,
                f"Plafond {fr_pct(ts.cap, 0)}",
                position="bottom right",
            )
        _add_panel_label(
            fig,
            3,
            174.0,
            float(note_y[-1]),
            f"{fr_num(float(note_y[-1]), 0)}{NNBSP}%",
            color=viz.INK,
            xanchor="right",
            yanchor="bottom",
            yshift=4,
        )
        y_candidates.append(float(note_y.max()))
    else:
        max_cpn = 100.0 * ts.coupon_rate * ts.maturity
        is_euro = PROFILE_PLAIN in profile or ts.barrier_monitoring == "maturity"
        put_src = profile[PROFILE_PLAIN] if is_euro else profile[PROFILE_HIT]
        put_y = np.asarray(put_src, dtype=np.float64) - 100.0
        if ts.kind == "phoenix":
            cpn_y = np.where(levels >= ts.coupon_barrier, max_cpn, 0.0)
            cpn_name = "Coupons cumulés (si versés)"
            call_x = 100.0 * ts.autocall_trigger
            for col_i in (2, 3):
                fig.add_vrect(
                    x0=call_x,
                    x1=float(x[-1]),
                    fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.055),
                    line_width=0,
                    layer="below",
                    row=1,
                    col=col_i,
                )
        else:
            cpn_y = np.full_like(x, max_cpn)
            cpn_name = "Coupons fixes"

        fig.add_trace(
            go.Scatter(
                x=x,
                y=cpn_y,
                mode="lines",
                name=cpn_name,
                showlegend=False,
                line={
                    **viz.line_style(viz.DIVERGING_COOL),
                    "shape": "hv" if ts.kind == "phoenix" else "linear",
                },
                fill="tozeroy",
                fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.16),
                hovertemplate=viz.hovertemplate(
                    "+%{y:.1f}", _PCT_NOMINAL, name=cpn_name
                ),
            ),
            row=1,
            col=2,
        )
        put_trace_name = (
            "Put KI vendu (à maturité)" if is_euro else "Put KI vendu (si touchée)"
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=put_y,
                mode="lines",
                name=put_trace_name,
                showlegend=False,
                line=viz.line_style(viz.DIVERGING_WARM, "dash"),
                fill="tozeroy",
                fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.16),
                hovertemplate=viz.hovertemplate(
                    "%{y:.1f}", _PCT_NOMINAL, name="Put KI vendu"
                ),
            ),
            row=1,
            col=2,
        )

        ki_x = 100.0 * ts.ki_barrier
        if ts.kind == "phoenix":
            cb_x = 100.0 * ts.coupon_barrier
            if abs(cb_x - ki_x) < 1e-6:
                _add_vline_panel(
                    fig,
                    2,
                    ki_x,
                    f"KI et cpn {fr_pct(ts.ki_barrier, 0)}",
                    position="bottom right",
                    dash="solid",
                )
            else:
                _add_vline_panel(
                    fig,
                    2,
                    ki_x,
                    f"KI {fr_pct(ts.ki_barrier, 0)}",
                    position="bottom left",
                    dash="solid",
                )
                _add_vline_panel(
                    fig,
                    2,
                    cb_x,
                    f"Cpn {fr_pct(ts.coupon_barrier, 0)}",
                    position="top left",
                )
            _add_vline_panel(
                fig,
                2,
                100.0 * ts.autocall_trigger,
                f"Rappel {fr_pct(ts.autocall_trigger, 0)}",
                position="top right",
            )
        else:
            _add_vline_panel(
                fig,
                2,
                ki_x,
                f"KI {fr_pct(ts.ki_barrier, 0)}",
                position="bottom left",
                dash="solid",
            )

        if max_cpn > 0.0:
            _add_panel_label(
                fig,
                2,
                174.0,
                max_cpn,
                f"Coupons +{fr_num(max_cpn, 1)}{NNBSP}%",
                color=viz.DIVERGING_COOL,
                xanchor="right",
                yanchor="bottom",
                yshift=4,
            )
        _add_panel_label(
            fig,
            2,
            0.5 * (float(x[0]) + ki_x),
            float(np.interp(0.5 * (float(x[0]) + ki_x), x, put_y)),
            "Put KI vendu",
            color=viz.DIVERGING_WARM,
            xanchor="left",
            yanchor="top",
            xshift=4,
            yshift=-4,
        )

        if is_euro:
            note_plain = np.asarray(profile[PROFILE_PLAIN], dtype=np.float64) + cpn_y
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=note_plain,
                    mode="lines",
                    name="Note (barrière à maturité)",
                    showlegend=False,
                    line={**viz.line_style(viz.INK, "solid"), "width": 2.5},
                    hovertemplate=viz.hovertemplate(
                        "%{y:.1f}", _PCT_NOMINAL, name="À maturité"
                    ),
                ),
                row=1,
                col=3,
            )
        else:
            note_intact = np.asarray(profile[PROFILE_INTACT], dtype=np.float64) + cpn_y
            note_hit = np.asarray(profile[PROFILE_HIT], dtype=np.float64) + cpn_y
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=note_intact,
                    mode="lines",
                    name="Note, sans touche",
                    showlegend=False,
                    line={**viz.line_style(viz.INK, "solid"), "width": 2.5},
                    hovertemplate=viz.hovertemplate(
                        "%{y:.1f}", _PCT_NOMINAL, name="Sans touche"
                    ),
                ),
                row=1,
                col=3,
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=note_hit,
                    mode="lines",
                    name="Note, barrière touchée",
                    showlegend=False,
                    line=viz.line_style(viz.INK_SECONDARY, "dash"),
                    hovertemplate=viz.hovertemplate(
                        "%{y:.1f}", _PCT_NOMINAL, name="Barrière touchée"
                    ),
                ),
                row=1,
                col=3,
            )
        _add_vline_panel(
            fig,
            3,
            ki_x,
            f"KI {fr_pct(ts.ki_barrier, 0)}",
            position="bottom left",
            dash="solid",
        )
        if ts.kind == "phoenix":
            _add_vline_panel(
                fig,
                3,
                100.0 * ts.autocall_trigger,
                f"Rappel {fr_pct(ts.autocall_trigger, 0)}",
                position="top right",
            )
        if is_euro:
            _add_panel_label(
                fig,
                3,
                174.0,
                float(np.nanmax(note_plain)),
                "À maturité",
                color=viz.INK,
                xanchor="right",
                yanchor="bottom",
                yshift=4,
            )
            y_candidates += [
                float(np.nanmin(put_y)),
                float(np.nanmax(note_plain)),
            ]
        else:
            _add_panel_label(
                fig,
                3,
                174.0,
                float(np.nanmax(note_intact)),
                "Sans touche",
                color=viz.INK,
                xanchor="right",
                yanchor="bottom",
                yshift=4,
            )
            _add_panel_label(
                fig,
                3,
                float(x[0]) + 4.0,
                float(note_hit[0]),
                "Touchée",
                color=viz.INK_SECONDARY,
                xanchor="left",
                yanchor="top",
                yshift=-4,
            )
            y_candidates += [
                float(np.nanmin(put_y)),
                float(np.nanmax(note_intact)),
                float(np.nanmax(note_hit)),
            ]

    # Zero baseline across all 3 panels + par reference on Panel 3
    for col_i in (1, 2, 3):
        fig.add_hline(
            y=0.0,
            line={"color": viz.BASELINE, "width": 1.2},
            layer="below",
            row=1,
            col=col_i,
        )
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
        layer="below",
        row=1,
        col=3,
    )

    # Large visual equation operators '+' and '=' between the 3 panels
    panel_w = (1.0 - 2.0 * _SPACING) / 3.0
    for x_op, sym in (
        (panel_w + 0.5 * _SPACING, "+"),
        (2.0 * panel_w + 1.5 * _SPACING, "="),
    ):
        fig.add_annotation(
            x=x_op,
            y=0.52,
            xref="paper",
            yref="paper",
            text=f"<b>{sym}</b>",
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            font={"color": viz.INK_SECONDARY, "size": 22, "family": viz.FONT_FAMILY},
        )

    # Clean styling of subplot title annotations (first 3 annotations added by make_subplots)
    for ann in fig.layout.annotations[:3]:
        ann.update(
            yshift=8,
            font={"color": viz.INK, "size": 11, "family": viz.FONT_FAMILY},
        )

    subtitle = (
        f"Profil à maturité et valeur t = 0 ({_PCT_NOMINAL})<br>"
        f"bleu{NNBSP}: acheté · rouge{NNBSP}: vendu (spread {fr_num(spread_bp, 0)}{NNBSP}pb)"
    )
    layout = viz.base_layout(
        _anatomy_main_title(ts),
        subtitle,
        "",
        "",
        height=_ANATOMY_HEIGHT,
        hovermode="x unified",
    )
    layout["margin"]["t"] = layout["margin"]["t"] + 54
    layout["margin"]["b"] = 58
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(**layout)

    y_low = min(y_candidates)
    y_high = max(y_candidates)
    pad_low = min(-10.0, y_low * 1.24) if y_low < 0.0 else -8.0
    pad_high = max(130.0, y_high * 1.22)

    for col_i in (1, 2, 3):
        fig.update_xaxes(
            **{
                **xaxis,
                "range": [float(x[0]), float(x[-1])],
                "tickvals": _TICKS_X,
                "hoverformat": ".0f",
                "unifiedhovertitle": {
                    "text": f"<b>S<sub>T</sub>/S<sub>0</sub> = %{{x:.0f}}{NNBSP}%</b>"
                },
                "title": {
                    "text": (
                        "Niveau final S<sub>T</sub>/S<sub>0</sub> (% du spot initial)"
                        if col_i == 2
                        else ""
                    ),
                    "font": {"color": viz.INK_SECONDARY, "size": 12},
                },
            },
            row=1,
            col=col_i,
        )
        fig.update_yaxes(
            **{
                **yaxis,
                "range": [pad_low, pad_high],
                "title": {
                    "text": (
                        f"Payoff à maturité ({_PCT_NOMINAL})" if col_i == 1 else ""
                    ),
                    "font": {"color": viz.INK_SECONDARY, "size": 12},
                },
            },
            row=1,
            col=col_i,
        )
    return fig


def anatomy_table(
    ts: TermSheet,
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
) -> pd.DataFrame:
    """Tabular breakdown of every building block at ``t = 0``."""
    norm_bricks, opt_bricks, norm_funding = _normalize_pct(
        ts, bricks, option_bricks, funding
    )
    zero = norm_bricks["Zéro-coupon"]
    coupons = norm_bricks["Coupons"]
    cost = zero + coupons + norm_bricks["Options"]
    estimated = cost - norm_funding
    margin = 100.0 - estimated

    rows: list[tuple[str, str, float]] = [
        (
            "Obligation zéro-coupon",
            "Achetée (plancher capital)"
            if ts.kind == "capital_protected"
            else "Achetée (rembourse le pair)",
            zero,
        )
    ]
    for key, val in opt_bricks.items():
        _, table_label, role = option_brick_meta(
            key, barrier_monitoring=ts.barrier_monitoring
        )
        rows.append((table_label, role, val))
    if ts.kind != "capital_protected":
        rows.append(("Coupons", "Reçus par l’investisseur", coupons))
    rows.extend(
        [
            ("Coût de réplication (taux sans risque)", "Sous-total sans risque", cost),
            ("Financement émetteur", "Actualisation au taux banque", -norm_funding),
            ("Valeur estimée", "Valeur économique à t = 0", estimated),
            ("Marge émetteur", "Distribution, couverture et profit", margin),
            ("Prix d’émission", "Payé par l’investisseur", 100.0),
        ]
    )
    return pd.DataFrame(
        rows, columns=["Composante", "Rôle", f"Valeur t = 0 ({_PCT_NOMINAL})"]
    )


def anatomy_example(
    ts: TermSheet,
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
) -> str:
    """One French sentence summing the exact ``t = 0`` bricks to estimated value."""
    norm_bricks, opt_bricks, norm_funding = _normalize_pct(
        ts, bricks, option_bricks, funding
    )
    zero = norm_bricks["Zéro-coupon"]
    coupons = norm_bricks["Coupons"]
    cost = zero + coupons + norm_bricks["Options"]
    est = cost - norm_funding
    mrg = 100.0 - est
    head = (
        f"À t = 0, la note vaut {fr_num(est)}{NNBSP}% "
        f"(marge {fr_num(mrg)}{NNBSP}%){NNBSP}: "
        f"zéro-coupon {fr_num(zero)}{NNBSP}%"
    )
    if ts.kind == "phoenix":
        early = opt_bricks.get("Rappel anticipé", 0.0)
        put = opt_bricks.get("Put KI vendu", 0.0)
        return (
            f"{head} + rappel anticipé {fr_signed(early)}{NNBSP}% "
            f"{fr_signed(put)}{NNBSP}% de put KI vendu "
            f"+ coupons {fr_num(coupons)}{NNBSP}% "
            f"− financement {fr_num(norm_funding)}{NNBSP}%."
        )
    if ts.kind == "reverse_convertible":
        put = opt_bricks.get("Put KI vendu", norm_bricks["Options"])
        return (
            f"{head} {fr_signed(put)}{NNBSP}% de put KI vendu "
            f"+ coupons {fr_num(coupons)}{NNBSP}% "
            f"− financement {fr_num(norm_funding)}{NNBSP}%."
        )
    c_long = opt_bricks.get("Call acheté", norm_bricks["Options"])
    if "Call plafond vendu" in opt_bricks:
        c_short = opt_bricks["Call plafond vendu"]
        return (
            f"{head} + call acheté {fr_num(c_long)}{NNBSP}% "
            f"{fr_signed(c_short)}{NNBSP}% de call plafond vendu "
            f"− financement {fr_num(norm_funding)}{NNBSP}%."
        )
    return (
        f"{head} + call acheté {fr_num(c_long)}{NNBSP}% "
        f"− financement {fr_num(norm_funding)}{NNBSP}%."
    )


# --- funding balance (Sources vs Emplois at t = 0) ---------------------------------


def _balance_sides(
    ts: TermSheet,
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
) -> tuple[list[tuple[str, float, str, str]], list[tuple[str, float, str, str]]]:
    """Build exact positive (label, value, color, text_color) stacks for both sides.

    ``sum(sources) == sum(uses)`` identically for every term sheet, even when
    the issuer margin is negative.
    """
    norm_bricks, opt_bricks, norm_funding = _normalize_pct(
        ts, bricks, option_bricks, funding
    )
    zero = norm_bricks["Zéro-coupon"]
    coupons = norm_bricks["Coupons"]
    cost = zero + coupons + norm_bricks["Options"]
    estimated = cost - norm_funding
    margin = 100.0 - estimated

    sources: list[tuple[str, float, str, str]] = [
        ("Prix d’émission payé", 100.0, viz.TOTAL_FILL, viz.WHITE),
    ]
    uses: list[tuple[str, float, str, str]] = [
        ("Obligation zéro-coupon", zero, viz.SEQUENTIAL[10], viz.WHITE),
    ]

    for key, val in opt_bricks.items():
        if abs(val) < 1e-9:
            continue
        _, full_label, _ = option_brick_meta(
            key, barrier_monitoring=ts.barrier_monitoring
        )
        if val < 0.0:
            sources.append((full_label, -val, viz.DIVERGING_WARM, viz.WHITE))
        else:
            col = viz.SEQUENTIAL[4] if key == "Rappel anticipé" else viz.DIVERGING_COOL
            txt = viz.INK if key == "Rappel anticipé" else viz.WHITE
            uses.append((full_label, val, col, txt))

    if coupons > 1e-9:
        uses.append(("Coupons", coupons, viz.DIVERGING_COOL, viz.WHITE))

    if norm_funding > 1e-9:
        sources.append(
            (
                "Financement émetteur",
                norm_funding,
                viz.fill_color(viz.DIVERGING_WARM, 0.55),
                viz.INK,
            )
        )
    elif norm_funding < -1e-9:
        uses.append(
            (
                "Coût de financement",
                -norm_funding,
                viz.fill_color(viz.DIVERGING_COOL, 0.55),
                viz.INK,
            )
        )

    if margin >= 1e-9:
        uses.append(("Marge émetteur", margin, viz.TOTAL_FILL, viz.WHITE))
    elif margin <= -1e-9:
        sources.append(
            (
                "Déficit émetteur",
                -margin,
                viz.fill_color(viz.INK_MUTED, 0.35),
                viz.INK,
            )
        )

    return sources, uses


def _place_side_callouts(
    fig: go.Figure,
    items: list[tuple[str, float, float]],
    *,
    bar_x: float,
    half_w: float,
    side: str,
    total: float,
) -> None:
    """Non-overlapping external labels for thin stacked segments."""
    if not items:
        return
    min_gap = max(7.4, 0.072 * total)
    ys = [mid for _, _, mid in items]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    is_left = side == "left"
    x_edge = bar_x - half_w if is_left else bar_x + half_w
    x_text = bar_x - half_w - 0.10 if is_left else bar_x + half_w + 0.10
    for (label, val, raw_mid), y_pos in zip(items, ys, strict=True):
        fig.add_annotation(
            x=x_edge,
            y=raw_mid,
            ax=x_text,
            ay=y_pos,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text=f"{label}{NNBSP}: <b>{fr_num(val)}{NNBSP}%</b>",
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor=viz.INK_MUTED,
            xanchor="right" if is_left else "left",
            align="right" if is_left else "left",
            font={"color": viz.INK, "size": 11},
        )


def funding_balance_figure(
    ts: TermSheet,
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
    spread_bp: float,
) -> go.Figure:
    """Two-column structuring balance at ``t = 0``: Sources vs Uses."""
    sources, uses = _balance_sides(ts, bricks, option_bricks, funding)
    total = sum(v for _, v, _, _ in sources)
    bar_w = 0.40
    half_w = bar_w / 2.0
    inside_floor = max(8.0, 0.075 * total)
    wrap_inside = {
        "Prix d’émission payé": "Prix d’émission<br>payé",
        "Obligation zéro-coupon": "Obligation<br>zéro-coupon",
        "Call ATM acheté": "Call ATM<br>acheté",
    }

    fig = go.Figure()
    for col_idx, side_items, side_dir in (
        (0.0, sources, "left"),
        (1.0, uses, "right"),
    ):
        running = 0.0
        thin: list[tuple[str, float, float]] = []
        for label, val, color, txt_color in side_items:
            mid = running + 0.5 * val
            tall = val >= inside_floor
            line_col = viz.INK if label == "Marge émetteur" else viz.SURFACE
            fig.add_trace(
                go.Bar(
                    x=[col_idx],
                    y=[val],
                    base=[running],
                    width=bar_w,
                    name=label,
                    showlegend=False,
                    marker={"color": color, "line": {"color": line_col, "width": 2}},
                    text=[
                        f"{wrap_inside.get(label, label)}<br><b>{fr_num(val)}{NNBSP}%</b>"
                        if tall
                        else ""
                    ],
                    textposition="inside",
                    textangle=0,
                    insidetextanchor="middle",
                    constraintext="none",
                    textfont={"color": txt_color, "size": 11},
                    hovertemplate=viz.hovertemplate(
                        "%{y:.2f}", _PCT_NOMINAL, name=label
                    ),
                )
            )
            if not tall:
                thin.append((label, val, mid))
            running += val
        _place_side_callouts(
            fig, thin, bar_x=col_idx, half_w=half_w, side=side_dir, total=total
        )
        fig.add_annotation(
            x=col_idx,
            y=total,
            text=f"<b>Total {fr_num(total)}{NNBSP}%</b>",
            showarrow=False,
            yanchor="bottom",
            yshift=6,
            font={"color": viz.INK, "size": 12, "family": viz.MONO_FAMILY},
        )

    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
        layer="below",
    )
    fig.add_annotation(
        x=0.5,
        y=100.0,
        text=f"Prix d’émission 100{NNBSP}%",
        showarrow=False,
        xanchor="center",
        yanchor="top",
        yshift=-4,
        font={"color": viz.INK_MUTED, "size": 11},
        bgcolor=viz.SURFACE,
    )

    extra_funding = total - 100.0
    title = (
        f"Budget total {fr_num(total)}{NNBSP}% (+{fr_num(extra_funding)}{NNBSP}% financés)"
        if extra_funding > 0.05
        else f"Budget total {fr_num(total)}{NNBSP}% à l’émission"
    )
    subtitle = (
        f"Équilibre sources et emplois à t = 0 ({_PCT_NOMINAL})<br>"
        f"spread {fr_num(spread_bp, 0)}{NNBSP}pb · rouge{NNBSP}: vendu · bleu{NNBSP}: acheté"
    )
    layout = viz.base_layout(
        title,
        subtitle,
        "Côté du bilan de structuration",
        f"Montant ({_PCT_NOMINAL})",
        height=_BALANCE_HEIGHT,
    )
    layout["barmode"] = "overlay"
    layout["xaxis"].update(
        range=[-1.18, 2.18],
        tickmode="array",
        tickvals=[0.0, 1.0],
        ticktext=["Ce qui finance<br>(sources)", "Ce qui est financé<br>(emplois)"],
        tickfont={"color": viz.INK, "size": 12, "family": viz.FONT_FAMILY},
        showgrid=False,
    )
    layout["yaxis"]["range"] = [0.0, total * 1.24]
    fig.update_layout(**layout)
    return fig


def funding_balance_table(
    ts: TermSheet,
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
) -> pd.DataFrame:
    """Tabular view of the structuring balance (Sources vs Uses)."""
    sources, uses = _balance_sides(ts, bricks, option_bricks, funding)
    rows = [("Sources (ce qui finance)", lab, val) for lab, val, _, _ in sources]
    rows += [("Emplois (ce qui est financé)", lab, val) for lab, val, _, _ in uses]
    return pd.DataFrame(rows, columns=["Côté", "Poste", f"Montant ({_PCT_NOMINAL})"])


def funding_balance_example(
    ts: TermSheet,
    bricks: dict[str, float],
    option_bricks: dict[str, float] | None,
    funding: float,
) -> str:
    """One French sentence reading what funds the note beyond the 100 % issue price."""
    norm_bricks, _, norm_funding = _normalize_pct(ts, bricks, option_bricks, funding)
    sources, uses = _balance_sides(ts, bricks, option_bricks, funding)
    total = sum(v for _, v, _, _ in sources)
    extra = total - 100.0
    margin = 100.0 - (
        norm_bricks["Zéro-coupon"]
        + norm_bricks["Coupons"]
        + norm_bricks["Options"]
        - norm_funding
    )
    if ts.kind == "capital_protected":
        bought = next((v for lab, v, _, _ in uses if lab.startswith("Call")), 0.0)
        return (
            f"Au-delà des 100{NNBSP}% payés, les sources "
            f"complémentaires ajoutent {fr_num(extra)}{NNBSP}% pour financer le "
            f"zéro-coupon ({fr_num(norm_bricks['Zéro-coupon'])}{NNBSP}%), le call "
            f"acheté ({fr_num(bought)}{NNBSP}%) et la marge "
            f"({fr_num(margin)}{NNBSP}%)."
        )
    return (
        f"Au-delà des 100{NNBSP}% payés, la vente du put "
        f"et le financement apportent {fr_num(extra)}{NNBSP}% de ressources "
        f"pour financer l’obligation, les coupons "
        f"({fr_num(norm_bricks['Coupons'])}{NNBSP}%) et la marge "
        f"({fr_num(margin)}{NNBSP}%)."
    )
