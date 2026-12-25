"""
Stepwise hedge construction charts (one position at a time)
===========================================================

Pure figure builders (no Streamlit) showing how the hedge book builds up one
position at a time, which position enters at each step, and how the residual
vega evolves across the total portfolio.

Ordering
--------
- ``preserve_order=True`` (hand-built mode): keeps the exact order in which the
  student added the legs, skipping zero-quantity legs.
- ``preserve_order=False`` (optimiser modes): orders the final book's active
  positions greedily by marginal reduction of the L2 residual norm, so the
  pillar option appears first and diminishing returns read immediately.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.hedging import HedgeInstrument
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import HEDGE_QTY_ZERO_TOL
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.hedge import CHALLENGE_MIN_REDUCTION
from streamlit_app.replication.charts.journeys import (
    PLAY_TOGGLE_LABEL,
    PLAYER_BOTTOM_MARGIN,
    legend_right,
    obs_axis_ticks,
)
from streamlit_app.replication.charts.measure import (
    _interval_labels,
    _intervals,
    _pct_levels,
)
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_sig,
    fr_signed,
    fr_trim,
    fr_years,
)

if TYPE_CHECKING:
    from streamlit_app.replication.charts.hedge_stepwise_3d import (
        stepwise_surface_figure,
    )

__all__ = [
    "STEPWISE_FORMATS",
    "HedgeStep",
    "build_stepwise_trace",
    "position_full_label",
    "position_short_label",
    "stepwise_example",
    "stepwise_figure",
    "stepwise_heatmap_figure",
    "stepwise_surface_figure",
    "stepwise_table",
]

_PER_POINT = 0.01
_VEGA_UNIT = "% nominal / pt de vol"

STEPWISE_FORMATS: dict[str, str | Callable[[float], str]] = {
    "Étape": "integer",
    "Résiduel (% note)": "percent:1",
    "Réduction cumulée": "percent:1",
    "Variation résiduel (pts)": lambda v: fr_signed(float(v), 1),
    "Coût cumulé (%)": "fixed:3",
}


@dataclasses.dataclass(frozen=True, eq=False)
class HedgeStep:
    """One cumulative step of the hedge book (step 0 = note alone)."""

    step: int
    instrument: HedgeInstrument | None
    quantity: float
    position_label: str
    short_label: str
    added_buckets: np.ndarray
    book_buckets: np.ndarray
    residual_buckets: np.ndarray
    residual_ratio: float
    reduction: float
    delta_reduction: float
    step_cost: float
    cum_cost: float


def _compact_maturity(years: float) -> str:
    months = years * 12.0
    if years < 1.0 - 1e-9 and abs(months - round(months)) < 1e-6:
        return f"{round(months)}m"
    return f"{fr_trim(years, 2)}a"


def _fmt_qty(quantity: float) -> str:
    mag = abs(float(quantity))
    if 0.0 < mag < 0.01:
        return fr_sig(mag, 2)
    return fr_trim(mag, 2)


def position_full_label(inst: HedgeInstrument, quantity: float, spot: float) -> str:
    """Human-readable French label of an added option position."""
    side = "Achat" if quantity >= 0.0 else "Vente"
    kind = "Call" if inst.is_call else "Put"
    k_pct = fr_num(100.0 * inst.strike / spot, 0)
    return (
        f"{side} {_fmt_qty(quantity)} {kind} "
        f"{k_pct}{NNBSP}% · {fr_years(inst.maturity)}"
    )


def position_short_label(inst: HedgeInstrument, quantity: float, spot: float) -> str:
    """Compact label fitting slider ticks and plot subtitles."""
    side = "Achat" if quantity >= 0.0 else "Vente"
    kind = "Call" if inst.is_call else "Put"
    k_pct = fr_num(100.0 * inst.strike / spot, 0)
    return (
        f"{side} {_fmt_qty(quantity)} {kind} "
        f"{k_pct}{NNBSP}% {_compact_maturity(inst.maturity)}"
    )


def _greedy_order(target: np.ndarray, contribs: np.ndarray) -> list[int]:
    """Order positions by greedy marginal L2 reduction of the residual."""
    remaining = list(range(contribs.shape[0]))
    resid = target.copy()
    order: list[int] = []
    while remaining:
        best = min(
            remaining,
            key=lambda idx: (
                float(np.linalg.norm(resid - contribs[idx])),
                -float(np.linalg.norm(contribs[idx])),
            ),
        )
        order.append(best)
        resid = resid - contribs[best]
        remaining.remove(best)
    return order


def build_stepwise_trace(
    target: np.ndarray,
    instrument_buckets: np.ndarray | None,
    instruments: Sequence[HedgeInstrument],
    quantities: Sequence[float] | np.ndarray,
    spot: float,
    *,
    preserve_order: bool = True,
    notional: float = 100.0,
) -> tuple[HedgeStep, ...]:
    """Build step 0 (note alone) then one cumulative step per active option.

    Parameters
    ----------
    target : np.ndarray
        Note vega buckets in the note's sign (1D, 2D or scalar-sized).
    instrument_buckets : np.ndarray or None
        Unit bucket vega of each instrument in ``instruments``, shape
        ``(len(instruments), target.size)``. May be ``None`` when there are no
        instruments.
    instruments : Sequence[HedgeInstrument]
        Option legs of the hedge portfolio.
    quantities : Sequence[float] or np.ndarray
        Desk signed quantities (> 0 buy, < 0 sell), same length as ``instruments``.
    spot : float
        Reference market spot for strike percentages.
    preserve_order : bool, default True
        Keep the caller's order (manual build) or sort greedily by marginal
        residual reduction (optimiser books).
    """
    tgt = np.asarray(target, dtype=np.float64)
    t_flat = tgt.ravel()
    t_norm = float(np.linalg.norm(t_flat))
    zero = np.zeros_like(tgt)
    step0 = HedgeStep(
        step=0,
        instrument=None,
        quantity=0.0,
        position_label="Note seule (aucune option)",
        short_label="0 · Note",
        added_buckets=zero.copy(),
        book_buckets=zero.copy(),
        residual_buckets=tgt.copy(),
        residual_ratio=1.0 if t_norm > 0.0 else 0.0,
        reduction=0.0,
        delta_reduction=0.0,
        step_cost=0.0,
        cum_cost=0.0,
    )
    insts = tuple(instruments)
    qs = np.asarray(quantities, dtype=np.float64)
    active = [i for i, q in enumerate(qs) if abs(float(q)) > HEDGE_QTY_ZERO_TOL]
    if not active or instrument_buckets is None:
        return (step0,)

    a = np.asarray(instrument_buckets, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(len(insts), -1)
    if a.shape != (len(insts), t_flat.size):
        raise ValueError(
            f"instrument_buckets shape {a.shape} does not match "
            f"({len(insts)}, {t_flat.size})"
        )

    active_insts = [insts[i] for i in active]
    active_qs = np.array([float(qs[i]) for i in active], dtype=np.float64)
    contribs = active_qs[:, None] * a[active]
    order = (
        list(range(len(active))) if preserve_order else _greedy_order(t_flat, contribs)
    )

    steps: list[HedgeStep] = [step0]
    cum_book = np.zeros_like(t_flat)
    cum_cost = 0.0
    prev_red = 0.0
    cost_scale = 100.0 / float(notional)
    for step_idx, pos_idx in enumerate(order, start=1):
        inst = active_insts[pos_idx]
        q = float(active_qs[pos_idx])
        added = contribs[pos_idx]
        cum_book = cum_book + added
        resid = t_flat - cum_book
        ratio = float(np.linalg.norm(resid)) / t_norm if t_norm > 0.0 else 0.0
        red = 1.0 - ratio if t_norm > 0.0 else 0.0
        step_cost = cost_scale * float(inst.half_spread) * abs(q)
        cum_cost += step_cost
        steps.append(
            HedgeStep(
                step=step_idx,
                instrument=inst,
                quantity=q,
                position_label=f"+ {position_full_label(inst, q, spot)}",
                short_label=f"{step_idx} · {position_short_label(inst, q, spot)}",
                added_buckets=added.reshape(tgt.shape),
                book_buckets=cum_book.reshape(tgt.shape),
                residual_buckets=resid.reshape(tgt.shape),
                residual_ratio=ratio,
                reduction=red,
                delta_reduction=red - prev_red,
                step_cost=step_cost,
                cum_cost=cum_cost,
            )
        )
        prev_red = red
    return tuple(steps)


def stepwise_table(steps: Sequence[HedgeStep]) -> pd.DataFrame:
    """One row per step: added position, remaining residual, marginal gain and cost."""
    return pd.DataFrame(
        {
            "Étape": [s.step for s in steps],
            "Position ajoutée": [s.position_label for s in steps],
            "Résiduel (% note)": [100.0 * s.residual_ratio for s in steps],
            "Réduction cumulée": [100.0 * s.reduction for s in steps],
            "Variation résiduel (pts)": [-100.0 * s.delta_reduction for s in steps],
            "Coût cumulé (%)": [s.cum_cost for s in steps],
        }
    )


def stepwise_example(steps: Sequence[HedgeStep]) -> str:
    """Read the last added position (or empty basket) and its effect on the residual."""
    if len(steps) <= 1:
        return (
            "Aucune option dans le book\u202f: le résiduel reste à 100\u202f% du "
            "vega de la note. Ajoutez une position à gauche pour suivre son effet."
        )
    last = steps[-1]
    prev = steps[-2]
    pos = last.position_label.removeprefix("+ ")
    before_pct = fr_pct(prev.residual_ratio, 1)
    after_pct = fr_pct(last.residual_ratio, 1)
    delta_pts = -100.0 * last.delta_reduction
    verb = "fait baisser" if delta_pts <= 0.0 else "fait monter"
    return (
        f"À l’étape {last.step}, l’ajout de {pos} {verb} le résiduel de "
        f"{before_pct} à {after_pct} ({fr_signed(delta_pts, 1)} pts, "
        f"coût cumulé {fr_num(last.cum_cost, 3)}{NNBSP}%)."
    )


def _step_tick_label(
    step: HedgeStep, spot: float, *, include_maturity: bool = False
) -> str:
    """Compact two-line x-axis tick showing which position enters at step k."""
    if step.step == 0 or step.instrument is None:
        return "0<br>Note"
    side = "+" if step.quantity >= 0.0 else "−"
    kind = "C" if step.instrument.is_call else "P"
    k_pct = fr_num(100.0 * step.instrument.strike / spot, 0)
    if include_maturity:
        mat = _compact_maturity(step.instrument.maturity)
        return f"#{step.step} · {mat}<br>{side}{kind} {k_pct}{NNBSP}%"
    return f"#{step.step}<br>{side}{kind} {k_pct}{NNBSP}%"


def _chart_title(final_step: HedgeStep, *, layout: str = "Heston") -> str:
    red = final_step.reduction
    if final_step.step == 0 or (-0.005 < red < 0.005):
        if layout == "parallel":
            return "La couverture ne retire aucun vega"
        return "La couverture ne retire aucun vega par bucket"
    if red >= 0.005:
        if layout == "parallel":
            return f"La couverture retire {fr_pct(red, 0)} du vega"
        cand = f"La couverture retire {fr_pct(red, 0)} du vega par bucket"
        if viz.visible_length(cand) <= viz.TITLE_MAX_CHARS:
            return cand
        return f"La couverture retire {fr_pct(red, 0)} du vega"
    return f"Le résidu dépasse la note de {fr_pct(-red, 0)}"


def _frame_subtitle(step: HedgeStep, total_positions: int, spot: float) -> str:
    res_pct = fr_pct(step.residual_ratio, 0)
    if step.step == 0 or step.instrument is None:
        if total_positions == 0:
            return f"Étape 0{NNBSP}: note seule · résiduel {res_pct}"
        return f"Étape 0/{total_positions}{NNBSP}: note seule · résiduel {res_pct}"
    short = position_short_label(step.instrument, step.quantity, spot)
    return f"#{step.step}/{total_positions}{NNBSP}: {short} → rés. {res_pct}"


def _profile_1d(
    buckets: np.ndarray,
    layout: str,
    n_horizon: int | None,
    *,
    notional: float = 100.0,
) -> np.ndarray:
    scale = _PER_POINT * (100.0 / float(notional))
    arr = scale * np.asarray(buckets, dtype=np.float64)
    if layout == "Heston" and arr.ndim == 2:
        return arr.sum(axis=0)
    flat = arr.ravel()
    return flat[:n_horizon] if n_horizon is not None else flat


def _player_controls(
    steps: Sequence[HedgeStep],
    *,
    active: int,
    slider_prefix: str = f"Étape{NNBSP}: ",
) -> tuple[list[dict], list[dict]]:
    animate = {"mode": "immediate", "transition": {"duration": 0}}
    steps_ui = [
        {
            "method": "animate",
            "label": str(s.step),
            "args": [[str(i)], {**animate, "frame": {"duration": 0, "redraw": True}}],
        }
        for i, s in enumerate(steps)
    ]
    updatemenus = [
        {
            "type": "buttons",
            "direction": "right",
            "active": -1,
            "x": 0.0,
            "y": 0.0,
            "xanchor": "left",
            "yanchor": "top",
            "pad": {"t": 64, "r": 10, "b": 4},
            "showactive": True,
            "bgcolor": viz.WHITE,
            "bordercolor": viz.BASELINE,
            "borderwidth": 1,
            "font": {"color": viz.INK, "size": 12},
            "buttons": [
                {
                    "label": PLAY_TOGGLE_LABEL,
                    "method": "animate",
                    "args": [
                        None,
                        {
                            **animate,
                            "frame": {"duration": 900, "redraw": True},
                            "fromcurrent": True,
                        },
                    ],
                    "args2": [
                        [None],
                        {**animate, "frame": {"duration": 0, "redraw": False}},
                    ],
                }
            ],
        }
    ]
    sliders = [
        {
            "active": active,
            "x": 0.0,
            "y": 0.0,
            "len": 1.0,
            "xanchor": "left",
            "yanchor": "top",
            "pad": {"t": 72, "b": 10},
            "bgcolor": viz.GRID,
            "activebgcolor": viz.CATEGORICAL[0],
            "bordercolor": viz.BASELINE,
            "borderwidth": 1,
            "ticklen": 4,
            "tickcolor": viz.BASELINE,
            "minorticklen": 0,
            "font": {"color": viz.INK_MUTED, "size": 10},
            "currentvalue": {
                "visible": True,
                "xanchor": "right",
                "offset": 12,
                "prefix": slider_prefix,
                "font": {"color": viz.INK_SECONDARY, "size": 12},
            },
            "steps": steps_ui,
        }
    ]
    return updatemenus, sliders


def stepwise_figure(
    steps: Sequence[HedgeStep],
    market: SyntheticMarket,
    maturity: float,
    layout: str,
    *,
    sign: float = -1.0,
    sign_text: str = "signe du desk",
    show_challenge_target: bool = False,
    notional: float = 100.0,
) -> go.Figure:
    """Two-panel animated chart: vega profile per added position + residual path.

    Opens on the final step (the full current portfolio) so adding a leg
    immediately highlights that leg and the latest drop in residual risk.
    """
    if not steps:
        raise ValueError("stepwise_figure needs at least one step.")
    spot = float(market.spot)
    n_pos = len(steps) - 1
    k_last = len(steps) - 1

    # X axis of panel 1
    n_horizon: int | None = None
    tickvals_x: list[float] | None = None
    ticktext_x: list[str] | None = None
    x_cats: list[str] | None = None
    if layout == "Heston":
        xs = _pct_levels(market)
        x_title = "Strike (% du spot)"
        x_hover_ctx = f"K %{{x:.0f}}{NNBSP}%"
    elif layout == "GBM":
        mats, n_horizon = _intervals(market, maturity)
        edges = np.concatenate([[0.0], mats[:n_horizon]])
        xs = 0.5 * (edges[:-1] + edges[1:])
        tickvals_x, ticktext_x = obs_axis_ticks(
            mats[:n_horizon], include_zero=True, max_ticks=14
        )
        interval_labels = _interval_labels(mats, n_horizon)
        x_title = "Échéance (années)"
        x_hover_ctx = "intervalle %{text} an"
    else:
        xs = np.array([0.0], dtype=np.float64)
        x_cats = ["Vega parallèle"]
        x_title = "Exposition"
        x_hover_ctx = "vega parallèle"

    note_y = sign * _profile_1d(
        steps[0].residual_buckets, layout, n_horizon, notional=notional
    )
    if xs.size != note_y.size:
        n_common = min(xs.size, note_y.size)
        xs = xs[:n_common]
        note_y = note_y[:n_common]
    n_pts = xs.size
    # Desk hedge legs keep their physical desk sign (+q * vega), matching leg_builder:
    # - In desk view (sign = -1): note = -t, book = +q*A, residual = note + book = -t + q*A.
    # - In investor view (sign = +1): note = +t, book = +q*A (replication), residual = note - book.
    added_ys = [
        _profile_1d(s.added_buckets, layout, n_horizon, notional=notional)[:n_pts]
        for s in steps
    ]
    book_ys = [
        _profile_1d(s.book_buckets, layout, n_horizon, notional=notional)[:n_pts]
        for s in steps
    ]
    resid_ys = [
        sign
        * _profile_1d(s.residual_buckets, layout, n_horizon, notional=notional)[:n_pts]
        for s in steps
    ]
    profile_subtitle = (
        "Profil de vega (résiduel = note + book)"
        if sign < 0.0
        else "Profil de vega (résiduel = note − book)"
    )

    span = float(xs.max() - xs.min()) if xs.size > 1 else 1.0
    if layout == "GBM" and n_horizon:
        mats_gbm, _ = _intervals(market, maturity)
        span = float(mats_gbm[n_horizon - 1])
    bar_w = (
        0.46 * viz.capped_bar_width(xs, span=span, plot_px=480.0, fill=0.82)
        if layout != "parallel"
        else 0.24
    )

    step_nums = np.array([s.step for s in steps], dtype=np.float64)
    resid_pct = np.array([100.0 * s.residual_ratio for s in steps], dtype=np.float64)
    pos_labels = [s.position_label for s in steps]
    delta_pts = np.array([-100.0 * s.delta_reduction for s in steps], dtype=np.float64)
    cum_costs = np.array([s.cum_cost for s in steps], dtype=np.float64)
    path_custom = [
        [lbl, float(dp), float(cc)]
        for lbl, dp, cc in zip(pos_labels, delta_pts, cum_costs, strict=True)
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        horizontal_spacing=0.11,
        subplot_titles=(
            profile_subtitle,
            "Résiduel total par position ajoutée",
        ),
    )

    x_plot: np.ndarray | list[str] = x_cats if x_cats is not None else xs
    text_arg = interval_labels[:n_pts] if layout == "GBM" else None
    hover_p1 = viz.hovertemplate("%{y:.3f}", _VEGA_UNIT, context=x_hover_ctx)

    # Trace 0: Residual remaining after step k (violet bars, flips sign with viewpoint)
    fig.add_trace(
        go.Bar(
            x=x_plot,
            y=resid_ys[k_last],
            width=bar_w,
            offset=0.0 if layout != "parallel" else None,
            name="Résiduel",
            text=text_arg,
            textposition="none",
            marker=viz.bar_marker(viz.color_for("après")),
            hovertemplate=hover_p1,
        ),
        row=1,
        col=1,
    )
    # Trace 1: Marginal contribution of the position added at step k (teal bars)
    fig.add_trace(
        go.Bar(
            x=x_plot,
            y=added_ys[k_last],
            width=bar_w,
            offset=-bar_w if layout != "parallel" else None,
            name="Position ajoutée",
            text=text_arg,
            textposition="none",
            marker=viz.bar_marker(viz.color_for("Position ajoutée")),
            hovertemplate=hover_p1,
        ),
        row=1,
        col=1,
    )
    # Trace 2: Note alone (before hedge) — fixed reference across steps
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=note_y,
            mode="lines+markers" if layout != "parallel" else "markers",
            name="Note seule",
            text=text_arg,
            line=viz.line_style(viz.color_for("avant")),
            marker=viz.marker_style(viz.color_for("avant"), size=8),
            hovertemplate=hover_p1,
        ),
        row=1,
        col=1,
    )
    # Trace 3: Cumulative hedge book at step k (dashed dark ink)
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=book_ys[k_last],
            mode="lines+markers" if layout != "parallel" else "markers",
            name="Book cumulé",
            text=text_arg,
            line=viz.line_style(
                viz.color_for("Book cumulé"), viz.dash_for("Book cumulé")
            ),
            marker=viz.marker_style(viz.color_for("Book cumulé"), size=7),
            hovertemplate=hover_p1,
        ),
        row=1,
        col=1,
    )

    # Panel 2 — Trace 4: full dashed guide path of residual across steps 0..K
    fig.add_trace(
        go.Scatter(
            x=step_nums,
            y=resid_pct,
            mode="lines",
            name="Trajectoire complète",
            line={"color": viz.BASELINE, "width": 1.5, "dash": "dot"},
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    # Panel 2 — Trace 5: active residual curve from step 0 up to current step k
    hover_p2 = viz.hovertemplate(
        f"%{{y:.1f}}{NNBSP}%",
        "du vega initial",
        context=(
            "étape %{x:.0f} · %{customdata[0]}<br>"
            f"variation %{{customdata[1]:+.1f}} pts · coût %{{customdata[2]:.3f}}{NNBSP}%"
        ),
        name="Résiduel",
    )
    fig.add_trace(
        go.Scatter(
            x=step_nums[: k_last + 1],
            y=resid_pct[: k_last + 1],
            mode="lines+markers",
            name="Évolution du résiduel",
            line=viz.line_style(viz.color_for("après")),
            marker=viz.marker_style(viz.color_for("après"), size=8),
            customdata=path_custom[: k_last + 1],
            showlegend=False,
            hovertemplate=hover_p2,
        ),
        row=1,
        col=2,
    )
    # Panel 2 — Trace 6: highlighted marker on current step k
    fig.add_trace(
        go.Scatter(
            x=[step_nums[k_last]],
            y=[resid_pct[k_last]],
            mode="markers+text",
            text=[f"{fr_num(float(resid_pct[k_last]), 0)}{NNBSP}%"],
            textposition="top center",
            textfont={"color": viz.INK, "size": 11, "family": viz.MONO_FAMILY},
            name="Étape courante",
            marker=viz.marker_style(viz.color_for("Position ajoutée"), size=12),
            customdata=path_custom[k_last : k_last + 1],
            showlegend=False,
            hovertemplate=hover_p2,
        ),
        row=1,
        col=2,
    )

    if show_challenge_target:
        target_res = 100.0 * (1.0 - CHALLENGE_MIN_REDUCTION)
        fig.add_hline(
            y=target_res,
            line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dash"},
            annotation_text=f"Objectif défi ({fr_num(target_res, 0)}{NNBSP}%)",
            annotation_position="top right",
            annotation_font={"color": viz.INK_SECONDARY, "size": 10},
            annotation_bgcolor=viz.SURFACE,
            row=1,
            col=2,
        )

    subtitles = [_frame_subtitle(s, n_pos, spot) for s in steps]
    title = _chart_title(steps[-1], layout=layout)

    base = viz.base_layout(
        title,
        subtitles[k_last],
        x_title,
        f"Vega ({_VEGA_UNIT}), {sign_text}",
        height=500 if n_pos >= 1 else 450,
        legend=True,
    )
    legend_right(base, title="<b>Séries</b>")
    xaxis, yaxis = base.pop("xaxis"), base.pop("yaxis")

    extra_layout: dict[str, object] = {}
    if n_pos >= 1:
        base["margin"]["b"] = PLAYER_BOTTOM_MARGIN
        updatemenus, sliders = _player_controls(steps, active=k_last)
        extra_layout["updatemenus"] = updatemenus
        extra_layout["sliders"] = sliders
        fig.frames = [
            go.Frame(
                name=str(i),
                data=[
                    go.Bar(x=x_plot, y=resid_ys[i]),
                    go.Bar(x=x_plot, y=added_ys[i]),
                    go.Scatter(x=x_plot, y=book_ys[i]),
                    go.Scatter(
                        x=step_nums[: i + 1],
                        y=resid_pct[: i + 1],
                        customdata=path_custom[: i + 1],
                    ),
                    go.Scatter(
                        x=[step_nums[i]],
                        y=[resid_pct[i]],
                        text=[f"{fr_num(float(resid_pct[i]), 0)}{NNBSP}%"],
                        customdata=path_custom[i : i + 1],
                    ),
                ],
                traces=[0, 1, 3, 5, 6],
                layout={"title": {"subtitle": {"text": subtitles[i]}}},
            )
            for i in range(len(steps))
        ]
    else:
        fig.add_annotation(
            x=0.5,
            y=0.32,
            xref="x2 domain",
            yref="y2 domain",
            text="Ajoutez une option à gauche<br>pour suivre la baisse du résiduel",
            showarrow=False,
            font={"color": viz.INK_MUTED, "size": 11},
            bgcolor=viz.SURFACE,
        )

    fig.update_layout(
        **base,
        barmode="overlay" if layout != "parallel" else "group",
        **extra_layout,
    )
    fig.update_xaxes(**xaxis)
    fig.update_yaxes(**yaxis)

    if layout == "GBM" and tickvals_x is not None and ticktext_x is not None:
        fig.update_xaxes(
            tickmode="array",
            tickvals=tickvals_x,
            ticktext=ticktext_x,
            range=[0.0, span],
            row=1,
            col=1,
        )
    elif layout == "Heston" and xs.size > 0:
        fig.update_xaxes(tickvals=list(xs), row=1, col=1)

    # Panel 1 y-range locked across every animation frame so bars never jump.
    if n_pts > 0:
        all_p1 = np.concatenate([note_y, *resid_ys, *added_ys, *book_ys])
        lo = float(np.min(all_p1))
        hi = float(np.max(all_p1))
        pad = 0.10 * (hi - lo or 1.0)
        fig.update_yaxes(
            range=[lo - pad, hi + pad],
            zeroline=True,
            zerolinecolor=viz.BASELINE,
            zerolinewidth=1,
            row=1,
            col=1,
        )

    # Panel 2 axes: steps 0..K labelled with each added position
    strikes_seen = [
        (s.instrument.is_call, round(100.0 * s.instrument.strike / spot))
        for s in steps
        if s.instrument is not None
    ]
    include_mat = layout != "Heston" or len(strikes_seen) != len(set(strikes_seen))
    tick_labels_p2 = [
        _step_tick_label(s, spot, include_maturity=include_mat) for s in steps
    ]
    fig.update_xaxes(
        title={"text": "Positions ajoutées"},
        tickmode="array",
        tickvals=list(step_nums),
        ticktext=tick_labels_p2,
        tickangle=-35 if n_pos >= 6 else 0,
        zeroline=False,
        range=[-0.42, max(float(n_pos), 1.0) + 0.42],
        row=1,
        col=2,
    )
    y2_max = max(float(np.max(resid_pct)) * 1.18, 115.0)
    fig.update_yaxes(
        title={"text": "Résiduel (% de la note)"},
        range=[0.0, y2_max],
        row=1,
        col=2,
    )
    for note in fig.layout.annotations:
        if note.text in (
            profile_subtitle,
            "Résiduel total par position ajoutée",
        ):
            note.font = {"color": viz.INK_SECONDARY, "size": 12}
    return fig


def stepwise_heatmap_figure(
    steps: Sequence[HedgeStep],
    se: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
    *,
    sign: float = -1.0,
    notional: float = 100.0,
) -> go.Figure:
    """Animated 2D K × T bucket heatmaps: before (note) vs. residual at step k."""
    if not steps:
        raise ValueError("stepwise_heatmap_figure needs at least one step.")
    levels = _pct_levels(market)
    mats = np.asarray(market.maturities, dtype=np.float64)
    spot = float(market.spot)
    n_pos = len(steps) - 1
    k_last = len(steps) - 1

    scale = _PER_POINT * (100.0 / float(notional))
    before = scale * sign * np.asarray(steps[0].residual_buckets, dtype=np.float64)
    resids = [
        scale
        * sign
        * np.asarray(s.residual_buckets, dtype=np.float64).reshape(before.shape)
        for s in steps
    ]
    se_grid = scale * np.asarray(se, dtype=np.float64).reshape(before.shape)
    bound = (
        float(max(np.max(np.abs(before)), *(np.max(np.abs(r)) for r in resids))) or 1.0
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.05,
        subplot_titles=("Avant (note seule)", "Après (résiduel)"),
    )
    style = viz.heatmap_style(colorbar_title="Vega<br>% nominal<br>/ pt de vol")
    for col, (z, name) in enumerate(
        ((before, "Avant (note seule)"), (resids[k_last], "Après (résiduel)")),
        start=1,
    ):
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=levels,
                y=mats,
                customdata=se_grid,
                coloraxis="coloraxis",
                xgap=style["xgap"],
                ygap=style["ygap"],
                name=name,
                hovertemplate=viz.hovertemplate(
                    "%{z:.2g}",
                    _VEGA_UNIT,
                    context=(
                        f"K %{{x:.0f}}{NNBSP}% · T %{{y:.2f}} an<br>"
                        "erreur type %{customdata:.2g}"
                    ),
                    name=name,
                ),
            ),
            row=1,
            col=col,
        )

    def _marker_coords(step: HedgeStep) -> tuple[list[float], list[float], list[str]]:
        if step.instrument is None:
            return [], [], []
        return (
            [100.0 * step.instrument.strike / spot],
            [float(step.instrument.maturity)],
            [step.position_label],
        )

    mx, my, mtxt = _marker_coords(steps[k_last])
    # Trace 2: diamond pin on the K × T cell of the position added at step k
    fig.add_trace(
        go.Scatter(
            x=mx,
            y=my,
            mode="markers",
            name="Position ajoutée",
            marker=viz.marker_style(viz.INK, size=11, symbol="diamond"),
            text=mtxt,
            showlegend=False,
            hovertemplate="%{text}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    subtitles = [_frame_subtitle(s, n_pos, spot) for s in steps]
    base = viz.base_layout(
        _chart_title(steps[-1], layout="Heston"),
        subtitles[k_last],
        "Strike (% du spot)",
        "Échéance (années)",
        height=500 if n_pos >= 1 else 460,
    )
    xaxis, yaxis = base.pop("xaxis"), base.pop("yaxis")
    yaxis["showgrid"] = False
    extra: dict[str, object] = {}
    if n_pos >= 1:
        base["margin"]["b"] = PLAYER_BOTTOM_MARGIN
        updatemenus, sliders = _player_controls(steps, active=k_last)
        extra["updatemenus"] = updatemenus
        extra["sliders"] = sliders
        frames = []
        for i, s in enumerate(steps):
            fx, fy, ftxt = _marker_coords(s)
            frames.append(
                go.Frame(
                    name=str(i),
                    data=[
                        go.Heatmap(z=resids[i]),
                        go.Scatter(x=fx, y=fy, text=ftxt),
                    ],
                    traces=[1, 2],
                    layout={"title": {"subtitle": {"text": subtitles[i]}}},
                )
            )
        fig.frames = frames

    fig.update_layout(
        **base,
        coloraxis={
            "colorscale": style["colorscale"],
            "cmin": -bound,
            "cmax": bound,
            "cmid": 0,
            "colorbar": style["colorbar"],
        },
        **extra,
    )
    fig.update_xaxes(**{**xaxis, "tickvals": list(levels[::2])})
    fig.update_yaxes(**yaxis)
    fig.update_yaxes(title=None, row=1, col=2)
    for note in fig.layout.annotations:
        if note.text in ("Avant (note seule)", "Après (résiduel)"):
            note.font = {"color": viz.INK_SECONDARY, "size": 12}
    if maturity < mats[-1]:
        line = {"color": viz.INK_SECONDARY, "width": 1, "dash": "solid"}
        for col in (1, 2):
            fig.add_hline(y=maturity, line=line, row=1, col=col)
        fig.add_annotation(
            x=1.0,
            xref="x2 domain",
            y=maturity,
            yref="y2",
            text="Échéance de la note",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"color": viz.INK_SECONDARY, "size": 11},
            bgcolor=viz.SURFACE,
        )
    return fig


def __getattr__(name: str) -> object:
    """Lazy re-export of ``stepwise_surface_figure`` to avoid circular imports."""
    if name == "stepwise_surface_figure":
        from streamlit_app.replication.charts.hedge_stepwise_3d import (
            stepwise_surface_figure,
        )

        return stepwise_surface_figure
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
