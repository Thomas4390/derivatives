"""
Convergence of the hedge optimizer (animated)
=============================================

Pure figure builders (no Streamlit) for the trace of
``backend.hedging.optimizer_trace``: an animated figure with Play, Pause and
an iteration slider, and the table of its table-view twin.

View choice
-----------
Left, the vega profile of the note and of the book at iteration k, with the
residual in bars. Under GBM the buckets are forward-vol intervals, so the
profile is by maturity. Under Heston it is by strike, summed over maturities:
the 2D grid animated as a heatmap changes colour everywhere at once, while a
strike profile shows where each option lands (a put 80 % fills the left
wing). Right, the objective and the residual left (1 - reduction) on one
axis, both 1 for the empty book, with a point that moves along.

Note and residual arrive in the note's sign and are multiplied by ``sign``
(the caller passes ``viewpoint.note_sign()`` and ``sign_label()``). The hedge
book keeps its physical desk sign (``+q @ A``), so in desk view
``residual = note + book`` and in investor view ``residual = note - book``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.hedging import HedgeInstrument
from backend.hedging.optimizer_trace import OptimizerStep
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import (
    PLAY_TOGGLE_LABEL,
    PLAYER_BOTTOM_MARGIN,
    legend_right,
    obs_axis_ticks,
)
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_pct, fr_years

__all__ = [
    "CONVERGENCE_FORMATS",
    "convergence_example",
    "convergence_figure",
    "convergence_table",
    "step_label",
]

_PER_POINT = 0.01
_VEGA_UNIT = "% nominal / pt de vol"
CONVERGENCE_FORMATS: dict[str, str] = {
    "Itération": "integer",
    "Options actives": "integer",
    "Objectif": "significant:3",
    "Réduction du résidu": "percent:1",
}


def _name(inst: HedgeInstrument, spot: float) -> str:
    kind = "Call" if inst.is_call else "Put"
    return f"{kind} {fr_num(100.0 * inst.strike / spot, 0)}{NNBSP}% {fr_years(inst.maturity)}"


def step_label(
    step: OptimizerStep, instruments: Sequence[HedgeInstrument], spot: float
) -> str:
    """« Itération k : + Put 80 % 2 ans », or « Élagage : 8 options gardées »."""
    if step.kind == "prune":
        return f"Élagage{NNBSP}: {step.active.size} options gardées"
    moves = [f"+ {_name(instruments[i], spot)}" for i in step.entered]
    moves += [f"− {_name(instruments[i], spot)}" for i in step.left]
    if not moves:
        what = "quantités ajustées"
    elif len(moves) == 1:
        what = moves[0]
    else:
        what = f"{moves[0]} et {len(moves) - 1} autre(s)"
    return f"Itération {step.iteration}{NNBSP}: {what}"


def convergence_example(
    steps: Sequence[OptimizerStep],
    instruments: Sequence[HedgeInstrument],
    spot: float,
    threshold: float = 0.8,
) -> str:
    """The frame where the reduction first passes ``threshold``, and what entered."""
    final = fr_pct(steps[-1].reduction, 0)
    hit = next((s for s in steps if s.reduction >= threshold), None)
    if hit is None:
        best = max(steps, key=lambda s: s.reduction)
        return (
            f"La réduction ne dépasse jamais {fr_pct(threshold, 0)} : elle culmine "
            f"à {fr_pct(best.reduction, 0)} à l’itération {best.iteration}, et le "
            f"book final retire {final} du vega."
        )
    if hit.entered:
        what = f"avec l’entrée du {_name(instruments[hit.entered[0]], spot)}"
        if len(hit.entered) > 1:
            what += f" et de {len(hit.entered) - 1} autre(s)"
    elif hit.kind == "prune":
        what = "à l’élagage du book"
    else:
        what = "en ajustant les quantités, sans nouvelle option"
    return (
        f"À l’itération {hit.iteration}, la réduction du résidu dépasse "
        f"{fr_pct(threshold, 0)} et atteint {fr_pct(hit.reduction, 0)}, {what}. "
        f"Le book final retire {final} du vega."
    )


def _profile(buckets: np.ndarray, model: str, *, notional: float = 100.0) -> np.ndarray:
    del model
    scale = _PER_POINT * (100.0 / float(notional))
    b = scale * np.asarray(buckets, dtype=np.float64)
    return b.sum(axis=0) if b.ndim == 2 else b.ravel()


def convergence_table(
    steps: Sequence[OptimizerStep], instruments: Sequence[HedgeInstrument], spot: float
) -> pd.DataFrame:
    """One row per frame: label, active options, objective, residual reduction (%)."""
    return pd.DataFrame(
        {
            "Itération": [s.iteration for s in steps],
            "Étape": [step_label(s, instruments, spot) for s in steps],
            "Options actives": [int(s.active.size) for s in steps],
            "Objectif": [s.objective for s in steps],
            "Réduction du résidu": [100.0 * s.reduction for s in steps],
        }
    )


def convergence_figure(
    steps: Sequence[OptimizerStep],
    target: np.ndarray,
    instruments: Sequence[HedgeInstrument],
    x_values: np.ndarray,
    x_title: str,
    model: str,
    spot: float,
    sign: float = -1.0,
    sign_text: str = "signe du desk",
    *,
    notional: float = 100.0,
) -> go.Figure:
    """Animated convergence: vega profile at iteration k and the objective path.

    ``x_values`` are the positions of the profile (maturity mid-points under
    GBM, strikes in % of spot under Heston), one per entry of ``_profile``.
    Opens on the last frame, Play replays from the first.
    """
    if not steps:
        raise ValueError("convergence_figure needs at least one step.")
    note = sign * _profile(target, model, notional=notional)
    n = min(note.size, np.asarray(x_values).size)
    xs, note = np.asarray(x_values, dtype=np.float64)[:n], note[:n]
    books = [_profile(s.book_buckets, model, notional=notional)[:n] for s in steps]
    resid = [
        sign * _profile(s.residual_buckets, model, notional=notional)[:n] for s in steps
    ]
    it = np.array([s.iteration for s in steps], dtype=np.float64)
    obj0 = 1.0  # objective and residual of the empty book
    obj = np.array([s.objective for s in steps]) / obj0
    left = np.array([1.0 - s.reduction for s in steps])
    labels = [step_label(s, instruments, spot) for s in steps]
    if xs.size == 0:
        span, width = 1.0, 0.2
    else:
        span = float(xs.max() - xs.min()) or 1.0
        width = viz.capped_bar_width(xs, span=span, plot_px=420.0, fill=0.7)

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12)
    k = len(steps) - 1
    hover = viz.hovertemplate("%{y:.3f}", _VEGA_UNIT, context=x_title + " %{x:.2f}")
    fig.add_trace(
        go.Bar(
            x=xs,
            y=resid[k],
            width=width,
            name="Résidu",
            marker=viz.bar_marker(viz.color_for("après")),
            hovertemplate=hover,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=note,
            mode="lines+markers",
            name="Note",
            line=viz.line_style(viz.color_for("avant")),
            hovertemplate=hover,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=books[k],
            mode="lines+markers",
            name="Book",
            line=viz.line_style(viz.INK, "dash"),
            hovertemplate=hover,
        ),
        row=1,
        col=1,
    )
    for y, name, dash in ((obj, "Objectif", "solid"), (left, "Résidu restant", "dot")):
        fig.add_trace(
            go.Scatter(
                x=it,
                y=y,
                mode="lines",
                name=name,
                line=viz.line_style(viz.INK_SECONDARY, dash),
                hovertemplate=viz.hovertemplate(
                    "%{y:.3f}", context="itération %{x}", name=name
                ),
            ),
            row=1,
            col=2,
        )
    fig.add_trace(
        go.Scatter(
            x=[it[k], it[k]],
            y=[obj[k], left[k]],
            mode="markers",
            name="Itération courante",
            marker=viz.marker_style(viz.color_for("après")),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    title = "L’optimiseur converge vers le book final"
    fig.frames = [
        go.Frame(
            name=str(i),
            data=[
                go.Bar(x=xs, y=resid[i]),
                go.Scatter(x=xs, y=books[i]),
                go.Scatter(x=[it[i], it[i]], y=[obj[i], left[i]]),
            ],
            traces=[0, 2, 5],
            layout={"title": {"subtitle": {"text": labels[i]}}},
        )
        for i in range(len(steps))
    ]
    animate = {"mode": "immediate", "transition": {"duration": 0}}
    steps_ui = [
        {
            "method": "animate",
            "label": str(s.iteration),
            "args": [[str(i)], {**animate, "frame": {"duration": 0, "redraw": True}}],
        }
        for i, s in enumerate(steps)
    ]
    layout = viz.base_layout(
        title, labels[k], x_title, f"Vega ({_VEGA_UNIT}), {sign_text}", legend=True
    )
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    legend_right(layout, title="<b>Courbes</b>")
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(
        **layout,
        updatemenus=[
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
                                "frame": {"duration": 600, "redraw": True},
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
        ],
        sliders=[
            {
                "active": k,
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
                "font": {"color": "rgba(0,0,0,0)"},
                "currentvalue": {
                    "visible": True,
                    "xanchor": "right",
                    "offset": 12,
                    "prefix": f"Itération{NNBSP}: ",
                    "font": {"color": viz.INK_SECONDARY, "size": 12},
                },
                "steps": steps_ui,
            }
        ],
    )
    fig.update_xaxes(**xaxis)
    if np.asarray(target).ndim < 2 and xs.size > 0:
        tickvals, ticktext = obs_axis_ticks(xs, include_zero=True, max_ticks=14)
        fig.update_xaxes(
            tickmode="array",
            tickvals=tickvals,
            ticktext=ticktext,
            range=[0.0, float(xs.max()) * 1.04],
            row=1,
            col=1,
        )
    fig.update_yaxes(**yaxis)
    fig.update_xaxes(title={"text": "Itération"}, row=1, col=2)
    fig.update_yaxes(title={"text": "Relatif au book vide"}, row=1, col=2)
    if note.size > 0:
        lo = float(
            min(
                np.min(note),
                min(np.min(r) for r in resid),
                min(np.min(b) for b in books),
            )
        )
        hi = float(
            max(
                np.max(note),
                max(np.max(r) for r in resid),
                max(np.max(b) for b in books),
            )
        )
        pad = 0.08 * (hi - lo or 1.0)
        fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1)
    fig.update_yaxes(
        range=[0.0, 1.05 * float(max(obj.max(), left.max(), 1.0))], row=1, col=2
    )
    return fig
