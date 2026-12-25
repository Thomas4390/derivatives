"""
3D stepwise relief figure for the « Couvrir » tab
=================================================

Pure figure builder (no Streamlit) rendering the default 3D view on 2D K × T
models (Heston, Merton, Bates, Heston-Nandi): two synchronized 3D vega reliefs
(note alone vs. residual at step k) on the top row, paired with the total
residual trajectory by added position on the bottom row and animated with Play
and a step slider.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.market.synthetic import SyntheticMarket
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.hedge import CHALLENGE_MIN_REDUCTION
from streamlit_app.replication.charts.hedge_stepwise import (
    _PER_POINT,
    HedgeStep,
    _chart_title,
    _frame_subtitle,
    _player_controls,
    _step_tick_label,
)
from streamlit_app.replication.charts.journeys import (
    PLAYER_BOTTOM_MARGIN,
    legend_right,
)
from streamlit_app.replication.charts.measure import _pct_levels
from streamlit_app.replication.components.format import NNBSP, fr_num

__all__ = ["stepwise_surface_figure"]

_SURFACE_CAMERA_EYE = {"x": -1.15, "y": -1.90, "z": 1.05}
_Z_TITLE = "Vega (%/pt)"


def stepwise_surface_figure(
    steps: Sequence[HedgeStep],
    market: SyntheticMarket,
    *,
    sign: float = -1.0,
    show_challenge_target: bool = False,
    notional: float = 100.0,
) -> go.Figure:
    """Animated 3D relief pair (before vs. residual at step k) + residual path.

    Top row: two synchronized 3D vega surfaces on a shared symmetric scale, with
    a 3D marker locating the position ``(K_k, T_k)`` added at step ``k``.
    Bottom row: total residual evolution across each added position (0..K),
    labelled with every added option and synchronized with Play / slider.
    """
    if not steps:
        raise ValueError("stepwise_surface_figure needs at least one step.")
    levels = _pct_levels(market)
    mats = np.asarray(market.maturities, dtype=np.float64)
    spot = float(market.spot)
    n_pos = len(steps) - 1
    k_last = len(steps) - 1

    scale = _PER_POINT * (100.0 / float(notional))
    before = (
        scale
        * sign
        * np.asarray(steps[0].residual_buckets, dtype=np.float64).reshape(
            mats.size, levels.size
        )
    )
    resids = [
        scale
        * sign
        * np.asarray(s.residual_buckets, dtype=np.float64).reshape(before.shape)
        for s in steps
    ]
    bound = (
        float(max(np.max(np.abs(before)), *(np.max(np.abs(r)) for r in resids))) or 1.0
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
        rows=2,
        cols=2,
        specs=[
            [{"type": "scene"}, {"type": "scene"}],
            [{"type": "xy", "colspan": 2}, None],
        ],
        row_heights=[0.66, 0.34],
        vertical_spacing=0.10,
        horizontal_spacing=0.04,
        subplot_titles=(
            "Avant (note seule)",
            "Après (résiduel)",
            "Résiduel total par position ajoutée",
        ),
    )

    hover_3d = viz.surface_hovertemplate(
        ("K", ".0f", "%"), ("T", ".2f", "ans"), ("vega", ".2g", "%/pt")
    )
    colors = viz.surface_coloraxis(
        "Vega<br>% nominal<br>/ pt de vol", signed=True, bound=bound
    )
    colors_bar = {
        **colors,
        "colorbar": {
            **colors["colorbar"],
            "y": 0.72,
            "yanchor": "middle",
            "len": 0.50,
            "x": 1.02,
        },
    }
    # Trace 0: Note alone 3D relief (fixed reference)
    fig.add_trace(
        go.Surface(
            x=levels,
            y=mats,
            z=before,
            **viz.surface_style(hover_3d),
            **{**colors, "showscale": False},
        ),
        row=1,
        col=1,
    )
    # Trace 1: Residual 3D relief at step k (animates)
    fig.add_trace(
        go.Surface(
            x=levels,
            y=mats,
            z=resids[k_last],
            **viz.surface_style(hover_3d),
            **colors_bar,
        ),
        row=1,
        col=2,
    )

    def _pin_3d(
        step: HedgeStep, grid: np.ndarray
    ) -> tuple[list[float], list[float], list[float], list[str]]:
        if step.instrument is None:
            return [], [], [], []
        k_val = 100.0 * float(step.instrument.strike) / spot
        t_val = float(step.instrument.maturity)
        j = int(np.argmin(np.abs(levels - k_val)))
        i = int(np.argmin(np.abs(mats - t_val)))
        z_lift = float(grid[i, j]) + 0.035 * bound
        return [k_val], [t_val], [z_lift], [step.position_label]

    px, py, pz, ptxt = _pin_3d(steps[k_last], resids[k_last])
    # Trace 2: 3D marker locating the newly added option on the residual surface
    fig.add_trace(
        go.Scatter3d(
            x=px,
            y=py,
            z=pz,
            mode="markers",
            name="Position ajoutée",
            marker={
                "size": 7,
                "color": viz.color_for("Position ajoutée"),
                "symbol": "diamond",
                "line": {"color": viz.SURFACE, "width": 2},
            },
            text=ptxt,
            showlegend=False,
            hovertemplate="%{text}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    # Bottom row — Trace 3: full dashed guide path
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
        row=2,
        col=1,
    )
    # Bottom row — Trace 4: active residual curve up to step k
    hover_path = viz.hovertemplate(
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
            name="Résiduel",
            line=viz.line_style(viz.color_for("après")),
            marker=viz.marker_style(viz.color_for("après"), size=8),
            customdata=path_custom[: k_last + 1],
            hovertemplate=hover_path,
        ),
        row=2,
        col=1,
    )
    # Bottom row — Trace 5: highlighted marker on current step k
    fig.add_trace(
        go.Scatter(
            x=[step_nums[k_last]],
            y=[resid_pct[k_last]],
            mode="markers+text",
            text=[f"{fr_num(float(resid_pct[k_last]), 0)}{NNBSP}%"],
            textposition="top center",
            textfont={"color": viz.INK, "size": 11, "family": viz.MONO_FAMILY},
            cliponaxis=False,
            name="Position ajoutée",
            marker=viz.marker_style(viz.color_for("Position ajoutée"), size=12),
            customdata=path_custom[k_last : k_last + 1],
            hovertemplate=hover_path,
        ),
        row=2,
        col=1,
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
            row=2,
            col=1,
        )

    subtitles = [_frame_subtitle(s, n_pos, spot) for s in steps]
    title = _chart_title(steps[-1], layout="Heston")
    height = 700 if n_pos >= 1 else 650
    layout = viz.surface_layout(
        title,
        subtitles[k_last],
        ("Strike (% du spot)", "Échéance (années)", _Z_TITLE),
        scene_titles=("K (% spot)", "T (ans)", _Z_TITLE),
        height=height,
    )
    scene = layout.pop("scene")
    layout.pop("xaxis", None)
    layout.pop("yaxis", None)
    scene["zaxis"] = {
        **scene["zaxis"],
        "range": [-1.05 * bound, 1.05 * bound],
        "nticks": 5,
    }
    scene["xaxis"] = {**scene["xaxis"], "tickvals": list(levels[::2])}
    scene["camera"] = {**scene["camera"], "eye": dict(_SURFACE_CAMERA_EYE)}
    layout["scene"] = scene
    layout["scene2"] = dict(scene)
    layout["margin"]["l"] = 68
    layout["margin"]["t"] = 100
    layout["showlegend"] = True
    legend_right(layout, title="<b>Séries</b>")
    layout["legend"].update(y=0.30, yanchor="top")

    extra: dict[str, object] = {}
    if n_pos >= 1:
        layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
        updatemenus, sliders = _player_controls(steps, active=k_last)
        extra["updatemenus"] = updatemenus
        extra["sliders"] = sliders
        frames = []
        for i, s in enumerate(steps):
            fx, fy, fz, ftxt = _pin_3d(s, resids[i])
            frames.append(
                go.Frame(
                    name=str(i),
                    data=[
                        go.Surface(z=resids[i], cmin=-bound, cmax=bound),
                        go.Scatter3d(x=fx, y=fy, z=fz, text=ftxt),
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
                    traces=[1, 2, 4, 5],
                    layout={"title": {"subtitle": {"text": subtitles[i]}}},
                )
            )
        fig.frames = frames
    else:
        fig.add_annotation(
            x=0.5,
            y=0.32,
            xref="x domain",
            yref="y domain",
            text="Ajoutez une option à gauche pour suivre la baisse du résiduel",
            showarrow=False,
            font={"color": viz.INK_MUTED, "size": 11},
            bgcolor=viz.SURFACE,
        )

    fig.update_layout(**layout, **extra)
    strikes_seen = [
        (s.instrument.is_call, round(100.0 * s.instrument.strike / spot))
        for s in steps
        if s.instrument is not None
    ]
    include_mat = len(strikes_seen) != len(set(strikes_seen))
    tick_labels = [
        _step_tick_label(s, spot, include_maturity=include_mat) for s in steps
    ]
    fig.update_xaxes(
        title={
            "text": "Positions ajoutées",
            "font": {"color": viz.INK_SECONDARY, "size": 12},
            "standoff": 8,
        },
        tickmode="array",
        tickvals=list(step_nums),
        ticktext=tick_labels,
        tickfont={"family": viz.MONO_FAMILY, "color": viz.INK_MUTED, "size": 11},
        tickangle=-30 if n_pos >= 7 else 0,
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=viz.BASELINE,
        automargin=True,
        range=[-0.42, max(float(n_pos), 1.0) + 0.42],
        row=2,
        col=1,
    )
    y2_max = max(float(np.max(resid_pct)) * 1.22, 118.0)
    fig.update_yaxes(
        title={
            "text": "Résiduel (% note)",
            "font": {"color": viz.INK_SECONDARY, "size": 12},
            "standoff": 10,
        },
        tickfont={"family": viz.MONO_FAMILY, "color": viz.INK_MUTED, "size": 11},
        showgrid=True,
        gridcolor=viz.GRID,
        showline=True,
        linecolor=viz.BASELINE,
        automargin=True,
        range=[0.0, y2_max],
        row=2,
        col=1,
    )
    for note in fig.layout.annotations:
        if note.text in (
            "Avant (note seule)",
            "Après (résiduel)",
            "Résiduel total par position ajoutée",
        ):
            note.font = {"color": viz.INK, "size": 13}
    return fig
