"""
Synchronized 3D Before / After stress relief for the « Backtester » tab
=======================================================================

Pure figure builder (no Streamlit) rendering the opening 3D hero chart of Tab 5:
two synchronized 3D P&L surfaces on a shared symmetric scale — unhedged note
(``-note_change``) on the left and hedged desk book (``net``) on the right —
across combined spot jumps and parallel volatility shocks, with a live 3D
marker tracking the sidebar's active stress scenario.

Also provides the secondary « Couvert + Contours » view (reusing
``stress_surface_figure`` with the active marker overlaid), bilinear scenario
interpolation, worked example text and the collapsed table twin.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.surfaces import (
    stress_example,
    stress_surface_figure,
)
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_signed,
    fr_trim,
)
from streamlit_app.replication.services.backtest import StressGrid

__all__ = [
    "STRESS_3D_FORMATS",
    "STRESS_VIEWS",
    "STRESS_VIEW_BEFORE_AFTER",
    "STRESS_VIEW_CONTOUR",
    "STRESS_VIEW_ISOLATED",
    "StressPoint",
    "interpolate_stress_point",
    "stress_3d_example",
    "stress_3d_table",
    "stress_3d_title",
    "stress_before_after_3d_figure",
    "stress_contour_3d_figure",
]

STRESS_VIEW_BEFORE_AFTER = "Avant / Après 3D"
STRESS_VIEW_CONTOUR = "Couvert + Contours"
STRESS_VIEW_ISOLATED = "Chocs isolés"
STRESS_VIEWS: tuple[str, ...] = (
    STRESS_VIEW_BEFORE_AFTER,
    STRESS_VIEW_CONTOUR,
    STRESS_VIEW_ISOLATED,
)

_JUMP_LABEL = "Saut du spot (%)"
_DVOL_LABEL = "Choc de vol (pts)"
_PNL_NOTE_COL = "Note seule (% nominal)"
_PNL_HEDGE_COL = "Δ couverture (% nominal)"
_PNL_NET_COL = "P&L net couvert (% nominal)"
_CAMERA_EYE = {"x": -1.55, "y": -1.75, "z": 1.05}

STRESS_3D_FORMATS: dict[str, str] = {
    _DVOL_LABEL: "fixed:1",
    _JUMP_LABEL: "fixed:1",
    _PNL_NOTE_COL: "fixed:2",
    _PNL_HEDGE_COL: "fixed:2",
    _PNL_NET_COL: "fixed:2",
    "Erreur type (pt)": "fixed:2",
}


@dataclasses.dataclass(frozen=True)
class StressPoint:
    """Interpolated desk P&L at one ``(spot_jump, vol_shock)`` scenario."""

    spot_jump: float
    vol_shock: float
    note_pnl: float
    hedge_pnl: float
    net_pnl: float
    cushion: float


def _bilinear(
    xs: np.ndarray, ys: np.ndarray, z: np.ndarray, x: float, y: float
) -> float:
    """Bilinear interpolation on grid ``z[iy, ix]`` clamped to axis bounds."""
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    xc = float(np.clip(x, x_arr[0], x_arr[-1]))
    yc = float(np.clip(y, y_arr[0], y_arr[-1]))

    ix1 = int(np.searchsorted(x_arr, xc, side="right"))
    ix1 = min(max(ix1, 1), x_arr.size - 1)
    ix0 = ix1 - 1
    tx = (
        0.0
        if x_arr[ix1] == x_arr[ix0]
        else (xc - float(x_arr[ix0])) / float(x_arr[ix1] - x_arr[ix0])
    )

    iy1 = int(np.searchsorted(y_arr, yc, side="right"))
    iy1 = min(max(iy1, 1), y_arr.size - 1)
    iy0 = iy1 - 1
    ty = (
        0.0
        if y_arr[iy1] == y_arr[iy0]
        else (yc - float(y_arr[iy0])) / float(y_arr[iy1] - y_arr[iy0])
    )

    v00 = float(z_arr[iy0, ix0])
    v01 = float(z_arr[iy0, ix1])
    v10 = float(z_arr[iy1, ix0])
    v11 = float(z_arr[iy1, ix1])
    v0 = v00 * (1.0 - tx) + v01 * tx
    v1 = v10 * (1.0 - tx) + v11 * tx
    return v0 * (1.0 - ty) + v1 * ty


def interpolate_stress_point(
    grid: StressGrid, spot_jump: float, vol_shock: float
) -> StressPoint:
    """Evaluate desk P&L components at any ``(spot_jump, vol_shock)`` on the grid."""
    note_pnl = -_bilinear(
        grid.spot_shocks, grid.vol_shocks, grid.note_change, spot_jump, vol_shock
    )
    hedge_pnl = _bilinear(
        grid.spot_shocks, grid.vol_shocks, grid.hedge_change, spot_jump, vol_shock
    )
    net_pnl = _bilinear(
        grid.spot_shocks, grid.vol_shocks, grid.net, spot_jump, vol_shock
    )
    cushion = abs(note_pnl) - abs(net_pnl)
    return StressPoint(
        spot_jump=float(spot_jump),
        vol_shock=float(vol_shock),
        note_pnl=note_pnl,
        hedge_pnl=hedge_pnl,
        net_pnl=net_pnl,
        cushion=cushion,
    )


def stress_3d_title(grid: StressGrid) -> str:
    """Takeaway headline comparing worst loss before vs. after hedging."""
    unhedged = -np.asarray(grid.note_change, dtype=np.float64)
    hedged = np.asarray(grid.net, dtype=np.float64)
    worst_unh = max(float(-np.min(unhedged)), 0.0)
    worst_hed = max(float(-np.min(hedged)), 0.0)
    if worst_unh <= 1e-6 and worst_hed <= 1e-6:
        return "Aucune perte sur toute la grille spot × vol"
    if worst_hed <= 1e-6:
        return "La couverture efface la perte sur toute la grille"
    if worst_unh > 1e-6 and worst_hed < worst_unh:
        reduction = 1.0 - worst_hed / worst_unh
        if reduction >= 0.05:
            return f"La couverture réduit la pire perte de {fr_pct(reduction, 0)}"
        return "Couverture proche de la note seule aux extrêmes"
    if worst_hed > worst_unh + 0.05:
        return (
            f"Aux extrêmes, la pire perte monte à {fr_num(worst_hed, 1)}{NNBSP}% "
            f"(contre {fr_num(worst_unh, 1)}{NNBSP}%)"
        )
    return "Relief 3D du stress combiné, note seule contre couvert"


def _signed_short(val: float, decimals: int = 1) -> str:
    return ("+" if val > 0 else "") + fr_trim(val, decimals)


def _marker_hover(label: str, pt: StressPoint, pnl: float) -> str:
    return (
        f"<b>{label}</b><br>"
        f"Saut{NNBSP}: {_signed_short(pt.spot_jump, 0)}{NNBSP}%<br>"
        f"Δσ{NNBSP}: {_signed_short(pt.vol_shock, 0)} pts<br>"
        f"<b>P&L{NNBSP}: {fr_signed(pnl, 2)}{NNBSP}%</b>"
        "<extra></extra>"
    )


def stress_before_after_3d_figure(
    grid: StressGrid,
    model: str,
    *,
    spot_jump: float = -20.0,
    vol_shock: float = 10.0,
) -> go.Figure:
    """Two synchronized 3D reliefs (unhedged note vs. hedged book) on one scale."""
    unhedged = -np.asarray(grid.note_change, dtype=np.float64)
    hedged = np.asarray(grid.net, dtype=np.float64)
    unhedged_amp = float(np.max(np.abs(unhedged)))
    hedged_amp = float(np.max(np.abs(hedged)))
    bound = float(max(unhedged_amp, hedged_amp)) or 1.0
    flat_hedged = unhedged_amp > 0.0 and hedged_amp < 0.18 * unhedged_amp
    pt = interpolate_stress_point(grid, spot_jump, vol_shock)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        horizontal_spacing=0.04,
        subplot_titles=("Avant · Note seule", "Après · Book couvert"),
    )
    hover = viz.surface_hovertemplate(
        ("Saut", "+.1f", "%"), ("Δσ", "+.1f", "pts"), ("P&L", "+.2f", "%")
    )
    colors = viz.surface_coloraxis(
        "P&L net<br>(% nominal)", signed=True, bound=bound, negative_is_warm=True
    )
    colors_bar = {
        **colors,
        "colorbar": {**colors["colorbar"], "x": 1.02, "len": 0.72},
    }
    mesh_color = "rgba(71, 85, 105, 0.50)" if flat_hedged else "rgba(15, 23, 42, 0.10)"
    mesh_width = 2 if flat_hedged else 1
    x_step = (
        float(grid.spot_shocks[1] - grid.spot_shocks[0])
        if len(grid.spot_shocks) > 1
        else 10.0
    )
    y_step = (
        float(grid.vol_shocks[1] - grid.vol_shocks[0])
        if len(grid.vol_shocks) > 1
        else 5.0
    )
    hedged_contours = {
        "x": {
            "show": True,
            "color": mesh_color,
            "width": mesh_width,
            "start": float(grid.spot_shocks[0]),
            "end": float(grid.spot_shocks[-1]),
            "size": abs(x_step) or 10.0,
        },
        "y": {
            "show": True,
            "color": mesh_color,
            "width": mesh_width,
            "start": float(grid.vol_shocks[0]),
            "end": float(grid.vol_shocks[-1]),
            "size": abs(y_step) or 5.0,
        },
    }

    base_style = viz.surface_style(hover)
    hedged_style = {
        **base_style,
        "contours": {**base_style.get("contours", {}), **hedged_contours},
    }

    fig.add_trace(
        go.Surface(
            x=grid.spot_shocks,
            y=grid.vol_shocks,
            z=unhedged,
            **base_style,
            **{**colors, "showscale": False},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Surface(
            x=grid.spot_shocks,
            y=grid.vol_shocks,
            z=hedged,
            opacity=0.94 if flat_hedged else 1.0,
            **hedged_style,
            **colors_bar,
        ),
        row=1,
        col=2,
    )

    marker_style = {
        "size": 7,
        "color": viz.INK,
        "symbol": "circle",
        "line": {"color": viz.WHITE, "width": 2},
    }
    z_lift = 0.03 * bound
    fig.add_trace(
        go.Scatter3d(
            x=[pt.spot_jump],
            y=[pt.vol_shock],
            z=[pt.note_pnl + z_lift],
            mode="markers",
            marker=marker_style,
            name="Choc actif (note seule)",
            hovertemplate=_marker_hover("Choc actif · Note seule", pt, pt.note_pnl),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[pt.spot_jump],
            y=[pt.vol_shock],
            z=[pt.net_pnl + z_lift],
            mode="markers",
            marker=marker_style,
            name="Choc actif (book couvert)",
            hovertemplate=_marker_hover("Choc actif · Couvert", pt, pt.net_pnl),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    subtitle = (
        f"P&L net instantané sous {model}, même échelle · rouge = perte · "
        f"point noir = choc actif ({_signed_short(pt.spot_jump, 0)}{NNBSP}% / "
        f"{_signed_short(pt.vol_shock, 0)} pts)"
    )
    layout = viz.surface_layout(
        stress_3d_title(grid),
        subtitle,
        (_JUMP_LABEL, _DVOL_LABEL, "P&L (%)"),
        scene_titles=("Saut (%)", "Δσ (pts)", "P&L (%)"),
        height=540,
    )
    scene = layout.pop("scene")
    layout.pop("xaxis", None)
    layout.pop("yaxis", None)
    scene["zaxis"] = {**scene["zaxis"], "range": [-1.05 * bound, 1.05 * bound]}
    scene["camera"] = {**scene["camera"], "eye": dict(_CAMERA_EYE)}
    layout["scene"] = scene
    layout["scene2"] = dict(scene)
    layout["margin"]["t"] = 122
    layout["margin"]["r"] = 86
    fig.update_layout(**layout)
    for ann in fig.layout.annotations or ():
        ann.update(
            font={"color": viz.INK, "size": 13, "family": viz.FONT_FAMILY},
            yshift=2,
        )
    return fig


def stress_contour_3d_figure(
    grid: StressGrid,
    model: str,
    *,
    spot_jump: float = -20.0,
    vol_shock: float = 10.0,
) -> go.Figure:
    """Hedged 3D relief + 2D contour twin with the active scenario pinned."""
    fig = stress_surface_figure(grid, model)
    pt = interpolate_stress_point(grid, spot_jump, vol_shock)
    bound = float(np.max(np.abs(grid.net))) or 1.0
    fig.add_trace(
        go.Scatter3d(
            x=[pt.spot_jump],
            y=[pt.vol_shock],
            z=[pt.net_pnl + 0.03 * bound],
            mode="markers",
            marker={
                "size": 7,
                "color": viz.INK,
                "line": {"color": viz.WHITE, "width": 2},
            },
            name="Choc actif",
            hovertemplate=_marker_hover("Choc actif · Couvert", pt, pt.net_pnl),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[pt.spot_jump],
            y=[pt.vol_shock],
            mode="markers+text",
            marker={
                "symbol": "diamond",
                "size": 10,
                "color": viz.INK,
                "line": {"color": viz.WHITE, "width": 2},
            },
            text=["Actif"],
            textposition="top center",
            textfont={"color": viz.INK, "size": 11},
            name="Choc actif",
            hovertemplate=_marker_hover("Choc actif · Couvert", pt, pt.net_pnl),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    return fig


def stress_3d_example(grid: StressGrid, point: StressPoint) -> str:
    """Read the active stress point (or worst cell when neutral at 0 / 0)."""
    if abs(point.spot_jump) < 1e-9 and abs(point.vol_shock) < 1e-9:
        return stress_example(grid)
    shock = (
        f"spot {_signed_short(point.spot_jump, 0)}{NNBSP}%, "
        f"vol {_signed_short(point.vol_shock, 0)} pts"
    )
    return (
        f"Au choc actif ({shock}){NNBSP}: la note seule affiche "
        f"{fr_signed(point.note_pnl, 2)}{NNBSP}% du nominal, la couverture "
        f"apporte {fr_signed(point.hedge_pnl, 2)}{NNBSP}%, pour un net desk de "
        f"{fr_signed(point.net_pnl, 2)}{NNBSP}%."
    )


def stress_3d_table(grid: StressGrid) -> pd.DataFrame:
    """Long table twin with unhedged note, hedge change, net P&L and SE."""
    vol, jump = np.meshgrid(grid.vol_shocks, grid.spot_shocks, indexing="ij")
    return pd.DataFrame(
        {
            _DVOL_LABEL: vol.ravel(),
            _JUMP_LABEL: jump.ravel(),
            _PNL_NOTE_COL: (-grid.note_change).ravel(),
            _PNL_HEDGE_COL: grid.hedge_change.ravel(),
            _PNL_NET_COL: grid.net.ravel(),
            "Erreur type (pt)": grid.std_error.ravel(),
        }
    )
