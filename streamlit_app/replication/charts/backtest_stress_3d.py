"""
3D Before / After stress reliefs (static t = 0 and time-animated) for Backtester
================================================================================

Pure figure builders (no Streamlit) for Tab 5's opening 3D stress hero:
time-animated synchronized Before / After surfaces + active-shock dissipation
curve (``dynamic_stress_before_after_3d_figure``), animated hedged relief + 2D
contour twin (``dynamic_stress_contour_3d_figure``), and static t = 0 builders
preserved for backward compatibility.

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
from streamlit_app.replication.charts.journeys import (
    PLAYER_BOTTOM_MARGIN,
    legend_right,
    player,
)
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
    fr_years,
)
from streamlit_app.replication.services.backtest import StressGrid
from streamlit_app.replication.services.dynamic_stress import (
    DynamicStressGrid,
    DynamicStressSeries,
    _bilinear_stack,
    interpolate_dynamic_stress,
)

__all__ = [
    "DYNAMIC_STRESS_3D_FORMATS",
    "STRESS_3D_FORMATS",
    "STRESS_VIEWS",
    "STRESS_VIEW_BEFORE_AFTER",
    "STRESS_VIEW_CONTOUR",
    "STRESS_VIEW_ISOLATED",
    "StressPoint",
    "dynamic_stress_before_after_3d_figure", "dynamic_stress_contour_3d_figure",
    "dynamic_stress_example", "dynamic_stress_table", "dynamic_stress_title",
    "interpolate_stress_point",
    "stress_3d_example", "stress_3d_table", "stress_3d_title",
    "stress_before_after_3d_figure", "stress_contour_3d_figure",
]

STRESS_VIEW_BEFORE_AFTER = "Avant / Après 3D"
STRESS_VIEW_CONTOUR = "Couvert + Contours"
STRESS_VIEW_ISOLATED = "Chocs isolés"
STRESS_VIEWS: tuple[str, ...] = (
    STRESS_VIEW_BEFORE_AFTER, STRESS_VIEW_CONTOUR, STRESS_VIEW_ISOLATED,
)

_JUMP_LABEL, _DVOL_LABEL = "Saut du spot (%)", "Choc de vol (pts)"
_PNL_NOTE_COL = "Note seule (% nominal)"
_PNL_HEDGE_COL = "Δ couverture (% nominal)"
_PNL_NET_COL = "P&L net couvert (% nominal)"
_TIME_COL, _TAU_COL, _ALIVE_COL = "Instant t (ans)", "Temps restant τ (ans)", "Options vivantes"
_CAMERA_EYE = {"x": -1.55, "y": -1.75, "z": 1.05}
_FRAME_MS = 480

STRESS_3D_FORMATS: dict[str, str] = {
    _DVOL_LABEL: "fixed:1", _JUMP_LABEL: "fixed:1",
    _PNL_NOTE_COL: "fixed:2", _PNL_HEDGE_COL: "fixed:2", _PNL_NET_COL: "fixed:2",
    "Erreur type (pt)": "fixed:2",
}
DYNAMIC_STRESS_3D_FORMATS: dict[str, str] = {
    _TIME_COL: "fixed:2", _TAU_COL: "fixed:2", _ALIVE_COL: "integer",
    _DVOL_LABEL: "fixed:1", _JUMP_LABEL: "fixed:1",
    _PNL_NOTE_COL: "fixed:2", _PNL_HEDGE_COL: "fixed:2", _PNL_NET_COL: "fixed:2",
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


def interpolate_stress_point(
    grid: StressGrid, spot_jump: float, vol_shock: float
) -> StressPoint:
    """Evaluate desk P&L components at any ``(spot_jump, vol_shock)`` on the grid."""
    xs, ys = grid.spot_shocks, grid.vol_shocks
    note_pnl = -float(_bilinear_stack(xs, ys, grid.note_change[None], spot_jump, vol_shock)[0])
    hedge_pnl = float(_bilinear_stack(xs, ys, grid.hedge_change[None], spot_jump, vol_shock)[0])
    net_pnl = float(_bilinear_stack(xs, ys, grid.net[None], spot_jump, vol_shock)[0])
    return StressPoint(
        float(spot_jump), float(vol_shock), note_pnl, hedge_pnl, net_pnl, abs(note_pnl) - abs(net_pnl)
    )


def _signed_short(val: float, decimals: int = 1) -> str:
    return ("+" if val > 0 else "") + fr_trim(val, decimals)


def _marker_hover_xy(
    label: str, spot_jump: float, vol_shock: float, pnl: float, extra: str = ""
) -> str:
    tail = f"<br>{extra}" if extra else ""
    return (
        f"<b>{label}</b><br>Saut{NNBSP}: {_signed_short(spot_jump, 0)}{NNBSP}%<br>"
        f"Δσ{NNBSP}: {_signed_short(vol_shock, 0)} pts{tail}<br>"
        f"<b>P&L{NNBSP}: {fr_signed(pnl, 2)}{NNBSP}%</b><extra></extra>"
    )


def _surface_styles(
    spot_shocks: np.ndarray, vol_shocks: np.ndarray, *, flat_hedged: bool
) -> tuple[dict, dict]:
    hover = viz.surface_hovertemplate(
        ("Saut", "+.1f", "%"), ("Δσ", "+.1f", "pts"), ("P&L", "+.2f", "%")
    )
    mesh_color = (
        viz.fill_color(viz.INK_SECONDARY, 0.50)
        if flat_hedged
        else viz.fill_color(viz.INK, 0.10)
    )
    mesh_w = 2 if flat_hedged else 1
    dx = (
        abs(float(np.min(np.diff(spot_shocks))))
        if len(spot_shocks) > 1
        else 5.0
    )
    dy = (
        abs(float(np.min(np.diff(vol_shocks))))
        if len(vol_shocks) > 1
        else 2.0
    )
    base = viz.surface_style(hover)
    contours = {
        **base.get("contours", {}),
        "x": {
            "show": True, "color": mesh_color, "width": mesh_w,
            "start": float(spot_shocks[0]), "end": float(spot_shocks[-1]), "size": dx or 10.0,
        },
        "y": {
            "show": True, "color": mesh_color, "width": mesh_w,
            "start": float(vol_shocks[0]), "end": float(vol_shocks[-1]), "size": dy or 5.0,
        },
    }
    return base, {**base, "contours": contours}


def _marker_3d(x: float, y: float, z: float, name: str, hover: str) -> go.Scatter3d:
    return go.Scatter3d(
        x=[x], y=[y], z=[z], mode="markers", name=name, hovertemplate=hover, showlegend=False,
        marker={"size": 7, "color": viz.INK, "symbol": "circle", "line": {"color": viz.WHITE, "width": 2}},
    )


def _diamond_2d(x: float, y: float, hover: str) -> go.Scatter:
    return go.Scatter(
        x=[x], y=[y], mode="markers+text", text=["Actif"], textposition="top center",
        textfont={"color": viz.INK, "size": 11}, name="Choc actif", hovertemplate=hover,
        showlegend=False,
        marker={"symbol": "diamond", "size": 10, "color": viz.INK, "line": {"color": viz.WHITE, "width": 2}},
    )


def _lock_scene(
    scene: dict, x_rng: list[float], y_rng: list[float], z_rng: list[float],
    *, revision: str | None = None, custom_eye: bool = True,
) -> dict:
    out = dict(scene)
    out["xaxis"] = {**out["xaxis"], "range": x_rng, "autorange": False}
    out["yaxis"] = {**out["yaxis"], "range": y_rng, "autorange": False}
    out["zaxis"] = {**out["zaxis"], "range": z_rng, "autorange": False}
    if custom_eye:
        out["camera"] = {**out["camera"], "eye": dict(_CAMERA_EYE)}
    if revision is not None:
        out["uirevision"] = revision
    return out


# --- Static t = 0 figures (preserved for backward compatibility) ---------------------


def stress_3d_title(grid: StressGrid) -> str:
    """Takeaway headline comparing worst loss before vs. after hedging."""
    worst_unh = max(float(-np.min(-np.asarray(grid.note_change, dtype=np.float64))), 0.0)
    worst_hed = max(float(-np.min(np.asarray(grid.net, dtype=np.float64))), 0.0)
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


def stress_before_after_3d_figure(
    grid: StressGrid, model: str, *, spot_jump: float = -20.0, vol_shock: float = 10.0,
) -> go.Figure:
    """Two synchronized 3D reliefs (unhedged note vs. hedged book) on one scale."""
    unhedged = -np.asarray(grid.note_change, dtype=np.float64)
    hedged = np.asarray(grid.net, dtype=np.float64)
    unh_amp, hed_amp = float(np.max(np.abs(unhedged))), float(np.max(np.abs(hedged)))
    bound = float(max(unh_amp, hed_amp)) or 1.0
    flat = unh_amp > 0.0 and hed_amp < 0.18 * unh_amp
    pt = interpolate_stress_point(grid, spot_jump, vol_shock)

    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
        horizontal_spacing=0.04, subplot_titles=("Avant · Note seule", "Après · Book couvert"),
    )
    colors = viz.surface_coloraxis("P&L net<br>(% nominal)", signed=True, bound=bound, negative_is_warm=True)
    colors_bar = {**colors, "colorbar": {**colors["colorbar"], "x": 1.02, "len": 0.72}}
    base_s, hedged_s = _surface_styles(grid.spot_shocks, grid.vol_shocks, flat_hedged=flat)

    fig.add_trace(go.Surface(x=grid.spot_shocks, y=grid.vol_shocks, z=unhedged, **base_s, **{**colors, "showscale": False}), row=1, col=1)
    fig.add_trace(go.Surface(x=grid.spot_shocks, y=grid.vol_shocks, z=hedged, opacity=0.94 if flat else 1.0, **hedged_s, **colors_bar), row=1, col=2)
    z_lift = 0.03 * bound
    fig.add_trace(_marker_3d(pt.spot_jump, pt.vol_shock, pt.note_pnl + z_lift, "Choc actif (note seule)", _marker_hover_xy("Choc actif · Note seule", pt.spot_jump, pt.vol_shock, pt.note_pnl)), row=1, col=1)
    fig.add_trace(_marker_3d(pt.spot_jump, pt.vol_shock, pt.net_pnl + z_lift, "Choc actif (book couvert)", _marker_hover_xy("Choc actif · Couvert", pt.spot_jump, pt.vol_shock, pt.net_pnl)), row=1, col=2)

    subtitle = (
        f"P&L net instantané sous {model}, même échelle · rouge = perte · "
        f"point noir = choc actif ({_signed_short(pt.spot_jump, 0)}{NNBSP}% / "
        f"{_signed_short(pt.vol_shock, 0)} pts)"
    )
    layout = viz.surface_layout(
        stress_3d_title(grid), subtitle, (_JUMP_LABEL, _DVOL_LABEL, "P&L (%)"),
        scene_titles=("Saut (%)", "Δσ (pts)", "P&L (%)"), height=540,
    )
    scene = layout.pop("scene")
    layout.pop("xaxis", None)
    layout.pop("yaxis", None)
    scene["zaxis"] = {**scene["zaxis"], "range": [-1.05 * bound, 1.05 * bound]}
    scene["camera"] = {**scene["camera"], "eye": dict(_CAMERA_EYE)}
    layout["scene"], layout["scene2"] = scene, dict(scene)
    layout["margin"].update(t=122, r=86)
    fig.update_layout(**layout)
    for ann in fig.layout.annotations or ():
        ann.update(font={"color": viz.INK, "size": 13, "family": viz.FONT_FAMILY}, yshift=2)
    return fig


def stress_contour_3d_figure(
    grid: StressGrid, model: str, *, spot_jump: float = -20.0, vol_shock: float = 10.0,
) -> go.Figure:
    """Hedged 3D relief + 2D contour twin with the active scenario pinned."""
    fig = stress_surface_figure(grid, model)
    pt = interpolate_stress_point(grid, spot_jump, vol_shock)
    bound = float(np.max(np.abs(grid.net))) or 1.0
    hover = _marker_hover_xy("Choc actif · Couvert", pt.spot_jump, pt.vol_shock, pt.net_pnl)
    fig.add_trace(_marker_3d(pt.spot_jump, pt.vol_shock, pt.net_pnl + 0.03 * bound, "Choc actif", hover), row=1, col=1)
    fig.add_trace(_diamond_2d(pt.spot_jump, pt.vol_shock, hover), row=1, col=2)
    return fig


def stress_3d_example(grid: StressGrid, point: StressPoint) -> str:
    """Read the active stress point (or worst cell when neutral at 0 / 0)."""
    if abs(point.spot_jump) < 1e-9 and abs(point.vol_shock) < 1e-9:
        return stress_example(grid)
    shock = f"spot {_signed_short(point.spot_jump, 0)}{NNBSP}%, vol {_signed_short(point.vol_shock, 0)} pts"
    return (
        f"Au choc actif ({shock}){NNBSP}: la note seule affiche "
        f"{fr_signed(point.note_pnl, 2)}{NNBSP}% du nominal, la couverture "
        f"apporte {fr_signed(point.hedge_pnl, 2)}{NNBSP}%, pour un net desk de "
        f"{fr_signed(point.net_pnl, 2)}{NNBSP}%."
    )


def stress_3d_table(grid: StressGrid) -> pd.DataFrame:
    """Long table twin with unhedged note, hedge change, net P&L and SE."""
    vol, jump = np.meshgrid(grid.vol_shocks, grid.spot_shocks, indexing="ij")
    return pd.DataFrame({
        _DVOL_LABEL: vol.ravel(), _JUMP_LABEL: jump.ravel(),
        _PNL_NOTE_COL: (-grid.note_change).ravel(), _PNL_HEDGE_COL: grid.hedge_change.ravel(),
        _PNL_NET_COL: grid.net.ravel(), "Erreur type (pt)": grid.std_error.ravel(),
    })


# --- Dynamic (time-animated) 3D figures ----------------------------------------------


def dynamic_stress_title(grid: DynamicStressGrid) -> str:
    """Takeaway headline summarizing how hedge resistance evolves over time."""
    worst_0 = max(float(-np.min(grid.net[0])), 0.0)
    worst_all = max(float(-np.min(grid.net)), 0.0)
    if worst_all <= 1e-6:
        return "Le book couvert résiste sur toute la durée de vie"
    if grid.expiry_times.size > 0 and worst_all > worst_0 + 0.5:
        return "Le bouclier initial se dissipe à l’expiration des vanilles"
    if worst_all > worst_0 + 0.5:
        return "La vulnérabilité au stress s’accentue à l’approche de T"
    return "Résistance au stress combiné au fil du temps"


def _dyn_subtitle(
    grid: DynamicStressGrid, series: DynamicStressSeries, ti: int, model: str
) -> str:
    t_s = fr_years(round(float(grid.times[ti]), 2))
    tau_s = fr_years(round(float(grid.taus[ti]), 2))
    alive, tot = int(grid.alive_counts[ti]), int(grid.total_options)
    opt_word = "option vivante" if alive <= 1 else "options vivantes"
    opt_txt = f"{alive}/{tot} {opt_word}" if tot > 0 else "0 option"
    pnl_txt = (
        f"choc actif{NNBSP}: {fr_signed(float(series.note_pnl[ti]), 1)}{NNBSP}% → "
        f"{fr_signed(float(series.net_pnl[ti]), 1)}{NNBSP}%"
    )
    ki_tag = " · KI touchée" if grid.ki_hit0 else ""
    return f"t = {t_s} (τ = {tau_s}) · {opt_txt} · {pnl_txt} ({model}{ki_tag})"


def _dyn_prep(
    grid: DynamicStressGrid, model: str, spot_jump: float, vol_shock: float
) -> tuple[DynamicStressSeries, float, float, list[str], list[str]]:
    series = interpolate_dynamic_stress(grid, spot_jump, vol_shock)
    pt_x = float(np.clip(spot_jump, grid.spot_shocks[0], grid.spot_shocks[-1]))
    pt_y = float(np.clip(vol_shock, grid.vol_shocks[0], grid.vol_shocks[-1]))
    subtitles = [_dyn_subtitle(grid, series, ti, model) for ti in range(grid.times.size)]
    t_tags = [f"t = {fr_years(round(float(t), 2))}" for t in grid.times]
    return series, pt_x, pt_y, subtitles, t_tags


def _step_label(grid: DynamicStressGrid, ti: int) -> str:
    t_s = fr_years(round(float(grid.times[ti]), 2))
    if grid.total_options > 0:
        return f"{t_s} ({int(grid.alive_counts[ti])}/{int(grid.total_options)} opt.)"
    return t_s


def _add_expiry_markers(fig: go.Figure, grid: DynamicStressGrid) -> None:
    """Draw vertical dashed markers at distinct vanilla expiries on the 2D panel."""
    if grid.expiry_times.size == 0:
        return
    if grid.expiry_counts is not None and grid.expiry_counts.size == grid.expiry_times.size:
        counts = [int(c) for c in grid.expiry_counts]
    else:
        counts = []
        for t_exp in grid.expiry_times:
            bef = np.flatnonzero(grid.times < float(t_exp) - 1e-9)
            aft = np.flatnonzero(grid.times >= float(t_exp) - 1e-9)
            drop = int(grid.alive_counts[bef[-1]] - grid.alive_counts[aft[0]]) if bef.size and aft.size else 0
            counts.append(max(drop, 0))
    t_span = max(float(grid.times[-1]), 1e-6)
    last_x = [-1e9, -1e9]
    for t_raw, cnt in zip(grid.expiry_times, counts, strict=True):
        t_exp = float(t_raw)
        fig.add_shape(
            type="line", x0=t_exp, x1=t_exp, y0=0.0, y1=1.0, xref="x", yref="y domain",
            line={"color": viz.INK_MUTED, "width": 1.2, "dash": "dash"}, layer="below",
        )
        tier = 0 if (t_exp - last_x[0]) > 0.14 * t_span else 1
        last_x[tier] = t_exp
        fig.add_annotation(
            x=t_exp, y=1.0, xref="x", yref="y domain",
            text=f"exp. {cnt} opt." if cnt > 0 else "exp.",
            showarrow=False, xanchor="left", yanchor="top", xshift=3, yshift=-2 - 14 * tier,
            font={"color": viz.INK_SECONDARY, "size": 10}, bgcolor=viz.SURFACE,
        )


def _attach_player(fig: go.Figure, grid: DynamicStressGrid) -> None:
    player(
        fig, grid.times, redraw=True, active=0,
        step_labels=[_step_label(grid, ti) for ti in range(grid.times.size)],
        prefix=f"Instant t{NNBSP}: ", suffix="", frame_ms=_FRAME_MS,
    )


def dynamic_stress_before_after_3d_figure(
    grid: DynamicStressGrid, model: str, *, spot_jump: float = -20.0, vol_shock: float = 10.0,
) -> go.Figure:
    """Animated 2-row 3D Before / After stress relief + time-dissipation curve."""
    if grid.times.size == 0:
        raise ValueError("dynamic_stress_before_after_3d_figure needs at least one frame.")
    unhedged = -np.asarray(grid.note_change, dtype=np.float64)
    hedged = np.asarray(grid.net, dtype=np.float64)
    unh_amp, hed_amp = float(np.max(np.abs(unhedged))), float(np.max(np.abs(hedged)))
    bound = float(max(unh_amp, hed_amp)) or 1.0
    flat = unh_amp > 0.0 and float(np.max(np.abs(hedged[0]))) < 0.18 * unh_amp
    series, pt_x, pt_y, subtitles, t_tags = _dyn_prep(grid, model, spot_jump, vol_shock)
    z_lift = 0.03 * bound

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}], [{"type": "xy", "colspan": 2}, None]],
        row_heights=[0.66, 0.34], vertical_spacing=0.10, horizontal_spacing=0.04,
        subplot_titles=("Avant · Note seule", "Après · Book couvert", "Dissipation du bouclier au choc actif"),
    )
    colors = viz.surface_coloraxis("P&L net<br>(% nominal)", signed=True, bound=bound, negative_is_warm=True)
    colors_bar = {**colors, "colorbar": {**colors["colorbar"], "x": 1.02, "y": 0.72, "yanchor": "middle", "len": 0.50}}
    base_s, hedged_s = _surface_styles(grid.spot_shocks, grid.vol_shocks, flat_hedged=flat)

    # Traces 0..3: Avant surface, Après surface, and both active-shock 3D markers
    fig.add_trace(go.Surface(x=grid.spot_shocks, y=grid.vol_shocks, z=unhedged[0], **base_s, **{**colors, "showscale": False}), row=1, col=1)
    fig.add_trace(go.Surface(x=grid.spot_shocks, y=grid.vol_shocks, z=hedged[0], opacity=0.94 if flat else 1.0, **hedged_s, **colors_bar), row=1, col=2)
    fig.add_trace(_marker_3d(pt_x, pt_y, float(series.note_pnl[0]) + z_lift, "Choc actif (note seule)", _marker_hover_xy("Choc actif · Note seule", pt_x, pt_y, float(series.note_pnl[0]), t_tags[0])), row=1, col=1)
    fig.add_trace(_marker_3d(pt_x, pt_y, float(series.net_pnl[0]) + z_lift, "Choc actif (book couvert)", _marker_hover_xy("Choc actif · Couvert", pt_x, pt_y, float(series.net_pnl[0]), t_tags[0])), row=1, col=2)

    # Traces 4..6: 2D time-dissipation curves + active-frame teal marker
    alive_col = [int(a) for a in grid.alive_counts]
    h_note = f"<b>Note seule</b><br>t = %{{x:.2f}} an<br><b>P&L{NNBSP}: %{{y:+.2f}}{NNBSP}%</b><extra></extra>"
    h_hed = f"<b>Book couvert</b><br>t = %{{x:.2f}} an · %{{customdata}}/{int(grid.total_options)} opt.<br><b>P&L{NNBSP}: %{{y:+.2f}}{NNBSP}%</b><extra></extra>"
    fig.add_trace(go.Scatter(x=grid.times, y=series.note_pnl, mode="lines+markers", name="Note seule", line=viz.line_style(viz.color_for("non couvert"), dash="dash"), marker=viz.marker_style(viz.color_for("non couvert"), size=6), hovertemplate=h_note), row=2, col=1)
    fig.add_trace(go.Scatter(x=grid.times, y=series.net_pnl, mode="lines+markers", name="Book couvert", line=viz.line_style(viz.color_for("couvert")), marker=viz.marker_style(viz.color_for("couvert"), size=6), customdata=alive_col, hovertemplate=h_hed), row=2, col=1)
    fig.add_trace(go.Scatter(x=[float(grid.times[0])], y=[float(series.net_pnl[0])], mode="markers+text", name="Instant actif", marker=viz.marker_style(viz.color_for("Position ajoutée"), size=12), text=[f"{fr_signed(float(series.net_pnl[0]), 1)}{NNBSP}%"], textposition="top center", textfont={"color": viz.INK, "size": 11, "family": viz.MONO_FAMILY}, cliponaxis=False, customdata=[alive_col[0]], hovertemplate=h_hed), row=2, col=1)

    fig.add_shape(type="line", x0=0.0, x1=1.0, y0=0.0, y1=0.0, xref="x domain", yref="y", line={"color": viz.BASELINE, "width": 1}, layer="below")
    _add_expiry_markers(fig, grid)

    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[
                go.Surface(z=unhedged[ti], cmin=-bound, cmax=bound),
                go.Surface(z=hedged[ti], cmin=-bound, cmax=bound),
                go.Scatter3d(x=[pt_x], y=[pt_y], z=[float(series.note_pnl[ti]) + z_lift], hovertemplate=_marker_hover_xy("Choc actif · Note seule", pt_x, pt_y, float(series.note_pnl[ti]), t_tags[ti])),
                go.Scatter3d(x=[pt_x], y=[pt_y], z=[float(series.net_pnl[ti]) + z_lift], hovertemplate=_marker_hover_xy("Choc actif · Couvert", pt_x, pt_y, float(series.net_pnl[ti]), t_tags[ti])),
                go.Scatter(x=[float(grid.times[ti])], y=[float(series.net_pnl[ti])], text=[f"{fr_signed(float(series.net_pnl[ti]), 1)}{NNBSP}%"], customdata=[alive_col[ti]]),
            ],
            traces=[0, 1, 2, 3, 6],
            layout={"title": {"subtitle": {"text": subtitles[ti]}}},
        )
        for ti in range(grid.times.size)
    ]

    layout = viz.surface_layout(
        dynamic_stress_title(grid), subtitles[0], (_JUMP_LABEL, _DVOL_LABEL, "P&L (%)"),
        scene_titles=("Saut (%)", "Δσ (pts)", "P&L (%)"), height=740,
    )
    scene = layout.pop("scene")
    layout.pop("xaxis", None)
    layout.pop("yaxis", None)
    rev = f"dyn_stress_ba|{model}|{int(grid.ki_hit0)}"
    x_rng = [float(grid.spot_shocks[0]), float(grid.spot_shocks[-1])]
    y_rng = [float(grid.vol_shocks[0]), float(grid.vol_shocks[-1])]
    locked = _lock_scene(scene, x_rng, y_rng, [-1.05 * bound, 1.05 * bound], revision=rev)
    layout["uirevision"], layout["scene"], layout["scene2"] = rev, locked, dict(locked)
    layout["margin"].update(l=64, t=112, b=PLAYER_BOTTOM_MARGIN)
    legend_right(layout, title="<b>Courbes</b>", right_margin=210)
    layout["legend"].update(y=0.30, yanchor="top")
    fig.update_layout(**layout)

    t_end = float(grid.times[-1]) if grid.times.size else 1.0
    t_pad = max(0.03 * t_end, 0.02)
    y_lo = float(min(np.min(series.note_pnl), np.min(series.net_pnl), 0.0))
    y_hi = float(max(np.max(series.note_pnl), np.max(series.net_pnl), 0.0))
    y_span = max(y_hi - y_lo, 2.0)
    tick_font = {"family": viz.MONO_FAMILY, "color": viz.INK_MUTED, "size": 11}
    fig.update_xaxes(
        title={"text": "Temps écoulé t (années)", "font": {"color": viz.INK_SECONDARY, "size": 12}},
        tickfont=tick_font, range=[-t_pad, t_end + t_pad], autorange=False,
        showgrid=False, zeroline=False, showline=True, linecolor=viz.BASELINE, row=2, col=1,
    )
    fig.update_yaxes(
        title={"text": "P&L choc actif (%)", "font": {"color": viz.INK_SECONDARY, "size": 12}},
        tickfont=tick_font, range=[y_lo - 0.16 * y_span, y_hi + 0.24 * y_span], autorange=False,
        showgrid=True, gridcolor=viz.GRID, zeroline=False, showline=True, linecolor=viz.BASELINE, row=2, col=1,
    )
    for ann in fig.layout.annotations or ():
        if ann.text in ("Avant · Note seule", "Après · Book couvert", "Dissipation du bouclier au choc actif"):
            ann.update(font={"color": viz.INK, "size": 13, "family": viz.FONT_FAMILY}, yshift=2)
    _attach_player(fig, grid)
    return fig


def dynamic_stress_contour_3d_figure(
    grid: DynamicStressGrid, model: str, *, spot_jump: float = -20.0, vol_shock: float = 10.0,
) -> go.Figure:
    """Animated 3D hedged relief + 2D contour twin with active-shock marker."""
    if grid.times.size == 0:
        raise ValueError("dynamic_stress_contour_3d_figure needs at least one frame.")
    hedged = np.asarray(grid.net, dtype=np.float64)
    bound = float(np.max(np.abs(hedged))) or 1.0
    series, pt_x, pt_y, subtitles, t_tags = _dyn_prep(grid, model, spot_jump, vol_shock)
    z_lift = 0.03 * bound

    hover = viz.surface_hovertemplate(("Saut", "+.1f", "%"), ("Δσ", "+.1f", "pts"), ("P&L", "+.2f", "%"))
    colors = viz.surface_coloraxis("P&L net<br>(% nominal)", signed=True, bound=bound, negative_is_warm=True)
    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=list(viz.SURFACE_COLUMN_WIDTHS), horizontal_spacing=viz.SURFACE_HORIZONTAL_SPACING,
    )
    h0 = _marker_hover_xy("Choc actif · Couvert", pt_x, pt_y, float(series.net_pnl[0]), t_tags[0])
    fig.add_trace(go.Surface(x=grid.spot_shocks, y=grid.vol_shocks, z=hedged[0], **viz.surface_style(hover), **colors), row=1, col=1)
    fig.add_trace(go.Contour(x=grid.spot_shocks, y=grid.vol_shocks, z=hedged[0], **viz.contour_twin_style(hover, signed=True), **viz.contour_colors(colors)), row=1, col=2)
    fig.add_trace(_marker_3d(pt_x, pt_y, float(series.net_pnl[0]) + z_lift, "Choc actif", h0), row=1, col=1)
    fig.add_trace(_diamond_2d(pt_x, pt_y, h0), row=1, col=2)

    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[
                go.Surface(z=hedged[ti], cmin=-bound, cmax=bound),
                go.Contour(z=hedged[ti], zmin=-bound, zmax=bound),
                go.Scatter3d(x=[pt_x], y=[pt_y], z=[float(series.net_pnl[ti]) + z_lift], hovertemplate=_marker_hover_xy("Choc actif · Couvert", pt_x, pt_y, float(series.net_pnl[ti]), t_tags[ti])),
                go.Scatter(x=[pt_x], y=[pt_y], hovertemplate=_marker_hover_xy("Choc actif · Couvert", pt_x, pt_y, float(series.net_pnl[ti]), t_tags[ti])),
            ],
            traces=[0, 1, 2, 3],
            layout={"title": {"subtitle": {"text": subtitles[ti]}}},
        )
        for ti in range(grid.times.size)
    ]

    layout = viz.surface_layout(
        dynamic_stress_title(grid), subtitles[0], (_JUMP_LABEL, _DVOL_LABEL, "P&L (%)"),
        scene_titles=("Saut (%)", "Δσ (pts)", "P&L (%)"), height=650,
    )
    rev = f"dyn_stress_cnt|{model}|{int(grid.ki_hit0)}"
    x_rng = [float(grid.spot_shocks[0]), float(grid.spot_shocks[-1])]
    y_rng = [float(grid.vol_shocks[0]), float(grid.vol_shocks[-1])]
    layout["uirevision"] = rev
    layout["margin"].update(b=PLAYER_BOTTOM_MARGIN, t=96)
    layout["xaxis"] = {**layout["xaxis"], "range": x_rng, "autorange": False}
    layout["yaxis"] = {**layout["yaxis"], "range": y_rng, "autorange": False}
    layout["scene"] = _lock_scene(layout["scene"], x_rng, y_rng, [-1.05 * bound, 1.05 * bound], revision=rev, custom_eye=False)
    fig.update_layout(**layout)
    _attach_player(fig, grid)
    return fig


def dynamic_stress_example(
    grid: DynamicStressGrid, spot_jump: float, vol_shock: float
) -> str:
    """Compare active-shock desk P&L at t = 0 against the worst later frame."""
    series = interpolate_dynamic_stress(grid, spot_jump, vol_shock)
    tot = int(grid.total_options)
    if abs(spot_jump) < 1e-9 and abs(vol_shock) < 1e-9:
        w0 = float(np.min(grid.net[0]))
        if grid.times.size > 1:
            later_min = np.min(grid.net[1:], axis=(1, 2))
            ti_w = 1 + int(np.argmin(later_min))
            aw = int(grid.alive_counts[ti_w])
            opt_w = "option vivante" if aw <= 1 else "options vivantes"
            return (
                f"Sans choc actif, la pire cellule passe de {fr_signed(w0, 2)}{NNBSP}% "
                f"à t = 0 à {fr_signed(float(later_min[ti_w - 1]), 2)}{NNBSP}% à "
                f"t = {fr_years(round(float(grid.times[ti_w]), 2))} ({aw}/{tot} {opt_w})."
            )
        return f"Sans choc actif, la pire cellule atteint {fr_signed(w0, 2)}{NNBSP}% à t = 0."

    shock = f"spot {_signed_short(spot_jump, 0)}{NNBSP}%, vol {_signed_short(vol_shock, 0)} pts"
    p0, n0 = float(series.net_pnl[0]), float(series.note_pnl[0])
    if grid.times.size == 1:
        return (
            f"Au choc actif ({shock}){NNBSP}: la note seule affiche "
            f"{fr_signed(n0, 2)}{NNBSP}% à t = 0, pour un net desk couvert de "
            f"{fr_signed(p0, 2)}{NNBSP}%."
        )
    ti_w = 1 + int(np.argmin(series.net_pnl[1:]))
    aw = int(grid.alive_counts[ti_w])
    opt_w = "option vivante" if aw <= 1 else "options vivantes"
    return (
        f"Au choc actif ({shock}){NNBSP}: le net desk couvert passe de "
        f"{fr_signed(p0, 2)}{NNBSP}% à t = 0 (note seule {fr_signed(n0, 2)}{NNBSP}%) "
        f"à {fr_signed(float(series.net_pnl[ti_w]), 2)}{NNBSP}% à "
        f"t = {fr_years(round(float(grid.times[ti_w]), 2))} ({aw}/{tot} {opt_w})."
    )


def dynamic_stress_table(grid: DynamicStressGrid) -> pd.DataFrame:
    """Long table across every (time, vol_shock, spot_jump) cell."""
    shape = grid.net.shape
    return pd.DataFrame({
        _TIME_COL: np.broadcast_to(grid.times[:, None, None], shape).ravel(),
        _TAU_COL: np.broadcast_to(grid.taus[:, None, None], shape).ravel(),
        _ALIVE_COL: np.broadcast_to(grid.alive_counts[:, None, None], shape).ravel().astype(int),
        _DVOL_LABEL: np.broadcast_to(grid.vol_shocks[None, :, None], shape).ravel(),
        _JUMP_LABEL: np.broadcast_to(grid.spot_shocks[None, None, :], shape).ravel(),
        _PNL_NOTE_COL: (-grid.note_change).ravel(), _PNL_HEDGE_COL: grid.hedge_change.ravel(),
        _PNL_NET_COL: grid.net.ravel(),
    })
