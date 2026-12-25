"""
Figures of the three pedagogical surfaces (Task 15b)
====================================================

Each builder returns one figure: the ``go.Surface`` in a 3D scene on top and
its 2D twin, a ``go.Contour`` of the same grid, below, both on one colour scale
(``viz.surface_layout``). The table-view twin is a long frame of the grid.

- ``note_surface_figure``: V(S, τ) of the note (Structurer), the knock-in
  barrier drawn on the surface and on the twin,
- ``vol_surface_figure``: implied volatility of the synthetic market (Mesurer),
- ``stress_surface_figure``: net P&L of the hedged book under spot × vol
  shocks (Backtester), diverging scale centred on 0, a loss in the warm pole.

Each ``*_example`` builder reads ONE point of its surface in a sentence with
its numbers, shown under the figure.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.services.backtest import StressGrid
from streamlit_app.replication.services.surfaces import (
    DesignSurface,
    NoteSurface,
    VolSurface,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "NOTE_SURFACE_FORMATS",
    "STRESS_SURFACE_FORMATS",
    "STRESS_TITLES",
    "VOL_SURFACE_FORMATS",
    "design_surface_example",
    "design_surface_figure",
    "design_surface_formats",
    "design_surface_table",
    "note_surface_example",
    "note_surface_figure",
    "note_surface_table",
    "stress_example",
    "stress_reading",
    "stress_regime",
    "stress_surface_figure",
    "stress_surface_table",
    "stress_title",
    "vol_surface_example",
    "vol_surface_figure",
    "vol_surface_table",
]

_SPOT = "Spot (% de S₀)"
_TAU = "Temps restant τ (années)"
_VALUE = "Valeur (% du nominal)"
_STRIKE = "Strike (% du spot)"
_MATURITY = "Échéance (années)"
_IV = "Vol implicite (%)"
_JUMP = "Saut du spot (%)"
_DVOL = "Choc de vol (pts)"
_PNL = "P&L net (% du nominal)"
# The scene's y and z titles stay short (« τ (années) », « V (%) »): seen from
# the default camera both sit on the left, where a long one overlaps or is cut
# in a 1024 px column. The twin and the colour bar carry the full titles.
# Stress: the edges « break » when they lose this many times the worst loss
# around the origin (the 3 × 3 centre of the grid).
_EDGE_RATIO = 2.0

NOTE_SURFACE_FORMATS: dict[str, str] = {
    _SPOT: "integer",
    _TAU: "fixed:2",
    _VALUE: "fixed:2",
    "Erreur type (pt)": "significant:2",
}
VOL_SURFACE_FORMATS: dict[str, str] = {
    _STRIKE: "integer",
    _MATURITY: "fixed:2",
    _IV: "fixed:2",
}
STRESS_SURFACE_FORMATS: dict[str, str] = {
    _JUMP: "fixed:1",
    _DVOL: "fixed:1",
    "Δ note": "fixed:3",
    "Δ couverture": "fixed:3",
    _PNL: "fixed:3",
    "Erreur type (pt)": "significant:2",
}


def _figure(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    layout: dict,
    hover: str,
    colors: dict,
) -> go.Figure:
    """Large surface on the left, contour twin on the right, one colour scale."""
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=list(viz.SURFACE_COLUMN_WIDTHS),
        horizontal_spacing=viz.SURFACE_HORIZONTAL_SPACING,
    )
    fig.add_trace(
        go.Surface(x=x, y=y, z=z, **viz.surface_style(hover), **colors), row=1, col=1
    )
    fig.add_trace(
        go.Contour(
            x=x,
            y=y,
            z=z,
            **viz.contour_twin_style(hover, signed=("cmid" in colors)),
            **viz.contour_colors(colors),
        ),
        row=1,
        col=2,
    )
    fig.update_layout(layout)
    return fig


# --- V(S, τ) ---------------------------------------------------------------------------


def _note_title(ts: TermSheet) -> str:
    if ts.kind == "capital_protected":
        return "Le plancher tient, la hausse paie à maturité"
    return "La falaise KI se raidit quand τ tend vers 0"


def note_surface_figure(surf: NoteSurface, ts: TermSheet) -> go.Figure:
    """V(S, τ), the barrier marked on the surface and on the twin."""
    x = 100.0 * surf.spots
    hover = viz.surface_hovertemplate(
        ("S", ".0f", "%"), ("τ", ".2f", "ans"), ("V", ".1f", "%")
    )
    layout = viz.surface_layout(
        _note_title(ts),
        "Valeur en\u202f% du nominal, selon le spot et τ",
        (_SPOT, _TAU, "V (%)"),
        scene_titles=("Spot (% de S₀)", "τ (années)", "V (%)"),
    )
    fig = _figure(
        x,
        surf.taus,
        surf.value,
        layout,
        hover,
        viz.surface_coloraxis("V (% du nominal)"),
    )
    level = 100.0 * ts.ki_barrier
    # The marker only where the barrier lies on the spot axis (np.interp clamps).
    if ts.kind != "capital_protected" and x[0] <= level <= x[-1]:
        on_surface = np.array([np.interp(level, x, row) for row in surf.value])
        z_span = float(np.nanmax(surf.value) - np.nanmin(surf.value)) or 10.0
        label = f"Barrière KI {fr_num(level, 0)}{NNBSP}%"
        fig.add_trace(
            go.Scatter3d(
                x=np.full(surf.taus.size, level),
                y=surf.taus,
                z=on_surface + 0.015 * z_span,
                mode="lines",
                line={"color": viz.INK, "width": 5},
                name=label,
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.update_layout(
            scene_annotations=[
                {
                    "x": float(level),
                    "y": float(surf.taus[0]),
                    "z": float(on_surface[0] + 0.06 * z_span),
                    "text": f"<b>{label}</b>",
                    "showarrow": False,
                    "font": {"color": viz.INK, "size": 11},
                    "bgcolor": "rgba(255,255,255,0.88)",
                    "borderpad": 3,
                }
            ]
        )
        # The twin is the only xy subplot (axes x, y). add_vline(row=...) would
        # inspect the scene traces, which have no xaxis.
        fig.add_shape(
            type="line",
            x0=level,
            x1=level,
            y0=0.0,
            y1=1.0,
            xref="x",
            yref="y domain",
            line={"color": viz.INK, "width": 1.5},
        )
        fig.add_annotation(
            x=level,
            y=1.0,
            xref="x",
            yref="y domain",
            text=label,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            xshift=4,
            font={"color": viz.INK, "size": 11},
            bgcolor=viz.SURFACE,
        )
    return fig


def _pct(value: float, decimals: int = 0) -> str:
    return f"{fr_num(value, decimals)}{NNBSP}%"


def note_surface_example(surf: NoteSurface, ts: TermSheet) -> str:
    """V(S, τ) read at the shortest τ, on both sides of the KI barrier.

    Without a barrier on the spot axis (capital-protected note, or a barrier
    outside the grid) the point is the lowest spot at the shortest τ.
    """
    x = 100.0 * np.asarray(surf.spots, dtype=np.float64)
    row = np.asarray(surf.value, dtype=np.float64)[0]
    tau_val = float(surf.taus[0])
    tau = f"τ = {fr_num(tau_val, 3 if tau_val < 0.01 else 2)} an"
    level = 100.0 * ts.ki_barrier
    below = np.flatnonzero(x < level - 1e-9)
    above = np.flatnonzero(x > level + 1e-9)
    if ts.kind != "capital_protected" and below.size and above.size:
        jb, ja = int(below[-1]), int(above[0])
        return (
            f"S = {_pct(x[jb])}, {tau}, juste sous la barrière KI de "
            f"{_pct(level)}{NNBSP}: la note vaut {_pct(row[jb], 1)} du nominal, "
            f"contre {_pct(row[ja], 1)} à S = {_pct(x[ja])}, juste au-dessus. "
            "C’est la falaise."
        )
    text = f"S = {_pct(x[0])}, {tau}{NNBSP}: la note vaut {_pct(row[0], 1)} du nominal"
    if ts.kind == "capital_protected":
        text += (
            f", le plancher de la protection à {_pct(100 * ts.protection_level)}, "
            f"même après une baisse de {_pct(100.0 - x[0])} du spot"
        )
    return text + "."


def note_surface_table(surf: NoteSurface) -> pd.DataFrame:
    """Long frame of the grid: one row per (τ, S)."""
    tau, spot = np.meshgrid(surf.taus, 100.0 * surf.spots, indexing="ij")
    return pd.DataFrame(
        {
            _TAU: tau.ravel(),
            _SPOT: np.round(spot.ravel()).astype(int),
            _VALUE: surf.value.ravel(),
            "Erreur type (pt)": surf.std_error.ravel(),
        }
    )


# --- implied vol ---------------------------------------------------------------------


def vol_surface_figure(vs: VolSurface, model: str) -> go.Figure:
    """Implied vol of the market quotes, strike × maturity."""
    del model  # the surface is the market's, whatever the model (caption)
    hover = viz.surface_hovertemplate(
        ("K", ".0f", "%"), ("T", ".2f", "ans"), ("σ", ".1f", "%")
    )
    layout = viz.surface_layout(
        "Skew marqué, qui s’aplatit avec l’échéance",
        "Vol implicite du marché synthétique, strike × échéance",
        (_STRIKE, _MATURITY, "σ (%)"),
        scene_titles=("Strike (% du spot)", "T (années)", "σ (%)"),
    )
    return _figure(
        vs.strikes_pct,
        vs.maturities,
        vs.iv_pct,
        layout,
        hover,
        # Ruling R37: plum, not blue (the negative pole of the vega heatmap).
        viz.surface_coloraxis("Vol implicite (%)", ramp=viz.SEQUENTIAL_PLUM),
    )


def vol_surface_example(vs: VolSurface) -> str:
    """The low wing at the shortest maturity, against the money, same maturity."""
    strikes = np.asarray(vs.strikes_pct, dtype=np.float64)
    iv = np.asarray(vs.iv_pct, dtype=np.float64)[0]
    atm = int(np.argmin(np.abs(strikes - 100.0)))
    return (
        f"K = {_pct(strikes[0])}, T = {fr_years(float(vs.maturities[0]))}{NNBSP}: "
        f"vol implicite {_pct(iv[0], 1)}, contre {_pct(iv[atm], 1)} à la monnaie, "
        "c’est le skew."
    )


def vol_surface_table(vs: VolSurface) -> pd.DataFrame:
    """Long frame of the quotes: one row per (maturity, strike)."""
    mat, strike = np.meshgrid(vs.maturities, vs.strikes_pct, indexing="ij")
    return pd.DataFrame(
        {
            _MATURITY: mat.ravel(),
            _STRIKE: np.round(strike.ravel()).astype(int),
            _IV: vs.iv_pct.ravel(),
        }
    )


# --- stress ------------------------------------------------------------------------


STRESS_TITLES: dict[str, str] = {
    "never_loses": "Le book couvert ne perd sur aucun choc",
    "breaks_at_edges": "Plat au centre, la couverture cède aux bords",
    "loses_near_origin": "Le book perd déjà près de l’origine",
}
_STRESS_READINGS: dict[str, str] = {
    "never_loses": (
        "Sur toute la grille, le book couvert ne perd pas\u202f: la couverture "
        "compense la note, même aux bords. Le gain n’est pas garanti pour autant, "
        "il dépend du modèle de repricing."
    ),
    "breaks_at_edges": (
        "Près de l’origine, la surface reste plate\u202f: la couverture "
        "compense les petits chocs. Elle tombe là où la couverture casse\u202f: "
        "les grands sauts du spot, où la note est non linéaire (barrière, "
        "rappel), et les chocs de vol que les vanilles ne suivent pas."
    ),
    "loses_near_origin": (
        "Le book perd déjà sur de petits chocs\u202f: la couverture ne neutralise "
        "pas le voisinage de l’origine, et les bords ne perdent pas beaucoup plus. "
        "C’est une couverture à revoir avant de regarder les grands chocs."
    ),
}


def stress_regime(grid: StressGrid) -> str:
    """Key of ``STRESS_TITLES``: no loss, breaking at the edges, or losing early.

    The edges « break » when the worst loss of the grid exceeds ``_EDGE_RATIO``
    times the worst loss in the 3 × 3 centre around the origin.
    """
    i0 = int(np.argmin(np.abs(grid.vol_shocks)))
    j0 = int(np.argmin(np.abs(grid.spot_shocks)))
    centre = grid.net[max(i0 - 1, 0) : i0 + 2, max(j0 - 1, 0) : j0 + 2]
    worst_centre = max(float(-centre.min()), 0.0)
    worst_edge = max(float(-grid.net.min()), 0.0)
    if worst_edge <= 0.0:
        return "never_loses"
    if worst_edge > _EDGE_RATIO * worst_centre:
        return "breaks_at_edges"
    return "loses_near_origin"


def stress_title(grid: StressGrid) -> str:
    """Takeaway title of the stress surface (``stress_regime``)."""
    return STRESS_TITLES[stress_regime(grid)]


def stress_reading(grid: StressGrid) -> str:
    """The reading under the stress surface, consistent with its title."""
    return (
        _STRESS_READINGS[stress_regime(grid)]
        + " Les coupes passant par zéro (Δσ = 0 et saut = 0) isolent chacune un "
        "choc seul."
    )


def _signed(value: float) -> str:
    return ("+" if value > 0 else "") + fr_trim(value, 1)


def stress_example(grid: StressGrid) -> str:
    """The worst cell of the grid, the desk's P&L (never the viewpoint's).

    The origin (no shock, P&L 0 by construction) is left out, so a grid that
    never loses reads its lowest gain, not « saut de 0, choc de 0 ».
    """
    masked = np.array(grid.net, dtype=np.float64)
    if masked.size > 1:
        i0 = int(np.argmin(np.abs(grid.vol_shocks)))
        j0 = int(np.argmin(np.abs(grid.spot_shocks)))
        masked[i0, j0] = np.inf
    i, j = np.unravel_index(int(np.argmin(masked)), masked.shape)
    net = float(grid.net[i, j])
    shock = (
        f"saut du spot de {_signed(float(grid.spot_shocks[j]))}{NNBSP}% et choc de "
        f"vol de {_signed(float(grid.vol_shocks[i]))} pts"
    )
    if net < 0.0:
        return (
            f"La pire cellule, {shock}{NNBSP}: le book couvert du desk perd "
            f"{_pct(-net, 2)} du nominal."
        )
    return (
        f"Même la pire cellule, {shock}, laisse au desk un P&L de "
        f"{_pct(net, 2)} du nominal{NNBSP}: aucun choc de la grille ne le fait perdre."
    )


def stress_surface_figure(grid: StressGrid, model: str) -> go.Figure:
    """Net P&L of the hedged book, diverging scale centred on 0."""
    hover = viz.surface_hovertemplate(
        ("Saut", "+.1f", "%"), ("Δσ", "+.1f", "pts"), ("P&L", ".2f", "%")
    )
    layout = viz.surface_layout(
        stress_title(grid),
        f"P&L net du book couvert sous {model}, rouge = perte",
        (_JUMP, _DVOL, "P&L (%)"),
        scene_titles=("Saut du spot (%)", "Δσ (pts)", "P&L (%)"),
    )
    bound = float(np.abs(grid.net).max())
    return _figure(
        grid.spot_shocks,
        grid.vol_shocks,
        grid.net,
        layout,
        hover,
        viz.surface_coloraxis(
            "P&L net (% du nominal)", signed=True, bound=bound, negative_is_warm=True
        ),
    )


def stress_surface_table(grid: StressGrid) -> pd.DataFrame:
    """Long frame of the grid: one row per (vol shock, spot jump)."""
    vol, jump = np.meshgrid(grid.vol_shocks, grid.spot_shocks, indexing="ij")
    return pd.DataFrame(
        {
            _DVOL: vol.ravel(),
            _JUMP: jump.ravel(),
            "Δ note": grid.note_change.ravel(),
            "Δ couverture": grid.hedge_change.ravel(),
            _PNL: grid.net.ravel(),
            "Erreur type (pt)": grid.std_error.ravel(),
        }
    )


# --- 3D structuring trade-off surface -------------------------------------------------


def _design_titles(surf: DesignSurface) -> tuple[str, str]:
    if surf.kind == "phoenix":
        return (
            "Protéger plus bas réduit le coupon financé",
            (
                f"Coupon équitable à {fr_num(100 * surf.target_margin, 1)}{NNBSP}% "
                f"de marge ({surf.model})"
            ),
        )
    if surf.kind == "reverse_convertible":
        return (
            "Une barrière plus basse réduit le coupon",
            f"Coupon équitable selon barrière et marge ({surf.model})",
        )
    return (
        "Plus de participation hausse la valeur",
        f"Valeur estimée (% du nominal), {surf.model}",
    )


def design_surface_figure(surf: DesignSurface) -> go.Figure:
    """3D structuring trade-off surface + 2D contour twin, marking the active sheet."""
    hover = viz.surface_hovertemplate(
        (surf.x_short.split(" (")[0], ".0f", "%"),
        (
            surf.y_short.split(" (")[0],
            ".1f" if surf.kind == "reverse_convertible" else ".0f",
            "%",
        ),
        (surf.z_short.split(" (")[0], ".2f", "%"),
    )
    title, subtitle = _design_titles(surf)
    layout = viz.surface_layout(
        title,
        subtitle,
        (surf.x_label, surf.y_label, surf.z_label),
        scene_titles=(surf.x_short, surf.y_short, surf.z_short),
    )
    fig = _figure(
        surf.x_values,
        surf.y_values,
        surf.values,
        layout,
        hover,
        viz.surface_coloraxis(surf.z_label, ramp=viz.SEQUENTIAL_PLUM),
    )
    if surf.current_y is not None and surf.current_z is not None:
        in_x = surf.x_values[0] <= surf.current_x <= surf.x_values[-1]
        in_y = surf.y_values[0] <= surf.current_y <= surf.y_values[-1]
        if in_x and in_y:
            tag = f"Term sheet actuel ({fr_num(surf.current_z, 2)}{NNBSP}%)"
            finite_z = surf.values[np.isfinite(surf.values)]
            z_span = float(finite_z.max() - finite_z.min()) if finite_z.size else 1.0
            z_lift = surf.current_z + 0.03 * max(z_span, 0.5)
            x_name = surf.x_short.split(" (")[0]
            y_name = surf.y_short.split(" (")[0]
            z_name = surf.z_short.split(" (")[0]
            fig.add_trace(
                go.Scatter3d(
                    x=[surf.current_x],
                    y=[surf.current_y],
                    z=[z_lift],
                    mode="markers",
                    marker={
                        "size": 7,
                        "color": viz.INK,
                        "line": {"color": viz.WHITE, "width": 2},
                    },
                    name="Term sheet actuel",
                    hovertemplate=(
                        f"<b>Term sheet actuel</b><br>"
                        f"{x_name}{NNBSP}: {fr_num(surf.current_x, 0)}{NNBSP}%<br>"
                        f"{y_name}{NNBSP}: {fr_num(surf.current_y, 1)}{NNBSP}%<br>"
                        f"<b>{z_name}{NNBSP}: {fr_num(surf.current_z, 2)}{NNBSP}%</b>"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.update_layout(
                scene_annotations=[
                    {
                        "x": float(surf.current_x),
                        "y": float(surf.current_y),
                        "z": float(z_lift),
                        "text": f"<b>{tag}</b>",
                        "showarrow": True,
                        "arrowhead": 0,
                        "arrowcolor": viz.INK,
                        "ay": -28,
                        "font": {"color": viz.INK, "size": 11},
                        "bgcolor": "rgba(255,255,255,0.92)",
                        "bordercolor": viz.BASELINE,
                        "borderwidth": 1,
                        "borderpad": 3,
                    }
                ]
            )
            fig.add_trace(
                go.Scatter(
                    x=[surf.current_x],
                    y=[surf.current_y],
                    mode="markers",
                    marker={
                        "symbol": "diamond",
                        "size": 10,
                        "color": viz.INK,
                        "line": {"color": viz.WHITE, "width": 2},
                    },
                    name="Term sheet actuel",
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
            fig.add_annotation(
                x=float(surf.current_x),
                y=float(surf.current_y),
                xref="x",
                yref="y",
                text="<b>Actuel</b>",
                showarrow=False,
                yanchor="bottom",
                yshift=8,
                font={"color": viz.INK, "size": 11},
                bgcolor="rgba(255,255,255,0.88)",
                borderpad=2,
            )
    return fig


def design_surface_formats(surf: DesignSurface) -> dict[str, str]:
    """Table-view number formats for ``design_surface_table``."""
    return {
        surf.x_label: "fixed:0",
        surf.y_label: "fixed:1" if surf.kind == "reverse_convertible" else "fixed:0",
        surf.z_label: "fixed:2",
    }


def design_surface_table(surf: DesignSurface) -> pd.DataFrame:
    """Long frame of the structuring grid: one row per (y, x)."""
    y_grid, x_grid = np.meshgrid(surf.y_values, surf.x_values, indexing="ij")
    return pd.DataFrame(
        {
            surf.x_label: x_grid.ravel(),
            surf.y_label: y_grid.ravel(),
            surf.z_label: surf.values.ravel(),
        }
    )


def design_surface_example(surf: DesignSurface) -> str:
    """Reads the active term sheet against the two ends of its primary axis."""
    finite = np.isfinite(surf.values)
    if not np.any(finite):
        return (
            "Aucun couple de la grille n’atteint la marge visée avec un coupon positif."
        )
    if surf.current_y is not None and surf.current_z is not None:
        iy = int(np.argmin(np.abs(surf.y_values - surf.current_y)))
        row = surf.values[iy]
        ok = np.flatnonzero(np.isfinite(row))
        if ok.size >= 2:
            lo, hi = int(ok[0]), int(ok[-1])
            z_noun = surf.z_short.split(" (")[0].lower()
            z_label = f"la {z_noun}" if z_noun == "valeur" else f"le {z_noun}"
            return (
                f"Au term sheet actuel ({surf.x_short.split(' (')[0]} = "
                f"{_pct(surf.current_x)}, {surf.y_short.split(' (')[0]} = "
                f"{_pct(surf.current_y, 1 if surf.kind == 'reverse_convertible' else 0)}"
                f"), {z_label} vaut "
                f"{_pct(surf.current_z, 2)} — de {_pct(float(row[lo]), 2)} à "
                f"{_pct(float(surf.x_values[lo]))} jusqu’à {_pct(float(row[hi]), 2)} "
                f"à {_pct(float(surf.x_values[hi]))}."
            )
    i_max = np.unravel_index(int(np.nanargmax(surf.values)), surf.values.shape)
    return (
        f"Le maximum de la grille atteint {_pct(float(surf.values[i_max]), 2)} "
        f"pour {surf.x_short.split(' (')[0]} = {_pct(float(surf.x_values[i_max[1]]))} "
        f"et {surf.y_short.split(' (')[0]} = {_pct(float(surf.y_values[i_max[0]]))}."
    )
