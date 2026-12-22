"""
3D surface chrome of the replication app (Task 15b)
===================================================

Layout and trace styles of the three pedagogical surfaces. Each figure holds
one ``go.Surface`` in a large 3D scene (left) and its 2D twin, a ``go.Contour``
of the same grid (right), sharing one colour scale and range, so the values read
without perspective. Readability rules:

- one surface per chart, contour lines projected on the floor,
- a fixed default camera (``SURFACE_CAMERA``), the same on every render,
  rotation still allowed,
- the sequential one-hue ramp for unsigned values, the diverging poles with a
  neutral midpoint at 0 (``cmid = 0``, symmetric range) for a signed P&L,
- French separators, units on the three axes, hover « x = …, y = …, z = … ».

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from streamlit_app.replication.charts.viz.layout import base_layout
from streamlit_app.replication.charts.viz.tokens import (
    BASELINE,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    MONO_FAMILY,
    SURFACE,
    diverging_colorscale,
    sequential_colorscale,
)
from streamlit_app.replication.components.format import NNBSP, PLOTLY_SEPARATORS

__all__ = [
    "PLOTLY_SEPARATORS",
    "SURFACE_CAMERA",
    "SURFACE_COLUMN_WIDTHS",
    "SURFACE_HEIGHT",
    "SURFACE_HORIZONTAL_SPACING",
    "contour_colors",
    "contour_twin_style",
    "surface_coloraxis",
    "surface_hovertemplate",
    "surface_layout",
    "surface_style",
]

# Spot axis left to right, remaining time running into the page, seen from
# slightly above: the cliff at the barrier faces the reader.
SURFACE_CAMERA: dict[str, dict[str, float]] = {
    "eye": {"x": -1.55, "y": -2.55, "z": 1.45},
    "center": {"x": 0.04, "y": 0.0, "z": -0.10},
    "up": {"x": 0.0, "y": 0.0, "z": 1.0},
}
# Whole figure, full width: the scene takes most of it, the 2D twin sits on
# its right with the colour bar. Below 900 px the twin stays legible.
SURFACE_HEIGHT = 600
SURFACE_COLUMN_WIDTHS: tuple[float, float] = (0.56, 0.44)
SURFACE_HORIZONTAL_SPACING = 0.105
_COLORBAR_THICKNESS = 10


def _scene_axis(title: str, *, nticks: int | None = None) -> dict:
    axis = {
        "title": {"text": title, "font": {"color": INK_SECONDARY, "size": 11}},
        "backgroundcolor": SURFACE,
        "showbackground": True,
        "gridcolor": GRID,
        "zerolinecolor": BASELINE,
        "linecolor": BASELINE,
        "showspikes": False,
        "tickfont": {"family": MONO_FAMILY, "color": INK_MUTED, "size": 10},
    }
    if nticks is not None:
        axis["nticks"] = nticks
    return axis


def surface_coloraxis(
    colorbar_title: str,
    *,
    signed: bool = False,
    bound: float | None = None,
    negative_is_warm: bool = False,
    ramp: tuple[str, ...] | None = None,
) -> dict:
    """Colour scale shared by the surface and its twin, with a colour-scale legend.

    Returns the ``go.Surface`` colour kwargs (``colorscale``, ``colorbar`` and,
    when signed, ``cmid``/``cmin``/``cmax``). ``contour_colors`` maps them onto
    the twin. ``signed=True``: diverging poles, neutral midpoint at 0, symmetric
    range ``[-bound, bound]``. ``negative_is_warm`` puts the warm (red) pole on
    the negative side, for a P&L where a loss is the natural « bad » reading.
    ``ramp`` replaces the unsigned blue ramp, e.g. ``SEQUENTIAL_PLUM`` on
    Mesurer, whose diverging heatmap already uses blue (Ruling R37).
    """
    axis: dict = {
        "colorbar": {
            "title": {
                "text": colorbar_title,
                "font": {"color": INK_SECONDARY, "size": 11},
                "side": "right",
            },
            "outlinewidth": 0,
            "thickness": _COLORBAR_THICKNESS,
            "len": 0.82,
            "y": 0.5,
            "yanchor": "middle",
            "x": 1.01,
            "xanchor": "left",
            "tickfont": {"family": MONO_FAMILY, "color": INK_MUTED, "size": 11},
        }
    }
    if signed:
        scale = diverging_colorscale()
        if negative_is_warm:
            scale = [[1.0 - p, c] for p, c in reversed(scale)]
        b = float(bound) if bound and bound > 0.0 else 1.0
        axis.update(colorscale=scale, cmid=0.0, cmin=-b, cmax=b)
    else:
        axis["colorscale"] = (
            sequential_colorscale(ramp) if ramp else sequential_colorscale()
        )
    return axis


def contour_colors(colors: dict) -> dict:
    """The twin's colour kwargs from ``surface_coloraxis`` (same scale, no bar)."""
    out: dict = {"colorscale": colors["colorscale"], "showscale": False}
    for c, z in (("cmid", "zmid"), ("cmin", "zmin"), ("cmax", "zmax")):
        if c in colors:
            out[z] = colors[c]
    return out


def surface_hovertemplate(
    x: tuple[str, str, str], y: tuple[str, str, str], z: tuple[str, str, str]
) -> str:
    """French hover « S = 80 %, τ = 1,50 ans, V = 95,3 % ».

    Each axis is ``(label, d3 format, unit)``, e.g. ``("S", ".0f", "%")``.
    """

    def part(label: str, fmt: str, unit: str, field: str) -> str:
        sep = NNBSP if unit[:1] in "%:?!" else " "
        return f"{label} = %{{{field}:{fmt}}}{sep}{unit}"

    return f"{part(*x, 'x')}, {part(*y, 'y')}, <b>{part(*z, 'z')}</b><extra></extra>"


def surface_style(hovertemplate: str) -> dict:
    """``go.Surface`` kwargs: contours projected on the floor (colours apart)."""
    return {
        "contours": {
            "z": {
                "show": True,
                "project": {"z": True},
                "usecolormap": True,
                "width": 2,
                "highlightcolor": INK,
            }
        },
        "lighting": {"ambient": 0.75, "diffuse": 0.6, "specular": 0.05},
        "hovertemplate": hovertemplate,
    }


def contour_twin_style(hovertemplate: str, *, signed: bool = False) -> dict:
    """``go.Contour`` kwargs of the 2D twin: filled levels, labelled lines.

    Signed (diverging) contours have a white midpoint so dark ink labels keep
    high contrast; unsigned sequential contours (deep blue/plum upper range)
    use crisp white labels over the dark bands.
    """
    label_color = INK if signed else SURFACE
    return {
        "contours": {
            "coloring": "heatmap",
            "showlabels": True,
            "labelfont": {"color": label_color, "size": 10},
        },
        "line": {"color": SURFACE, "width": 1},
        "hovertemplate": hovertemplate,
    }


def surface_layout(
    title: str,
    subtitle: str,
    axis_titles: tuple[str, str, str],
    *,
    scene_titles: tuple[str, str, str] | None = None,
    height: int = SURFACE_HEIGHT,
) -> dict:
    """Layout of a surface figure: light chrome, scene, twin axes, fixed camera.

    ``axis_titles`` are the x, y and z titles with their units. The twin's x
    and y axes reuse the first two. ``scene_titles`` replaces them in the 3D
    scene (shorter titles that clear each other there), units kept.
    """
    x_title, y_title, _ = axis_titles
    sx, sy, sz = scene_titles or axis_titles
    layout = base_layout(title, subtitle, x_title, y_title, height=height)
    layout["margin"] = {**layout["margin"], "l": 44, "r": 76, "b": 56}
    layout["xaxis"]["showgrid"] = False
    layout["yaxis"]["showgrid"] = False
    layout["scene"] = {
        "xaxis": _scene_axis(sx),
        "yaxis": _scene_axis(sy),
        "zaxis": _scene_axis(sz, nticks=5),
        "camera": {k: dict(v) for k, v in SURFACE_CAMERA.items()},
        "aspectmode": "manual",
        "aspectratio": {"x": 1.3, "y": 1.0, "z": 0.75},
        "bgcolor": SURFACE,
    }
    return layout
