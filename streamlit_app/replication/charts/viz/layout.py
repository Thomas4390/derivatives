"""
Chart chrome, marks and hover text of the replication app
=========================================================

Plotly layout builder and mark helpers. Every colour comes from
``viz/tokens.py``, the only module of ``charts/`` and ``tabs/`` that holds a
hex literal.

Notes
-----
- Plotly draws bars in data units. ``capped_bar_width`` converts the 24 px cap
  for an assumed plot width, so the cap holds approximately on a stretched
  container.
- Title budget. The title (15 px) and the subtitle (12 px) must fit a half
  column of about 440 px, the narrowest real column of the wide layout. The
  title starts at the plot area, about 72 px in (y-axis title + ticks), so
  about 368 px are usable. At an average Inter glyph width of 0.55 em that is
  ``368 / (0.55 × 15) ≈ 44`` characters for the title and
  ``368 / (0.55 × 12) ≈ 55`` per subtitle line. ``visible_length`` strips the
  HTML tags before counting.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from streamlit_app.replication.charts.viz.tokens import (
    BASELINE,
    FONT_FAMILY,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    MONO_FAMILY,
    SURFACE,
    WHITE,
    diverging_colorscale,
    sequential_colorscale,
)
from streamlit_app.replication.components.format import NNBSP, PLOTLY_SEPARATORS

__all__ = [
    "BAR_MAX_PX",
    "CHART_HEIGHT",
    "PLOTLY_CONFIG",
    "STREAMLIT_CHART_KWARGS",
    "SUBTITLE_MAX_CHARS",
    "TITLE_MAX_CHARS",
    "add_reference_line",
    "bar_marker",
    "base_layout",
    "capped_bar_width",
    "direct_label",
    "heatmap_style",
    "hovertemplate",
    "line_style",
    "marker_style",
    "visible_length",
]

BAR_MAX_PX = 24.0
BAR_RADIUS = 4
LINE_WIDTH = 2
MARKER_SIZE = 9
GAP_PX = 2
CHART_HEIGHT = 460
# Typical plot-area width of a chart in a half-page column of the wide layout.
DEFAULT_PLOT_PX = 520.0
TITLE_FONT_PX = 15
SUBTITLE_FONT_PX = 12
_COLUMN_PX, _PLOT_LEFT_PX, _GLYPH_EM = 440.0, 72.0, 0.55
TITLE_MAX_CHARS = int((_COLUMN_PX - _PLOT_LEFT_PX) / (_GLYPH_EM * TITLE_FONT_PX))
SUBTITLE_MAX_CHARS = int((_COLUMN_PX - _PLOT_LEFT_PX) / (_GLYPH_EM * SUBTITLE_FONT_PX))
_SUBTITLE_LINE_PX = 16
_TAG = re.compile(r"<[^>]+>")

# Zoom as in the other three apps: the toolbar shows on hover (zoom, pan,
# reset, PNG), a drag zooms a 2D chart, the wheel zooms the 3D scenes only, so
# scrolling the page over a 2D chart still scrolls the page (Plotly's default).
PLOTLY_CONFIG: dict[str, object] = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "scrollZoom": "gl3d+geo+map",
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
    "responsive": True,
}
# ``theme=None`` keeps Streamlit from overriding the chrome built here.
STREAMLIT_CHART_KWARGS: dict[str, object] = {
    "config": PLOTLY_CONFIG,
    "theme": None,
    "width": "stretch",
}


def visible_length(text: str) -> int:
    """Length of the longest rendered line of ``text`` (HTML tags stripped)."""
    return max(len(_TAG.sub("", line)) for line in re.split(r"<br\s*/?>", text))


def heatmap_style(*, signed: bool = True, colorbar_title: str | None = None) -> dict:
    """Heatmap trace defaults: 2 px cell gap, symmetric diverging scale + legend.

    ``colorbar_title`` names the scale and its unit, e.g. « Vega (% du nominal) ».
    """
    style: dict = {
        "xgap": GAP_PX,
        "ygap": GAP_PX,
        "showscale": True,
        "colorbar": {
            "outlinewidth": 0,
            "thickness": 10,
            "tickfont": {"family": MONO_FAMILY, "color": INK_MUTED, "size": 11},
        },
    }
    if colorbar_title:
        style["colorbar"]["title"] = {
            "text": colorbar_title,
            "font": {"color": INK_SECONDARY, "size": 11},
        }
    if signed:
        style.update(colorscale=diverging_colorscale(), zmid=0)
    else:
        style.update(colorscale=sequential_colorscale())
    return style


def bar_marker(color: str) -> dict:
    """Bar fill with the 2 px surface gap (drawn as the outline in surface colour)."""
    return {"color": color, "line": {"color": SURFACE, "width": GAP_PX}}


def line_style(color: str, dash: str = "solid") -> dict:
    """2 px line. ``dash`` only where it carries meaning (a second identity channel)."""
    return {"color": color, "width": LINE_WIDTH, "dash": dash}


def marker_style(color: str, size: int = MARKER_SIZE, symbol: str = "circle") -> dict:
    """Marker of at least 8 px with a 2 px surface ring."""
    return {
        "color": color,
        "symbol": symbol,
        "size": max(size, 8),
        "line": {"color": SURFACE, "width": GAP_PX},
    }


def capped_bar_width(
    x: Sequence[float] | np.ndarray,
    *,
    span: float,
    plot_px: float = DEFAULT_PLOT_PX,
    fill: float = 0.6,
) -> float:
    """Bar width in data units: ``fill`` of the slot, at most ``BAR_MAX_PX``.

    ``span`` is the x-axis range shown, ``plot_px`` the assumed plot width.
    """
    values = np.sort(np.asarray(x, dtype=np.float64))
    slot = float(np.min(np.diff(values))) if values.size > 1 else span
    return min(fill * slot, BAR_MAX_PX * span / plot_px)


def _axis(title: str) -> dict:
    return {
        "title": {"text": title, "font": {"color": INK_SECONDARY, "size": 12}},
        "showgrid": True,
        "gridcolor": GRID,
        "gridwidth": 1,
        "griddash": "solid",
        "zeroline": False,
        "showline": True,
        "linecolor": BASELINE,
        "linewidth": 1,
        "ticks": "outside",
        "tickcolor": BASELINE,
        "ticklen": 4,
        "tickfont": {"family": MONO_FAMILY, "color": INK_MUTED, "size": 11},
        "automargin": True,
    }


def base_layout(
    title: str,
    subtitle: str | None,
    x_title: str,
    y_title: str,
    *,
    height: int = CHART_HEIGHT,
    legend: bool = False,
    hovermode: str = "closest",
    hover_title: str | None = None,
) -> dict:
    """Light chart chrome shared by every chart of the app.

    The title states the takeaway, the muted subtitle what is plotted. With
    ``legend=True`` the legend sits in one row between the subtitle and the plot.
    The x grid is off by default (the y grid carries the reading), one call away
    with ``layout["xaxis"]["showgrid"] = True``.

    ``hover_title`` is the header of a unified hover (``"x unified"`` or
    ``"y unified"``), such as ``"<b>t = %{x:.2f} an</b>"``. Without it Plotly
    prints the bare coordinate (``0.2380952``). The header carries the shared
    coordinate once, so the per-trace hovertemplates must not repeat it.
    """
    title_block: dict = {
        "text": title,
        "font": {"color": INK, "size": TITLE_FONT_PX, "family": FONT_FAMILY},
        "x": 0.0,
        "xanchor": "left",
        "xref": "paper",
        "y": 0.97,
        "yanchor": "top",
        "yref": "container",
    }
    if subtitle:
        title_block["subtitle"] = {
            "text": subtitle,
            "font": {"color": INK_SECONDARY, "size": SUBTITLE_FONT_PX},
        }
    extra = (
        0 if not subtitle else _SUBTITLE_LINE_PX * (len(re.findall(r"<br", subtitle)))
    )
    xaxis = _axis(x_title)
    xaxis["showgrid"] = False
    yaxis = _axis(y_title)
    if hover_title:
        unified_axis = yaxis if hovermode == "y unified" else xaxis
        unified_axis["unifiedhovertitle"] = {"text": hover_title}
    return {
        "title": title_block,
        "font": {"family": FONT_FAMILY, "color": INK_SECONDARY, "size": 12},
        "paper_bgcolor": SURFACE,
        "plot_bgcolor": SURFACE,
        "separators": PLOTLY_SEPARATORS,
        "height": height,
        "margin": {"l": 64, "r": 24, "t": (112 if legend else 84) + extra, "b": 64},
        "xaxis": xaxis,
        "yaxis": yaxis,
        "showlegend": legend,
        "legend": {
            "orientation": "h",
            "x": 0.0,
            "xanchor": "left",
            "y": 1.02,
            "yanchor": "bottom",
            "font": {"color": INK_SECONDARY, "size": 12},
            "bgcolor": "rgba(0,0,0,0)",
            "itemclick": False,
            "itemdoubleclick": False,
        },
        "barcornerradius": BAR_RADIUS,
        "hovermode": hovermode,
        "hoverlabel": {
            "bgcolor": WHITE,
            "bordercolor": GRID,
            "font": {"color": INK, "size": 12, "family": FONT_FAMILY},
        },
    }


def _with_unit(value: str, unit: str) -> str:
    if not unit:
        return value
    return value + (NNBSP if unit[0] in "%:?!" else " ") + unit


def hovertemplate(
    value: str, unit: str = "", *, context: str | None = None, name: str = ""
) -> str:
    """French hover text: the value (bold) leads, the context line follows.

    ``value`` is a Plotly field such as ``"%{y:.2f}"``. The trace name goes in
    ``<extra>`` (empty string hides the side box).
    """
    text = f"<b>{_with_unit(value, unit)}</b>"
    if context:
        text += f"<br>{context}"
    return f"{text}<extra>{name}</extra>"


def add_reference_line(
    fig: go.Figure,
    *,
    x: float | None = None,
    y: float | None = None,
    label: str,
    position: str | None = None,
) -> go.Figure:
    """1 px secondary-ink reference line (barrier, analytic value) with a label."""
    line = {"color": INK_SECONDARY, "width": 1, "dash": "solid"}
    note = {
        "annotation_text": label,
        "annotation_font": {"color": INK_SECONDARY, "size": 11},
        "annotation_bgcolor": SURFACE,
    }
    if x is not None:
        fig.add_vline(
            x=x, line=line, annotation_position=position or "top right", **note
        )
    elif y is not None:
        fig.add_hline(
            y=y, line=line, annotation_position=position or "top left", **note
        )
    else:
        raise ValueError("add_reference_line needs x or y.")
    return fig


def direct_label(
    fig: go.Figure,
    x: float,
    y: float,
    text: str,
    *,
    xanchor: str = "left",
    yanchor: str = "bottom",
    xshift: int = 6,
    yshift: int = 4,
    background: bool = True,
) -> go.Figure:
    """Direct label in ink (never the series colour) at a data point.

    ``background=False`` drops the surface box, for a label that sits next to a
    reference line it must not hide.
    """
    fig.add_annotation(
        x=x,
        y=y,
        text=text,
        showarrow=False,
        xanchor=xanchor,
        yanchor=yanchor,
        xshift=xshift,
        yshift=yshift,
        font={"color": INK, "size": 11},
        bgcolor=SURFACE if background else "rgba(0,0,0,0)",
    )
    return fig
