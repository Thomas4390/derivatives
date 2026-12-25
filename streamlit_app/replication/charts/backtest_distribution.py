"""
Unified P&L distribution & three-book risk figure for the « Backtester » tab
============================================================================

Pure figure builder (no Streamlit) combining the two complementary lenses on
the 20 000-path backtest into a single readable figure:

- Left panel (60 %): log-scale P&L step distribution of the unhedged note, the
  static hedge held to expiry and (on callable notes) the static hedge unwound
  at the call, with Moyenne, VaR 99 % and CVaR 99 % markers.
- Right panel (40 %): grouped bars of standard deviation, VaR 99 % and CVaR 99 %
  for the three books side by side, so students immediately connect the tail
  shape to the three summary risk measures.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.hedging.backtest import BacktestResult
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.backtest import (
    HIST_LOG_FLOOR,
    _risk_marker_positions,
    _scale,
    books_example,
    histogram_title,
)
from streamlit_app.replication.charts.journeys import legend_right
from streamlit_app.replication.components.format import NNBSP, fr_num
from streamlit_app.replication.services.backtest import BOOK_LABELS, BOOKS, ThreeBooks

__all__ = [
    "DIST_VIEWS",
    "DIST_VIEW_COMBINED",
    "DIST_VIEW_SCATTER",
    "DIST_VIEW_SPLIT",
    "distribution_and_books_example",
    "distribution_and_books_figure",
    "distribution_and_books_table",
]

DIST_VIEW_COMBINED = "Distribution & 3 books"
DIST_VIEW_SCATTER = "P&L selon le spot final"
DIST_VIEW_SPLIT = "Rappelées vs non rappelées"
DIST_VIEWS: tuple[str, ...] = (
    DIST_VIEW_COMBINED,
    DIST_VIEW_SCATTER,
    DIST_VIEW_SPLIT,
)

_N_BINS = 70
_HEDGED = "couvert"
_UNHEDGED = "non couvert"
_MEASURES: tuple[tuple[str, str], ...] = (
    ("std", "Écart type"),
    ("var_99", f"VaR 99{NNBSP}%"),
    ("cvar_99", f"CVaR 99{NNBSP}%"),
)


def _shared_bins(arrays: list[np.ndarray]) -> np.ndarray:
    non_empty = [a for a in arrays if a.size > 0]
    if not non_empty:
        return np.linspace(-1.0, 1.0, _N_BINS + 1)
    both = np.concatenate(non_empty)
    lo, hi = float(both.min()), float(both.max())
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, _N_BINS + 1)


def _shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    return 100.0 * counts / max(values.size, 1)


def _bar_marker(book: str) -> dict:
    if book == "unhedged":
        return viz.bar_marker(viz.color_for(_UNHEDGED))
    if book == "held":
        return viz.bar_marker(viz.color_for(_HEDGED))
    return {
        "color": viz.fill_color(_HEDGED, 0.35),
        "line": {"color": viz.color_for(_HEDGED), "width": 2},
    }


def _step_curve(
    values: np.ndarray,
    edges: np.ndarray,
    book: str,
    *,
    showlegend: bool,
) -> go.Scatter:
    shares = _shares(values, edges)
    shown = np.maximum(shares, HIST_LOG_FLOOR)
    centers = 0.5 * (edges[:-1] + edges[1:])
    label = BOOK_LABELS[book]
    if book == "unhedged":
        color = viz.color_for(_UNHEDGED)
        line = {**viz.line_style(color), "shape": "hv"}
        fill: str | None = "tozeroy"
        fillcolor: str | None = viz.fill_color(_UNHEDGED, 0.10)
    elif book == "held":
        color = viz.color_for(_HEDGED)
        line = {**viz.line_style(color), "shape": "hv"}
        fill = "tozeroy"
        fillcolor = viz.fill_color(_HEDGED, 0.12)
    else:
        color = viz.color_for(_HEDGED)
        line = {**viz.line_style(color, dash="dash"), "shape": "hv"}
        fill = None
        fillcolor = None

    kwargs: dict = {
        "x": np.append(edges[:-1], edges[-1]),
        "y": np.append(shown, shown[-1]),
        "name": label,
        "legendgroup": book,
        "showlegend": showlegend,
        "mode": "lines",
        "line": line,
        "customdata": np.stack(
            [np.append(centers, centers[-1]), np.append(shares, shares[-1])], axis=1
        ),
        "hovertemplate": viz.hovertemplate(
            f"%{{customdata[1]:.2f}}{NNBSP}% des trajectoires",
            context=f"P&L près de %{{customdata[0]:.1f}}{NNBSP}%",
            name=label,
        ),
    }
    if fill is not None:
        kwargs["fill"] = fill
        kwargs["fillcolor"] = fillcolor
    return go.Scatter(**kwargs)


def _risk_marker(
    fig: go.Figure, x: float, label: str, y_frac: float, left: bool
) -> None:
    fig.add_vline(
        x=x,
        line={"color": viz.INK_SECONDARY, "width": 1, "dash": "solid"},
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=x,
        y=y_frac,
        xref="x",
        yref="y domain",
        text=label,
        showarrow=False,
        xanchor="right" if left else "left",
        yanchor="top",
        xshift=-4 if left else 4,
        font={"color": viz.INK_SECONDARY, "size": 10},
        bgcolor=viz.SURFACE,
        borderpad=2,
    )


def distribution_and_books_figure(
    result: BacktestResult, books: ThreeBooks, model: str
) -> go.Figure:
    """Two-panel figure: log P&L distribution (left) + 3-book risk bars (right)."""
    s_books = _scale(books.notional)
    s_res = _scale(result.notional)
    callable_note = bool(np.any(books.called))
    hist_books = BOOKS if callable_note else ("unhedged", "held")
    arrays = [s_books * np.asarray(books.pnl[b], dtype=np.float64) for b in hist_books]
    edges = _shared_bins(arrays)
    right_title = "Synthèse des 3 books" if callable_note else "Synthèse des 2 books"

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.60, 0.40],
        horizontal_spacing=0.10,
        subplot_titles=(
            "Distribution du P&L (échelle log)",
            right_title,
        ),
    )

    for book, arr in zip(hist_books, arrays, strict=True):
        fig.add_trace(
            _step_curve(arr, edges, book, showlegend=False),
            row=1,
            col=1,
        )

    pnl = np.asarray(result.pnl, dtype=np.float64)
    if pnl.size > 0 and 0.99 in result.var and 0.99 in result.cvar:
        mean_val = s_res * float(result.mean)
        var = s_res * float(result.var[0.99])
        cvar = s_res * float(result.cvar[0.99])
        pos_mean, pos_var, pos_cvar = _risk_marker_positions(
            mean_val, var, cvar, float(edges[0]), float(edges[-1])
        )
        _risk_marker(
            fig, pos_mean[0], f"Moy. {fr_num(mean_val, 2)}", pos_mean[1], pos_mean[2]
        )
        _risk_marker(
            fig, pos_var[0], f"VaR 99{NNBSP}% {fr_num(var, 1)}", pos_var[1], pos_var[2]
        )
        _risk_marker(
            fig,
            pos_cvar[0],
            f"CVaR 99{NNBSP}% {fr_num(cvar, 1)}",
            pos_cvar[1],
            pos_cvar[2],
        )

    measure_labels = [label for _, label in _MEASURES]
    min_bar = 0.0
    max_bar = 1.0
    for book in hist_books:
        y = [s_books * float(books.stats.loc[book, col]) for col, _ in _MEASURES]
        min_bar = min(min_bar, *y)
        max_bar = max(max_bar, *y)
        fig.add_trace(
            go.Bar(
                x=measure_labels,
                y=y,
                name=BOOK_LABELS[book],
                legendgroup=book,
                showlegend=True,
                marker=_bar_marker(book),
                text=[fr_num(v, 1) for v in y],
                textposition="outside",
                textfont={"color": viz.INK, "size": 10},
                cliponaxis=False,
                hovertemplate=viz.hovertemplate(
                    f"%{{y:.2f}}{NNBSP}% du nominal",
                    context=f"%{{x}}, {BOOK_LABELS[book].lower()}",
                    name=BOOK_LABELS[book],
                ),
            ),
            row=1,
            col=2,
        )

    top = max(1.0, *(float(np.max(_shares(a, edges))) for a in arrays))
    subtitle = (
        f"{fr_num(pnl.size, 0)} trajectoires sous {model} · repères du book "
        "statique tenu, pertes VaR / CVaR positives à droite"
    )
    layout = viz.base_layout(
        histogram_title(result),
        subtitle,
        "P&L du desk (% du nominal)",
        "Trajectoires (%, log)",
        height=470,
        legend=True,
        hovermode="closest",
    )
    axis_x = layout.pop("xaxis")
    axis_y = layout.pop("yaxis")
    layout["barmode"] = "group"
    layout["bargap"] = 0.24
    layout["bargroupgap"] = 0.08
    layout["margin"]["l"] = 64
    layout["margin"]["t"] = 104
    layout["margin"]["b"] = 66
    legend_right(layout, title="<b>Books</b>")

    fig.update_layout(**layout)
    fig.update_xaxes(**axis_x, row=1, col=1)
    fig.update_yaxes(
        **{
            **axis_y,
            "type": "log",
            "range": [np.log10(HIST_LOG_FLOOR), np.log10(2.4 * top)],
            "tickvals": [0.01, 0.1, 1, 10, 100],
            "ticktext": ["0,01", "0,1", "1", "10", "100"],
        },
        row=1,
        col=1,
    )
    fig.update_xaxes(
        **{
            **axis_x,
            "title": {"text": "Mesure de risque", "font": axis_x["title"]["font"]},
        },
        row=1,
        col=2,
    )
    y_lo = 1.18 * min_bar if min_bar < 0.0 else 0.0
    fig.update_yaxes(
        **{
            **axis_y,
            "title": {
                "text": "Risque (% du nominal)",
                "font": axis_y["title"]["font"],
            },
            "range": [y_lo, 1.22 * max_bar],
            "rangemode": "tozero",
        },
        row=1,
        col=2,
    )
    for ann in fig.layout.annotations or ():
        if ann.text in (
            "Distribution du P&L (échelle log)",
            right_title,
        ):
            ann.update(
                font={"color": viz.INK, "size": 13, "family": viz.FONT_FAMILY},
                yshift=6,
            )
    return fig


def distribution_and_books_example(result: BacktestResult, books: ThreeBooks) -> str:
    """Worked reading tying the held 99 % VaR to unwound and unhedged books."""
    if result.pnl.size == 0:
        return "Aucune trajectoire disponible."
    return books_example(
        books.stats,
        callable_note=bool(np.any(books.called)),
        notional=books.notional,
    )


def distribution_and_books_table(books: ThreeBooks) -> pd.DataFrame:
    """Book summary table in French columns, hiding the duplicate unwound row on non-callable notes."""
    s = _scale(books.notional)
    active_books = BOOKS if bool(np.any(books.called)) else ("unhedged", "held")
    return pd.DataFrame(
        {
            "Book": [BOOK_LABELS[b] for b in active_books],
            "Moyenne": [s * float(books.stats.loc[b, "mean"]) for b in active_books],
            "Écart type": [s * float(books.stats.loc[b, "std"]) for b in active_books],
            f"VaR 99{NNBSP}%": [
                s * float(books.stats.loc[b, "var_99"]) for b in active_books
            ],
            f"CVaR 99{NNBSP}%": [
                s * float(books.stats.loc[b, "cvar_99"]) for b in active_books
            ],
        }
    )
