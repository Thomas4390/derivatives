"""
Charts of the « Backtester » tab
================================

Pure figure and table builders (no Streamlit): the three books compared
(unhedged, static held, static unwound at the call), the P&L histograms of the
hedged and unhedged books with their risk lines, the risk table, the split
by called vs non-called paths, the decomposition of the hedged mean, the
stress table and the model-risk matrix. Each chart has its ``*_example``, one
point of the chart read with its numbers.

Units
-----
Every P&L is discounted to t = 0 and reads in % of the nominal (nominal 100).
VaR and CVaR are positive losses (``backend.hedging.backtest``), so their
reference lines sit at ``x = -VaR`` on the P&L axis.

Colour decisions (dataviz-spec Ruling R24)
------------------------------------------
- Books: couvert violet (10 % fill, 2 px step outline), non couvert muted ink.
  The split chart colours by book too, the subset sits on the x axis. In the
  three-book chart the two static books are both violet: held solid, unwound
  a 35 % wash with a violet outline (the replay tells them apart by dash).
- Reference lines (moyenne, VaR, CVaR): 1 px secondary ink, solid, labelled.
- Model-risk matrix: the one-hue sequential blue ramp, std being an unsigned
  magnitude.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from backend.hedging.backtest import BacktestResult
from backend.utils.constants.replication import BACKTEST_QUANTILES, BACKTEST_VAR_LEVELS
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import (
    OUTCOME_COLORS,
    legend_right,
    rgba,
)
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_signed,
)
from streamlit_app.replication.services.backtest import BOOK_LABELS, BOOKS

if TYPE_CHECKING:
    from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "BOOKS_FORMATS",
    "MATRIX_FORMATS",
    "MODE_LABELS",
    "RISK_FORMATS",
    "SCATTER_FORMATS",
    "SPLIT_FORMATS",
    "STRESS_FORMATS",
    "TERMS_FORMATS",
    "books_example",
    "books_figure",
    "books_reading",
    "books_table",
    "books_title",
    "histogram_example",
    "histogram_figure",
    "histogram_table",
    "histogram_title",
    "matrix_example",
    "matrix_figure",
    "matrix_table",
    "risk_table",
    "scatter_example",
    "scatter_figure",
    "scatter_table",
    "split_example",
    "split_figure",
    "split_table",
    "std_change_label",
    "std_reduction",
    "stress_example",
    "stress_figure",
    "stress_frame",
    "tail_change",
    "terms_table",
    "waterfall_example",
    "waterfall_figure",
]

_HEDGED, _UNHEDGED = "couvert", "non couvert"
_PNL_AXIS = "P&L du desk (% du nominal)"
_N_BINS = 70
# Floor of the log share axis (% of paths): one path in 20 000 is 0,005 %.
HIST_LOG_FLOOR = 0.004
_UNWIND_ZERO_TOL = 1e-12


def _scale(notional: float) -> float:
    """Factor converting currency units to % of notional."""
    return 100.0 / float(notional) if float(notional) > 0.0 else 1.0


def _risk_marker_positions(
    mean_val: float,
    var: float,
    cvar: float,
    x_lo: float,
    x_hi: float,
) -> tuple[
    tuple[float, float, bool],
    tuple[float, float, bool],
    tuple[float, float, bool],
]:
    """Non-overlapping ``(x, y_frac, left)`` slots for Moy., VaR 99 % and CVaR 99 %."""
    x_span = max(x_hi - x_lo, 1e-6)
    u_mean = (mean_val - x_lo) / x_span
    u_var = (-var - x_lo) / x_span
    u_cvar = (-cvar - x_lo) / x_span

    mean_left = u_mean > 0.72
    cvar_left = u_cvar >= 0.28
    var_left = u_var > 0.78

    def _interval(u: float, width: float, left: bool) -> tuple[float, float]:
        return (u - width, u) if left else (u, u + width)

    slots = (0.99, 0.80, 0.61)
    occupied: list[list[tuple[float, float]]] = [[] for _ in slots]
    pad = 0.03

    def _place(u: float, width: float, left: bool, min_slot: int = 0) -> float:
        a, b = _interval(u, width, left)
        for idx in range(min_slot, len(slots)):
            if all(b + pad <= oa or a - pad >= ob for oa, ob in occupied[idx]):
                occupied[idx].append((a, b))
                return slots[idx]
        occupied[-1].append((a, b))
        return slots[-1]

    y_mean = _place(u_mean, 0.16, mean_left, min_slot=0)
    y_var = _place(u_var, 0.22, var_left, min_slot=1)
    y_cvar = _place(u_cvar, 0.24, cvar_left, min_slot=1)
    return (
        (mean_val, y_mean, mean_left),
        (-var, y_var, var_left),
        (-cvar, y_cvar, cvar_left),
    )


MODE_LABELS: dict[str, str] = {
    "variance": "Variance minimale",
    "buckets": "Appariement des buckets",
}
SUBSET_LABELS: dict[str, str] = {
    "called": "Rappelées avant l’échéance",
    "not_called": "Non rappelées",
}
SHOCK_LABELS: dict[str, str] = {
    "vol_parallel": "Vol parallèle",
    "skew_steepen": "Pente du skew",
    "spot_jump": "Saut du spot",
}

RISK_FORMATS: dict[str, str] = {
    "Couvert": "fixed:2",
    "Non couvert": "fixed:2",
    "Écart": "fixed:2",
}
HIST_FORMATS: dict[str, str] = {
    "P&L de (% nominal)": "fixed:2",
    "P&L à (% nominal)": "fixed:2",
    "Couvert (% des trajectoires)": "fixed:2",
    "Non couvert (% des trajectoires)": "fixed:2",
}
SPLIT_FORMATS: dict[str, str] = {
    "Part des trajectoires": "percent:1",
    "Écart type couvert": "fixed:2",
    "Écart type non couvert": "fixed:2",
    "Moyenne couverte": "fixed:2",
    "Moyenne non couverte": "fixed:2",
}
TERMS_FORMATS: dict[str, str] = {"Montant (% nominal)": "fixed:3"}
BOOKS_FORMATS: dict[str, str] = {
    "Moyenne": "fixed:2",
    "Écart type": "fixed:2",
    f"VaR 99{NNBSP}%": "fixed:2",
    f"CVaR 99{NNBSP}%": "fixed:2",
}
STRESS_FORMATS: dict[str, str] = {
    "Δ note": "fixed:2",
    "Δ couverture": "fixed:2",
    "Net (desk)": "fixed:2",
}
SCATTER_FORMATS: dict[str, str] = {
    "Trajectoires": "integer",
    "Part (%)": "fixed:1",
    "Niveau médian (%)": "fixed:1",
    "P&L moyen (%)": "fixed:2",
    "P&L médian (%)": "fixed:2",
    "Écart type (%)": "fixed:2",
}
MATRIX_FORMATS: dict[str, str] = {"Écart type (% nominal)": "fixed:2"}


def std_reduction(result: BacktestResult) -> float:
    """``1 - std(hedged) / std(unhedged)``, negative when the hedge adds risk."""
    if result.unhedged_pnl.size == 0 or not math.isfinite(result.std):
        return 0.0
    base = float(np.std(result.unhedged_pnl))
    return 0.0 if base == 0.0 else 1.0 - result.std / base


def std_change_label(result: BacktestResult) -> str:
    """Signed change of the std caused by the hedge: ``+52 %`` is a rise.

    Same quantity as the histogram title (``-std_reduction``), so the metric
    never says « baisse » next to a title that says « accroît ». It is rounded
    to a whole percent first: a move under 0,5 % reads ``0 %``, never ``+0 %``.
    """
    whole = round(-100.0 * std_reduction(result))
    return f"{fr_signed(float(whole), 0)}{NNBSP}%"


def tail_change(result: BacktestResult) -> tuple[str, float] | None:
    """First 99 % tail measure the hedge makes worse, with its rise in pt.

    VaR is checked before CVaR. None when both stay at or under the unhedged
    book, the case where a lower std tells the whole story. A rise that the
    title would print as « +0,0 pt » counts as none.
    """
    s = _scale(result.notional)
    for name, hedged, unhedged in (
        ("VaR", result.var, result.unhedged_var),
        ("CVaR", result.cvar, result.unhedged_cvar),
    ):
        if 0.99 not in hedged or 0.99 not in unhedged:
            continue
        rise = s * float(hedged[0.99] - unhedged[0.99])
        if math.isfinite(rise) and round(rise, 1) > 0.0:
            return name, rise
    return None


def histogram_title(result: BacktestResult) -> str:
    """Takeaway of the histogram, the heavier tail first when there is one.

    A hedge can cut the std and still fatten the 99 % tail (the vanillas
    outlive an autocalled note). The title then opens on the tail. It always
    keeps « réduit » or « accroît » so it reads like the std tile next to it.
    """
    red = std_reduction(result)
    tail = tail_change(result)
    if tail is None:
        verb = "réduit" if red >= 0 else "accroît"
        return f"La couverture {verb} l’écart type de {fr_pct(abs(red), 0)}"
    name, rise = tail
    head = f"{name} 99{NNBSP}% +{fr_num(rise, 0 if rise >= 10.0 else 1)}{NNBSP}pt"
    if red >= 0:
        return f"{head}, écart type réduit de {fr_pct(red, 0)}"
    return f"{head}, l’écart type s’accroît"


# --- histograms ------------------------------------------------------------------


def _bins(result: BacktestResult) -> np.ndarray:
    s = _scale(result.notional)
    both = s * np.concatenate([result.pnl, result.unhedged_pnl])
    if both.size == 0:
        return np.linspace(-1.0, 1.0, _N_BINS + 1)
    lo, hi = float(both.min()), float(both.max())
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, _N_BINS + 1)


def _shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    return 100.0 * counts / max(values.size, 1)


def histogram_table(result: BacktestResult) -> pd.DataFrame:
    """Share of paths per P&L bin, both books on the same bins."""
    s = _scale(result.notional)
    edges = _bins(result)
    return pd.DataFrame(
        {
            "P&L de (% nominal)": edges[:-1],
            "P&L à (% nominal)": edges[1:],
            "Couvert (% des trajectoires)": _shares(s * result.pnl, edges),
            "Non couvert (% des trajectoires)": _shares(s * result.unhedged_pnl, edges),
        }
    )


def _step_trace(values: np.ndarray, edges: np.ndarray, name: str) -> go.Scatter:
    shares = _shares(values, edges)
    color = viz.color_for(name)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Log scale: an empty bin sits on the floor of the axis, hover reads the share.
    shown = np.maximum(shares, HIST_LOG_FLOOR)
    return go.Scatter(
        x=np.append(edges[:-1], edges[-1]),
        y=np.append(shown, shown[-1]),
        name=name,
        mode="lines",
        line={**viz.line_style(color), "shape": "hv"},
        fill="tozeroy",
        fillcolor=viz.fill_color(name, 0.10),
        customdata=np.stack(
            [np.append(centers, centers[-1]), np.append(shares, shares[-1])], axis=1
        ),
        # The P&L level sits once in the unified header (histogram_figure).
        hovertemplate=viz.hovertemplate(
            f"%{{customdata[1]:.2f}}{NNBSP}% des trajectoires", name=name
        ),
    )


def _risk_line(fig: go.Figure, x: float, label: str, y: float, left: bool) -> None:
    fig.add_vline(x=x, line={"color": viz.INK_SECONDARY, "width": 1, "dash": "solid"})
    fig.add_annotation(
        x=x,
        y=y,
        yref="paper",
        text=label,
        showarrow=False,
        xanchor="right" if left else "left",
        yanchor="top",
        xshift=-4 if left else 4,
        font={"color": viz.INK_SECONDARY, "size": 11},
        bgcolor=viz.SURFACE,
    )


def histogram_figure(result: BacktestResult, model: str | None = None) -> go.Figure:
    """Hedged over unhedged P&L, with the hedged mean, VaR and CVaR at 99 %."""
    s = _scale(result.notional)
    edges = _bins(result)
    pnl = s * np.asarray(result.pnl, dtype=np.float64)
    unhedged = s * np.asarray(result.unhedged_pnl, dtype=np.float64)
    fig = go.Figure(
        [
            _step_trace(unhedged, edges, _UNHEDGED),
            _step_trace(pnl, edges, _HEDGED),
        ]
    )
    if pnl.size > 0 and 0.99 in result.var and 0.99 in result.cvar:
        mean_val = s * float(result.mean)
        var = s * float(result.var[0.99])
        cvar = s * float(result.cvar[0.99])
        pos_mean, pos_var, pos_cvar = _risk_marker_positions(
            mean_val, var, cvar, float(edges[0]), float(edges[-1])
        )
        _risk_line(
            fig, pos_mean[0], f"Moyenne {fr_num(mean_val, 2)}", pos_mean[1], pos_mean[2]
        )
        _risk_line(
            fig, pos_var[0], f"VaR 99{NNBSP}% {fr_num(var, 1)}", pos_var[1], pos_var[2]
        )
        _risk_line(
            fig,
            pos_cvar[0],
            f"CVaR 99{NNBSP}% {fr_num(cvar, 1)}",
            pos_cvar[1],
            pos_cvar[2],
        )
    title = histogram_title(result)
    where = f" sous {model}" if model else ""
    subtitle = f"{fr_num(pnl.size, 0)} trajectoires{where}, repères du couvert"
    layout = viz.base_layout(
        title,
        subtitle,
        _PNL_AXIS,
        "Trajectoires (%, échelle log)",
        legend=True,
        hovermode="x unified",
        hover_title=f"<b>P&L près de %{{x:.1f}}{NNBSP}%</b>",
    )
    top = max(
        1.0,
        *(float(np.max(_shares(a, edges))) for a in (pnl, unhedged)),
    )
    layout["yaxis"].update(
        type="log",
        range=[np.log10(HIST_LOG_FLOOR), np.log10(2.0 * top)],
        tickvals=[0.01, 0.1, 1, 10, 100],
        ticktext=["0,01", "0,1", "1", "10", "100"],
    )
    legend_right(layout, title="<b>Books</b>")
    fig.update_layout(**layout)
    return fig


def _loss(value: float) -> str:
    return f"{fr_num(value, 1)}{NNBSP}%"


def histogram_example(result: BacktestResult) -> str:
    """The hedged 99 % VaR line read against the unhedged one.

    The hedged book of the histogram is the static hedge held to the expiry of
    its vanillas, the « tenu » of the three-book strip.
    """
    if (
        result.pnl.size == 0
        or 0.99 not in result.var
        or 0.99 not in result.unhedged_var
    ):
        return "Aucune trajectoire disponible."
    s = _scale(result.notional)
    var, unh = s * result.var[0.99], s * result.unhedged_var[0.99]
    head = (
        f"VaR 99{NNBSP}% du book couvert (statique tenu) {_loss(var)} contre "
        f"{_loss(unh)} sans couverture{NNBSP}: "
    )
    if var <= 0.0:
        return head + "à 99 %, le book couvert ne perd pas."
    return head + f"1 trajectoire sur 100 perd plus de {_loss(var)} du nominal."


def _quantile_label(level: float) -> str:
    """``0.05`` reads « Quantile 5 % », the median is named as such."""
    label = f"Quantile {fr_num(100 * level, 0)}{NNBSP}%"
    return label + " (médiane)" if level == 0.5 else label


def risk_table(result: BacktestResult) -> pd.DataFrame:
    """Mean, std, P&L quantiles, VaR and CVaR, hedged against unhedged.

    Quantiles are signed P&L (a loss is negative), VaR and CVaR are positive
    losses. The unhedged quantiles come from ``unhedged_pnl`` with the same
    estimator (``np.quantile``) as ``result.quantiles``.
    """
    s = _scale(result.notional)
    unh = s * result.unhedged_pnl
    unh_q = np.quantile(unh, BACKTEST_QUANTILES)
    rows = [
        ("Moyenne", s * result.mean, float(unh.mean())),
        ("Écart type", s * result.std, float(unh.std())),
    ]
    for level, unhedged in zip(BACKTEST_QUANTILES, unh_q, strict=True):
        rows.append(
            (_quantile_label(level), s * result.quantiles[level], float(unhedged))
        )
    for kind, hedged, unhedged in (
        ("VaR", result.var, result.unhedged_var),
        ("CVaR", result.cvar, result.unhedged_cvar),
    ):
        for lvl in BACKTEST_VAR_LEVELS:
            rows.append(
                (
                    f"{kind} {fr_num(100 * lvl, 0)}{NNBSP}%",
                    s * hedged[lvl],
                    s * unhedged[lvl],
                )
            )
    df = pd.DataFrame(rows, columns=["Mesure", "Couvert", "Non couvert"])
    df["Écart"] = df["Couvert"] - df["Non couvert"]
    return df


# --- split by autocall -------------------------------------------------------------


def _subset_label(row: pd.Series) -> str:
    return f"{SUBSET_LABELS[row.subset]}<br>({fr_pct(row.share, 0)} des trajectoires)"


def split_title(split: pd.DataFrame) -> str:
    """Takeaway of the split, read from the numbers (a sheet can flip it)."""
    s = split.set_index("subset")
    worse = {
        name: bool(s.loc[name, "std_hedged"] > s.loc[name, "std_unhedged"])
        for name in ("called", "not_called")
        if np.isfinite(s.loc[name, "std_hedged"])
    }
    if worse.get("called"):
        return "Rappel : la couverture ajoute du risque"
    if worse.get("not_called"):
        return "Sans rappel, la couverture accroît le risque"
    return "Couverture efficace, rappel ou non"


def split_figure(split: pd.DataFrame, *, notional: float = 100.0) -> go.Figure:
    """Std of the P&L per subset (x), hedged and unhedged books side by side."""
    s = _scale(notional)
    rows = split[np.isfinite(split.std_hedged)]
    x = [_subset_label(r) for r in rows.itertuples()]
    fig = go.Figure()
    for name, col in ((_UNHEDGED, "std_unhedged"), (_HEDGED, "std_hedged")):
        y = s * rows[col].to_numpy()
        fig.add_trace(
            go.Bar(
                x=x,
                y=y,
                name=name,
                marker=viz.bar_marker(viz.color_for(name)),
                width=0.3,
                text=[fr_num(v, 1) for v in y],
                textposition="outside",
                textfont={"color": viz.INK, "size": 12},
                cliponaxis=False,
                hovertemplate=viz.hovertemplate(
                    f"%{{y:.2f}}{NNBSP}% du nominal", context=f"écart type, {name}"
                ),
            )
        )
    layout = viz.base_layout(
        split_title(split),
        "Écart type du P&L par groupe de trajectoires",
        "Trajectoires",
        "Écart type du P&L (% du nominal)",
        legend=True,
    )
    layout["barmode"] = "group"
    layout["bargap"] = 0.35
    layout["yaxis"]["rangemode"] = "tozero"
    legend_right(layout, title="<b>Books</b>")
    fig.update_layout(**layout)
    return fig


def split_table(split: pd.DataFrame, *, notional: float = 100.0) -> pd.DataFrame:
    """The split in French columns (statistics of an empty subset read « — »)."""
    s = _scale(notional)
    return pd.DataFrame(
        {
            "Trajectoires": [SUBSET_LABELS[sub] for sub in split.subset],
            "Part des trajectoires": 100.0 * split.share,
            "Écart type couvert": s * split.std_hedged,
            "Écart type non couvert": s * split.std_unhedged,
            "Moyenne couverte": s * split.mean_hedged,
            "Moyenne non couverte": s * split.mean_unhedged,
        }
    )


def split_example(split: pd.DataFrame, *, notional: float = 100.0) -> str:
    """The two bars of the called group (the non-called one if none is called)."""
    s = _scale(notional)
    by_sub = split.set_index("subset")
    name = "called" if by_sub.loc["called", "share"] > 0.0 else "not_called"
    row = by_sub.loc[name]
    return (
        f"{SUBSET_LABELS[name]} ({fr_pct(row.share, 0)} des trajectoires){NNBSP}: "
        f"écart type {_loss(s * row.std_hedged)} du nominal pour le book couvert, "
        f"contre {_loss(s * row.std_unhedged)} sans couverture."
    )


# --- three books ---------------------------------------------------------------------


_MEASURES: tuple[tuple[str, str], ...] = (
    ("std", "Écart type"),
    ("var_99", f"VaR 99{NNBSP}%"),
    ("cvar_99", f"CVaR 99{NNBSP}%"),
)
# Above this ratio of the two VaR, unwinding at the call visibly changes the tail.
_UNWIND_RATIO = 1.05


def _book_marker(book: str) -> dict:
    if book == "unhedged":
        return viz.bar_marker(viz.color_for(_UNHEDGED))
    if book == "held":
        return viz.bar_marker(viz.color_for(_HEDGED))
    return {
        "color": viz.fill_color(_HEDGED, 0.35),
        "line": {"color": viz.color_for(_HEDGED), "width": 2},
    }


def books_title(stats: pd.DataFrame, *, notional: float = 100.0) -> str:
    """Takeaway of the three books, checking both 99 % VaR and 99 % CVaR."""
    s = _scale(notional)
    held = s * float(stats.loc["held", "var_99"])
    unwound = s * float(stats.loc["unwound", "var_99"])
    unhedged = s * float(stats.loc["unhedged", "var_99"])
    if unwound > 0.0 and held >= _UNWIND_RATIO * unwound:
        return f"VaR 99{NNBSP}% divisée par {fr_num(held / unwound, 1)} au débouclage"
    if held > 0.0 and unwound >= _UNWIND_RATIO * held:
        return f"Le débouclage alourdit la VaR 99{NNBSP}%"
    best_var = min(held, unwound)
    cvar_worse = False
    if "cvar_99" in stats.columns:
        best_cvar = s * min(
            float(stats.loc["held", "cvar_99"]),
            float(stats.loc["unwound", "cvar_99"]),
        )
        unh_cvar = s * float(stats.loc["unhedged", "cvar_99"])
        cvar_worse = best_cvar - unh_cvar >= 0.05
    if best_var - unhedged >= 0.05 or cvar_worse:
        return "La couverture statique alourdit la queue"
    if abs(best_var - unhedged) < 0.05:
        return "La couverture ne modifie pas la queue"
    return "La couverture statique allège la queue"


def books_figure(stats: pd.DataFrame, *, notional: float = 100.0) -> go.Figure:
    """Std, VaR and CVaR at 99 % (x) of the three books side by side."""
    s = _scale(notional)
    x = [label for _, label in _MEASURES]
    fig = go.Figure()
    for book in BOOKS:
        y = [s * float(stats.loc[book, col]) for col, _ in _MEASURES]
        fig.add_trace(
            go.Bar(
                x=x,
                y=y,
                name=BOOK_LABELS[book],
                marker=_book_marker(book),
                text=[fr_num(v, 1) for v in y],
                textposition="outside",
                textfont={"color": viz.INK, "size": 12},
                cliponaxis=False,
                hovertemplate=viz.hovertemplate(
                    f"%{{y:.2f}}{NNBSP}% du nominal",
                    context=f"%{{x}}, {BOOK_LABELS[book].lower()}",
                ),
            )
        )
    layout = viz.base_layout(
        books_title(stats, notional=notional),
        f"Mêmes trajectoires, en{NNBSP}% du nominal, pertes positives",
        "Mesure de risque",
        "Risque (% du nominal)",
        legend=True,
    )
    layout["barmode"] = "group"
    layout["bargap"] = 0.3
    layout["yaxis"]["rangemode"] = "tozero"
    legend_right(layout, title="<b>Books</b>")
    fig.update_layout(**layout)
    return fig


def books_table(stats: pd.DataFrame, *, notional: float = 100.0) -> pd.DataFrame:
    """The three books in French columns, mean included."""
    s = _scale(notional)
    return pd.DataFrame(
        {
            "Book": [BOOK_LABELS[b] for b in BOOKS],
            "Moyenne": [s * float(stats.loc[b, "mean"]) for b in BOOKS],
            **{
                label: [s * float(stats.loc[b, col]) for b in BOOKS]
                for col, label in _MEASURES
            },
        }
    )


def _no_call(stats: pd.DataFrame) -> bool:
    """Held and unwound books coincide (no early call or no vanilla option)."""
    cols = [c for c in ("mean", "std", "var_99", "cvar_99") if c in stats.columns]
    return all(
        abs(float(stats.loc["held", c]) - float(stats.loc["unwound", c])) < 1e-9
        for c in cols
    )


def books_example(
    stats: pd.DataFrame,
    *,
    callable_note: bool | None = None,
    notional: float = 100.0,
) -> str:
    """The VaR bar of the held book, read against the two others."""
    s = _scale(notional)
    var = s * stats["var_99"]
    head = (
        f"Barre VaR 99{NNBSP}% du statique tenu{NNBSP}: {_loss(var['held'])} du "
        "nominal. 1 trajectoire sur 100 perd plus que cela, contre "
    )
    if _no_call(stats):
        if callable_note is True:
            return head + (
                f"{_loss(var['unhedged'])} sans couverture. Sans option vanille "
                "dans le book, le débouclage au rappel ne change rien."
            )
        return head + (
            f"{_loss(var['unhedged'])} sans couverture. Sans rappel avant "
            "l’échéance, le book débouclé est le même."
        )
    return head + (
        f"{_loss(var['unwound'])} une fois les vanilles débouclées au rappel et "
        f"{_loss(var['unhedged'])} sans couverture."
    )


def books_reading(
    stats: pd.DataFrame,
    *,
    callable_note: bool | None = None,
    notional: float = 100.0,
) -> str:
    """What the unwind changes, then whether the static hedge beats the bare note."""
    s = _scale(notional)
    held = s * float(stats.loc["held", "var_99"])
    unwound = s * float(stats.loc["unwound", "var_99"])
    unhedged = s * float(stats.loc["unhedged", "var_99"])
    cuts = False
    if _no_call(stats):
        if callable_note is True:
            head = (
                f"Tenu et débouclé coïncident (VaR 99{NNBSP}% de {_loss(held)})"
                f"{NNBSP}: aucune option vanille à déboucler au rappel."
            )
        else:
            head = (
                f"Tenu et débouclé coïncident (VaR 99{NNBSP}% de {_loss(held)})"
                f"{NNBSP}: aucun rappel ne les sépare sur cette note."
            )
    elif unwound > 0.0 and held >= _UNWIND_RATIO * unwound:
        cuts = True
        head = (
            "Déboucler les vanilles au rappel divise la VaR 99 % par "
            f"{fr_num(held / unwound, 1)}, de {_loss(held)} à {_loss(unwound)}."
        )
    elif held > 0.0 and unwound >= _UNWIND_RATIO * held:
        head = (
            "Déboucler les vanilles au rappel alourdit la VaR 99 %, de "
            f"{_loss(held)} à {_loss(unwound)}."
        )
    else:
        head = (
            f"Tenu ou débouclé au rappel, la VaR 99{NNBSP}% reste près de "
            f"{_loss(held)}{NNBSP}: le débouclage ne change presque rien ici."
        )
    best_var = min(held, unwound)
    cvar_worse = False
    best_cvar = unh_cvar = 0.0
    if "cvar_99" in stats.columns:
        best_cvar = s * min(
            float(stats.loc["held", "cvar_99"]),
            float(stats.loc["unwound", "cvar_99"]),
        )
        unh_cvar = s * float(stats.loc["unhedged", "cvar_99"])
        cvar_worse = best_cvar - unh_cvar >= 0.05
    if best_var - unhedged >= 0.05:
        return head + (
            f" {'Mais la' if cuts else 'La'} couverture vega statique reste plus "
            f"risquée en queue que la note seule ({_loss(best_var)} contre "
            f"{_loss(unhedged)}), faute de delta rebalancé."
        )
    if cvar_worse:
        return head + (
            f" {'Mais la' if cuts else 'La'} couverture vega statique reste plus "
            f"risquée en queue que la note seule (CVaR 99{NNBSP}% "
            f"{_loss(best_cvar)} contre {_loss(unh_cvar)}), faute de delta "
            "rebalancé."
        )
    if abs(best_var - unhedged) < 0.05:
        return head + (
            f" La couverture statique laisse la queue inchangée par rapport à la "
            f"note seule ({_loss(best_var)} contre {_loss(unhedged)})."
        )
    return head + (
        f" La couverture statique allège{' aussi' if cuts else ''} la queue de la "
        f"note seule ({_loss(best_var)} contre {_loss(unhedged)})."
    )


# --- hedged mean ---------------------------------------------------------------------


_TERMS: tuple[tuple[str, str, str], ...] = (
    (
        "premium",
        "Prime moins flux de la note",
        (
            "Prime encaissée moins les flux actualisés de la note. Proche de 0 quand "
            "le rejeu suit le modèle du prix (bruit Monte-Carlo)."
        ),
    ),
    (
        "half_spread",
        "Coût en demi-fourchette",
        "Σ demi-fourchette × |quantité|, payé à la mise en place.",
    ),
    (
        "vanilla_gap",
        "Écart modèle contre marché",
        "Valeur des vanilles sous le modèle de rejeu, moins leur prix mid coté.",
    ),
    (
        "unwind",
        "Débouclage au rappel",
        (
            "Gain moyen de la revente des vanilles au rappel, contre leur "
            "détention jusqu’à l’échéance."
        ),
    ),
    (
        "underlying",
        "Jambe sous-jacent",
        "Nulle en espérance sous un modèle risque-neutre\u202f: reste du bruit.",
    ),
)


def terms_table(result: BacktestResult, unwind: float | None = None) -> pd.DataFrame:
    """The hedged mean, term by term of the P&L algebra, then the total.

    The « unwind » row shows when its term is materially non-zero (above
    ``1e-12``): ``unwind`` when given (the unwound minus the held mean of
    ``services.backtest.three_books``), else ``result.terms["unwind"]``. The
    total then is the mean of the book unwound at the call. It is always the
    sum of the rows shown, scaled to % of nominal.
    """
    s = _scale(result.notional)
    terms = dict(result.terms)
    if unwind is not None:
        terms["unwind"] = float(unwind)
    rows = [
        {"Terme": label, "Montant (% nominal)": s * float(terms[key]), "Lecture": text}
        for key, label, text in _TERMS
        if key != "unwind" or abs(float(terms.get(key, 0.0))) > _UNWIND_ZERO_TOL
    ]
    unwound = len(rows) == len(_TERMS)
    rows.append(
        {
            "Terme": "Moyenne débouclée" if unwound else "Moyenne couverte",
            "Montant (% nominal)": float(sum(r["Montant (% nominal)"] for r in rows)),
            "Lecture": "Somme des termes, égale à la moyenne du book "
            + ("débouclé au rappel." if unwound else "couvert."),
        }
    )
    return pd.DataFrame(rows)


_WATERFALL_BRICKS: tuple[tuple[str, str, str], ...] = (
    ("premium", "Prime", "prime"),
    ("half_spread", "Demi-<br>fourchette", "coût en demi-fourchette"),
    ("vanilla_gap", "Écart<br>vanilles", "écart modèle contre marché"),
    ("unwind", "Débouclage<br>au rappel", "débouclage au rappel"),
    ("underlying", "Sous-<br>jacent", "jambe sous-jacent"),
)
_WATERFALL_FILL = 0.62


def _waterfall_items(
    result: BacktestResult, unwind: float | None = None
) -> list[tuple[str, str, str, float]]:
    s = _scale(result.notional)
    terms = dict(result.terms)
    if unwind is not None:
        terms["unwind"] = float(unwind)
    return [
        (key, label, desc, s * float(terms.get(key, 0.0)))
        for key, label, desc in _WATERFALL_BRICKS
        if key != "unwind" or abs(float(terms.get(key, 0.0))) > _UNWIND_ZERO_TOL
    ]


def waterfall_figure(result: BacktestResult, unwind: float | None = None) -> go.Figure:
    """Floating-bar decomposition of the hedged mean P&L, ending on P&L moyen."""
    items = _waterfall_items(result, unwind)
    labels: list[str] = []
    y: list[float] = []
    base: list[float] = []
    colors: list[str] = []
    text: list[str] = []
    cum = 0.0
    for _, label, _, val in items:
        labels.append(label)
        base.append(cum)
        y.append(val)
        cum += val
        colors.append(viz.DIVERGING_COOL if val >= 0.0 else viz.DIVERGING_WARM)
        text.append(f"{fr_signed(val, 2)}{NNBSP}%")
    total = cum
    labels.append("P&L<br>moyen")
    base.append(0.0)
    y.append(total)
    colors.append(viz.TOTAL_FILL)
    text.append(f"{fr_signed(total, 2)}{NNBSP}%")

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=y,
            base=base,
            meta="waterfall",
            width=_WATERFALL_FILL,
            marker={"color": colors, "line": {"color": viz.SURFACE, "width": 2}},
            text=text,
            textposition="outside",
            textfont={"color": viz.INK, "size": 12, "family": viz.MONO_FAMILY},
            cliponaxis=False,
            constraintext="none",
            hovertemplate=viz.hovertemplate("%{y:.2f}", "% du nominal", context="%{x}"),
        )
    )
    half = _WATERFALL_FILL / 2.0
    ends = [b + v for b, v in zip(base, y, strict=True)]
    for i, level in enumerate(ends[:-1]):
        fig.add_shape(
            type="line",
            x0=i + half,
            x1=i + 1 - half,
            y0=level,
            y1=level,
            line={"color": viz.BASELINE, "width": 1},
            layer="below",
        )
    fig.add_hline(
        y=0.0,
        line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
        layer="below",
    )
    layout = viz.base_layout(
        f"P&L moyen du book{NNBSP}: {fr_signed(total, 2)}{NNBSP}%",
        f"En{NNBSP}% du nominal · bleu{NNBSP}: gain, rouge{NNBSP}: perte",
        "Terme de la décomposition",
        "Contribution (% du nominal)",
    )
    pts = [0.0, *base, *ends]
    lo, hi = min(pts), max(pts)
    span = (hi - lo) or 1.0
    layout["yaxis"]["range"] = [lo - 0.18 * span, hi + 0.22 * span]
    layout["xaxis"]["tickangle"] = 0
    layout["xaxis"]["title"]["standoff"] = 14
    layout["xaxis"]["tickfont"]["color"] = viz.INK_SECONDARY
    fig.update_layout(**layout)
    return fig


def waterfall_example(result: BacktestResult, unwind: float | None = None) -> str:
    """The largest P&L driver and the resulting mean P&L."""
    items = _waterfall_items(result, unwind)
    if not items:
        s = _scale(result.notional)
        return (
            f"P&L moyen du book{NNBSP}: "
            f"{fr_signed(s * result.mean, 2)}{NNBSP}% du nominal."
        )
    _, _, desc, best_val = max(items, key=lambda it: abs(it[3]))
    total = sum(it[3] for it in items)
    return (
        f"Premier moteur{NNBSP}: {desc} ({fr_signed(best_val, 2)}{NNBSP}% du nominal), "
        f"pour un P&L moyen final de {fr_signed(total, 2)}{NNBSP}%."
    )


# --- scatter: hedged P&L vs final underlying level -----------------------------------


_SCATTER_MAX_POINTS = 2000
_SCATTER_ORDER: tuple[tuple[str, str], ...] = (
    ("called", "Rappel anticipé"),
    ("intact", "Barrière intacte"),
    ("touched_par", "Touchée, capital rendu"),
    ("loss", "Perte en capital"),
)


def _outcome_label(key: str, ts: TermSheet | None = None) -> str:
    if key == "intact" and ts is not None:
        if ts.kind == "capital_protected":
            return "Capital protégé"
        if ts.barrier_monitoring == "maturity":
            return "Pair à l’échéance"
    return dict(_SCATTER_ORDER)[key]


def _stratified_indices(
    outcome: np.ndarray, present_keys: list[str], budget: int = _SCATTER_MAX_POINTS
) -> dict[str, np.ndarray]:
    counts = {k: int(np.sum(outcome == k)) for k in present_keys}
    total = sum(counts.values())
    if total <= budget:
        return {k: np.flatnonzero(outcome == k) for k in present_keys}
    floor = min(200, budget // max(len(present_keys), 1))
    alloc = {k: min(c, floor) for k, c in counts.items()}
    rem = budget - sum(alloc.values())
    if rem > 0:
        leftover = {k: counts[k] - alloc[k] for k in present_keys}
        sum_left = sum(leftover.values())
        if sum_left > 0:
            for k in present_keys:
                alloc[k] += min(leftover[k], int(rem * leftover[k] / sum_left))
    out: dict[str, np.ndarray] = {}
    for k in present_keys:
        idx = np.flatnonzero(outcome == k)
        take = min(idx.size, max(1, alloc[k]))
        if take == idx.size:
            out[k] = idx
        else:
            out[k] = idx[np.linspace(0, idx.size - 1, take, dtype=int)]
    return out


def scatter_figure(
    result: BacktestResult,
    ts: TermSheet | None = None,
    model: str | None = None,
) -> go.Figure:
    """Desk hedged P&L (% nominal) vs final underlying level (% fixing), by outcome."""
    s = _scale(result.notional)
    levels = np.asarray(result.final_level_pct, dtype=np.float64)
    outcomes = np.asarray(result.outcome, dtype=object)
    pnl = s * np.asarray(result.pnl, dtype=np.float64)
    where = f" sous {model}" if model else ""
    if levels.size == 0 or outcomes.size == 0 or levels.size != pnl.size:
        fig = go.Figure()
        layout = viz.base_layout(
            "P&L couvert selon le niveau final",
            f"{fr_num(pnl.size, 0)} trajectoires{where}, par issue",
            "Niveau final (% du fixing)",
            "P&L couvert (% du nominal)",
            legend=True,
        )
        legend_right(layout, title="<b>Issues</b>")
        fig.update_layout(**layout)
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="Aucune donnée de niveau final disponible.",
            showarrow=False,
            font={"color": viz.INK_MUTED, "size": 12},
        )
        return fig

    present_keys = [k for k, _ in _SCATTER_ORDER if np.any(outcomes == k)]
    sampled = _stratified_indices(outcomes, present_keys)
    fig = go.Figure()
    for key in present_keys:
        idx = sampled[key]
        label = _outcome_label(key, ts)
        color = OUTCOME_COLORS[key]
        fig.add_trace(
            go.Scatter(
                x=levels[idx],
                y=pnl[idx],
                mode="markers",
                name=label,
                marker={
                    "color": rgba(color, 0.55),
                    "size": 6,
                    "line": {"color": rgba(color, 0.85), "width": 0.5},
                },
                hovertemplate=viz.hovertemplate(
                    f"%{{y:.2f}}{NNBSP}%",
                    context=f"niveau %{{x:.1f}}{NNBSP}%",
                    name=label,
                ),
            )
        )
    viz.add_reference_line(fig, y=0.0, label="P&L nul", position="bottom right")
    if ts is not None and ts.kind != "capital_protected":
        ki_pct = 100.0 * float(ts.ki_barrier)
        ki_prefix = (
            "Barrière KI (échéance) "
            if ts.barrier_monitoring == "maturity"
            else "Barrière KI "
        )
        viz.add_reference_line(
            fig,
            x=ki_pct,
            label=f"{ki_prefix}{fr_num(ki_pct, 0)}{NNBSP}%",
            position="top left",
        )
        if ts.kind == "phoenix":
            call_pct = 100.0 * float(ts.autocall_trigger)
            viz.add_reference_line(
                fig,
                x=call_pct,
                label=f"Rappel {fr_num(call_pct, 0)}{NNBSP}%",
                position="top right",
            )
    layout = viz.base_layout(
        "P&L couvert selon le niveau final",
        f"{fr_num(pnl.size, 0)} trajectoires{where}, par issue",
        "Niveau final (% du fixing)",
        "P&L couvert (% du nominal)",
        legend=True,
    )
    legend_right(layout, title="<b>Issues</b>")
    fig.update_layout(**layout)
    return fig


def scatter_table(result: BacktestResult, ts: TermSheet | None = None) -> pd.DataFrame:
    """Summary statistics per outcome for the hedged desk P&L scatter."""
    cols = [
        "Issue",
        "Trajectoires",
        "Part (%)",
        "Niveau médian (%)",
        "P&L moyen (%)",
        "P&L médian (%)",
        "Écart type (%)",
    ]
    s = _scale(result.notional)
    levels = np.asarray(result.final_level_pct, dtype=np.float64)
    outcomes = np.asarray(result.outcome, dtype=object)
    pnl = s * np.asarray(result.pnl, dtype=np.float64)
    if levels.size == 0 or outcomes.size == 0 or levels.size != pnl.size:
        return pd.DataFrame(columns=cols)
    rows = []
    n_total = max(pnl.size, 1)
    for key, _ in _SCATTER_ORDER:
        mask = outcomes == key
        if not np.any(mask):
            continue
        p = pnl[mask]
        lv = levels[mask]
        rows.append(
            {
                "Issue": _outcome_label(key, ts),
                "Trajectoires": int(np.sum(mask)),
                "Part (%)": 100.0 * float(np.sum(mask)) / n_total,
                "Niveau médian (%)": float(np.median(lv)),
                "P&L moyen (%)": float(np.mean(p)),
                "P&L médian (%)": float(np.median(p)),
                "Écart type (%)": float(np.std(p)),
            }
        )
    return pd.DataFrame(rows, columns=cols)


def scatter_example(result: BacktestResult, ts: TermSheet | None = None) -> str:
    """The worst-P&L trajectory read with its outcome, final level and P&L."""
    s = _scale(result.notional)
    levels = np.asarray(result.final_level_pct, dtype=np.float64)
    outcomes = np.asarray(result.outcome, dtype=object)
    pnl = s * np.asarray(result.pnl, dtype=np.float64)
    if levels.size == 0 or outcomes.size == 0 or levels.size != pnl.size:
        return (
            f"P&L moyen du book{NNBSP}: "
            f"{fr_signed(s * result.mean, 2)}{NNBSP}% du nominal."
        )
    idx = int(np.argmin(pnl))
    key = str(outcomes[idx])
    label = _outcome_label(key, ts) if key in dict(_SCATTER_ORDER) else key
    return (
        f"Trajectoire la plus coûteuse ({label.lower()}){NNBSP}: niveau final à "
        f"{fr_num(float(levels[idx]), 1)}{NNBSP}% du fixing, P&L couvert de "
        f"{fr_signed(float(pnl[idx]), 2)}{NNBSP}% du nominal."
    )


# --- stress ----------------------------------------------------------------------------


def _shock_size(name: str, size: float) -> str:
    if name == "vol_parallel":
        return f"{fr_signed(size, 0)} pts"
    if name == "skew_steepen":
        return f"{fr_signed(size, 0)} pts"
    return f"{fr_signed(size, 0)}{NNBSP}%"


def stress_frame(
    raw: pd.DataFrame, shocks: Mapping[str, float], *, notional: float = 100.0
) -> pd.DataFrame:
    """The stress table in French, with the sense of the desk's net P&L."""
    s = _scale(notional)
    net = s * raw.net.to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "Choc": [SHOCK_LABELS[k] for k in raw.shock],
            "Taille": [_shock_size(k, float(shocks[k])) for k in raw.shock],
            "Δ note": s * raw.note_value_change.to_numpy(dtype=float),
            "Δ couverture": s * raw.hedge_value_change.to_numpy(dtype=float),
            "Net (desk)": net,
            "Sens": [
                "nul" if abs(v) < 5e-3 else ("gain" if v > 0 else "perte") for v in net
            ],
        }
    )


def stress_figure(
    raw: pd.DataFrame,
    shocks: Mapping[str, float],
    model: str | None = None,
    *,
    notional: float = 100.0,
) -> go.Figure:
    """Horizontal diverging bar chart of instantaneous shocks: −Δ note, +Δ couverture, Net desk."""
    s = _scale(notional)
    y_labels = [
        f"{SHOCK_LABELS[k]} ({_shock_size(k, float(shocks[k]))})" for k in raw.shock
    ]
    d_note = -s * raw.note_value_change.to_numpy(dtype=float)
    d_hedge = s * raw.hedge_value_change.to_numpy(dtype=float)
    net = s * raw.net.to_numpy(dtype=float)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=d_note,
            y=y_labels,
            orientation="h",
            name="−Δ note",
            marker=viz.bar_marker(viz.color_for("−Δ note")),
            hovertemplate=viz.hovertemplate(
                f"%{{x:.2f}}{NNBSP}% du nominal", name="−Δ note"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            x=d_hedge,
            y=y_labels,
            orientation="h",
            name="+Δ couverture",
            marker=viz.bar_marker(viz.color_for("+Δ couverture")),
            hovertemplate=viz.hovertemplate(
                f"%{{x:.2f}}{NNBSP}% du nominal", name="+Δ couverture"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=net,
            y=y_labels,
            mode="markers",
            name="Net desk",
            marker=viz.marker_style(
                viz.color_for("Net desk"), size=10, symbol="diamond"
            ),
            hovertemplate=viz.hovertemplate(
                f"%{{x:.2f}}{NNBSP}% du nominal", name="Net desk"
            ),
        )
    )
    fig.add_vline(
        x=0.0,
        line={"color": viz.INK_SECONDARY, "width": 1, "dash": "solid"},
        layer="below",
    )
    fig.add_annotation(
        x=0.0,
        y=1.03,
        xref="x",
        yref="paper",
        text="Équilibre",
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        font={"color": viz.INK_SECONDARY, "size": 11},
        bgcolor=viz.SURFACE,
    )
    worst_idx = int(np.argmax(np.abs(net)))
    worst_name = SHOCK_LABELS[str(raw.shock.iloc[worst_idx])].lower()
    worst_net = float(net[worst_idx])
    where = f" sous {model}" if model else ""
    prefix = "Pire choc" if worst_net <= 0 else "Choc dominant"
    layout = viz.base_layout(
        f"{prefix}{NNBSP}: {worst_name} ({fr_signed(worst_net, 2)}{NNBSP}%)",
        f"Repricing à t = 0{where}, en{NNBSP}% du nominal",
        "Impact sur le P&L (% du nominal)",
        "",
        height=330,
        legend=True,
        hovermode="y unified",
    )
    layout["margin"]["t"] = 96
    layout["barmode"] = "relative"
    layout["xaxis"]["showgrid"] = True
    layout["yaxis"]["autorange"] = "reversed"
    layout["yaxis"]["showgrid"] = False
    pos_sum = np.maximum(0.0, d_note) + np.maximum(0.0, d_hedge)
    neg_sum = np.minimum(0.0, d_note) + np.minimum(0.0, d_hedge)
    x_lo = min(0.0, float(neg_sum.min()), float(net.min()))
    x_hi = max(0.0, float(pos_sum.max()), float(net.max()))
    pad = 0.14 * ((x_hi - x_lo) or 1.0)
    layout["xaxis"]["range"] = [x_lo - pad, x_hi + pad]
    legend_right(layout, title="<b>Effet</b>")
    fig.update_layout(**layout)
    return fig


def stress_example(
    raw: pd.DataFrame, shocks: Mapping[str, float], *, notional: float = 100.0
) -> str:
    """The largest net-impact shock read with −Δ note, +Δ couverture and Net desk."""
    sc = _scale(notional)
    net = sc * raw.net.to_numpy(dtype=float)
    idx = int(np.argmax(np.abs(net)))
    s = str(raw.shock.iloc[idx])
    size = _shock_size(s, float(shocks[s]))
    dn = -sc * float(raw.note_value_change.iloc[idx])
    dh = sc * float(raw.hedge_value_change.iloc[idx])
    return (
        f"{SHOCK_LABELS[s]} ({size}){NNBSP}: la note donne {fr_signed(dn, 2)}{NNBSP}%, "
        f"la couverture {fr_signed(dh, 2)}{NNBSP}%, soit un net desk de "
        f"{fr_signed(float(net[idx]), 2)}{NNBSP}% du nominal."
    )


# --- model-risk matrix -------------------------------------------------------------


def _diagonal_wins(mat: pd.DataFrame) -> bool:
    return all(mat.loc[c, c] <= mat[c].min() + 1e-12 for c in mat.columns)


def _matrix_title(mat: pd.DataFrame) -> str:
    """Takeaway of the matrix, read by column (a sheet can flip it). Beyond two
    models there is no single « other » hedge: the title counts the worlds
    whose own hedge wins."""
    if len(mat.columns) == 1:
        return f"La couverture {mat.columns[0]} dans son propre monde"
    if _diagonal_wins(mat):
        return "Chaque monde préfère sa propre couverture"
    for row in mat.index:
        if all(mat.loc[row, c] <= mat[c].min() + 1e-12 for c in mat.columns):
            return f"La couverture {row} gagne partout"
    n = len(mat.columns)
    if n == 2:
        return "Chaque monde préfère l’autre couverture"
    wins = sum(mat.loc[c, c] <= mat[c].min() + 1e-12 for c in mat.columns)
    if wins == 0:
        return "Aucun monde ne préfère sa propre couverture"
    return f"Le bon modèle gagne dans {wins} monde{'s' if wins > 1 else ''} sur {n}"


def matrix_figure(mat: pd.DataFrame, mode: str) -> go.Figure:
    """Std of the hedged P&L, rows = build model, columns = replay model."""
    z = mat.to_numpy(dtype=float)
    x, y = list(mat.columns), list(mat.index)
    style = viz.heatmap_style(signed=False, colorbar_title="Écart type (% nominal)")
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x,
            y=y,
            zmin=float(z.min()),
            zmax=float(z.max()),
            hovertemplate=viz.hovertemplate(
                f"%{{z:.2f}}{NNBSP}% du nominal",
                context="construit sous %{y}, rejoué sous %{x}",
            ),
            **style,
        )
    )
    mid = 0.5 * (float(z.min()) + float(z.max()))
    for i, row in enumerate(y):
        for j, col in enumerate(x):
            v = float(z[i, j])
            fig.add_annotation(
                x=col,
                y=row,
                text=fr_num(v, 2),
                showarrow=False,
                font={"color": viz.WHITE if v > mid else viz.INK, "size": 13},
            )
    title = _matrix_title(mat)
    layout = viz.base_layout(
        title,
        f"Écart type du P&L couvert · {MODE_LABELS[mode].lower()}",
        "Modèle de rejeu (le monde)",
        "Modèle de construction",
        height=360,
    )
    layout["yaxis"]["autorange"] = "reversed"
    layout["yaxis"]["showgrid"] = False
    fig.update_layout(**layout)
    return fig


def matrix_table(mat: pd.DataFrame) -> pd.DataFrame:
    """The matrix as one row per (build, replay) pair."""
    return pd.DataFrame(
        [
            {
                "Construction": build,
                "Rejeu": replay,
                "Écart type (% nominal)": float(mat.loc[build, replay]),
            }
            for build in mat.index
            for replay in mat.columns
        ]
    )


def matrix_example(mat: pd.DataFrame) -> str:
    """One off-diagonal cell of the last world, read against its diagonal."""
    world = mat.columns[-1]
    build = next((b for b in mat.index if b != world), mat.index[0])
    off, own = float(mat.loc[build, world]), float(mat.loc[world, world])
    return (
        f"Cellule construite sous {build}, rejouée sous {world}{NNBSP}: écart type "
        f"{fr_num(off, 2)}{NNBSP}% du nominal, contre {fr_num(own, 2)}{NNBSP}% pour "
        f"la couverture construite sous {world}, dans le même monde."
    )
