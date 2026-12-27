"""
Charts of the « Structurer » tab
================================

Pure figure builders (no Streamlit): bricks waterfall and its issuer cascade
(cost of replication, funding, estimated value, margin, issue price),
redemption profile at maturity, the
outcomes of the note (called at a date, par or loss at maturity) and the
investor's annualised-return histogram, each with the data frame of its
table-view twin. Chrome, colours and hover text come from ``charts/viz``.

The ``*_example`` builders read ONE point of a chart as drawn (the largest
bar, the barrier, the option brick) in a French sentence, shown under it.

Colour decisions (dataviz-spec Ruling R24)
------------------------------------------
- Waterfall: the three priced bricks are coloured by sign. Blue adds value for
  the investor, red removes it, and the subtitle says so. Totals (« Valeur
  modèle », « Nominal ») and the issuer margin, a closing brick that is
  ``notional − value`` and not a priced brick, use the neutral ink whatever
  their sign. The waterfall is drawn as floating bars (``base``) because a
  Plotly ``Waterfall`` trace colours every relative brick by its sign.
- Redemption profile: the branches are scenarios of one note, so they use
  neutral inks, solid for « Sans touche » and dashed for « Touchée ». Model
  hues stay free for the model-coloured call bars on the same screen.
- Issuer cascade: same rule as the waterfall. The funding brick is coloured by
  sign (it removes value), the cost of replication, the estimated value, the
  margin and the issue price are neutral.
- Return histogram: the model hue, the bins of negative return in the warm
  pole, the displayed coupon as a reference line.
- Outcomes: the calls in the model hue on a light tint of it (the early-call
  zone), the par redemption neutral on a neutral tint (the maturity zone), the
  capital loss in the warm pole.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.anatomy import option_brick_meta
from streamlit_app.replication.charts.journeys import (
    format_period_tick,
    rgba,
)
from streamlit_app.replication.charts.viz.layout import DEFAULT_PLOT_PX
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_pct_trim,
    fr_signed,
    fr_years,
)
from streamlit_app.replication.services.termsheet import (
    PROFILE_HIT,
    PROFILE_INTACT,
    PROFILE_PLAIN,
    TermSheet,
)

__all__ = [
    "OUTCOME_FORMATS",
    "PAYOFF_FORMATS",
    "RETURN_FORMATS",
    "issuer_waterfall_figure",
    "issuer_waterfall_table",
    "outcome_example",
    "outcome_figure",
    "outcome_table",
    "payoff_example",
    "payoff_figure",
    "payoff_table",
    "return_histogram_figure",
    "return_histogram_table",
    "waterfall_example",
    "waterfall_figure",
    "waterfall_table",
]

MARGIN_LABEL = "Marge<br>nominal −<br>valeur"
_PCT_NOMINAL = "% du nominal"
_WATERFALL_LABELS = (
    "Zéro-<br>coupon",
    "Coupons",
    "Options",
    "Valeur<br>modèle",
    MARGIN_LABEL,
    "Nominal",
)
# Balanced bar width for the full-width waterfall layout.
_WATERFALL_SLOT_FILL = 0.50
_PROFILE_TABLE_STEP = 10.0  # % of the initial spot between table rows


def _years(t: float) -> str:
    """A date shown to two decimals: a monthly ``1/6`` reads « 0,17 an »."""
    return fr_years(round(float(t), 2))


# --- waterfall --------------------------------------------------------------------


def _waterfall_values(bricks: dict[str, float], notional: float) -> list[float]:
    scale = 100.0 / float(notional)
    zero = scale * float(bricks["Zéro-coupon"])
    coupons = scale * float(bricks["Coupons"])
    options = scale * float(bricks["Options"])
    value = zero + coupons + options
    margin = scale * float(bricks["Marge émetteur"])
    return [zero, coupons, options, value, margin, 100.0]


def _signed(value: float) -> str:
    return fr_signed(value)


def _floating_bars(
    labels: tuple[str, ...],
    y: list[float],
    base: list[float],
    colors: list[str],
    text: list[str],
    title: str,
    subtitle: str,
    *,
    highlight_index: int | None = None,
    par_line: float | None = None,
    par_label: str = "",
    phases: tuple[tuple[float, float, str, bool], ...] = (),
) -> go.Figure:
    """Floating-bar waterfall: each bar sits on ``base``, hairlines join them."""
    line_colors: str | list[str] = viz.SURFACE
    if highlight_index is not None:
        line_colors = [
            viz.INK if i == highlight_index else viz.SURFACE for i in range(len(labels))
        ]
    line_widths = [
        2.0 if i == highlight_index else (0.5 if abs(v) < 2.0 else 2.0)
        for i, v in enumerate(y)
    ]
    fig = go.Figure(
        go.Bar(
            x=list(labels),
            y=y,
            base=base,
            meta="waterfall",
            width=_WATERFALL_SLOT_FILL,
            marker={
                "color": colors,
                "line": {"color": line_colors, "width": line_widths},
            },
            text=text,
            textposition="outside",
            textfont={"color": viz.INK, "size": 12, "family": viz.MONO_FAMILY},
            cliponaxis=False,
            constraintext="none",
            hovertemplate=viz.hovertemplate("%{y:.2f}", _PCT_NOMINAL, context="%{x}"),
        )
    )
    # Subtle phase bands and top stage labels (e.g. 1. Réplication / 2. Financement / 3. Marge).
    for x0, x1, phase_label, shaded in phases:
        if shaded:
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor=viz.fill_color(viz.INK_MUTED, 0.045),
                line_width=0,
                layer="below",
            )
        fig.add_annotation(
            x=0.5 * (x0 + x1),
            y=1.04,
            xref="x",
            yref="paper",
            text=f"<b>{phase_label}</b>",
            showarrow=False,
            yanchor="bottom",
            font={"color": viz.INK_MUTED, "size": 11},
        )
    # Hairline connectors from each bar end to the start of the next bar.
    half = _WATERFALL_SLOT_FILL / 2.0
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
    if par_line is not None:
        fig.add_hline(
            y=par_line,
            line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
            layer="below",
        )
        # Keep the par label clear of the first bar's value label when close to 100 %.
        near_first = bool(ends) and abs(ends[0] - par_line) < 10.0
        fig.add_annotation(
            x=len(labels) - 0.54 if near_first else -0.46,
            y=par_line,
            text=par_label,
            showarrow=False,
            xanchor="right" if near_first else "left",
            yanchor="bottom",
            yshift=18 if near_first else 4,
            font={"color": viz.INK_MUTED, "size": 11},
            bgcolor=viz.SURFACE,
        )
    layout = viz.base_layout(
        title,
        subtitle,
        "Composante de la note",
        f"Montant ({_PCT_NOMINAL})",
        height=490 if phases else viz.CHART_HEIGHT,
    )
    if phases:
        layout["margin"]["t"] = layout["margin"]["t"] + 26
    low = min(0.0, *ends)
    high = max(*ends, *base, par_line or 0.0)
    layout["yaxis"]["range"] = [low, high * 1.16]
    layout["xaxis"]["tickangle"] = 0
    layout["xaxis"]["title"]["standoff"] = 14
    layout["xaxis"]["tickfont"]["color"] = viz.INK_SECONDARY
    fig.update_layout(**layout)
    return fig


def _sign_colors(values: list[float]) -> list[str]:
    return [viz.DIVERGING_COOL if v >= 0 else viz.DIVERGING_WARM for v in values]


def waterfall_figure(bricks: dict[str, float], notional: float) -> go.Figure:
    """Zéro-coupon, coupons and options up to the model value, then the margin.

    The margin is ``notional − value``: not a priced brick, it closes the gap
    between the model value and the issue price at par.
    """
    zero, coupons, options, value, margin, par = _waterfall_values(bricks, notional)
    y = [zero, coupons, options, value, margin, par]
    text = [
        fr_num(zero),
        _signed(coupons),
        _signed(options),
        f"<b>{fr_num(value)}</b>",
        _signed(margin),
        f"<b>{fr_num(par)}</b>",
    ]
    return _floating_bars(
        _WATERFALL_LABELS,
        y,
        [0.0, zero, zero + coupons, 0.0, value, 0.0],
        _sign_colors(y[:3]) + [viz.TOTAL_FILL] * 3,
        text,
        f"Valeur modèle {fr_pct(value / 100.0, 2)}, marge {fr_pct(margin / 100.0, 2)}",
        f"Composantes de la note, en {_PCT_NOMINAL}<br>"
        f"bleu{NNBSP}: ajoute de la valeur, rouge{NNBSP}: en retire",
    )


# --- issuer cascade ----------------------------------------------------------------


_ISSUER_LABELS = (
    "Zéro-<br>coupon",
    "Coupons",
    "Options",
    "Coût de<br>réplication",
    "Finan-<br>cement",
    "Valeur<br>estimée",
    "Marge<br>émetteur",
    "Prix<br>d’émission",
)
_ISSUER_TABLE_LABELS = (
    "Zéro-coupon",
    "Coupons",
    "Options",
    "Coût de réplication (taux sans risque)",
    "Financement émetteur",
    "Valeur estimée",
    "Marge émetteur",
    "Prix d’émission",
)


def _issuer_breakdown(
    bricks: dict[str, float],
    issue_price: float,
    funding: float,
    option_bricks: dict[str, float] | None = None,
    has_coupons: bool | None = None,
    barrier_monitoring: str = "continuous",
) -> tuple[tuple[str, ...], tuple[str, ...], list[float], list[float], int]:
    """Return ``(bar_labels, table_labels, values, bases, cost_idx)`` for the cascade.

    When ``option_bricks`` is ``None`` the original 8-bar layout is returned
    unchanged. When provided, ``Options`` is split into its signed economic
    legs (e.g. ``Rappel anticipé`` and ``Put KI vendu`` on a Phoenix, or
    ``Call acheté`` and ``Call plafond vendu`` on a capped CPN) and the zero
    coupons bar is omitted on notes without coupons.
    """
    scale = 100.0 / float(issue_price)
    zero = scale * float(bricks["Zéro-coupon"])
    coupons = scale * float(bricks["Coupons"])
    options = scale * float(bricks["Options"])
    fund = scale * float(funding)
    par = 100.0
    cost = zero + coupons + options
    estimated = cost - fund
    margin = par - estimated

    if not option_bricks:
        values = [zero, coupons, options, cost, -fund, estimated, margin, par]
        bases = [0.0, zero, zero + coupons, 0.0, cost, 0.0, estimated, 0.0]
        return _ISSUER_LABELS, _ISSUER_TABLE_LABELS, values, bases, 3

    bar_labels: list[str] = ["Zéro-<br>coupon"]
    table_labels: list[str] = ["Zéro-coupon"]
    rep_values: list[float] = [zero]
    for key, val in option_bricks.items():
        short_lbl, full_lbl, _ = option_brick_meta(
            key, barrier_monitoring=barrier_monitoring
        )
        bar_labels.append(short_lbl)
        table_labels.append(full_lbl)
        rep_values.append(scale * float(val))
    show_coupons = has_coupons if has_coupons is not None else abs(coupons) > 1e-12
    if show_coupons:
        bar_labels.append("Coupons")
        table_labels.append("Coupons")
        rep_values.append(coupons)

    cost_idx = len(rep_values)
    bases = []
    running = 0.0
    for val in rep_values:
        bases.append(running)
        running += val

    bar_labels.extend(
        [
            "Coût de<br>réplication",
            "Finan-<br>cement",
            "Valeur<br>estimée",
            "Marge<br>émetteur",
            "Prix<br>d’émission",
        ]
    )
    table_labels.extend(
        [
            "Coût de réplication (taux sans risque)",
            "Financement émetteur",
            "Valeur estimée",
            "Marge émetteur",
            "Prix d’émission",
        ]
    )
    values = [*rep_values, cost, -fund, estimated, margin, par]
    bases.extend([0.0, cost, 0.0, estimated, 0.0])
    return tuple(bar_labels), tuple(table_labels), values, bases, cost_idx


def issuer_waterfall_figure(
    bricks: dict[str, float],
    issue_price: float,
    funding: float,
    spread_bp: float,
    *,
    option_bricks: dict[str, float] | None = None,
    has_coupons: bool | None = None,
    barrier_monitoring: str = "continuous",
) -> go.Figure:
    """From the bricks to the issue price, through the issuer's funding.

    Zéro-coupon + option leg(s) + coupons make the cost of replication (risk-free
    rate). Minus the funding advantage it gives the estimated value, plus the
    issuer margin the issue price. Totals and the closing margin are neutral,
    the priced bricks and the funding are coloured by sign.
    """
    labels, _, values, base, cost_idx = _issuer_breakdown(
        bricks,
        issue_price,
        funding,
        option_bricks,
        has_coupons,
        barrier_monitoring,
    )
    rep_vals = values[:cost_idx]
    cost, minus_funding, estimated, margin, price = values[cost_idx:]
    colors = (
        _sign_colors(rep_vals)
        + [viz.TOTAL_FILL]
        + _sign_colors([minus_funding])
        + [viz.TOTAL_FILL] * 3
    )
    text = [
        fr_num(rep_vals[0]),
        *(_signed(v) for v in rep_vals[1:]),
        f"<b>{fr_num(cost)}</b>",
        _signed(minus_funding),
        f"<b>{fr_num(estimated)}</b>",
        _signed(margin),
        f"<b>{fr_num(price)}</b>",
    ]
    return _floating_bars(
        labels,
        values,
        base,
        colors,
        text,
        f"Valeur estimée {fr_pct(estimated / 100.0, 2)}, "
        f"marge {fr_pct(margin / 100.0, 2)}",
        f"En {_PCT_NOMINAL}, financement à {fr_num(spread_bp, 0)}{NNBSP}pb<br>"
        f"bleu{NNBSP}: ajoute de la valeur, rouge{NNBSP}: en retire",
        highlight_index=cost_idx + 2,
        par_line=price,
        par_label=f"Prix d’émission {fr_num(price, 0)}{NNBSP}%",
        phases=(
            (-0.45, cost_idx + 0.45, "1. Réplication sans risque", False),
            (cost_idx + 0.55, cost_idx + 2.45, "2. Financement", True),
            (cost_idx + 2.55, cost_idx + 4.45, "3. Marge et émission", False),
        ),
    )


def issuer_waterfall_table(
    bricks: dict[str, float],
    issue_price: float,
    funding: float,
    *,
    option_bricks: dict[str, float] | None = None,
    has_coupons: bool | None = None,
    barrier_monitoring: str = "continuous",
) -> pd.DataFrame:
    """Plotted values of the issuer cascade."""
    _, table_labels, values, _, _ = _issuer_breakdown(
        bricks,
        issue_price,
        funding,
        option_bricks,
        has_coupons,
        barrier_monitoring,
    )
    return pd.DataFrame(
        {
            "Composante": list(table_labels),
            f"Montant ({_PCT_NOMINAL})": values,
        }
    )


def waterfall_table(bricks: dict[str, float], notional: float) -> pd.DataFrame:
    """Plotted values of the waterfall."""
    labels = [
        lab.replace("-<br>", "-").replace("<br>", " ") for lab in _WATERFALL_LABELS
    ]
    return pd.DataFrame(
        {
            "Composante": labels,
            f"Montant ({_PCT_NOMINAL})": _waterfall_values(bricks, notional),
        }
    )


# --- redemption profile ----------------------------------------------------------


_BRANCH_NAMES = {PROFILE_INTACT: "Sans touche", PROFILE_HIT: "Touchée"}


def _branch(name: str) -> str:
    """Short display name of a profile branch (one « Barrière KI » per chart)."""
    return _BRANCH_NAMES.get(name, name)


def _payoff_titles(ts: TermSheet) -> tuple[str, str]:
    if ts.kind == "capital_protected":
        cap = "sans plafond" if ts.cap is None else f"plafond {fr_pct(ts.cap, 0)}"
        return (
            f"Capital protégé, {fr_pct_trim(ts.participation_rate)} de la hausse",
            f"Remboursement du capital à maturité, {cap}",
        )
    return (
        "Sous la barrière, le capital suit l’indice",
        "Remboursement du capital à maturité (hors coupons)",
    )


def payoff_figure(
    levels: np.ndarray, profile: dict[str, np.ndarray], ts: TermSheet
) -> go.Figure:
    """Capital repaid at maturity against the final level of the underlying.

    Branches differ by ink, dash and a direct label, never by colour alone.
    Both branches pay 100 above the initial level, so the touched branch is
    labelled at its left end and the other at the start of its plateau, where
    they separate. A single series is labelled at its right end.
    """
    x = 100.0 * np.asarray(levels)
    fig = go.Figure()
    for raw, values in profile.items():
        name = _branch(raw)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=values,
                mode="lines",
                name=name,
                line=viz.line_style(viz.color_for(name), viz.dash_for(name)),
                hovertemplate=viz.hovertemplate("%{y:.1f}", _PCT_NOMINAL, name=name),
            )
        )
    several = len(profile) >= 2
    for raw, values in profile.items():
        finite = np.flatnonzero(np.isfinite(values))
        if finite.size == 0:
            continue
        hit = raw == PROFILE_HIT
        if not several:
            i = int(finite[-1])
        elif hit:
            i = int(finite[0])
        else:  # start of the plateau: the boundary point can still read the hit value
            top = np.nanmax(values)
            i = int(finite[np.isclose(np.asarray(values)[finite], top)][0])
        text = fr_num(float(values[i]), 0) + NNBSP + "%"
        if not several:
            viz.direct_label(
                fig, float(x[i]), float(values[i]), text, xanchor="right", xshift=0
            )
            continue
        viz.direct_label(
            fig,
            float(x[i]),
            float(values[i]),
            # Two lines keep the touched label clear of the barrier line.
            f"{_branch(raw)}<br>{text}" if hit else f"{_branch(raw)} · {text}",
            yanchor="top" if hit else "bottom",
            yshift=-6 if hit else 6,
            xshift=8 if hit else 4,
            background=not hit,  # never hide the barrier line beside it
        )
    if ts.kind != "capital_protected":
        ki_prefix = (
            "Barrière KI (échéance) "
            if ts.barrier_monitoring == "maturity"
            else "Barrière KI "
        )
        viz.add_reference_line(
            fig,
            x=100.0 * ts.ki_barrier,
            label=ki_prefix + fr_pct(ts.ki_barrier, 0),
            position="top left",
        )
    elif ts.cap is not None:
        viz.add_reference_line(
            fig,
            x=100.0 * ts.cap,
            label="Plafond " + fr_pct(ts.cap, 0),
            position="bottom right",
        )
    title, subtitle = _payoff_titles(ts)
    layout = viz.base_layout(
        title,
        subtitle,
        "Niveau final S<sub>T</sub>/S<sub>0</sub> (% du spot initial)",
        f"Remboursement ({_PCT_NOMINAL})",
        legend=several,
        hovermode="x unified",
        hover_title=f"<b>niveau final %{{x:.0f}}{NNBSP}%</b>",
    )
    top = float(np.nanmax([np.nanmax(v) for v in profile.values()]))
    layout["yaxis"]["range"] = [0.0, top * 1.18]
    layout["xaxis"]["range"] = [float(x[0]), float(x[-1])]
    layout["xaxis"]["hoverformat"] = ".0f"
    layout["xaxis"]["showspikes"] = True
    layout["xaxis"]["spikecolor"] = viz.INK_MUTED
    layout["xaxis"]["spikethickness"] = 1
    layout["xaxis"]["spikedash"] = "solid"
    fig.update_layout(**layout)
    return fig


# Table-twin formats (components.table_view presets): the level grid is integral.
PAYOFF_FORMATS: dict[str, str] = {"Niveau final (% du spot initial)": "integer"}


def payoff_table(levels: np.ndarray, profile: dict[str, np.ndarray]) -> pd.DataFrame:
    """Profile values on a 10 % grid of the final level (blank: impossible state)."""
    x = 100.0 * np.asarray(levels)
    rows = np.flatnonzero(
        np.isclose(np.mod(x + 1e-9, _PROFILE_TABLE_STEP), 0.0, atol=1e-6)
    )
    data = {"Niveau final (% du spot initial)": np.round(x[rows], 6)}
    for name, values in profile.items():
        data[f"{_branch(name)} ({_PCT_NOMINAL})"] = np.asarray(values)[rows]
    return pd.DataFrame(data)


# --- note outcomes -------------------------------------------------------------------


_PROB_AXIS = "Probabilité (%)"
_OUTCOME_MAX_TICKS = 12  # dates labelled one by one (a quarterly 3-year note)
OUTCOME_FORMATS: dict[str, str] = {_PROB_AXIS: "percent:1"}


def _outcome_labels(times: np.ndarray, protected: bool) -> list[str]:
    """Compact call period ticks, followed by maturity outcomes."""
    par = "Pair ou +" if protected else "Pair"
    return [format_period_tick(float(t)) for t in times] + [par, "Perte"]


_OUTCOME_LABEL_FLOOR = 0.02  # a call bar of at least 2 % shows its value
_OUTCOME_HEADROOM = 1.35  # y range over the tallest bar: room for the zone headers
_CALL_TINT = 0.07  # opacity of the early-call zone (model hue)
_MATURITY_TINT = 0.13  # opacity of the maturity zone (neutral ink)
_NON_CALL_TINT = 0.14  # opacity of the non-call band (neutral ink, darker)
_X_LEFT = -0.75  # left edge of the category axis: room for the first value label
_LABEL_PX_PER_CHAR = 6.0  # width of one 10 px glyph, to fit « Non rappelable »


def _zone_header(
    fig: go.Figure, x: float, text: str, value: float, anchor: str
) -> None:
    """Zone header in ink at the top of the plot: name, then its total in bold."""
    fig.add_annotation(
        x=x,
        y=1.0,
        xref="x",
        yref="paper",
        text=f"{text}<br><b>{fr_pct(value, 1)}</b>",
        showarrow=False,
        xanchor=anchor,
        yanchor="top",
        xshift=6 if anchor == "left" else -6,
        yshift=-4,
        align=anchor,
        font={"color": viz.INK_SECONDARY, "size": 11},
    )


def _non_call_band(fig: go.Figure, n_out: int, n_slots: int) -> None:
    """Grey band over the dates where the note cannot be called yet.

    The label lies flat when the band is wide enough, upright otherwise.
    """
    fig.add_vrect(
        x0=_X_LEFT,
        x1=n_out - 0.5,
        fillcolor=rgba(viz.INK_MUTED, _NON_CALL_TINT),
        line_width=0,
        layer="below",
    )
    label = "Non rappelable"
    band_px = DEFAULT_PLOT_PX * n_out / max(n_slots, 1)
    flat = band_px >= _LABEL_PX_PER_CHAR * len(label) + 8
    fig.add_annotation(
        x=(n_out - 1) / 2.0,
        y=0.0,
        xref="x",
        yref="paper",
        text=label,
        showarrow=False,
        textangle=0 if flat else -90,
        xanchor="center",
        yanchor="bottom",
        yshift=6,
        font={"color": viz.INK_SECONDARY, "size": 10},
    )


def _outcome_hovers(
    times: np.ndarray, call_probs: np.ndarray, protected: bool, n_out: int
) -> list[str]:
    """One hover per bar: the call date and the running total of calls, then the
    two maturity outcomes."""
    cumul = np.cumsum(call_probs)
    hovers = []
    for i, t in enumerate(times):
        context = (
            f"Observation à {_years(t)}<br>Date non rappelable"
            if i < n_out
            else f"Rappel à {_years(t)}<br>"
            f"Cumul des rappels{NNBSP}: {fr_pct(float(cumul[i]), 1)}"
        )
        hovers.append(viz.hovertemplate("%{y:.1f}", "%", context=context))
    par = "Pair ou plus à l’échéance" if protected else "Pair à l’échéance"
    for context in (par, "Perte à l’échéance"):
        hovers.append(viz.hovertemplate("%{y:.1f}", "%", context=context))
    return hovers


def outcome_figure(
    times: np.ndarray,
    call_probs: np.ndarray,
    par: float,
    loss: float,
    model: str,
    *,
    protected: bool = False,
    first_call_time: float = 0.0,
    maturity: float | None = None,
) -> go.Figure:
    """Probability of each way the note ends: a call at each observation date,
    par at maturity, a capital loss at maturity (in the warm pole).

    Two tinted zones group the bars, each headed by its total: the early calls
    (model hue) and the two maturity outcomes (neutral). A grey band marks the
    dates before the first call date. The hover of a call date adds the running
    total of calls. A note without autocall (all calls zero) shows the two
    maturity bars only, without zones.
    """
    times = np.asarray(times, dtype=np.float64)
    call_probs = np.asarray(call_probs, dtype=np.float64)
    if maturity is not None and times.size:
        early_mask = times < maturity - 1e-6
        times, call_probs = times[early_mask], call_probs[early_mask]
    callable_ = bool(call_probs.sum() > 0.0)
    if not callable_:
        times, call_probs = times[:0], call_probs[:0]
    labels = _outcome_labels(times, protected)
    probs = np.append(call_probs, [par, loss])
    n_calls, n = call_probs.size, probs.size
    colors = [viz.color_for(model)] * n_calls + [viz.TOTAL_FILL, viz.DIVERGING_WARM]
    peak = int(np.argmax(call_probs)) if n_calls else -1
    dense = times.size > _OUTCOME_MAX_TICKS
    # Dates before the first call date: the note cannot be called there yet.
    n_out = int(np.sum(times < first_call_time - 1e-6)) if first_call_time > 1e-6 else 0

    # Values: the peak call in bold, the other calls of at least 2 % (sparse
    # schedules only), both maturity bars.
    shown = {peak} if dense else {peak, n - 2, n - 1}
    if not dense:
        shown |= {i for i, p in enumerate(call_probs) if p >= _OUTCOME_LABEL_FLOOR}
    text = [
        (f"<b>{fr_pct(p, 1)}</b>" if i == peak else fr_pct(p, 1)) if i in shown else ""
        for i, p in enumerate(probs)
    ]
    text_colors = [
        viz.INK if i in (peak, n - 2, n - 1) else viz.INK_SECONDARY for i in range(n)
    ]
    text_sizes = [12 if i in (peak, n - 2, n - 1) else 11 for i in range(n)]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=100.0 * probs,
            width=viz.capped_bar_width(np.arange(n, dtype=np.float64), span=float(n)),
            marker={"color": colors, "line": {"color": viz.SURFACE, "width": 2}},
            text=text,
            textposition="outside",
            textfont={"color": text_colors, "size": text_sizes},
            cliponaxis=False,
            constraintext="none",
            hovertemplate=_outcome_hovers(times, call_probs, protected, n_out),
        )
    )
    if dense:
        # On 60-date monthly charts Par and Loss sit 1 slot apart: stagger
        # vertically or anchor inside the right margin so Loss never clips.
        y_par = 100.0 * float(probs[n - 2])
        y_loss = 100.0 * float(probs[n - 1])
        fig.add_annotation(
            x=n - 2,
            y=y_par,
            text=fr_pct(float(probs[n - 2]), 1),
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            xshift=-3,
            yshift=4,
            font={"color": viz.INK, "size": 12},
        )
        fig.add_annotation(
            x=n - 1,
            y=y_loss,
            text=fr_pct(float(probs[n - 1]), 1),
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            yshift=18 if abs(y_loss - y_par) < 4.0 else 4,
            font={"color": viz.INK, "size": 12},
        )
    called = float(call_probs.sum())
    if callable_:
        # Early-call zone (model hue) and maturity zone (neutral), each headed
        # by its total, so the reader sees how the 100 % splits.
        fig.add_vrect(
            x0=n_out - 0.5 if n_out else _X_LEFT,
            x1=n_calls - 0.5,
            fillcolor=rgba(viz.color_for(model), _CALL_TINT),
            line_width=0,
            layer="below",
        )
        fig.add_vrect(
            x0=n_calls - 0.5,
            x1=n - 0.5,
            fillcolor=rgba(viz.INK_MUTED, _MATURITY_TINT),
            line_width=0,
            layer="below",
        )
        fig.add_vline(
            x=n_calls - 0.5,
            line={"color": viz.BASELINE, "width": 1},
            layer="below",
        )
        if n_out:
            _non_call_band(fig, n_out, n)
        _zone_header(fig, n_out - 0.5, "Rappel anticipé", called, "left")
        _zone_header(fig, n - 0.5, "À l’échéance", par + loss, "right")
    if callable_:
        title = f"Rappel dans {fr_pct(called, 1)}, perte dans {fr_pct(loss, 1)}"
    elif protected:
        title = f"Capital rendu dans {fr_pct(par, 1)} des cas"
    else:
        title = f"Au pair dans {fr_pct(par, 1)}, perte dans {fr_pct(loss, 1)}"
    x_title = "Périodes de rappel, puis échéance" if callable_ else "Issue à l’échéance"
    layout = viz.base_layout(
        title,
        f"Probabilité de chaque issue ({model}), total 100{NNBSP}%",
        x_title,
        _PROB_AXIS,
    )
    layout["xaxis"]["type"] = "category"
    layout["xaxis"]["tickangle"] = 0
    # A little room left of the first bar, so its value label clears the y axis.
    layout["xaxis"]["range"] = [_X_LEFT, n + (0.6 if dense else -0.5)]
    if dense:
        layout["margin"]["r"] = max(layout["margin"]["r"], 44)
    if times.size > _OUTCOME_MAX_TICKS:
        # Dense monthly schedules: keep first call date (if > 0) + whole years + maturity bars.
        keep_mask = np.isclose(times, np.round(times), atol=1e-6)
        if first_call_time > 1e-6:
            i_fc = int(np.argmin(np.abs(times - first_call_time)))
            if abs(float(times[i_fc]) - first_call_time) < 0.05:
                keep_mask[i_fc] = True
        keep_mask[-3:] = False  # room for « Pair » and « Perte »
        ticks = [lab for lab, keep in zip(labels, keep_mask, strict=False) if keep]
        ticks += labels[-2:]
        tick_text = [*ticks[:-1], "<br>" + ticks[-1]]
        layout["xaxis"].update(tickmode="array", tickvals=ticks, ticktext=tick_text)
    top = float(probs.max(initial=0.0))
    headroom = _OUTCOME_HEADROOM if callable_ else 1.18
    layout["yaxis"]["range"] = [0.0, max(5.0, 100.0 * headroom * top)]
    fig.update_layout(**layout)
    return fig


def outcome_table(
    times: np.ndarray,
    call_probs: np.ndarray,
    par: float,
    loss: float,
    *,
    protected: bool = False,
    first_call_time: float = 0.0,
    maturity: float | None = None,
) -> pd.DataFrame:
    """Plotted values of the outcome bars (calls labelled by their date)."""
    times = np.asarray(times, dtype=np.float64)
    call_probs = np.asarray(call_probs, dtype=np.float64)
    if maturity is not None and times.size:
        early_mask = times < maturity - 1e-6
        times, call_probs = times[early_mask], call_probs[early_mask]
    if call_probs.sum() <= 0.0:
        times, call_probs = times[:0], call_probs[:0]
    labels = [
        f"Observation à {_years(t)} (non rappelable)"
        if first_call_time > 1e-6 and float(t) < first_call_time - 1e-6
        else f"Rappel à {_years(t)}"
        for t in times
    ]
    labels += [
        "Pair ou plus à l’échéance" if protected else "Pair à l’échéance",
        "Perte à l’échéance",
    ]
    return pd.DataFrame(
        {
            "Issue": labels,
            _PROB_AXIS: 100.0 * np.append(call_probs, [par, loss]),
        }
    )


# --- examples: one point of each chart, read in words ------------------------------


_PAR = f"100{NNBSP}% du nominal"


def outcome_example(
    times: np.ndarray,
    call_probs: np.ndarray,
    par: float,
    loss: float,
    mean_loss: float,
    maturity: float,
    *,
    protected: bool = False,
) -> str:
    """The largest bar of ``outcome_figure``, its probability and what it pays."""
    call_probs = np.asarray(call_probs, dtype=np.float64)
    top_call = float(call_probs.max(initial=0.0))
    end = fr_years(maturity)
    if top_call >= max(par, loss) and top_call > 0.0:
        i = int(np.argmax(call_probs))
        return (
            f"{fr_pct(top_call, 1)} des trajectoires sont rappelées à "
            f"{_years(np.asarray(times)[i])}{NNBSP}: l’investisseur "
            f"récupère alors {_PAR} plus le coupon de la date."
        )
    if loss > par:
        kept = fr_pct(1.0 - mean_loss, 0) if np.isfinite(mean_loss) else "moins"
        return (
            f"{fr_pct(loss, 1)} des trajectoires finissent en perte à {end}"
            f"{NNBSP}: l’investisseur ne récupère alors en moyenne que {kept} du "
            "nominal."
        )
    paid = (
        "au moins le nominal protégé, plus la participation à la hausse"
        if protected
        else f"{_PAR}, plus les coupons versés"
    )
    return (
        f"{fr_pct(par, 1)} des trajectoires vont jusqu’à l’échéance de {end} sans "
        f"perte{NNBSP}: l’investisseur récupère {paid}."
    )


def waterfall_example(
    bricks: dict[str, float],
    kind: str,
    *,
    option_bricks: dict[str, float] | None = None,
    barrier_monitoring: str = "continuous",
    notional: float = 100.0,
) -> str:
    """The option leg(s) of the cascade, their sign and economic meaning."""
    scale = 100.0 / float(notional)
    put_name = (
        "put KI à maturité" if barrier_monitoring == "maturity" else "put down-and-in"
    )
    if option_bricks:
        if kind == "phoenix":
            put = scale * float(option_bricks.get("Put KI vendu", 0.0))
            early = scale * float(option_bricks.get("Rappel anticipé", 0.0))
            return (
                f"Le {put_name} vendu vaut {fr_signed(put)}{NNBSP}% (il finance "
                f"les coupons), tandis que le rappel anticipé ajoute "
                f"{fr_signed(early)}{NNBSP}% en remboursant le capital plus tôt."
            )
        if kind == "reverse_convertible":
            put = scale * float(option_bricks.get("Put KI vendu", bricks["Options"]))
            return (
                f"Le {put_name} vendu vaut {fr_signed(put)}{NNBSP}% du "
                "nominal\u202f: c’est la prime cédée par l’investisseur pour "
                "financer le coupon fixe."
            )
        c_long = scale * float(option_bricks.get("Call acheté", bricks["Options"]))
        if "Call plafond vendu" in option_bricks:
            c_short = scale * float(option_bricks["Call plafond vendu"])
            net = c_long + c_short
            return (
                f"Le call acheté vaut {fr_signed(c_long)}{NNBSP}% et le call au "
                f"plafond vendu réduit ce coût de {fr_signed(c_short)}{NNBSP}% "
                f"(option nette {fr_signed(net)}{NNBSP}%)."
            )
        return (
            f"Le call acheté vaut {fr_signed(c_long)}{NNBSP}% du nominal\u202f: "
            "il délivre la participation illimitée à la hausse."
        )

    options = scale * float(bricks["Options"])
    value = f"{fr_signed(options)}{NNBSP}% du nominal"
    if kind == "capital_protected":
        why = (
            "c’est le call plafonné que l’investisseur achète, il ajoute de la "
            "valeur à la note."
        )
    elif options < 0.0:
        why = (
            f"c’est le {put_name} que l’investisseur vend, il retire de la "
            "valeur à la note."
        )
    else:
        why = (
            "le rappel anticipé, qui rend le nominal plus tôt que le zéro-coupon, "
            f"pèse plus que le {put_name} vendu par l’investisseur."
        )
    return f"La composante Options vaut {value}{NNBSP}: {why}"


def _floor_tenth(level: float) -> float:
    """Largest multiple of 10 % strictly below ``level`` (at least 10 %)."""
    return max(0.1, float(np.ceil(10.0 * level - 1e-9) - 1.0) / 10.0)


def payoff_example(
    levels: np.ndarray, profile: dict[str, np.ndarray], ts: TermSheet
) -> str:
    """One level of the redemption profile: under the barrier, or at the cap."""
    x = np.asarray(levels, dtype=np.float64)
    if ts.kind == "capital_protected":
        level = ts.cap if ts.cap is not None else 1.5
        values = next(iter(profile.values()))
        where = ", au plafond" if ts.cap is not None else ""
        why = f"la note reverse {fr_pct_trim(ts.participation_rate)} de la hausse" + (
            ", jamais plus" if ts.cap is not None else ""
        )
    else:
        level = _floor_tenth(ts.ki_barrier)
        values = (
            profile[PROFILE_HIT] if PROFILE_HIT in profile else profile[PROFILE_PLAIN]
        )
        where = (
            ", sous la barrière européenne"
            if ts.barrier_monitoring == "maturity"
            else ", barrière touchée"
        )
        why = "sous la barrière, le capital suit l’indice"
    i = int(np.argmin(np.abs(x - level)))
    return (
        f"À un niveau final de {fr_pct(float(x[i]), 0)} du spot initial{where}, "
        f"le remboursement vaut {fr_num(float(values[i]), 0)}{NNBSP}% du "
        f"nominal{NNBSP}: {why}."
    )


# --- investor returns ----------------------------------------------------------------


_RETURN_AXIS = "Rendement annualisé (% par an)"
_RETURN_COLUMN = "Rendement annualisé, centre de classe (% par an)"
_SHARE_AXIS = "Part des trajectoires (%)"
RETURN_FORMATS: dict[str, str] = {_RETURN_COLUMN: "percent:2", _SHARE_AXIS: "percent:2"}


def return_histogram_figure(
    edges: np.ndarray,
    shares: np.ndarray,
    mean_return: float,
    coupon_rate: float | None,
    model: str,
) -> go.Figure:
    """Histogram of the simple annualised return, the loss zone in red.

    A bin lies in the loss zone when its right edge is at or below zero (zero
    is an edge whenever the returns straddle it, see ``services.investor``).
    The displayed coupon is a reference line: the gap between the coupon and
    the returns shows at a glance.
    """
    edges = 100.0 * np.asarray(edges, dtype=np.float64)
    shares = 100.0 * np.asarray(shares, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    span = float(edges[-1] - edges[0])
    colors = [
        viz.DIVERGING_WARM if right <= 1e-9 else viz.color_for(model)
        for right in edges[1:]
    ]
    fig = go.Figure(
        go.Bar(
            x=centers,
            y=shares,
            width=viz.capped_bar_width(centers, span=span, fill=0.9),
            marker={"color": colors, "line": {"color": viz.SURFACE, "width": 1}},
            hovertemplate=viz.hovertemplate(
                "%{y:.2f}", "%", context="Rendement %{x:.2f}" + NNBSP + "% par an"
            ),
        )
    )
    if coupon_rate is not None and coupon_rate > 0.0:
        viz.add_reference_line(
            fig,
            x=100.0 * coupon_rate,
            label="Coupon affiché " + fr_pct(coupon_rate, 2),
            position="top left",
        )
    has_neg = any(
        right <= 1e-9 and share > 0.0
        for right, share in zip(edges[1:], shares, strict=True)
    )
    subtitle = f"Rendement annualisé simple ({model}), par trajectoire"
    if has_neg:
        subtitle += f"<br>rouge{NNBSP}: rendement négatif"
    layout = viz.base_layout(
        f"Rendement moyen {fr_pct(mean_return, 1)} par an",
        subtitle,
        _RETURN_AXIS,
        _SHARE_AXIS,
    )
    pad = 0.02 * span
    layout["xaxis"]["range"] = [float(edges[0]) - pad, float(edges[-1]) + pad]
    layout["yaxis"]["range"] = [0.0, max(1.0, 1.15 * float(shares.max(initial=0.0)))]
    fig.update_layout(**layout)
    return fig


def return_histogram_table(edges: np.ndarray, shares: np.ndarray) -> pd.DataFrame:
    """Plotted values of the return histogram (bin centres, shares in %)."""
    edges = 100.0 * np.asarray(edges, dtype=np.float64)
    return pd.DataFrame(
        {
            _RETURN_COLUMN: 0.5 * (edges[:-1] + edges[1:]),
            _SHARE_AXIS: 100.0 * np.asarray(shares, dtype=np.float64),
        }
    )
