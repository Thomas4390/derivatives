"""
Payoffs of the note: the decomposed profile and the simulated payoffs
=====================================================================

Pure figure builders (no Streamlit), after the « P&L by DTE » chart of the
simulation app (``simulation/charts/pnl_analysis.render_pnl_by_dte``): a cloud
of simulated outcomes, its marginal histogram on the right, a time slider.

Left panel, the reference first:

- the bond (dotted, the capital it repays at maturity),
- the note's capital at maturity (thick ink, dashed when the barrier was
  touched), and between bond and note the option leg as a shaded band: the put
  sold by the investor of a barrier note (red, under the bond), the call bought
  by the holder of a capital protected note (teal, over the bond).

Then every simulated note as one point, all moving together in time: x is the
level of the underlying (held once the note has stopped, % of the fixing), y
what the investor has received so far (coupons plus capital, % of the
nominal, undiscounted), the colour its final outcome, an open circle while the
note is alive (a ★ once called early, when the call stars are on). Right panel, the histogram of what has been received, stacked
by outcome.

Play moves monthly from the start to maturity, every observation date
included: the cloud starts at (100, 0), spreads with the market, climbs by
the coupons, and a note jumps to its capital when it stops. At maturity the
points sit on the reference, raised by their coupons. The subtitle gives the
share of notes ended and the mean received so far, undiscounted: a mean of
flows, not the price.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import (
    OUTCOME_COLORS,
    PLAYER_BOTTOM_MARGIN,
    legend_right,
    path_alpha,
    player,
    rgba,
)
from streamlit_app.replication.charts.viz.tokens import TEAL
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_pct_trim,
    fr_years,
)
from streamlit_app.replication.services.journeys import (
    OUTCOMES,
    JourneyPool,
    outcome_label,
)
from streamlit_app.replication.services.termsheet import (
    PROFILE_HIT,
    PROFILE_INTACT,
    PROFILE_PLAIN,
    TermSheet,
)

__all__ = [
    "decomposition_example",
    "decomposition_table",
    "legs",
    "payoff_example",
    "payoff_figure",
]

_HEIGHT = 645
_BINS = 40
_MARKER = 6
_DOT_ALPHA = 0.6  # dot ink at opacity scale 1
_BAR_ALPHA = 0.78  # histogram ink at opacity scale 1
_PAYOFF_TITLE = "Ce que chaque note a rendu, au fil du temps"


def _pct(value: float, decimals: int = 1) -> str:
    return f"{fr_num(value, decimals)}{NNBSP}%"


def legs(
    ts: TermSheet, profile: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Bond and option leg of the capital repaid (note = bond + leg), the leg's
    name and colour."""
    if ts.kind == "capital_protected":
        note = profile[PROFILE_PLAIN]
        bond = np.full_like(note, 100.0 * ts.protection_level)
        cap = f", plafond {fr_pct(ts.cap, 0)}" if ts.cap is not None else ""
        name = f"Call acheté (participation {fr_pct_trim(ts.participation_rate)}{cap})"
        return bond, note - bond, name, TEAL
    if PROFILE_PLAIN in profile:
        note = profile[PROFILE_PLAIN]
        bond = np.full_like(note, 100.0)
        name = "Put européen + digital vendus (barrière à l’échéance)"
        return bond, note - bond, name, viz.STATUS["critical"]
    note = profile[PROFILE_HIT]
    bond = np.full_like(note, 100.0)
    name = "Put down-and-in vendu, si la barrière est touchée"
    return bond, note - bond, name, viz.STATUS["critical"]


def _reference_labels(
    fig: go.Figure,
    ts: TermSheet,
    x: np.ndarray,
    bond: np.ndarray,
    leg: np.ndarray,
    leg_name: str,
    profile: dict[str, np.ndarray],
) -> None:
    """Direct labels of the bond, the option band and the note's capital."""
    font = {"color": viz.INK_SECONDARY, "size": 11}

    def label(xv: float, yv: float, text: str, **kw) -> None:
        fig.add_annotation(
            x=xv,
            y=yv,
            text=text,
            showarrow=False,
            font=font,
            bgcolor=viz.SURFACE,
            row=1,
            col=1,
            **kw,
        )

    label(float(x[-1]), float(bond[-1]), "Obligation", xanchor="right", yanchor="top")
    if ts.kind == "capital_protected":
        i = int(np.argmin(np.abs(x - 125.0)))
        label(
            float(x[i]), float(bond[i] + leg[i] / 2.0), "Call acheté", xanchor="center"
        )
        return
    i = int(np.argmin(np.abs(x - 0.5 * (x[0] + 100.0 * ts.ki_barrier))))
    label(float(x[i]), float(bond[i] + leg[i] / 3.0), "Put vendu", xanchor="center")
    if PROFILE_PLAIN in profile:
        label(
            float(x[i]),
            float(profile[PROFILE_PLAIN][i]),
            "Capital à l’échéance",
            xanchor="left",
            yanchor="top",
            xshift=6,
            yshift=-4,
        )
        return
    j = int(np.argmin(np.abs(x - 0.5 * (100.0 * ts.ki_barrier + 100.0))))
    label(
        float(x[j]),
        float(profile[PROFILE_HIT][j]),
        "Capital si barrière touchée",
        xanchor="left",
        yanchor="top",
        xshift=6,
    )


_FRAMES_PER_YEAR = 12


def _frame_times(pool: JourneyPool) -> np.ndarray:
    """Monthly dates and every observation date, from 0 to maturity."""
    T = pool.maturity
    grid = np.linspace(0.0, T, max(2, round(_FRAMES_PER_YEAR * T)) + 1)
    return np.unique(np.round(np.concatenate([grid, pool.obs_times]), 10))


def _column(pool: JourneyPool, t: float) -> int:
    """Index of the drawing-grid column at or just before ``t``."""
    return max(int(np.searchsorted(pool.times, t + 1e-12)) - 1, 0)


def _progress_text(pool: JourneyPool, n: int, t: float) -> str:
    done = pool.stop_time[:n] <= t + 1e-12
    got = pool.received[:n, _column(pool, t)]
    return (
        f"À {fr_years(round(t, 2))}{NNBSP}: {fr_pct(float(done.mean()))} des notes "
        f"terminées, reçu moyen jusqu’ici {_pct(float(got.mean()), 1)} du nominal "
        "(non actualisé, ce n’est pas le prix)"
    )


def payoff_figure(
    ts: TermSheet,
    pool: JourneyPool,
    n: int,
    levels: np.ndarray,
    profile: dict[str, np.ndarray],
    *,
    show_stars: bool = False,
    opacity_scale: float = 1.0,
) -> go.Figure:
    """Decomposed profile, simulated payoffs and their histogram, by date.

    ``show_stars`` draws a ★ in place of the dot of every note called early,
    from its call date on. ``opacity_scale`` scales the ink of the dots and bars.
    """
    outcomes = OUTCOMES[ts.kind]
    dot_alpha = path_alpha(opacity_scale, _DOT_ALPHA)
    bar_alpha = path_alpha(opacity_scale, _BAR_ALPHA)
    called = pool.stop_time[:n] < pool.maturity - 1e-9
    stars = show_stars and bool(np.any(called))
    x = 100.0 * np.asarray(levels)
    bond, leg, leg_name, leg_color = legs(ts, profile)
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.8, 0.2],
        shared_yaxes=True,
        horizontal_spacing=0.02,
    )
    # Reference: bond, then the note on the leg's side, the band between them.
    fig.add_trace(
        go.Scatter(
            x=x,
            y=bond,
            mode="lines",
            name="Obligation zéro-coupon",
            showlegend=False,
            line=viz.line_style(viz.INK_MUTED, "dot"),
            hovertemplate=viz.hovertemplate(
                "%{y:.1f}", "% du nominal", name="Obligation"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=bond + leg,
            mode="lines",
            name=leg_name,
            showlegend=False,
            line={"color": rgba(leg_color, 0.0), "width": 0},
            fill="tonexty",
            fillcolor=rgba(leg_color, 0.16),
            hovertemplate=viz.hovertemplate(
                "%{customdata:.1f}", "% du nominal", name=leg_name
            ),
            customdata=leg,
        ),
        row=1,
        col=1,
    )
    if PROFILE_PLAIN in profile:
        notes = [("Capital de la note", profile[PROFILE_PLAIN], "solid")]
    else:
        notes = [
            ("Capital, barrière jamais touchée", profile[PROFILE_INTACT], "solid"),
            ("Capital, barrière touchée", profile[PROFILE_HIT], "dash"),
        ]
    for name, y, dash in notes:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=name,
                showlegend=False,
                line={**viz.line_style(viz.INK, dash), "width": 2.5},
                hovertemplate=viz.hovertemplate("%{y:.1f}", "% du nominal", name=name),
            ),
            row=1,
            col=1,
        )
    _reference_labels(fig, ts, x, bond, leg, leg_name, profile)
    n_ref = len(fig.data)
    present = [k for k in range(len(outcomes)) if np.any(pool.outcome[:n] == k)]
    got_all = pool.received[:n]
    edges = np.linspace(
        min(0.0, float(got_all.min())), float(got_all.max()) + 1.0, _BINS + 1
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_w = float(edges[1] - edges[0])

    def data_at(t: float) -> list[dict]:
        """Every note at ``t``: its level (held at its stop) and what it has
        paid so far, plus pre-binned horizontal bar counts for smooth playback."""
        c = _column(pool, t)
        x_now = pool.levels_held[:n, c]
        y_now = got_all[:, c]
        alive = pool.stop_time[:n] > t + 1e-12
        out = []
        symbol = np.where(alive, "circle-open", "circle")
        size: int | np.ndarray = _MARKER
        if stars:
            star = called & ~alive
            symbol = np.where(star, "star", symbol)
            size = np.where(star, _MARKER + 4, _MARKER)
        for k in present:
            m = pool.outcome[:n] == k
            out.append(
                {
                    "x": x_now[m].tolist(),
                    "y": y_now[m].tolist(),
                    "marker": {
                        "symbol": symbol[m].tolist(),
                        "size": size if np.isscalar(size) else size[m].tolist(),
                        "color": rgba(OUTCOME_COLORS[outcomes[k][0]], dot_alpha),
                        "line": {"width": 1},
                    },
                }
            )
        for k in present:
            counts, _ = np.histogram(y_now[pool.outcome[:n] == k], bins=edges)
            out.append({"x": counts.tolist(), "y": centers.tolist()})
        return out

    dates = _frame_times(pool)
    max_stack = max(
        int(np.histogram(got_all[:, _column(pool, float(t))], bins=edges)[0].max())
        for t in dates
    )
    init = data_at(float(dates[-1]))  # opens on the final state; ▶ Lecture replays
    for i, k in enumerate(present):
        key, _raw = outcomes[k]
        label = outcome_label(ts, key)
        fig.add_trace(
            go.Scatter(
                **init[i],
                mode="markers",
                name=label,
                legendgroup=key,
                hovertemplate=viz.hovertemplate(
                    "%{y:.1f}",
                    "% du nominal reçus",
                    context=f"niveau %{{x:.1f}}{NNBSP}% du fixing",
                    name=label,
                ),
            ),
            row=1,
            col=1,
        )
    for i, k in enumerate(present):
        key, _raw = outcomes[k]
        label = outcome_label(ts, key)
        fig.add_trace(
            go.Bar(
                **init[len(present) + i],
                orientation="h",
                width=bin_w * 0.92,
                marker={
                    "color": rgba(OUTCOME_COLORS[key], bar_alpha),
                    "line": {"width": 0},
                },
                name=label,
                legendgroup=key,
                showlegend=False,
                hovertemplate=viz.hovertemplate(
                    "%{x}", "notes", context=f"reçu %{{y:.1f}}{NNBSP}%", name=label
                ),
            ),
            row=1,
            col=2,
        )
    vlines: list[tuple[str, float, bool]] = []
    if ts.kind == "capital_protected":
        vlines.append(("Fixing", 100.0, False))
        if ts.cap is not None and abs(100.0 * ts.cap - 100.0) > 1e-6:
            vlines.append(("Plafond", 100.0 * ts.cap, False))
    else:
        ki_name = (
            "Barrière KI (échéance)"
            if ts.barrier_monitoring == "maturity"
            else (
                "Barrière KI (obs.)"
                if ts.barrier_monitoring == "discrete"
                else "Barrière KI"
            )
        )
        ki_lv = 100.0 * ts.ki_barrier
        if ts.kind == "phoenix":
            ac_lv = 100.0 * ts.autocall_trigger
            if abs(ac_lv - ki_lv) <= 1e-6:
                vlines.append((f"{ki_name} & rappel", ki_lv, True))
            else:
                vlines.append((ki_name, ki_lv, False))
                vlines.append(("Seuil de rappel", ac_lv, True))
        else:
            if abs(ki_lv - 100.0) <= 1e-6:
                vlines.append((f"{ki_name} & fixing", 100.0, False))
            else:
                vlines.append((ki_name, ki_lv, False))
                vlines.append(("Fixing", 100.0, False))
    vlines.sort(key=lambda item: item[1])
    for idx, (name, lv, is_call) in enumerate(vlines):
        if is_call:
            pos = "top right"
        elif idx == 0 and len(vlines) > 1 and (vlines[1][1] - lv) < 42.0:
            pos = "bottom left"
        else:
            pos = "bottom right"
        fig.add_vline(
            x=lv,
            line={
                "color": viz.INK_SECONDARY,
                "width": 1,
                "dash": "dot" if is_call else "solid",
            },
            annotation_text=f"{name} {_pct(lv, 0)}",
            annotation_position=pos,
            annotation_font={"color": viz.INK_SECONDARY, "size": 11},
            annotation_bgcolor=viz.SURFACE,
            row=1,
            col=1,
        )
    # Pair nominal reference across scatter and marginal histogram.
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dot"},
        annotation_text=f"Nominal 100{NNBSP}%",
        annotation_position="top left",
        annotation_font={"color": viz.INK_SECONDARY, "size": 11},
        annotation_bgcolor=viz.SURFACE,
        row=1,
        col=1,
    )
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dot"},
        row=1,
        col=2,
    )
    fig.frames = [
        go.Frame(
            name=str(i),
            data=[
                go.Scatter(**d) if j < len(present) else go.Bar(**d)
                for j, d in enumerate(data_at(float(t)))
            ],
            traces=list(range(n_ref, n_ref + 2 * len(present))),
            layout={
                "title": {
                    "text": _PAYOFF_TITLE,
                    "subtitle": {"text": _progress_text(pool, n, float(t))},
                }
            },
        )
        for i, t in enumerate(dates)
    ]
    player(fig, dates)
    layout = viz.base_layout(
        _PAYOFF_TITLE,
        _progress_text(pool, n, float(dates[-1])),
        "",
        "",
        height=_HEIGHT,
    )
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    legend_right(layout, right_margin=245)
    layout["barmode"] = "stack"
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(**layout)
    fig.update_xaxes(**xaxis)
    fig.update_yaxes(**yaxis)
    held = pool.levels_held[:n]
    p1, p99 = np.nanpercentile(held, [1, 99])
    x_lo = min(float(x[0]), float(p1) - 2.0)
    x_hi = max(float(x[-1]), float(p99) + 2.0)
    fig.update_xaxes(
        range=[x_lo, x_hi],
        title={
            "text": "Niveau du sous-jacent (% du fixing), figé à l’arrêt de la note"
        },
        row=1,
        col=1,
    )
    fig.update_xaxes(
        range=[0.0, max(1.0, 1.08 * max_stack)],
        title={"text": "Notes"},
        showticklabels=False,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        range=[float(edges[0]) - 2.0, float(edges[-1]) + 4.0],
        title={"text": "Reçu jusqu’ici (% du nominal)"},
        row=1,
        col=1,
    )
    return fig


def payoff_example(ts: TermSheet, pool: JourneyPool, n: int) -> str:
    """Reads one point: the lowest total received among the first ``n`` paths."""
    i = int(np.argmin(pool.total[:n]))
    label = outcome_label(ts, OUTCOMES[ts.kind][pool.outcome[i]][0]).lower()
    return (
        f"le point le plus bas est une note « {label} » arrêtée à "
        f"{fr_years(round(float(pool.stop_time[i]), 2))}, au niveau "
        f"{_pct(float(pool.final_level[i]))} du fixing{NNBSP}: l’investisseur a reçu "
        f"{_pct(float(pool.coupons[i]), 2)} de coupons et "
        f"{_pct(float(pool.capital[i]), 2)} de capital, soit "
        f"{_pct(float(pool.total[i]), 2)} au total."
    )


def _at(levels: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(np.asarray(levels) - target)))


def decomposition_example(
    ts: TermSheet, levels: np.ndarray, profile: dict[str, np.ndarray]
) -> str:
    """Reads one level of the reference: below the barrier, or above the fixing."""
    bond, leg, _, _ = legs(ts, profile)
    if ts.kind == "capital_protected":
        target = 1.3 if ts.cap is None or ts.cap > 1.3 else 0.5 * (1.0 + ts.cap)
        i = _at(levels, target)
        return (
            f"à {_pct(100.0 * levels[i], 0)} du fixing, l’obligation rend "
            f"{_pct(bond[i], 0)} et le call acheté ajoute {_pct(leg[i], 1)}{NNBSP}: la "
            f"note rembourse {_pct(bond[i] + leg[i], 1)} du nominal."
        )
    i = _at(levels, round(0.8 * ts.ki_barrier, 2))
    cond = (
        "sous la barrière européenne"
        if ts.barrier_monitoring == "maturity"
        else "barrière touchée"
    )
    return (
        f"à {_pct(100.0 * levels[i], 0)} du fixing, {cond}, l’obligation "
        f"rend {_pct(bond[i], 0)} et le put vendu coûte {_pct(-leg[i], 1)}{NNBSP}: "
        f"la note rembourse {_pct(bond[i] + leg[i], 1)} du nominal, la bande rouge."
    )


def decomposition_table(
    ts: TermSheet, levels: np.ndarray, profile: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Bond, option leg and note at every 10 % of the fixing."""
    bond, leg, leg_name, _ = legs(ts, profile)
    pick = [_at(levels, v / 100.0) for v in range(20, 181, 10)]
    return pd.DataFrame(
        {
            "Niveau final (% du fixing)": [100.0 * levels[i] for i in pick],
            "Obligation (% du nominal)": [bond[i] for i in pick],
            f"{leg_name} (% du nominal)": [leg[i] for i in pick],
            "Note (% du nominal)": [bond[i] + leg[i] for i in pick],
        }
    )
