"""
Replay of one path (animated)
=============================

Pure figure builders (no Streamlit) for ``services.replay.Replay``: an
animated figure with Play, Pause and a time slider, its title, the reading
line and the worked example under it, and the table of its table-view twin.

View choice
-----------
Two panels on one time axis. Top, the spot drawn up to the frame (from the
daily path, so a knock-in between two monthly frames shows) against the
note's levels as 1 px reference lines, a glyph per observation date already
passed (✓ coupon paid, ✗ missed, ★ call) and the knock-in touch. Bottom, the
note value and the three desk P&L in % of nominal on one axis: the note swings
over tens of points while the hedged books stay near zero, which is the
reading. No legend: each curve carries its name at its head, a text trace
that moves with the frames (a layout annotation would stay put).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import (
    PLAY_TOGGLE_LABEL,
    PLAYER_BOTTOM_MARGIN,
    add_non_call_zone,
    obs_axis_ticks,
    rgba,
)
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_signed,
    fr_years,
)
from streamlit_app.replication.services.replay import Replay

if TYPE_CHECKING:
    from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "replay_example",
    "replay_figure",
    "replay_reading",
    "replay_table",
    "replay_title",
]

NBSP = " "
_HEIGHT = 640
_FRAME_MS = 250
_LABEL_GAP = 0.075  # minimum gap of two head labels, share of the y range
# (name, attribute, colour, dash) of the bottom panel, in drawing order
_SERIES: tuple[tuple[str, str, str, str], ...] = (
    ("Note (MTM t)", "note_value", viz.INK, "solid"),
    ("Non couvert", "pnl_unhedged", viz.color_for("non couvert"), "solid"),
    ("Statique", "pnl_static", viz.color_for("couvert"), "solid"),
    ("Statique + delta", "pnl_dynamic", viz.color_for("couvert"), "dash"),
)


def _scale(res: Replay) -> float:
    """Factor converting currency units of ``res`` to % of notional."""
    return 100.0 / float(res.notional) if float(res.notional) > 0.0 else 1.0


_LEVELS: tuple[tuple[str, str], ...] = (
    ("ki", "Barrière KI"),
    ("coupon", "Seuil de coupon"),
    ("autocall", "Seuil de rappel"),
)


def _years(t: float) -> str:
    return fr_years(round(t, 2))


def _pct(value: float, decimals: int = 1) -> str:
    return f"{fr_num(value, decimals)}{NNBSP}%"


def _spct(value: float, decimals: int = 1) -> str:
    return f"{fr_signed(value, decimals)}{NNBSP}%"


def _monitoring(res: Replay, ts: TermSheet | None = None) -> str:
    return ts.barrier_monitoring if ts is not None else res.barrier_monitoring


def _levels(res: Replay, monitoring: str = "continuous") -> list[tuple[str, float]]:
    """Levels the note actually has, merging KI and coupon when equal."""
    ki = float(res.levels.get("ki", 0.0))
    cpn = float(res.levels.get("coupon", 0.0))
    ac = float(res.levels.get("autocall", 0.0))
    has_ki = math.isfinite(ki) and ki > 0.0
    has_cpn = math.isfinite(cpn) and cpn > 0.0
    has_ac = math.isfinite(ac) and ac > 0.0
    out: list[tuple[str, float]] = []
    if has_ki and has_cpn and abs(ki - cpn) <= 1e-6 * max(res.fixing, 1.0):
        if monitoring == "maturity":
            shared = "Seuil coupon · KI échéance"
        elif monitoring == "discrete":
            shared = "Coupon & KI (obs.)"
        else:
            shared = "Barrière KI & coupon"
        out.append((shared, ki))
    else:
        if has_ki:
            ki_lbl = (
                "Barrière KI (échéance)"
                if monitoring == "maturity"
                else (
                    "Barrière KI (obs.)" if monitoring == "discrete" else "Barrière KI"
                )
            )
            out.append((ki_lbl, ki))
        if has_cpn:
            out.append(("Seuil de coupon", cpn))
    if has_ac:
        out.append(("Seuil de rappel", ac))
    return out


def _ki_index(res: Replay) -> int | None:
    if res.ki_time is None:
        return None
    return int(np.argmin(np.abs(res.path_times - res.ki_time)))


def _frame_at(res: Replay, t: float) -> int:
    """First frame at or after ``t``."""
    return min(int(np.searchsorted(res.times, t - 1e-12)), res.times.size - 1)


def replay_title(res: Replay) -> str:
    """Takeaway of the figure: how the note ends on this path."""
    if res.called:
        return f"Rappelée à {_years(res.stop_time)}{NNBSP}: les vanilles survivent"
    if res.ki_time is not None:
        if res.barrier_monitoring == "maturity":
            return "Barrière KI franchie à l’échéance"
        return f"Barrière KI touchée à {_years(res.ki_time)}"
    return "La note vit jusqu’à l’échéance"


def replay_reading(res: Replay) -> str:
    """Reading line of the section: the mechanism of the path's ending."""
    if res.called:
        head = f"Rappelée à {_years(res.stop_time)}"
        if res.ki_time is not None:
            head = (
                f"Barrière KI touchée à {_years(res.ki_time)}, puis rappelée à "
                f"{_years(res.stop_time)}"
            )
        return (
            f"{head}{NNBSP}: la note s’éteint, les vanilles du book statique restent "
            "ouvertes, le P&L du desk dépend désormais du marché seul. Le book "
            "rebalancé les revend au rappel, son P&L se fige."
        )
    s = _scale(res)
    final = _pct(s * float(res.note_value[-1]))
    if res.ki_time is not None:
        if res.barrier_monitoring == "maturity":
            return (
                f"Barrière KI européenne franchie à l’échéance ({_years(res.ki_time)})"
                f"{NNBSP}: le sous-jacent finit sous la barrière, la note verse {final} "
                "du nominal. Sans couverture, le desk vendeur encaisse cette baisse "
                f"({_spct(s * res.pnl_unhedged[-1])} à la fin), le book rebalancé finit à "
                f"{_spct(s * res.pnl_dynamic[-1])}."
            )
        return (
            f"Barrière KI touchée à {_years(res.ki_time)}{NNBSP}: l’investisseur porte "
            f"désormais la baisse du sous-jacent, la note verse {final} du nominal à "
            f"l’échéance. Sans couverture, le desk vendeur encaisse cette baisse "
            f"({_spct(s * res.pnl_unhedged[-1])} à la fin), le book rebalancé finit à "
            f"{_spct(s * res.pnl_dynamic[-1])}."
        )
    return (
        f"Jusqu’à l’échéance{NNBSP}: la note verse {final} du nominal à "
        f"{_years(res.stop_time)}. Le delta rebalancé suit la note pas à pas, le "
        "book statique ne la suit qu’en moyenne."
    )


def replay_example(res: Replay) -> str:
    """One telling point of the path, with its numbers (``plot_chart`` example)."""
    s = _scale(res)
    if res.called:
        i = _frame_at(res, res.stop_time)
        spot = 100.0 * float(res.spot[i]) / res.fixing
        return (
            f"À {_years(res.stop_time)}, le spot vaut {_pct(spot, 0)} et franchit le "
            f"seuil de rappel{NNBSP}: la note est remboursée, le P&L du desk statique "
            f"vaut alors {_spct(s * res.pnl_static[i])}, celui du book rebalancé "
            f"{_spct(s * res.pnl_dynamic[i])}."
        )
    if res.ki_time is not None:
        k = _ki_index(res)
        i = _frame_at(res, res.ki_time)
        spot = 100.0 * float(res.path_spot[k]) / res.fixing
        ki = 100.0 * res.levels["ki"] / res.fixing
        if res.barrier_monitoring == "maturity":
            return (
                f"À l’échéance ({_years(res.ki_time)}), le spot finit à {_pct(spot)}, "
                f"sous la barrière KI européenne de {_pct(ki, 0)}{NNBSP}: la note vaut "
                f"alors {_pct(s * res.note_value[i])} du nominal, le P&L du desk non couvert "
                f"{_spct(s * res.pnl_unhedged[i])}, le statique {_spct(s * res.pnl_static[i])}, "
                f"le rebalancé {_spct(s * res.pnl_dynamic[i])}."
            )
        return (
            f"À {_years(res.ki_time)}, le spot touche {_pct(spot)}, sous la "
            f"barrière KI de {_pct(ki, 0)}{NNBSP}: la note vaut alors "
            f"{_pct(s * res.note_value[i])} du nominal, le P&L du desk non couvert "
            f"{_spct(s * res.pnl_unhedged[i])}, le statique {_spct(s * res.pnl_static[i])}, "
            f"le rebalancé {_spct(s * res.pnl_dynamic[i])}."
        )
    spot = 100.0 * float(res.spot[-1]) / res.fixing
    return (
        f"À l’échéance ({_years(res.stop_time)}), le spot vaut {_pct(spot, 0)}{NNBSP}: "
        f"la note verse {_pct(s * res.note_value[-1])} du nominal, le P&L du desk "
        f"statique vaut {_spct(s * res.pnl_static[-1])}, celui du book rebalancé "
        f"{_spct(s * res.pnl_dynamic[-1])}."
    )


def replay_table(res: Replay) -> pd.DataFrame:
    """One row per frame: time, spot, note value and delta, the three P&L (% nominal)."""
    s = _scale(res)
    return pd.DataFrame(
        {
            "Temps (années)": res.times,
            "Spot": res.spot,
            "Valeur de la note": s * res.note_value,
            "Delta de la note": res.note_delta,
            "Vanilles": s * res.vanilla_value,
            "Sous-jacent (delta)": res.underlying,
            "P&L non couvert": s * res.pnl_unhedged,
            "P&L statique": s * res.pnl_static,
            "P&L statique + delta": s * res.pnl_dynamic,
        }
    )


def _events(
    res: Replay,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Observation glyphs: ✓ coupon paid, ✗ missed, ★ call (others skipped)."""
    s = _scale(res)
    xs, ys, text, colors, hover = [], [], [], [], []
    for e in res.events:
        if e.called:
            glyph, color = "★", viz.INK
            if e.coupon_paid > 0.0:
                what = (
                    f"Rappel{NNBSP}: nominal + coupon "
                    f"{fr_num(s * e.coupon_paid, 2)}{NNBSP}pt"
                )
            else:
                what = f"Rappel{NNBSP}: nominal remboursé"
        elif e.coupon_paid > 0.0:
            glyph, color = "✓", viz.STATUS["good"]
            what = f"Coupon payé{NNBSP}: {fr_num(s * e.coupon_paid, 2)}{NNBSP}pt"
        elif e.coupon_missed:
            glyph, color = "✗", viz.STATUS["critical"]
            what = "Coupon manqué"
        else:
            continue
        xs.append(e.t)
        ys.append(e.spot)
        text.append(glyph)
        colors.append(color)
        hover.append(f"<b>{what}</b><br>t = {_years(e.t)}<extra></extra>")
    return np.asarray(xs), np.asarray(ys), text, colors, hover


def _spread(
    ys: np.ndarray, gap: float, lo: float | None = None, hi: float | None = None
) -> np.ndarray:
    """Head label positions: push colliding labels apart symmetrically around their mean."""
    n = ys.size
    if n <= 1:
        return ys.astype(np.float64).copy()
    order = np.argsort(ys, kind="stable")
    s = ys[order].astype(np.float64)
    # Pool-adjacent-violators on transformed targets z_k = s_k - k * gap,
    # minimizing sum (out_k - s_k)^2 subject to out_{k+1} - out_k >= gap.
    blocks: list[list[float]] = []  # [sum_z, count]
    for k in range(n):
        zk = float(s[k]) - k * gap
        blocks.append([zk, 1.0])
        while len(blocks) >= 2 and (
            blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]
        ):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    placed = np.empty(n, dtype=np.float64)
    pos = 0
    for total_z, cnt in blocks:
        mean_z = total_z / cnt
        for _ in range(int(cnt)):
            placed[pos] = mean_z + pos * gap
            pos += 1
    if lo is not None and hi is not None and hi - lo >= (n - 1) * gap:
        if placed[0] < lo:
            placed += lo - placed[0]
        if placed[-1] > hi:
            placed -= placed[-1] - hi
    out = np.empty(n, dtype=np.float64)
    out[order] = placed
    return out


def _range(values: list[float], pad: float = 0.08) -> list[float]:
    lo, hi = float(min(values)), float(max(values))
    span = hi - lo or 1.0
    return [lo - pad * span, hi + pad * span]


def _best_level_position(
    y: float,
    y_range: list[float],
    t_end: float,
    path_t: np.ndarray,
    path_s: np.ndarray,
    ev_t: np.ndarray,
    ev_y: np.ndarray,
    taken: list[tuple[str, float]],
) -> str:
    """Choose the corner for a horizontal level label minimizing path/marker overlap."""
    y_lo, y_hi = float(y_range[0]), float(y_range[1])
    y_span = max(y_hi - y_lo, 1e-6)
    box_h = 0.11 * y_span
    t_span = max(t_end, 1e-6)
    candidates = (
        ("top right", 0.0),
        ("bottom right", 0.1),
        ("top left", 0.2),
        ("bottom left", 0.3),
    )
    best_pos = "top right"
    best_score = float("inf")
    n_pts = max(path_s.size, 1)
    for pos, tie in candidates:
        is_top = pos.startswith("top")
        is_right = pos.endswith("right")
        x0, x1 = (0.64 * t_span, 1.03 * t_span) if is_right else (0.0, 0.39 * t_span)
        y0, y1 = (y, y + box_h) if is_top else (y - box_h, y)
        score = tie
        if y1 > y_hi or y0 < y_lo:
            score += 1000.0
        in_path = (path_t >= x0) & (path_t <= x1) & (path_s >= y0) & (path_s <= y1)
        score += 200.0 * float(np.sum(in_path)) / n_pts
        if ev_t.size > 0:
            in_ev = (
                (ev_t >= x0 - 0.03 * t_span)
                & (ev_t <= x1 + 0.03 * t_span)
                & (ev_y >= y0 - 0.04 * y_span)
                & (ev_y <= y1 + 0.04 * y_span)
            )
            score += 120.0 * float(np.sum(in_ev))
        side = "right" if is_right else "left"
        mid_y = 0.5 * (y0 + y1)
        for prev_side, prev_mid in taken:
            if prev_side == side and abs(mid_y - prev_mid) < 0.12 * y_span:
                score += 250.0
        if score < best_score:
            best_score = score
            best_pos = pos
    side = "right" if best_pos.endswith("right") else "left"
    mid_y = y + 0.5 * box_h if best_pos.startswith("top") else y - 0.5 * box_h
    taken.append((side, mid_y))
    return best_pos


def replay_figure(res: Replay, ts: TermSheet | None = None) -> go.Figure:
    """Animated replay: spot against the levels, note value and desk P&L.

    Opens on the last frame (the whole path), Play replays from the first.
    """
    m = res.times.size
    if m == 0:
        raise ValueError("replay_figure needs at least one frame.")
    sc = _scale(res)
    series = [
        sc * np.asarray(getattr(res, attr), dtype=np.float64)
        for _, attr, _, _ in _SERIES
    ]
    names = [name for name, _, _, _ in _SERIES]
    ex, ey, etext, ecolor, ehover = _events(res)
    ki = _ki_index(res)
    path_cut = [int(np.searchsorted(res.path_times, t + 1e-12)) for t in res.times]
    ev_cut = [int(np.searchsorted(ex, t + 1e-12)) for t in res.times]
    y2 = _range([float(np.min(s)) for s in series] + [float(np.max(s)) for s in series])
    gap = _LABEL_GAP * (y2[1] - y2[0])

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.5, 0.5]
    )
    k = m - 1
    # 0: spot, drawn up to the frame
    fig.add_trace(
        go.Scatter(
            x=res.path_times[: path_cut[k]],
            y=res.path_spot[: path_cut[k]],
            mode="lines",
            name="Spot",
            line=viz.line_style(viz.INK),
            hovertemplate=viz.hovertemplate(
                "%{y:.2f}", context="t = %{x:.2f} an", name="Spot"
            ),
        ),
        row=1,
        col=1,
    )
    monitoring = _monitoring(res, ts)
    levels = _levels(res, monitoring)
    lv = [y for _, y in levels]
    y1 = _range([float(res.path_spot.min()), float(res.path_spot.max()), *lv])
    t_end = float(res.path_times[-1])
    x_right = 1.03 * t_end
    # Lift a terminal observation glyph slightly when it coincides with the KI diamond.
    ey_plot = ey.astype(np.float64).copy()
    if ki is not None and ex.size > 0:
        near_ki = np.abs(ex - float(res.path_times[ki])) < 1e-6
        ey_plot[near_ki] = ey_plot[near_ki] + 0.045 * (y1[1] - y1[0])

    # 1: observation glyphs
    fig.add_trace(
        go.Scatter(
            x=ex[: ev_cut[k]],
            y=ey_plot[: ev_cut[k]],
            mode="text",
            text=etext[: ev_cut[k]],
            textfont={"color": ecolor[: ev_cut[k]], "size": 15},
            textposition="top center",
            hovertemplate=ehover[: ev_cut[k]],
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    ki_label = "KI (échéance)" if monitoring == "maturity" else "Touche KI"
    ki_hover = "KI franchie à l’échéance" if monitoring == "maturity" else "Touche KI"
    ki_pos = (
        "bottom left"
        if ki is not None and res.path_times[ki] >= 0.85 * t_end
        else "bottom center"
    )
    # 2: knock-in event
    ki_shown = ki is not None and path_cut[k] > ki
    fig.add_trace(
        go.Scatter(
            x=[res.path_times[ki]] if ki_shown else [],
            y=[res.path_spot[ki]] if ki_shown else [],
            mode="markers+text",
            text=[ki_label] if ki_shown else [],
            textposition=ki_pos,
            textfont={"color": viz.INK, "size": 11},
            marker=viz.marker_style(viz.STATUS["critical"], symbol="diamond"),
            hovertemplate=viz.hovertemplate(
                "%{y:.2f}", context="t = %{x:.2f} an", name=ki_hover
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    # 3 to 6: note value (MTM at t) and the three desk P&L (PV at t = 0)
    for (name, attr, color, dash), s in zip(_SERIES, series, strict=True):
        unit = "% nominal (MTM t)" if attr == "note_value" else "% nominal (PV t = 0)"
        fig.add_trace(
            go.Scatter(
                x=res.times[: k + 1],
                y=s[: k + 1],
                mode="lines",
                name=name,
                line=viz.line_style(color, dash),
                hovertemplate=viz.hovertemplate(
                    "%{y:.2f}", unit, context="t = %{x:.2f} an", name=name
                ),
            ),
            row=2,
            col=1,
        )

    # 7: names at the curve heads
    head_colors = [color for _, _, color, _ in _SERIES]

    def heads(i: int) -> dict:
        ys = np.array([s[i] for s in series])
        return {
            "x": [res.times[i]] * len(names),
            "y": _spread(ys, gap, lo=y2[0], hi=y2[1]),
            "text": names,
        }

    fig.add_trace(
        go.Scatter(
            **heads(k),
            mode="text",
            textposition="middle right",
            textfont={"color": head_colors, "size": 11},
            cliponaxis=False,
            hoverinfo="skip",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    taken_levels: list[tuple[str, float]] = []
    for name, y in levels:
        ann_pos = _best_level_position(
            y,
            y1,
            t_end,
            res.path_times,
            res.path_spot,
            ex,
            ey_plot,
            taken_levels,
        )
        fig.add_hline(
            y=y,
            line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dot"},
            annotation_text=f"{name} {fr_num(100.0 * y / res.fixing, 0)}{NNBSP}%",
            annotation_position=ann_pos,
            annotation_font={"color": viz.INK_SECONDARY, "size": 11},
            annotation_bgcolor=viz.SURFACE,
            annotation_bordercolor=viz.GRID,
            annotation_borderwidth=1,
            annotation_borderpad=2,
            row=1,
            col=1,
        )
    ki_level = float(res.levels.get("ki", 0.0))
    if (
        monitoring == "maturity"
        and math.isfinite(ki_level)
        and ki_level > 0.0
        and y1[0] < ki_level
    ):
        red = viz.STATUS["critical"]
        cap_half = 0.012 * t_end
        fig.add_shape(
            type="rect",
            x0=t_end,
            x1=x_right,
            y0=y1[0],
            y1=ki_level,
            fillcolor=rgba(red, 0.14),
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )
        fig.add_shape(
            type="line",
            x0=t_end,
            x1=t_end,
            y0=y1[0],
            y1=ki_level,
            line={"color": red, "width": 3.5},
            layer="below",
            row=1,
            col=1,
        )
        fig.add_shape(
            type="line",
            x0=t_end - cap_half,
            x1=t_end + cap_half,
            y0=ki_level,
            y1=ki_level,
            line={"color": red, "width": 2.5},
            layer="below",
            row=1,
            col=1,
        )

    def subtitle(i: int) -> str:
        return (
            f"t = {_years(float(res.times[i]))} · spot "
            f"{fr_num(float(res.spot[i]), 1)} · MTM {_pct(series[0][i])} "
            "(P&L PV t = 0)"
        )

    fig.frames = [
        go.Frame(
            name=str(i),
            data=[
                go.Scatter(
                    x=res.path_times[: path_cut[i]], y=res.path_spot[: path_cut[i]]
                ),
                go.Scatter(
                    x=ex[: ev_cut[i]],
                    y=ey_plot[: ev_cut[i]],
                    text=etext[: ev_cut[i]],
                    textfont={"color": ecolor[: ev_cut[i]]},
                    hovertemplate=ehover[: ev_cut[i]],
                ),
                go.Scatter(
                    x=[res.path_times[ki]]
                    if ki is not None and path_cut[i] > ki
                    else [],
                    y=[res.path_spot[ki]]
                    if ki is not None and path_cut[i] > ki
                    else [],
                    text=[ki_label] if ki is not None and path_cut[i] > ki else [],
                ),
                *[go.Scatter(x=res.times[: i + 1], y=s[: i + 1]) for s in series],
                go.Scatter(**heads(i)),
            ],
            traces=list(range(3 + len(series) + 1)),
            layout={"title": {"subtitle": {"text": subtitle(i)}}},
        )
        for i in range(m)
    ]
    animate = {"mode": "immediate", "transition": {"duration": 0}}
    steps_ui = [
        {
            "method": "animate",
            "label": _years(float(t)),
            "args": [[str(i)], {**animate, "frame": {"duration": 0, "redraw": True}}],
        }
        for i, t in enumerate(res.times)
    ]
    layout = viz.base_layout(replay_title(res), subtitle(k), "", "Spot", height=_HEIGHT)
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["margin"]["r"] = 120  # room for the head labels at maturity
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(
        **layout,
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "active": -1,
                "x": 0.0,
                "y": 0.0,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 64, "r": 10, "b": 4},
                "showactive": True,
                "bgcolor": viz.WHITE,
                "bordercolor": viz.BASELINE,
                "borderwidth": 1,
                "font": {"color": viz.INK, "size": 12},
                "buttons": [
                    {
                        "label": PLAY_TOGGLE_LABEL,
                        "method": "animate",
                        "args": [
                            None,
                            {
                                **animate,
                                "frame": {"duration": _FRAME_MS, "redraw": True},
                                "fromcurrent": True,
                            },
                        ],
                        "args2": [
                            [None],
                            {**animate, "frame": {"duration": 0, "redraw": False}},
                        ],
                    }
                ],
            }
        ],
        sliders=[
            {
                "active": k,
                "x": 0.0,
                "y": 0.0,
                "len": 1.0,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 72, "b": 10},
                "bgcolor": viz.GRID,
                "activebgcolor": viz.CATEGORICAL[0],
                "bordercolor": viz.BASELINE,
                "borderwidth": 1,
                "ticklen": 4,
                "tickcolor": viz.BASELINE,
                "minorticklen": 0,
                # one step per frame: the tick labels would overlap, the
                # current value says the time
                "font": {"color": "rgba(0,0,0,0)"},
                "currentvalue": {
                    "visible": True,
                    "xanchor": "right",
                    "offset": 12,
                    "prefix": f"Instant{NNBSP}: ",
                    "suffix": "",
                    "font": {"color": viz.INK_SECONDARY, "size": 12},
                },
                "steps": steps_ui,
            }
        ],
    )
    fig.update_xaxes(**xaxis)
    fig.update_yaxes(**yaxis)
    kind = ts.kind if ts is not None else res.kind
    fc = float(ts.first_call_time) if ts is not None else float(res.first_call_time)
    if res.obs_times.size:
        obs_times = np.asarray(res.obs_times, dtype=np.float64)
    elif res.events:
        obs_times = np.array([e.t for e in res.events], dtype=np.float64)
    else:
        obs_times = np.array([t_end], dtype=np.float64)
    zone_ts = ts if ts is not None else SimpleNamespace(kind=kind, first_call_time=fc)
    add_non_call_zone(fig, zone_ts, rows=(1, 2))
    tickvals, ticktext = obs_axis_ticks(
        obs_times,
        include_zero=True,
        max_ticks=14,
        first_call_time=fc if kind == "phoenix" else 0.0,
    )
    x_title = (
        "Périodes de rappel et d’observation"
        if kind == "phoenix"
        else "Périodes d’observation"
    )
    fig.update_xaxes(
        range=[0.0, x_right],
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        title={"text": ""},
        row=1,
        col=1,
    )
    fig.update_xaxes(
        range=[0.0, x_right],
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        title={"text": x_title},
        row=2,
        col=1,
    )
    fig.update_yaxes(
        range=y1,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        range=y2,
        title={"text": "% du nominal (MTM t / P&L PV t = 0)"},
        row=2,
        col=1,
    )
    return fig
