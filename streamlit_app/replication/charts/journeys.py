"""
Journeys of a note: the typical cases together, the N paths over time
=====================================================================

Pure figure builders (no Streamlit) for ``services.journeys``.

- ``cases_figure``: the typical path of every outcome on one time axis,
  animated (Play, Pause, a time slider). Top, the level in % of the fixing
  against the note's levels, ★ at a call, ◆ at a knock-in touch, the case name
  at the head of its path. Bottom, what the investor of each case has received
  so far, in % of the nominal. Each path freezes where its note stops.
- ``fan_figure``: the first N paths, one colour per outcome (the final one),
  as on the first page of the simulation app: the most frequent outcome drawn
  first, the rarest on top, the opacity lowered as N grows. Play moves a mask
  that hides the future: only the mask, the « now » line and the counters
  change between frames, so the N paths are drawn once.

Every level is in % of the fixing, every flow in % of the nominal.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.viz.tokens import BLUE, ORANGE, PURPLE, TEAL
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_pct, fr_years
from streamlit_app.replication.services.journeys import (
    OUTCOMES,
    JourneyPool,
    LedgerRow,
    outcome_label,
    outcome_shares,
    possible_outcomes,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "LEDGER_FORMATS",
    "OUTCOME_COLORS",
    "PLAYER_BOTTOM_MARGIN",
    "PLAY_TOGGLE_LABEL",
    "Case",
    "add_non_call_zone",
    "cases_example",
    "cases_figure",
    "cases_table",
    "envelope_traces",
    "fan_counters",
    "fan_example",
    "fan_figure",
    "fan_table",
    "format_period_tick",
    "legend_right",
    "note_levels",
    "obs_axis_ticks",
    "path_alpha",
    "player",
    "rgba",
]

_HEIGHT_CASES = 685
_HEIGHT_FAN = 615
PLAYER_BOTTOM_MARGIN = 175
_FRAMES_PER_YEAR = 12
_FRAME_MS = 300
_FAN_MAX_ALPHA = 0.48
_FAN_MIN_ALPHA = 0.05
_STAR_MAX = 60  # call markers drawn at most on the fan when enabled

OUTCOME_COLORS: dict[str, str] = {
    # Validated with the dataviz skill's checker (light, all pairs): blue and
    # purple sit at the CVD floor (6,9), legal with the direct labels and the
    # outcome key the section shows.
    "called": BLUE,
    "intact": TEAL,
    "touched_par": PURPLE,
    "loss_covered": BLUE,
    "loss": viz.STATUS["critical"],
    "protected": ORANGE,
    "participation": TEAL,
    "capped": BLUE,
}
LEDGER_FORMATS = {
    "Date (années)": "fixed:2",
    "Niveau (% du fixing)": "fixed:1",
    "Coupon (% du nominal)": "fixed:2",
    "Capital (% du nominal)": "fixed:2",
    "Cumul reçu (% du nominal)": "fixed:2",
}

# (outcome index, seed of its typical path, its ledger)
Case = tuple[int, int, tuple[LedgerRow, ...]]


def _pct(value: float, decimals: int = 1) -> str:
    return f"{fr_num(value, decimals)}{NNBSP}%"


def rgba(hex_color: str, alpha: float) -> str:
    """``#rrggbb`` with an opacity."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha:.3f})"


def _ki_level_label(ts: TermSheet) -> str:
    """Short KI barrier line label reflecting its monitoring regime."""
    if ts.barrier_monitoring == "maturity":
        return "Barrière KI (échéance)"
    if ts.barrier_monitoring == "discrete":
        return "Barrière KI (obs.)"
    return "Barrière KI"


def _monitoring_note(ts: TermSheet) -> str:
    """Short subtitle suffix when the KI barrier is not continuously monitored."""
    if ts.kind == "capital_protected" or ts.barrier_monitoring == "continuous":
        return ""
    if ts.barrier_monitoring == "maturity":
        return " Barrière KI européenne (échéance)."
    return " Barrière KI aux observations."


def note_levels(ts: TermSheet) -> list[tuple[str, float]]:
    """(label, level in % of the fixing) of the lines drawn on the paths."""
    if ts.kind == "capital_protected":
        out = [("Fixing", 100.0)]
        if ts.cap is not None:
            out.append(("Plafond", 100.0 * ts.cap))
        return out
    if ts.kind == "phoenix":
        ki = 100.0 * ts.ki_barrier
        cb = 100.0 * ts.coupon_barrier
        ac = 100.0 * ts.autocall_trigger
        ki_eq_cb = abs(cb - ki) <= 1e-6
        cb_eq_ac = abs(ac - cb) <= 1e-6
        if ki_eq_cb and cb_eq_ac:
            return [("KI, coupon & rappel", ki)]
        if ki_eq_cb:
            if ts.barrier_monitoring == "maturity":
                shared = "Seuil coupon · KI échéance"
            elif ts.barrier_monitoring == "discrete":
                shared = "Coupon & KI (obs.)"
            else:
                shared = "Barrière KI & coupon"
            return [
                (shared, ki),
                ("Seuil de rappel", ac),
            ]
        if cb_eq_ac:
            return [
                (_ki_level_label(ts), ki),
                ("Coupon & rappel", ac),
            ]
        return [
            (_ki_level_label(ts), ki),
            ("Seuil de rappel", ac),
            ("Seuil de coupon", cb),
        ]
    ki = 100.0 * ts.ki_barrier
    if abs(ki - 100.0) <= 1e-6:
        return [(f"{_ki_level_label(ts)} & fixing", 100.0)]
    return [(_ki_level_label(ts), ki), ("Fixing", 100.0)]


def _add_levels(fig: go.Figure, ts: TermSheet, **where) -> None:
    items = sorted(note_levels(ts), key=lambda pair: pair[1])
    for idx, (name, y) in enumerate(items):
        guide_only = name == "Barrière KI (échéance)"
        color = viz.INK_MUTED if guide_only else viz.INK_SECONDARY
        close_above = idx + 1 < len(items) and (items[idx + 1][1] - y) < 16.0
        pos = "bottom right" if close_above else "top right"
        fig.add_hline(
            y=y,
            line={"color": color, "width": 1, "dash": "dot"},
            layer="below",
            annotation_text=f"{name} {_pct(y, 0)}",
            annotation_position=pos,
            annotation_font={"color": color, "size": 11},
            annotation_bgcolor=viz.SURFACE,
            **where,
        )


def _add_maturity_ki_gate(
    fig: go.Figure,
    ts: TermSheet,
    T: float,
    y_lo: float,
    *,
    x_right: float,
    as_trace: bool = False,
) -> None:
    """Red vertical KI gate at ``x = T`` for European (at-maturity) barriers.

    Makes visually obvious that the KI condition ``S_T <= ki_barrier`` applies
    only at final maturity, not during the life of the note.
    """
    if ts.kind == "capital_protected" or ts.barrier_monitoring != "maturity":
        return
    ki = 100.0 * ts.ki_barrier
    if y_lo >= ki:
        return
    red = OUTCOME_COLORS["loss"]
    cap_half = 0.012 * T
    if as_trace:
        fig.add_trace(
            go.Scatter(
                x=[T, T],
                y=[y_lo, ki],
                mode="lines",
                line={"color": red, "width": 4.5},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[T - cap_half, T + cap_half],
                y=[ki, ki],
                mode="lines",
                line={"color": red, "width": 2.5},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        return
    fig.add_shape(
        type="rect",
        x0=T,
        x1=x_right,
        y0=y_lo,
        y1=ki,
        fillcolor=rgba(red, 0.14),
        line_width=0,
        layer="below",
        row=1,
        col=1,
    )
    fig.add_shape(
        type="line",
        x0=T,
        x1=T,
        y0=y_lo,
        y1=ki,
        line={"color": red, "width": 3.5},
        layer="below",
        row=1,
        col=1,
    )
    fig.add_shape(
        type="line",
        x0=T - cap_half,
        x1=T + cap_half,
        y0=ki,
        y1=ki,
        line={"color": red, "width": 2.5},
        layer="below",
        row=1,
        col=1,
    )


def _effective_first_call_time(
    ts: TermSheet, obs_times: np.ndarray | None = None
) -> float:
    """First observation date eligible for autocall, snapped onto the schedule."""
    if ts.kind != "phoenix" or ts.first_call_time <= 1e-6:
        return 0.0
    obs = (
        np.asarray(obs_times, dtype=np.float64)
        if obs_times is not None
        else np.asarray(ts.build_note().observation_schedule.times, dtype=np.float64)
    )
    if obs.size == 0:
        return float(ts.first_call_time)
    eligible = obs[obs >= float(ts.first_call_time) - 1e-6]
    return float(eligible[0]) if eligible.size > 0 else float(ts.maturity)


def _zones(ts: TermSheet) -> list[tuple[float, float, str, str, float]]:
    """(low, high, label, colour, x_start) bands of the level axis, % of the fixing.

    Each band says what an observation date in it does to the note. The autocall
    zone starts at ``first_call_time`` so it never invades the non-call period.
    European maturity barriers do not paint the entire life red below KI.
    """
    inf = 1e6
    if ts.kind == "capital_protected":
        cap = 100.0 * ts.cap if ts.cap is not None else inf
        out = [
            (-inf, 100.0, "Protection", OUTCOME_COLORS["protected"], 0.0),
            (100.0, cap, "Participation", OUTCOME_COLORS["participation"], 0.0),
        ]
        if ts.cap is not None:
            out.append((cap, inf, "Plafond", OUTCOME_COLORS["capped"], 0.0))
        return out
    ki = 100.0 * ts.ki_barrier
    below_lbl = (
        "Sous la barrière (obs.)"
        if ts.barrier_monitoring == "discrete"
        else "Sous la barrière"
    )
    if ts.kind == "reverse_convertible":
        if ts.barrier_monitoring == "maturity":
            return [
                (
                    ki,
                    inf,
                    "Capital protégé à l’échéance",
                    OUTCOME_COLORS["intact"],
                    0.0,
                ),
            ]
        return [
            (ki, inf, "Capital protégé par la barrière", OUTCOME_COLORS["intact"], 0.0),
            (-inf, ki, below_lbl, OUTCOME_COLORS["loss"], 0.0),
        ]
    trig, cb = 100.0 * ts.autocall_trigger, 100.0 * ts.coupon_barrier
    x_call = _effective_first_call_time(ts)
    out = [
        (trig, inf, "Zone de rappel", OUTCOME_COLORS["called"], x_call),
        (cb, trig, "Coupon payé", OUTCOME_COLORS["intact"], 0.0),
    ]
    if ts.barrier_monitoring == "maturity":
        out.append((-inf, cb, "Coupon manqué", viz.INK_MUTED, 0.0))
        return out
    if cb > ki + 1e-9:
        out.append((ki, cb, "Coupon manqué", viz.INK_MUTED, 0.0))
    out.append((-inf, min(ki, cb), below_lbl, OUTCOME_COLORS["loss"], 0.0))
    return out


def _add_zones(fig: go.Figure, ts: TermSheet, y_rng: list[float], x_max: float) -> None:
    """Tinted bands of ``_zones`` on the level panel, labelled at their left."""
    for lo, hi, label, color, x_start in _zones(ts):
        y0, y1 = max(lo, y_rng[0]), min(hi, y_rng[1])
        if y1 <= y0 or x_start >= x_max:
            continue
        fig.add_shape(
            type="rect",
            x0=x_start,
            x1=x_max,
            y0=y0,
            y1=y1,
            fillcolor=rgba(color, 0.07),
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )
        fig.add_annotation(
            x=x_start,
            y=0.5 * (y0 + y1),
            xref="x",
            yref="y",
            text=label,
            showarrow=False,
            xanchor="left",
            xshift=6 if x_start > 0.0 else 4,
            font={"color": viz.INK_SECONDARY, "size": 10},
            bgcolor=rgba(viz.SURFACE, 0.82),
            borderpad=2,
        )


def format_period_tick(t: float) -> str:
    """Compact period tick label: ``0``, ``3m``, ``6m``, ``1 an``, ``15m``, ``2 ans``."""
    val = float(t)
    if val <= 1e-9:
        return "0"
    months = round(val * 12.0)
    if abs(val - months / 12.0) < 0.015:
        if months % 12 == 0:
            years = months // 12
            return f"{years} {'an' if years == 1 else 'ans'}"
        return f"{months}m"
    return fr_num(val, 2)


def obs_axis_ticks(
    obs_times: np.ndarray,
    *,
    include_zero: bool = True,
    max_ticks: int = 14,
    first_call_time: float = 0.0,
) -> tuple[list[float], list[str]]:
    """Readable observation/autocall tick positions and compact period labels.

    When the schedule fits within ``max_ticks`` (e.g. quarterly up to 3 years,
    semi-annual up to 5 years, monthly 1 year), every observation date gets its
    own tick. For denser schedules (e.g. monthly 5 years = 60 dates), prefers
    semi-annual or annual milestones while always keeping ``first_call_time``
    (if positive) and the maturity date.
    """
    obs = np.asarray(obs_times, dtype=np.float64)
    if obs.size == 0:
        return ([0.0], ["0"]) if include_zero else ([], [])
    budget = max_ticks - (1 if include_zero else 0)
    if obs.size <= budget:
        chosen = obs
    else:
        months = np.round(obs * 12.0).astype(int)
        semi = obs[months % 6 == 0]
        annual = obs[months % 12 == 0]
        if 2 <= semi.size <= budget:
            chosen = semi
        elif 2 <= annual.size <= budget:
            chosen = annual
        else:
            step = max(1, int(np.ceil(obs.size / max(budget, 2))))
            idx = np.unique(
                np.concatenate([np.arange(0, obs.size, step), [obs.size - 1]])
            )
            chosen = obs[idx]
        extras = [float(obs[-1])]
        if first_call_time > 1e-6:
            i_fc = int(np.argmin(np.abs(obs - first_call_time)))
            if abs(float(obs[i_fc]) - first_call_time) < 0.05:
                extras.append(float(obs[i_fc]))
        chosen = np.unique(np.round(np.concatenate([chosen, extras]), 8))
    vals = ([0.0] if include_zero else []) + [float(x) for x in chosen]
    return vals, [format_period_tick(x) for x in vals]


def _add_non_call_zone(
    fig: go.Figure, ts: TermSheet, *, rows: tuple[int, ...] | None = None
) -> None:
    """Borderless tinted band + right dashed divider for the initial non-call period."""
    t_fc = _effective_first_call_time(ts)
    if t_fc <= 1e-6:
        return
    if rows is None:
        fig.add_vrect(
            x0=0.0,
            x1=t_fc,
            fillcolor=rgba(viz.INK_MUTED, 0.065),
            line_width=0,
            layer="below",
        )
        fig.add_vline(
            x=t_fc,
            line={"color": viz.INK_MUTED, "width": 1.2, "dash": "dash"},
            layer="below",
            annotation_text="Non rappelable",
            annotation_position="top left",
            annotation_font={"color": viz.INK_SECONDARY, "size": 10},
            annotation_bgcolor=rgba(viz.SURFACE, 0.92),
        )
    else:
        for row in rows:
            fig.add_vrect(
                x0=0.0,
                x1=t_fc,
                fillcolor=rgba(viz.INK_MUTED, 0.065),
                line_width=0,
                layer="below",
                row=row,
                col=1,
            )
            kw: dict[str, object] = {}
            if row == 1:
                kw = {
                    "annotation_text": "Non rappelable",
                    "annotation_position": "top left",
                    "annotation_font": {"color": viz.INK_SECONDARY, "size": 10},
                    "annotation_bgcolor": rgba(viz.SURFACE, 0.92),
                }
            fig.add_vline(
                x=t_fc,
                line={"color": viz.INK_MUTED, "width": 1.2, "dash": "dash"},
                layer="below",
                row=row,
                col=1,
                **kw,
            )


add_non_call_zone = _add_non_call_zone


def _obs_ticks(obs_times: np.ndarray, *, max_lines: int = 16) -> np.ndarray:
    """Observation dates thinned cleanly when a monthly note has many dates."""
    obs = np.asarray(obs_times, dtype=np.float64)
    if obs.size <= max_lines:
        return obs
    step = max(1, int(np.ceil(obs.size / 12)))
    idx = np.unique(np.concatenate([np.arange(0, obs.size, step), [obs.size - 1]]))
    return obs[idx]


def _add_obs_lines(
    fig: go.Figure, obs_times: np.ndarray, *, rows: tuple[int, ...] | None = None
) -> None:
    """Faint vertical dotted lines marking the discrete observation dates."""
    for t_obs in _obs_ticks(obs_times):
        t_val = float(t_obs)
        if rows is None:
            fig.add_vline(
                x=t_val,
                line={"color": viz.GRID, "width": 1, "dash": "dot"},
                layer="below",
            )
        else:
            for row in rows:
                fig.add_vline(
                    x=t_val,
                    line={"color": viz.GRID, "width": 1, "dash": "dot"},
                    layer="below",
                    row=row,
                    col=1,
                )


def legend_right(
    layout: dict, *, title: str = "<b>Issues</b>", right_margin: int = 255
) -> None:
    """Vertical interactive legend parked cleanly to the right of the plot."""
    layout["showlegend"] = True
    layout["margin"]["r"] = max(layout["margin"]["r"], right_margin)
    layout["legend"].update(
        orientation="v",
        x=1.015,
        xanchor="left",
        y=1.0,
        yanchor="top",
        title={
            "text": f"{title}<br><sup>Cliquer pour filtrer</sup>",
            "font": {"color": viz.INK, "size": 12},
        },
        itemwidth=30,
        itemsizing="constant",
        itemclick="toggle",
        itemdoubleclick="toggleothers",
        tracegroupgap=8,
        font={"color": viz.INK_SECONDARY, "size": 12},
        bgcolor=viz.SURFACE,
        bordercolor=viz.GRID,
        borderwidth=1,
    )


PLAY_TOGGLE_LABEL = "▶ / ❚❚ Lecture"


def player(
    fig: go.Figure,
    frames_t: np.ndarray,
    *,
    redraw: bool = True,
    active: int | None = None,
    step_labels: list[str] | None = None,
    prefix: str | None = None,
    suffix: str = " an",
    frame_ms: int = _FRAME_MS,
) -> None:
    """Single Play/Pause toggle button above a full-width slider, clear of axes.

    Clicking the button once starts playback from frame 0 (``args``); clicking
    it again pauses immediately (``args2``). Opens on the final frame
    (``active = len(frames_t) - 1``) by default so every chart is immediately
    readable without clicking.

    Uses pixel ``pad.t`` from the bottom of the plot area so controls stay
    below the x-axis title at every chart height and viewport width:
    - the single toggle button sits on the left (64 px below the plot),
    - the current value readout sits on the top-right of the slider (aligned
      with the button, opposite side),
    - the slider track spans the full width below both.
    """
    animate = {"mode": "immediate", "transition": {"duration": 0}}
    if step_labels is not None:
        labels = step_labels
        cur_suffix = suffix
    elif suffix.strip() == "an":
        labels = [
            f"{fr_num(float(t), 2)} {'an' if float(t) < 2.0 else 'ans'}"
            for t in frames_t
        ]
        cur_suffix = ""
    else:
        labels = [fr_num(float(t), 2) for t in frames_t]
        cur_suffix = suffix
    active_idx = len(labels) - 1 if active is None else active
    cur_prefix = f"Instant{NNBSP}: " if prefix is None else prefix
    fig.update_layout(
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
                                "frame": {"duration": frame_ms, "redraw": redraw},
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
                "active": active_idx,
                "x": 0.0,
                "y": 0.0,
                "len": 1.0,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 72, "b": 10},
                "bgcolor": viz.GRID,
                "activebgcolor": TEAL,
                "bordercolor": viz.BASELINE,
                "borderwidth": 1,
                "ticklen": 4,
                "tickcolor": viz.BASELINE,
                "minorticklen": 0,
                "font": {"color": "rgba(0,0,0,0)"},
                "currentvalue": {
                    "visible": True,
                    "xanchor": "right",
                    "offset": 12,
                    "prefix": cur_prefix,
                    "suffix": cur_suffix,
                    "font": {"color": viz.INK_SECONDARY, "size": 12},
                },
                "steps": [
                    {
                        "method": "animate",
                        "label": lab,
                        "args": [
                            [str(i)],
                            {**animate, "frame": {"duration": 0, "redraw": redraw}},
                        ],
                    }
                    for i, lab in enumerate(labels)
                ],
            }
        ],
    )


def _frame_times(T: float, extra: list[float], stop: float) -> np.ndarray:
    grid = np.linspace(0.0, T, max(2, round(_FRAMES_PER_YEAR * T)) + 1)
    times = np.unique(np.round(np.concatenate([grid, extra]), 10))
    return times[times <= stop + 1e-12]


# --- the typical cases, together -------------------------------------------------------


def cases_figure(ts: TermSheet, pool: JourneyPool, cases: list[Case]) -> go.Figure:
    """Every typical path on one time axis, animated (module docstring)."""
    if not cases:
        raise ValueError("cases_figure needs at least one case.")
    T = pool.maturity
    times = pool.step_times
    n_steps = times.size - 1  # not ``n``: that one counts the envelope's notes
    outcomes = OUTCOMES[ts.kind]
    share, _ = outcome_shares(pool, pool.size)
    names = [outcome_label(ts, outcomes[k][0]) for k, _, _ in cases]
    legend_names = [
        f"{outcome_label(ts, outcomes[k][0])} · {fr_pct(float(share[k]))}"
        for k, _, _ in cases
    ]
    colors = [OUTCOME_COLORS[outcomes[k][0]] for k, _, _ in cases]
    levels = [100.0 * pool.spots[s] / pool.spots[s, 0] for _, s, _ in cases]
    stops = [float(pool.stop_time[s]) for _, s, _ in cases]
    flow_t = [np.array([0.0, *[r.t for r in rows]]) for _, _, rows in cases]
    flow_c = [np.array([0.0, *[r.cumulated for r in rows]]) for _, _, rows in cases]
    # ★ at a call, ◆ at a knock-in event, both kept from their date on.
    if ts.barrier_monitoring == "maturity":
        ki_hover = "KI franchie à l’échéance"
        ki_legend = "KI franchie à l’échéance"
    elif ts.barrier_monitoring == "discrete":
        ki_hover = "Touche KI (obs.)"
        ki_legend = "Touche barrière KI (obs.)"
    else:
        ki_hover = "Touche KI"
        ki_legend = "Touche barrière KI"
    marks: list[tuple[float, float, str, str, str]] = []
    for (_, s, _), lv, name in zip(cases, levels, names, strict=True):
        if np.isfinite(pool.ki_time[s]):
            j = round(pool.ki_time[s] / T * n_steps)
            marks.append((float(times[j]), float(lv[j]), "diamond", ki_hover, name))
        if pool.stop_time[s] < T - 1e-9:
            j = int(pool.stop_step[s])
            marks.append((float(times[j]), float(lv[j]), "star", "Rappel", name))
    frames_t = _frame_times(T, [r.t for _, _, rows in cases for r in rows], max(stops))
    active_levels = [
        lv[: max(1, int(pool.stop_step[s]) + 1)]
        for (_, s, _), lv in zip(cases, levels, strict=True)
    ]
    y_top = [
        min(float(np.min(lv)) for lv in active_levels),
        max(float(np.max(lv)) for lv in active_levels),
    ]
    y_top = [
        min(y_top[0], *[y for _, y in note_levels(ts)]),
        max(y_top[1], *[y for _, y in note_levels(ts)]),
    ]
    pad = 0.08 * (y_top[1] - y_top[0])
    y_top = [y_top[0] - pad, y_top[1] + pad]
    top_bottom = max(100.0, max(float(c.max()) for c in flow_c))
    y_bot = [-0.05 * top_bottom, 1.12 * top_bottom]

    def data_at(t: float) -> list[dict]:
        out = []
        heads_top, heads_bot = [], []
        for lv, stop in zip(levels, stops, strict=True):
            u = min(t, stop)
            k = int(np.searchsorted(times, u + 1e-12))
            out.append({"x": times[:k], "y": lv[:k]})
            heads_top.append((float(times[k - 1]), float(lv[k - 1])))
        for ft, fc, stop in zip(flow_t, flow_c, stops, strict=True):
            u = min(t, stop)
            j = int(np.searchsorted(ft, u + 1e-12))
            out.append({"x": [*ft[:j], u], "y": [*fc[:j], fc[j - 1]]})
            heads_bot.append((u, float(fc[j - 1])))
        shown = [m for m in marks if m[0] <= t + 1e-12]
        out.append(
            {
                "x": [m[0] for m in shown],
                "y": [m[1] for m in shown],
                "marker": {
                    "symbol": [m[2] for m in shown],
                    "size": 12,
                    "color": viz.INK,
                    "line": {"color": viz.WHITE, "width": 1},
                },
                "hovertemplate": [
                    f"<b>{m[3]}</b><br>{m[4]}<extra></extra>" for m in shown
                ],
            }
        )
        out.append(
            {
                "x": [h[0] for h in heads_top],
                "y": [h[1] for h in heads_top],
            }
        )
        out.append(
            {
                "x": [h[0] for h in heads_bot],
                "y": [h[1] for h in heads_bot],
            }
        )
        return out

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4]
    )
    last = data_at(float(frames_t[-1]))  # opens on the final state; ▶ Lecture replays
    c = len(cases)
    for i in range(c):
        fig.add_trace(
            go.Scatter(
                **last[i],
                mode="lines",
                name=legend_names[i],
                legendgroup=names[i],
                line={"color": colors[i], "width": 2},
                hovertemplate=viz.hovertemplate(
                    "%{y:.1f}", "% du fixing", name=names[i]
                ),
            ),
            row=1,
            col=1,
        )
    for i in range(c):
        fig.add_trace(
            go.Scatter(
                **last[c + i],
                mode="lines",
                name=legend_names[i],
                legendgroup=names[i],
                line={"color": colors[i], "width": 2, "shape": "hv"},
                hovertemplate=viz.hovertemplate(
                    "%{y:.2f}", "% du nominal", name=names[i]
                ),
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    fig.add_trace(
        go.Scatter(**last[2 * c], mode="markers", showlegend=False), row=1, col=1
    )
    head_marker = {
        "color": colors,
        "size": 8,
        "line": {"color": viz.WHITE, "width": 1.5},
    }
    for row, d in ((1, last[2 * c + 1]), (2, last[2 * c + 2])):
        fig.add_trace(
            go.Scatter(
                **d,
                mode="markers",
                marker=head_marker,
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=1,
        )
    # Static legend keys for the event symbols (placed after animated traces).
    symbols_present = {m[2] for m in marks}
    for sym, label in (("star", "Rappel anticipé"), ("diamond", ki_legend)):
        if sym in symbols_present:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=label,
                    legendgroup="events",
                    marker={
                        "symbol": sym,
                        "size": 10,
                        "color": viz.INK,
                        "line": {"color": viz.WHITE, "width": 1},
                    },
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
    # 3 % of room past maturity keeps the last points, heads and maturity KI gate clean.
    x_range = [0.0, 1.03 * T]
    _add_zones(fig, ts, y_top, x_range[1])
    _add_non_call_zone(fig, ts, rows=(1, 2))
    _add_obs_lines(fig, pool.obs_times, rows=(1, 2))
    _add_levels(fig, ts, row=1, col=1)
    _add_maturity_ki_gate(fig, ts, T, y_top[0], x_right=x_range[1])
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dot"},
        layer="below",
        annotation_text=f"Nominal 100{NNBSP}%",
        annotation_position="top left",
        annotation_font={"color": viz.INK_SECONDARY, "size": 11},
        annotation_bgcolor=viz.SURFACE,
        row=2,
        col=1,
    )
    fig.frames = [
        go.Frame(
            name=str(i),
            data=[go.Scatter(**d) for d in data_at(float(t))],
            traces=list(range(2 * c + 3)),
        )
        for i, t in enumerate(frames_t)
    ]
    player(fig, frames_t)
    layout = viz.base_layout(
        "Comment la note peut se terminer\u202f: une trajectoire par issue",
        f"Haut{NNBSP}: niveau du sous-jacent (% du fixing) et dates d’observation. "
        f"Bas{NNBSP}: reçu par l’investisseur (% du nominal). {pool.model}."
        f"{_monitoring_note(ts)}",
        "",
        "",
        height=_HEIGHT_CASES,
        hovermode="x unified",
        hover_title="<b>t = %{x:.2f} an</b>",
    )
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    legend_right(layout)
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(**layout)
    tickvals, ticktext = obs_axis_ticks(
        pool.obs_times,
        include_zero=True,
        max_ticks=14,
        first_call_time=_effective_first_call_time(ts, pool.obs_times),
    )
    time_title = (
        "Périodes de rappel et d’observation"
        if ts.kind == "phoenix"
        else "Périodes d’observation"
    )
    fig.update_xaxes(
        **xaxis,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor=viz.BASELINE,
        spikethickness=1,
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
    )
    fig.update_yaxes(**yaxis)
    fig.update_xaxes(range=x_range, title={"text": ""}, row=1, col=1)
    fig.update_xaxes(range=x_range, title={"text": time_title}, row=2, col=1)
    fig.update_yaxes(range=y_top, title={"text": "% du fixing"}, row=1, col=1)
    fig.update_yaxes(range=y_bot, title={"text": "Reçu (% du nominal)"}, row=2, col=1)
    return fig


def cases_table(ts: TermSheet, cases: list[Case]) -> pd.DataFrame:
    """The flow dates of every typical path, case by case."""
    outcomes = OUTCOMES[ts.kind]
    rows = [
        (outcome_label(ts, outcomes[k][0]), r) for k, _, ledger in cases for r in ledger
    ]
    return pd.DataFrame(
        {
            "Cas": [name for name, _ in rows],
            "Date (années)": [r.t for _, r in rows],
            "Niveau (% du fixing)": [r.level for _, r in rows],
            "Événement": [r.event for _, r in rows],
            "Coupon (% du nominal)": [r.coupon for _, r in rows],
            "Capital (% du nominal)": [r.capital for _, r in rows],
            "Cumul reçu (% du nominal)": [r.cumulated for _, r in rows],
        }
    )


def cases_example(ts: TermSheet, cases: list[Case]) -> str:
    """Reads the end of the lowest-total case against the highest one."""
    outcomes = OUTCOMES[ts.kind]
    worst = min(cases, key=lambda c: c[2][-1].cumulated)
    r = worst[2][-1]
    name = outcome_label(ts, outcomes[worst[0]][0]).lower()
    text = (
        f"la courbe «\u00a0{name}\u00a0» s’arrête à {fr_years(round(r.t, 2))}, au "
        f"niveau {_pct(r.level)} du fixing{NNBSP}: l’investisseur a reçu "
        f"{_pct(r.cumulated, 2)} du nominal au total."
    )
    best = max(cases, key=lambda c: c[2][-1].cumulated)
    if best is not worst:
        b = best[2][-1]
        other = outcome_label(ts, outcomes[best[0]][0]).lower()
        text += (
            f" Sur la même échelle, «\u00a0{other}\u00a0» finit à "
            f"{_pct(b.cumulated, 2)} à {fr_years(round(b.t, 2))}."
        )
    return text


# --- the N paths, over time ------------------------------------------------------------


def _alpha(n: int, opacity_scale: float = 1.0) -> float:
    """Line opacity: airy at N = 100 (0,32), light cloud at N = 2 000 (0,07)."""
    base = float(np.clip(3.2 / np.sqrt(max(n, 1)), _FAN_MIN_ALPHA, _FAN_MAX_ALPHA))
    return float(np.clip(base * opacity_scale, 0.03, 0.90))


def path_alpha(opacity_scale: float, base: float = 1.0) -> float:
    """Opacity of a mark drawn at ``base`` once the user scale is applied."""
    return float(np.clip(base * opacity_scale, 0.05, 1.0))


def envelope_traces(
    pool: JourneyPool, n: int, *, unified: bool = False
) -> list[go.Scatter]:
    """P10–P90 ribbon and haloed median of the first ``n`` notes still alive.

    Empty when fewer than five notes are alive at every date. The four traces
    share the legend group ``envelope``. ``unified=True`` drops the time line of
    the hover, for a figure whose unified box already heads with ``t = …``.
    """
    sub_levels = pool.levels[:n]
    alive_cols = np.sum(np.isfinite(sub_levels), axis=0) >= 5
    if not np.any(alive_cols):
        return []
    t_env = pool.times[alive_cols]
    p10, p50, p90 = np.nanpercentile(sub_levels[:, alive_cols], [10, 50, 90], axis=0)
    band = {"color": viz.INK_SECONDARY, "width": 1.2, "dash": "dash"}

    def hover(name: str) -> str:
        context = None if unified else "t = %{x:.2f} an"
        return viz.hovertemplate("%{y:.1f}", "% du fixing", context=context, name=name)

    return [
        go.Scatter(
            x=t_env,
            y=p90,
            mode="lines",
            name="P10–P90 (en vie)",
            legendgroup="envelope",
            line=band,
            hovertemplate=hover("P90"),
            showlegend=True,
        ),
        go.Scatter(
            x=t_env,
            y=p10,
            mode="lines",
            name="P10–P90 (en vie)",
            legendgroup="envelope",
            fill="tonexty",
            fillcolor=rgba(viz.INK, 0.075),
            line=band,
            hovertemplate=hover("P10"),
            showlegend=False,
        ),
        # White halo behind the median so it reads cleanly over dense path clusters.
        go.Scatter(
            x=t_env,
            y=p50,
            mode="lines",
            legendgroup="envelope",
            line={"color": rgba(viz.WHITE, 0.85), "width": 4.2},
            hoverinfo="skip",
            showlegend=False,
        ),
        go.Scatter(
            x=t_env,
            y=p50,
            mode="lines",
            name="Médiane (en vie)",
            legendgroup="envelope",
            line={"color": viz.INK, "width": 2.2},
            hovertemplate=hover("Médiane"),
        ),
    ]


def fan_counters(pool: JourneyPool, n: int, t: float) -> tuple[float, float, float]:
    """Shares of the first ``n`` paths at ``t``: called, touched, still alive."""
    stop, ki = pool.stop_time[:n], pool.ki_time[:n]
    called = float(np.mean((stop <= t + 1e-12) & (stop < pool.maturity - 1e-9)))
    touched = float(np.mean(np.isfinite(ki) & (ki <= t + 1e-12)))
    alive = float(np.mean(stop > t + 1e-12))
    return called, touched, alive


def _counter_text(ts: TermSheet, pool: JourneyPool, n: int, t: float) -> str:
    called, touched, alive = fan_counters(pool, n, t)
    parts = [f"<b>À {fr_years(round(t, 2))}</b>"]
    if ts.kind == "phoenix":
        parts.append(f"rappelées {fr_pct(called)}")
    if ts.kind != "capital_protected":
        if ts.barrier_monitoring == "maturity":
            if t < pool.maturity - 1e-9:
                parts.append("KI évaluée à l’échéance")
            else:
                parts.append(f"KI franchie à l’échéance {fr_pct(touched)}")
        else:
            parts.append(f"barrière touchée {fr_pct(touched)}")
    parts.append(f"encore en vie {fr_pct(alive)}")
    return "<br>".join(parts)


def fan_figure(
    ts: TermSheet,
    pool: JourneyPool,
    n: int,
    *,
    show_envelope: bool = True,
    show_stars: bool = False,
    opacity_scale: float = 1.0,
) -> go.Figure:
    """The first ``n`` paths over time, rarest outcome on top (module docstring)."""
    outcomes = OUTCOMES[ts.kind]
    share, _ = outcome_shares(pool, n)
    alpha = _alpha(n, opacity_scale)
    base_width = 1.25 if n <= 80 else (1.05 if n <= 200 else 0.85)
    T = pool.maturity
    fig = go.Figure()
    for k in sorted(range(len(outcomes)), key=lambda k: -share[k]):  # frequent first
        idx = np.flatnonzero(pool.outcome[:n] == k)
        if idx.size == 0:
            continue
        key, _raw = outcomes[k]
        label = outcome_label(ts, key)
        xs = np.tile(np.append(pool.times, np.nan), idx.size).astype(np.float32)
        ys = (
            np.column_stack([pool.levels[idx], np.full(idx.size, np.nan)])
            .ravel()
            .astype(np.float32)
        )
        # Minority outcomes get extra ink so losses and intact paths stand out clearly.
        rare = share[k] < 0.15
        a = float(np.clip(alpha * (1.85 if rare else 1.0), 0.04, 0.72))
        w = base_width + (0.2 if rare else 0.0)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=label,
                legendgroup=key,
                line={"color": rgba(OUTCOME_COLORS[key], a), "width": w},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Legend swatch in full ink: the faint path colour would not read.
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name=f"{label} · {fr_pct(float(share[k]))}",
                legendgroup=key,
                line={"color": OUTCOME_COLORS[key], "width": 3},
                hoverinfo="skip",
            )
        )
    if show_stars:
        called = np.flatnonzero(pool.stop_time[:n] < T - 1e-9)[:_STAR_MAX]
        if called.size:
            fig.add_trace(
                go.Scatter(
                    x=pool.stop_time[called],
                    y=pool.final_level[called],
                    mode="markers",
                    name="Rappel anticipé",
                    legendgroup="called",
                    marker={
                        "symbol": "star",
                        "size": 7,
                        "color": viz.INK,
                        "line": {"color": viz.WHITE, "width": 0.8},
                    },
                    hovertemplate=viz.hovertemplate(
                        "%{y:.1f}",
                        "% du fixing",
                        context="rappel à %{x:.2f} an",
                        name="",
                    ),
                    showlegend=False,
                )
            )
    if show_envelope:
        for trace in envelope_traces(pool, n):
            fig.add_trace(trace)
    finite = pool.levels[:n][np.isfinite(pool.levels[:n])]
    lv = [y for _, y in note_levels(ts)]
    p_lo, p_hi = np.percentile(finite, [0.5, 99.5])
    lo, hi = min(float(p_lo), *lv), max(float(p_hi), *lv)
    pad = 0.07 * (hi - lo)
    y_rng = [lo - pad, hi + pad]
    frames_t = _frame_times(T, [], T)

    def mask(t: float) -> dict:
        """The future, hidden: a filled rectangle from ``t`` to past maturity."""
        x0, x1 = t, T * 1.02
        return {
            "x": [x0, x1, x1, x0, x0],
            "y": [y_rng[0], y_rng[0], y_rng[1], y_rng[1], y_rng[0]],
        }

    def now(t: float) -> dict:
        return {"x": [t, t], "y": y_rng}

    def counter(t: float) -> dict:
        return {
            "x": [0.022 * T],
            "y": [y_rng[0] + 0.022 * (y_rng[1] - y_rng[0])],
            "text": [_counter_text(ts, pool, n, t)],
        }

    t_init = float(frames_t[-1])
    i_mask = len(fig.data)
    fig.add_trace(
        go.Scatter(
            **mask(t_init),
            mode="lines",
            fill="toself",
            fillcolor=viz.SURFACE,
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            **now(t_init),
            mode="lines",
            line={"color": viz.INK, "width": 1},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Opaque backdrop card behind the counter so crash paths never obscure it,
    # while keeping redraw=False for 60 FPS animation even at N = 2 000.
    n_lines = 2 + int(ts.kind == "phoenix") + int(ts.kind != "capital_protected")
    box_h = (0.044 * n_lines + 0.028) * (y_rng[1] - y_rng[0])
    box_w = 0.35 if ts.barrier_monitoring == "maturity" else 0.28
    box_x0, box_x1 = 0.012 * T, box_w * T
    box_y0, box_y1 = (
        y_rng[0] + 0.012 * (y_rng[1] - y_rng[0]),
        y_rng[0] + 0.012 * (y_rng[1] - y_rng[0]) + box_h,
    )
    fig.add_trace(
        go.Scatter(
            x=[box_x0, box_x1, box_x1, box_x0, box_x0],
            y=[box_y0, box_y0, box_y1, box_y1, box_y0],
            mode="lines",
            fill="toself",
            fillcolor=rgba(viz.SURFACE, 0.94),
            line={"color": viz.GRID, "width": 1},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    i_counter = len(fig.data)
    fig.add_trace(
        go.Scatter(
            **counter(t_init),
            mode="text",
            textposition="top right",
            textfont={"color": viz.INK, "size": 12},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    _add_non_call_zone(fig, ts)
    _add_obs_lines(fig, pool.obs_times)
    # Levels as traces, drawn over the mask: a frame never touches them.
    for name, y in note_levels(ts):
        guide_only = name == "Barrière KI (échéance)"
        fig.add_trace(
            go.Scatter(
                x=[0.0, T],
                y=[y, y],
                mode="lines",
                line={
                    "color": viz.INK_MUTED if guide_only else viz.INK_SECONDARY,
                    "width": 1.2,
                    "dash": "dot",
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=T,
            y=y,
            text=f"{name} {_pct(y, 0)}",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            yshift=2,
            font={"color": viz.INK, "size": 11},
            bgcolor=rgba(viz.SURFACE, 0.94),
            bordercolor=viz.GRID,
            borderwidth=1,
            borderpad=3,
        )
    _add_maturity_ki_gate(fig, ts, T, y_rng[0], x_right=1.015 * T, as_trace=True)
    fig.frames = [
        go.Frame(
            name=str(i),
            data=[
                go.Scatter(**mask(float(t))),
                go.Scatter(**now(float(t))),
                go.Scatter(**counter(float(t))),
            ],
            traces=[i_mask, i_mask + 1, i_counter],
        )
        for i, t in enumerate(frames_t)
    ]
    player(fig, frames_t, redraw=False)
    subtitle = (
        f"Niveau du sous-jacent (% du fixing), {pool.model}. "
        f"Enveloppe P10–P90 et médiane sur les notes en vie.{_monitoring_note(ts)}"
        if show_envelope
        else f"Niveau du sous-jacent (% du fixing), {pool.model}.{_monitoring_note(ts)}"
    )
    tickvals, ticktext = obs_axis_ticks(
        pool.obs_times,
        include_zero=True,
        max_ticks=14,
        first_call_time=_effective_first_call_time(ts, pool.obs_times),
    )
    time_title = (
        "Périodes de rappel et d’observation"
        if ts.kind == "phoenix"
        else "Périodes d’observation"
    )
    layout = viz.base_layout(
        f"{fr_num(n, 0)} trajectoires simulées, colorées selon leur issue",
        subtitle,
        time_title,
        "% du fixing",
        height=_HEIGHT_FAN,
    )
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    legend_right(layout)
    fig.update_layout(**layout)
    x_max = 1.015 * T if ts.barrier_monitoring == "maturity" else T
    fig.update_xaxes(
        range=[0.0, x_max],
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
    )
    fig.update_yaxes(range=y_rng)
    return fig


def fan_table(ts: TermSheet, pool: JourneyPool, n: int) -> pd.DataFrame:
    """Share of each outcome on the first ``n`` paths, with its 95 % interval."""
    share, half = outcome_shares(pool, n)
    possible = possible_outcomes(ts)
    return pd.DataFrame(
        {
            "Issue": [label for _, _, label in possible],
            "Part (%)": [100.0 * float(share[idx]) for idx, _, _ in possible],
            "± IC 95 % (pts)": [100.0 * float(half[idx]) for idx, _, _ in possible],
        }
    )


def fan_example(ts: TermSheet, pool: JourneyPool, n: int) -> str:
    """Reads the counters at the first (callable) date and at the end."""
    obs = pool.obs_times
    has_non_call = ts.kind == "phoenix" and ts.first_call_time > 1e-6 and obs.size > 0
    if has_non_call:
        eligible = obs[obs >= ts.first_call_time - 1e-6]
        first = float(eligible[0]) if eligible.size else float(obs[0])
    else:
        first = float(obs[0]) if obs.size else pool.maturity
    called, _touched, alive = fan_counters(pool, n, first)
    share, half = outcome_shares(pool, n)
    outcomes = OUTCOMES[ts.kind]
    labels = [outcome_label(ts, key) for key, _ in outcomes]
    top = int(np.argmax(share))
    when = "à la première date de rappel" if has_non_call else "à la première date"
    text = (
        f"{when} ({fr_years(round(first, 2))}), {fr_pct(alive)} des "
        f"{fr_num(n, 0)} notes sont encore en vie"
    )
    if ts.kind == "phoenix":
        text += f" et {fr_pct(called)} sont déjà rappelées"
    text += (
        f". À la fin, l’issue la plus fréquente est « {labels[top].lower()} »"
        f"{NNBSP}: {fr_pct(float(share[top]))} (± {fr_pct(float(half[top]))})."
    )
    return text
