"""
Time-animated anatomy, issuer cascade and funding balance charts
================================================================

Pure figure, table and worked-example builders (no Streamlit) for
``services.anatomy_evolution.AnatomyEvolution``, feeding the three switchable
views of Chart 1 (« Anatomie et valeur de la note ») in « Structurer »:

1. ``anatomy_animated_figure``: 3-panel visual equation
   ``Obligation zéro-coupon + Dérivés et coupons = Note assemblée`` over spot
   ``S_t / S_0``, evolving from ``t = 0`` to the exact terminal payoff at
   ``t = T`` with a vertical current-spot marker ``S_t``.
2. ``issuer_waterfall_animated_figure``: disaggregated issuer cascade at the
   selected current spot ``S_t`` over time ``t``, separating inception issuer
   margin (``t = 0``) from mid-life distance to par (``t > 0``).
3. ``funding_balance_animated_figure``: two-column Sources vs Uses accounting
   balance at ``S_t`` over time ``t`` (exact replication balance at every ``t``).

All three views share the unified Play/Pause + time slider (``charts/journeys.py::player``)
and pull every colour from ``charts/viz`` (zero hex literals here).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.anatomy import (
    _anatomy_main_title,
    option_brick_meta,
)
from streamlit_app.replication.charts.journeys import (
    PLAYER_BOTTOM_MARGIN,
    legend_right,
    player,
)
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.services.anatomy_evolution import (
    AnatomyEvolution,
    frame_bricks,
    initial_frame_index,
    is_inception_frame,
    nearest_spot_index,
)

try:
    from streamlit_app.replication.services.anatomy_evolution import (
        calendar_status_at as _svc_calendar_status_at,
    )
except ImportError:  # pragma: no cover - fallback before service-core merge
    _svc_calendar_status_at = None

__all__ = [
    "ANATOMY_TABLE_FORMATS",
    "BALANCE_TABLE_FORMATS",
    "TIME_TRAJECTORY_TABLE_FORMATS",
    "WATERFALL_TABLE_FORMATS",
    "anatomy_animated_example",
    "anatomy_animated_figure",
    "anatomy_animated_table",
    "anatomy_time_trajectory_example",
    "anatomy_time_trajectory_figure",
    "anatomy_time_trajectory_table",
    "funding_balance_animated_example",
    "funding_balance_animated_figure",
    "funding_balance_animated_table",
    "issuer_waterfall_animated_example",
    "issuer_waterfall_animated_figure",
    "issuer_waterfall_animated_table",
]

_PCT_NOMINAL = "% du nominal"
_SPACING = 0.075
_TICKS_X = [20, 60, 100, 140, 180]
_FRAME_MS = 380
_ANATOMY_HEIGHT = 605
_WATERFALL_HEIGHT = 595
_BALANCE_HEIGHT = 585
_TRAJECTORY_HEIGHT = 525
_WATERFALL_SLOT_FILL = 0.50

ANATOMY_TABLE_FORMATS: dict[str, str] = {
    "Instant t (ans)": "fixed:2",
    "Temps restant τ (ans)": "fixed:2",
}
WATERFALL_TABLE_FORMATS: dict[str, str] = {
    "Instant t (ans)": "fixed:2",
    "Temps restant τ (ans)": "fixed:2",
}
BALANCE_TABLE_FORMATS: dict[str, str] = {
    "Instant t (ans)": "fixed:2",
    f"Montant ({_PCT_NOMINAL})": "fixed:2",
}
TIME_TRAJECTORY_TABLE_FORMATS: dict[str, str] = {
    "Instant t (ans)": "fixed:2",
    "Temps restant τ (ans)": "fixed:2",
}


# --- shared formatting helpers -----------------------------------------------------


def _fmt_t(val: float) -> str:
    return fr_years(round(float(val), 2))


def _fmt_spot(val: float) -> str:
    return f"{fr_trim(float(val), 1)}{NNBSP}%"


def _step_labels(evo: AnatomyEvolution) -> list[str]:
    out = []
    n = evo.times.size
    for ti in range(n):
        t_lbl = _fmt_t(float(evo.times[ti]))
        if ti == 0:
            tag = "théorique" if evo.scenario.ki_hit0 else "émission"
            out.append(f"{t_lbl} ({tag})")
        elif ti == n - 1:
            out.append(f"{t_lbl} (échéance)")
        else:
            out.append(t_lbl)
    return out


def _fit_line(primary: str, fallback: str, limit: int) -> str:
    return primary if viz.visible_length(primary) <= limit else fallback


def _fit_candidates(candidates: Sequence[str], limit: int) -> str:
    """Return the first candidate within ``limit`` visible characters."""
    for cand in candidates:
        if viz.visible_length(cand) <= limit:
            return cand
    return candidates[-1][:limit]


def _obs_times_of(evo: AnatomyEvolution) -> np.ndarray:
    """Observation dates in years from ``evo`` (or fallback to term sheet)."""
    obs = getattr(evo, "obs_times", None)
    if obs is not None and np.asarray(obs).size > 0:
        return np.asarray(obs, dtype=np.float64)
    ts = evo.term_sheet
    if ts.kind == "capital_protected":
        return np.zeros(0, dtype=np.float64)
    return np.asarray(ts.build_note().observation_schedule.times, dtype=np.float64)


def _first_call_time_of(evo: AnatomyEvolution) -> float:
    """First autocall date in years from ``evo`` (or fallback to term sheet)."""
    fc = getattr(evo, "first_call_time", None)
    if fc is not None and float(fc) > 0.0:
        return float(fc)
    ts = evo.term_sheet
    return float(ts.first_call_time) if ts.kind == "phoenix" else 0.0


def _calendar_status(evo: AnatomyEvolution, ti: int) -> str:
    """Short French calendar status at frame ``ti``, delegating to service when present."""
    if _svc_calendar_status_at is not None:
        status = str(_svc_calendar_status_at(evo, ti))
        if ti == 0 and evo.scenario.ki_hit0 and "théorique" not in status.lower():
            return "comparatif théorique"
        return status
    n = evo.times.size
    if ti == 0:
        return "comparatif théorique" if evo.scenario.ki_hit0 else "émission"
    if ti == n - 1:
        return "échéance"
    t_now = float(evo.times[ti])
    ts = evo.term_sheet
    fc = _first_call_time_of(evo)
    if ts.kind == "phoenix" and fc > 1e-9 and t_now < fc - 1e-9:
        return "non-rappelable"
    obs = _obs_times_of(evo)
    if ts.kind != "capital_protected" and obs.size > 0:
        future = obs[obs > t_now + 1e-9]
        if future.size > 0:
            days = max(1, round(float(future[0] - t_now) * 252.0))
            if days <= 7:
                return f"constat dans {days} j"
            return "vie courante"
    return "vie courante"


def _thinned_obs_times(
    obs_times: np.ndarray,
    maturity: float,
    *,
    first_call_time: float = 0.0,
    max_markers: int = 5,
) -> np.ndarray:
    """Select at most ``max_markers`` interior observation dates to keep timelines crisp."""
    obs = np.asarray(obs_times, dtype=np.float64)
    if obs.size == 0:
        return np.zeros(0, dtype=np.float64)
    interior = obs[(obs > 1e-6) & (obs < maturity - 1e-6)]
    if first_call_time > 1e-6:
        interior = interior[np.abs(interior - first_call_time) > 1e-4]
    if interior.size <= max_markers:
        return interior
    months = np.round(interior * 12.0).astype(int)
    annual = interior[months % 12 == 0]
    if 1 <= annual.size <= max_markers:
        return annual
    semi = interior[months % 6 == 0]
    if 1 <= semi.size <= max_markers:
        return semi
    idx = np.round(np.linspace(0, interior.size - 1, max_markers)).astype(int)
    return np.unique(interior[idx])


def _align_curve_to_grid(
    src_x: np.ndarray, src_y: np.ndarray, dst_x: np.ndarray
) -> np.ndarray:
    """Interpolate ``(src_x, src_y)`` onto ``dst_x`` while preserving NaN masks."""
    sx = np.asarray(src_x, dtype=np.float64)
    sy = np.asarray(src_y, dtype=np.float64)
    dx = np.asarray(dst_x, dtype=np.float64)
    if sx.size == dx.size and np.allclose(sx, dx, atol=1e-9):
        return sy.copy()
    finite = np.isfinite(sx) & np.isfinite(sy)
    if int(np.sum(finite)) < 2:
        return np.full(dx.shape, np.nan, dtype=np.float64)
    fx = sx[finite]
    fy = sy[finite]
    order = np.argsort(fx)
    fx, fy = fx[order], fy[order]
    out = np.interp(dx, fx, fy)
    out[(dx < fx[0] - 1e-9) | (dx > fx[-1] + 1e-9)] = np.nan
    idx_r = np.searchsorted(sx, dx, side="left")
    for j, x_val in enumerate(dx):
        if not np.isfinite(out[j]):
            continue
        ir = int(idx_r[j])
        if ir < sx.size and abs(float(sx[ir]) - float(x_val)) <= 1e-9:
            if not np.isfinite(sy[ir]):
                out[j] = np.nan
        elif 0 < ir < sx.size and not (np.isfinite(sy[ir - 1]) and np.isfinite(sy[ir])):
            out[j] = np.nan
    return out


def _panel_titles_at(
    evo: AnatomyEvolution, ti: int, spot_idx: int
) -> tuple[str, str, str]:
    """Two-line subplot headers tying each panel curve to its value at ``(t, S_t)``."""
    ts = evo.term_sheet
    bricks, opt_bricks, funding = frame_bricks(evo, ti, spot_idx)
    zero = bricks["Zéro-coupon"]
    coupons = bricks["Coupons"]
    cost = zero + coupons + bricks["Options"]
    estimated = cost - funding
    t_tag = f"t = {fr_num(float(evo.times[ti]), 2)} an"
    if float(evo.times[ti]) >= 2.0 - 1e-6:
        t_tag = f"t = {fr_num(float(evo.times[ti]), 2)} ans"

    t1 = f"<b>1. Obligation zéro-coupon</b><br>{t_tag}{NNBSP}: {fr_num(zero)}{NNBSP}%"
    if ts.kind == "phoenix":
        early = opt_bricks.get("Rappel anticipé", 0.0)
        put = opt_bricks.get("Put KI vendu", 0.0)
        head2 = (
            "<b>2. Dérivés (Put vanille activé)</b><br>"
            if evo.scenario.ki_hit0
            else "<b>2. Dérivés et coupons</b><br>"
        )
        t2 = (
            head2
            + f"Put {fr_signed(put)}{NNBSP}% · Rappel {fr_signed(early)}{NNBSP}% · "
            + f"Cpn {fr_signed(coupons)}{NNBSP}%"
        )
    elif ts.kind == "reverse_convertible":
        put = opt_bricks.get("Put KI vendu", bricks["Options"])
        head2 = (
            "<b>2. Put vanille activé et coupons</b><br>"
            if evo.scenario.ki_hit0
            else "<b>2. Put vendu et coupons</b><br>"
        )
        t2 = (
            head2
            + f"Put {fr_signed(put)}{NNBSP}% · Coupons {fr_signed(coupons)}{NNBSP}%"
        )
    elif "Call plafond vendu" in opt_bricks:
        c_long = opt_bricks["Call acheté"]
        c_short = opt_bricks["Call plafond vendu"]
        t2 = (
            "<b>2. Call spread</b><br>"
            f"Call {fr_signed(c_long)}{NNBSP}% · Plafond {fr_signed(c_short)}{NNBSP}%"
        )
    else:
        c_long = opt_bricks.get("Call acheté", bricks["Options"])
        t2 = f"<b>2. Call acheté</b><br>{t_tag}{NNBSP}: {fr_signed(c_long)}{NNBSP}%"

    if is_inception_frame(evo, ti, spot_idx):
        margin = 100.0 - estimated
        tail = f"Marge {fr_num(margin)}{NNBSP}%"
    else:
        gap = estimated - 100.0
        tail = f"Δ pair {fr_signed(gap)}{NNBSP}%"
    t3 = (
        "<b>3. Note assemblée</b><br>"
        f"Coût {fr_num(cost)}{NNBSP}% · Est. {fr_num(estimated)}{NNBSP}% · {tail}"
    )
    return t1, t2, t3


def _anatomy_subtitle(evo: AnatomyEvolution, ti: int, spot_pct: float) -> str:
    """Two-line dynamic subtitle strictly within the 55-char per-line budget."""
    t_str = _fmt_t(float(evo.times[ti]))
    tau_str = _fmt_t(float(evo.taus[ti]))
    m_cnt = int(evo.missed_per_time[ti])
    sc_lbl = evo.scenario.short_label
    status = _calendar_status(evo, ti)
    c1_parts = [f"t = {t_str}", f"τ = {tau_str}", sc_lbl]
    if status:
        c1_parts.append(status)
    if m_cnt > 0:
        c1_parts.append(f"{m_cnt} mém.")
    c2_parts = [f"t = {t_str}", sc_lbl]
    if status:
        c2_parts.append(status)
    if m_cnt > 0:
        c2_parts.append(f"{m_cnt} mém.")
    c3_parts = (
        [f"t = {t_str}", status]
        if status
        else [f"t = {t_str}", f"τ = {tau_str}", sc_lbl]
    )
    if m_cnt > 0 and status:
        c3_parts.append(f"{m_cnt} mém.")
    line1 = _fit_candidates(
        [
            " · ".join(c1_parts),
            " · ".join(c2_parts),
            " · ".join(c3_parts),
            f"t = {t_str} · {status}" if status else f"t = {t_str} · τ = {tau_str}",
            f"t = {t_str} · τ = {tau_str}",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    spread_bp = 1e4 * evo.funding_spread
    line2 = _fit_candidates(
        [
            (
                f"Sₜ = {_fmt_spot(spot_pct)} · bleu{NNBSP}: acheté · rouge{NNBSP}: vendu "
                f"({fr_num(spread_bp, 0)}{NNBSP}pb)"
            ),
            f"Sₜ = {_fmt_spot(spot_pct)} · bleu{NNBSP}: acheté · rouge{NNBSP}: vendu",
            f"bleu{NNBSP}: acheté · rouge{NNBSP}: vendu ({fr_num(spread_bp, 0)}{NNBSP}pb)",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    return f"{line1}<br>{line2}"


def _add_vline_panel(
    fig: go.Figure,
    col: int,
    x_val: float,
    label: str,
    *,
    position: str = "top right",
    dash: str = "dot",
    color: str = viz.INK_MUTED,
    width: float = 1.0,
) -> None:
    fig.add_vline(
        x=x_val,
        line={"color": color, "width": width, "dash": dash},
        layer="below",
        annotation_text=label,
        annotation_position=position,
        annotation_font={"color": viz.INK_SECONDARY, "size": 10},
        annotation_bgcolor=viz.SURFACE,
        row=1,
        col=col,
    )


def _add_excluded_ki_zone(fig: go.Figure, col: int, x_lo: float, ki_x: float) -> None:
    fig.add_vrect(
        x0=x_lo,
        x1=ki_x,
        fillcolor=viz.fill_color(viz.INK_MUTED, 0.08),
        line_width=0,
        layer="below",
        row=1,
        col=col,
    )
    if col == 3 and ki_x - x_lo >= 20.0:
        fig.add_annotation(
            x=0.5 * (x_lo + ki_x),
            y=0.5,
            yref="y domain",
            text="Zone KI<br>exclue",
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            font={"color": viz.INK_MUTED, "size": 9},
            row=1,
            col=col,
        )


# --- View 1: Animated 3-panel Anatomy Equation ------------------------------------


def _reference_panel2_series(
    evo: AnatomyEvolution,
    ref_evo: AnatomyEvolution,
    ref_ti: int,
) -> np.ndarray:
    """Select and align the reference scenario's Panel 2 curve onto ``evo.spots_pct``."""
    ts = evo.term_sheet
    if ts.kind == "capital_protected":
        raw = sum(ref_evo.option_legs[k][ref_ti] for k in ref_evo.option_keys)
    elif (
        evo.scenario.ki_hit0 != ref_evo.scenario.ki_hit0
        and "Put KI vendu" in ref_evo.option_legs
    ):
        raw = ref_evo.option_legs["Put KI vendu"][ref_ti]
    elif evo.scenario.missed_cap != ref_evo.scenario.missed_cap:
        raw = ref_evo.coupons[ref_ti]
    else:
        raw = ref_evo.coupons[ref_ti] + sum(
            ref_evo.option_legs[k][ref_ti] for k in ref_evo.option_keys
        )
    return _align_curve_to_grid(ref_evo.spots_pct, raw, evo.spots_pct)


def _reference_panel_curves(
    evo: AnatomyEvolution, reference_evo: AnatomyEvolution | None
) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    """Pre-aligned per-frame ``(panel2, panel3)`` reference curves, or ``None``."""
    if reference_evo is None or reference_evo.scenario.key == evo.scenario.key:
        return None
    p2: list[np.ndarray] = []
    p3: list[np.ndarray] = []
    for ti in range(evo.times.size):
        ref_ti = int(np.argmin(np.abs(reference_evo.times - evo.times[ti])))
        p2.append(_reference_panel2_series(evo, reference_evo, ref_ti))
        p3.append(
            _align_curve_to_grid(
                reference_evo.spots_pct,
                reference_evo.replication_cost[ref_ti],
                evo.spots_pct,
            )
        )
    return p2, p3


def _anatomy_frame_traces(
    evo: AnatomyEvolution,
    ti: int,
    spot_idx: int,
    *,
    ref_p2: np.ndarray | None = None,
    ref_p3: np.ndarray | None = None,
) -> list[go.Scatter]:
    """Build the ordered trace updates for frame ``ti`` of the 3-panel equation."""
    ts = evo.term_sheet
    x = evo.spots_pct
    sx = float(x[spot_idx])
    bond_y = np.full_like(x, float(evo.zero_coupon[ti]))
    bond_pt = float(evo.zero_coupon[ti])
    note_y = evo.replication_cost[ti]
    note_pt = float(note_y[spot_idx])
    est_y = evo.estimated_value[ti]
    est_pt = float(est_y[spot_idx])

    traces: list[go.Scatter] = [
        go.Scatter(x=x, y=bond_y),
        go.Scatter(x=[sx], y=[bond_pt]),
    ]
    if ts.kind == "capital_protected":
        c_long = evo.option_legs["Call acheté"][ti]
        if "Call plafond vendu" in evo.option_legs:
            c_short = evo.option_legs["Call plafond vendu"][ti]
            c_net = c_long + c_short
            traces.extend(
                [
                    go.Scatter(x=x, y=c_long),
                    go.Scatter(x=x, y=c_short),
                    go.Scatter(x=x, y=c_net),
                    go.Scatter(x=[sx], y=[float(c_net[spot_idx])]),
                ]
            )
        else:
            traces.extend(
                [
                    go.Scatter(x=x, y=c_long),
                    go.Scatter(x=[sx], y=[float(c_long[spot_idx])]),
                ]
            )
    elif ts.kind == "reverse_convertible":
        cpn_y = evo.coupons[ti]
        put_y = evo.option_legs["Put KI vendu"][ti]
        traces.extend(
            [
                go.Scatter(x=x, y=cpn_y),
                go.Scatter(x=x, y=put_y),
                go.Scatter(
                    x=[sx, sx], y=[float(cpn_y[spot_idx]), float(put_y[spot_idx])]
                ),
            ]
        )
    else:
        cpn_y = evo.coupons[ti]
        early_y = evo.option_legs["Rappel anticipé"][ti]
        put_y = evo.option_legs["Put KI vendu"][ti]
        traces.extend(
            [
                go.Scatter(x=x, y=cpn_y),
                go.Scatter(x=x, y=early_y),
                go.Scatter(x=x, y=put_y),
                go.Scatter(
                    x=[sx, sx, sx],
                    y=[
                        float(cpn_y[spot_idx]),
                        float(early_y[spot_idx]),
                        float(put_y[spot_idx]),
                    ],
                ),
            ]
        )
    if ref_p2 is not None:
        traces.append(go.Scatter(x=x, y=ref_p2))

    # Panel 3: risk-free replication cost, estimated value (r + spread), active
    # markers, and optional ghost reference (terminal payoff stays static).
    traces.extend(
        [
            go.Scatter(x=x, y=note_y),
            go.Scatter(x=x, y=est_y),
            go.Scatter(x=[sx, sx], y=[note_pt, est_pt]),
        ]
    )
    if ref_p3 is not None:
        traces.append(go.Scatter(x=x, y=ref_p3))
    return traces


def anatomy_animated_figure(
    evo: AnatomyEvolution,
    spot_pct: float,
    *,
    reference_evo: AnatomyEvolution | None = None,
) -> go.Figure:
    """Time-animated 3-panel visual equation ``Bond + Options/Coupons = Note``."""
    ts = evo.term_sheet
    x = evo.spots_pct
    spot_idx = nearest_spot_index(evo, spot_pct)
    sx = float(x[spot_idx])
    init_idx = initial_frame_index(evo)
    init_titles = _panel_titles_at(evo, init_idx, spot_idx)
    ref_curves = _reference_panel_curves(evo, reference_evo)
    ref_lbl = (
        f"Réf. ({reference_evo.scenario.short_label})"
        if (ref_curves is not None and reference_evo is not None)
        else ""
    )
    put_label = "Put vanille activé" if evo.scenario.ki_hit0 else "Put KI vendu"

    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        horizontal_spacing=_SPACING,
        subplot_titles=init_titles,
    )

    # --- Panel 1: Zero-coupon bond (pull-to-par over time) ------------------------
    bond_lvl = 100.0 * ts.protection_level if ts.kind == "capital_protected" else 100.0
    bond_init = np.full_like(x, float(evo.zero_coupon[init_idx]))
    fig.add_trace(
        go.Scatter(
            x=x,
            y=bond_init,
            mode="lines",
            name="Obligation zéro-coupon",
            showlegend=False,
            line=viz.line_style(viz.DIVERGING_COOL),
            fill="tozeroy",
            fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.12),
            hovertemplate=viz.hovertemplate(
                "%{y:.1f}", _PCT_NOMINAL, name="Zéro-coupon"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[sx],
            y=[float(evo.zero_coupon[init_idx])],
            mode="markers",
            name="Zéro-coupon à Sₜ",
            showlegend=False,
            marker=viz.marker_style(viz.DIVERGING_COOL, size=8),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=bond_lvl,
        line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
        layer="below",
        row=1,
        col=1,
    )

    # --- Panel 2: Derivatives and coupons -----------------------------------------
    y_arrays: list[np.ndarray] = [
        np.array([0.0, bond_lvl], dtype=np.float64),
        evo.zero_coupon,
        evo.replication_cost,
        evo.estimated_value,
    ]
    if ts.kind == "capital_protected":
        c_long_all = evo.option_legs["Call acheté"]
        y_arrays.append(c_long_all)
        if "Call plafond vendu" in evo.option_legs:
            c_short_all = evo.option_legs["Call plafond vendu"]
            c_net_all = c_long_all + c_short_all
            y_arrays.extend([c_short_all, c_net_all])
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=c_long_all[init_idx],
                    mode="lines",
                    name="Call ATM acheté",
                    showlegend=False,
                    line={**viz.line_style(viz.DIVERGING_COOL, "dot"), "width": 1.8},
                    hovertemplate=viz.hovertemplate(
                        "+%{y:.1f}", _PCT_NOMINAL, name="Call acheté"
                    ),
                ),
                row=1,
                col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=c_short_all[init_idx],
                    mode="lines",
                    name="Call plafond vendu",
                    showlegend=False,
                    line=viz.line_style(viz.DIVERGING_WARM, "dash"),
                    fill="tozeroy",
                    fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.15),
                    hovertemplate=viz.hovertemplate(
                        "%{y:.1f}", _PCT_NOMINAL, name="Call plafond vendu"
                    ),
                ),
                row=1,
                col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=c_net_all[init_idx],
                    mode="lines",
                    name="Call spread net",
                    showlegend=False,
                    line={**viz.line_style(viz.DIVERGING_COOL), "width": 2.4},
                    fill="tozeroy",
                    fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.16),
                    hovertemplate=viz.hovertemplate(
                        "+%{y:.1f}", _PCT_NOMINAL, name="Call spread net"
                    ),
                ),
                row=1,
                col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=[sx],
                    y=[float(c_net_all[init_idx, spot_idx])],
                    mode="markers",
                    name="Options à Sₜ",
                    showlegend=False,
                    marker=viz.marker_style(viz.DIVERGING_COOL, size=8),
                    hoverinfo="skip",
                ),
                row=1,
                col=2,
            )
            _add_vline_panel(fig, 2, 100.0, "S₀", position="top left")
            if ts.cap is not None:
                _add_vline_panel(
                    fig,
                    2,
                    100.0 * ts.cap,
                    f"Plafond {fr_pct(ts.cap, 0)}",
                    position="top right",
                )
            fig.add_annotation(
                x=0.02,
                y=0.02,
                xref="x2 domain",
                yref="y2 domain",
                text=f"Trait plein{NNBSP}: spread net · pointillé{NNBSP}: call",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                font={"color": viz.INK_SECONDARY, "size": 9.5},
                bgcolor=viz.fill_color(viz.SURFACE, 0.88),
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=c_long_all[init_idx],
                    mode="lines",
                    name="Call ATM acheté",
                    showlegend=False,
                    line={**viz.line_style(viz.DIVERGING_COOL), "width": 2.4},
                    fill="tozeroy",
                    fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.16),
                    hovertemplate=viz.hovertemplate(
                        "+%{y:.1f}", _PCT_NOMINAL, name="Call acheté"
                    ),
                ),
                row=1,
                col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=[sx],
                    y=[float(c_long_all[init_idx, spot_idx])],
                    mode="markers",
                    name="Call à Sₜ",
                    showlegend=False,
                    marker=viz.marker_style(viz.DIVERGING_COOL, size=8),
                    hoverinfo="skip",
                ),
                row=1,
                col=2,
            )
            _add_vline_panel(fig, 2, 100.0, "S₀", position="top left")
    elif ts.kind == "reverse_convertible":
        cpn_all = evo.coupons
        put_all = evo.option_legs["Put KI vendu"]
        y_arrays.extend([cpn_all, put_all])
        fig.add_trace(
            go.Scatter(
                x=x,
                y=cpn_all[init_idx],
                mode="lines",
                name="Coupons fixes",
                showlegend=False,
                line=viz.line_style(viz.DIVERGING_COOL),
                fill="tozeroy",
                fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.16),
                hovertemplate=viz.hovertemplate(
                    "+%{y:.1f}", _PCT_NOMINAL, name="Coupons restants"
                ),
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=put_all[init_idx],
                mode="lines",
                name=put_label,
                showlegend=False,
                line=viz.line_style(viz.DIVERGING_WARM, "dash"),
                fill="tozeroy",
                fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.16),
                hovertemplate=viz.hovertemplate(
                    "%{y:.1f}", _PCT_NOMINAL, name=put_label
                ),
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=[sx, sx],
                y=[
                    float(cpn_all[init_idx, spot_idx]),
                    float(put_all[init_idx, spot_idx]),
                ],
                mode="markers",
                name="Composantes à Sₜ",
                showlegend=False,
                marker={
                    "color": [viz.DIVERGING_COOL, viz.DIVERGING_WARM],
                    "size": 8,
                    "line": {"color": viz.SURFACE, "width": 2},
                },
                hoverinfo="skip",
            ),
            row=1,
            col=2,
        )
        _add_vline_panel(
            fig,
            2,
            100.0 * ts.ki_barrier,
            f"KI {fr_pct(ts.ki_barrier, 0)}",
            position="bottom left",
            dash="solid",
        )
    else:
        cpn_all = evo.coupons
        early_all = evo.option_legs["Rappel anticipé"]
        put_all = evo.option_legs["Put KI vendu"]
        y_arrays.extend([cpn_all, early_all, put_all])
        call_x = 100.0 * ts.autocall_trigger
        for col_i in (2, 3):
            fig.add_vrect(
                x0=call_x,
                x1=float(x[-1]),
                fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.055),
                line_width=0,
                layer="below",
                row=1,
                col=col_i,
            )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=cpn_all[init_idx],
                mode="lines",
                name="Coupons conditionnels",
                showlegend=False,
                line=viz.line_style(viz.DIVERGING_COOL),
                fill="tozeroy",
                fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.15),
                hovertemplate=viz.hovertemplate(
                    "+%{y:.1f}", _PCT_NOMINAL, name="Coupons"
                ),
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=early_all[init_idx],
                mode="lines",
                name="Rappel anticipé",
                showlegend=False,
                line={**viz.line_style(viz.DIVERGING_COOL, "dot"), "width": 1.8},
                hovertemplate=viz.hovertemplate(
                    "+%{y:.1f}", _PCT_NOMINAL, name="Rappel anticipé"
                ),
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=put_all[init_idx],
                mode="lines",
                name=put_label,
                showlegend=False,
                line=viz.line_style(viz.DIVERGING_WARM, "dash"),
                fill="tozeroy",
                fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.16),
                hovertemplate=viz.hovertemplate(
                    "%{y:.1f}", _PCT_NOMINAL, name=put_label
                ),
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=[sx, sx, sx],
                y=[
                    float(cpn_all[init_idx, spot_idx]),
                    float(early_all[init_idx, spot_idx]),
                    float(put_all[init_idx, spot_idx]),
                ],
                mode="markers",
                name="Composantes à Sₜ",
                showlegend=False,
                marker={
                    "color": [
                        viz.DIVERGING_COOL,
                        viz.DIVERGING_COOL,
                        viz.DIVERGING_WARM,
                    ],
                    "size": 8,
                    "line": {"color": viz.SURFACE, "width": 2},
                },
                hoverinfo="skip",
            ),
            row=1,
            col=2,
        )
        ki_x = 100.0 * ts.ki_barrier
        cb_x = 100.0 * ts.coupon_barrier
        if abs(cb_x - ki_x) < 1e-6:
            _add_vline_panel(
                fig,
                2,
                ki_x,
                f"KI et cpn {fr_pct(ts.ki_barrier, 0)}",
                position="bottom right",
                dash="solid",
            )
        else:
            _add_vline_panel(
                fig,
                2,
                ki_x,
                f"KI {fr_pct(ts.ki_barrier, 0)}",
                position="bottom left",
                dash="solid",
            )
            _add_vline_panel(
                fig,
                2,
                cb_x,
                f"Cpn {fr_pct(ts.coupon_barrier, 0)}",
                position="top left",
            )
        _add_vline_panel(
            fig,
            2,
            call_x,
            f"Rappel {fr_pct(ts.autocall_trigger, 0)}",
            position="top right",
        )
        fig.add_annotation(
            x=0.98,
            y=0.02,
            xref="x2 domain",
            yref="y2 domain",
            text=f"Trait plein{NNBSP}: coupons · pointillé{NNBSP}: rappel",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"color": viz.INK_SECONDARY, "size": 9.5},
            bgcolor=viz.fill_color(viz.SURFACE, 0.88),
        )

    if ref_curves is not None:
        ref_p2_all, ref_p3_all = ref_curves
        y_arrays.extend([np.vstack(ref_p2_all), np.vstack(ref_p3_all)])
        fig.add_trace(
            go.Scatter(
                x=x,
                y=ref_p2_all[init_idx],
                mode="lines",
                name=ref_lbl,
                showlegend=False,
                line={"color": viz.INK_MUTED, "width": 1.6, "dash": "dot"},
                hovertemplate=viz.hovertemplate("%{y:.1f}", _PCT_NOMINAL, name=ref_lbl),
            ),
            row=1,
            col=2,
        )

    # --- Panel 3: Assembled note (replication cost + estimated value + funding band)
    note_init = evo.replication_cost[init_idx]
    est_init = evo.estimated_value[init_idx]
    note_terminal = evo.replication_cost[-1]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=note_init,
            mode="lines",
            name="Coût de réplication",
            showlegend=False,
            line={**viz.line_style(viz.INK, "solid"), "width": 2.5},
            fill="tozeroy",
            fillcolor=viz.fill_color(viz.INK_MUTED, 0.05),
            hovertemplate=viz.hovertemplate(
                "%{y:.1f}", _PCT_NOMINAL, name="Coût sans risque"
            ),
        ),
        row=1,
        col=3,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=est_init,
            mode="lines",
            name="Valeur estimée (r + spread)",
            showlegend=False,
            line={**viz.line_style(viz.DIVERGING_WARM, "dash"), "width": 2.0},
            fill="tonexty",
            fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.16),
            hovertemplate=viz.hovertemplate(
                "%{y:.1f}", _PCT_NOMINAL, name="Valeur estimée"
            ),
        ),
        row=1,
        col=3,
    )
    fig.add_trace(
        go.Scatter(
            x=[sx, sx],
            y=[float(note_init[spot_idx]), float(est_init[spot_idx])],
            mode="markers",
            name="Note à Sₜ",
            showlegend=False,
            marker={
                "color": [viz.INK, viz.DIVERGING_WARM],
                "size": [9, 8],
                "symbol": ["circle", "diamond"],
                "line": {"color": viz.SURFACE, "width": 2},
            },
            hoverinfo="skip",
        ),
        row=1,
        col=3,
    )
    if ref_curves is not None:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=ref_curves[1][init_idx],
                mode="lines",
                name=ref_lbl,
                showlegend=False,
                line={"color": viz.INK_MUTED, "width": 1.6, "dash": "dot"},
                hovertemplate=viz.hovertemplate("%{y:.1f}", _PCT_NOMINAL, name=ref_lbl),
            ),
            row=1,
            col=3,
        )
    # Static terminal payoff reference placed AFTER all animated traces so trace
    # indices 0..n_anim-1 stay contiguous for frame updates.
    n_anim_traces = len(fig.data)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=note_terminal,
            mode="lines",
            name="Payoff à l’échéance",
            showlegend=False,
            line={"color": viz.BASELINE, "width": 1.4, "dash": "dashdot"},
            hovertemplate=viz.hovertemplate("%{y:.1f}", _PCT_NOMINAL, name="Échéance"),
        ),
        row=1,
        col=3,
    )
    p3_cue = (
        f"Plein{NNBSP}: coût · tireté{NNBSP}: est. · point.{NNBSP}: réf."
        if ref_curves is not None
        else f"Plein{NNBSP}: coût · tireté{NNBSP}: estimée"
    )
    fig.add_annotation(
        x=0.02 if ts.kind == "capital_protected" else 0.98,
        y=0.02,
        xref="x3 domain",
        yref="y3 domain",
        text=p3_cue,
        showarrow=False,
        xanchor="left" if ts.kind == "capital_protected" else "right",
        yanchor="bottom",
        font={"color": viz.INK_SECONDARY, "size": 9.5},
        bgcolor=viz.fill_color(viz.SURFACE, 0.88),
    )

    if ts.kind == "capital_protected":
        _add_vline_panel(fig, 3, 100.0, "S₀", position="top left")
        if ts.cap is not None:
            _add_vline_panel(
                fig,
                3,
                100.0 * ts.cap,
                f"Plafond {fr_pct(ts.cap, 0)}",
                position="bottom right",
            )
    else:
        _add_vline_panel(
            fig,
            3,
            100.0 * ts.ki_barrier,
            f"KI {fr_pct(ts.ki_barrier, 0)}",
            position="bottom left",
            dash="solid",
        )
        if ts.kind == "phoenix":
            _add_vline_panel(
                fig,
                3,
                100.0 * ts.autocall_trigger,
                f"Rappel {fr_pct(ts.autocall_trigger, 0)}",
                position="top right",
            )

    # Excluded zone under continuous intact KI + zero/par lines + active S_t marker.
    for col_i in (1, 2, 3):
        fig.add_hline(
            y=0.0,
            line={"color": viz.BASELINE, "width": 1.2},
            layer="below",
            row=1,
            col=col_i,
        )
        if evo.scenario.mask_below_ki and ts.kind != "capital_protected" and col_i >= 2:
            _add_excluded_ki_zone(fig, col_i, float(x[0]), 100.0 * ts.ki_barrier)
        fig.add_vline(
            x=sx,
            line={"color": viz.INK_SECONDARY, "width": 1.1, "dash": "dashdot"},
            layer="below",
            annotation_text=f"Sₜ {_fmt_spot(sx)}" if col_i == 1 else "",
            annotation_position="bottom right",
            annotation_font={"color": viz.INK_SECONDARY, "size": 9},
            annotation_bgcolor=viz.SURFACE,
            row=1,
            col=col_i,
        )
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
        layer="below",
        row=1,
        col=3,
    )

    # Equation '+' and '=' operators between the three panels.
    panel_w = (1.0 - 2.0 * _SPACING) / 3.0
    for x_op, sym in (
        (panel_w + 0.5 * _SPACING, "+"),
        (2.0 * panel_w + 1.5 * _SPACING, "="),
    ):
        fig.add_annotation(
            x=x_op,
            y=0.52,
            xref="paper",
            yref="paper",
            text=f"<b>{sym}</b>",
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            font={"color": viz.INK_SECONDARY, "size": 22, "family": viz.FONT_FAMILY},
        )

    # First 3 annotations are subplot titles (updated per frame); rest are static.
    title_templates = []
    for ann in fig.layout.annotations[:3]:
        ann.update(
            yshift=8,
            font={"color": viz.INK, "size": 11, "family": viz.FONT_FAMILY},
        )
        title_templates.append(ann.to_plotly_json())
    static_anns = [ann.to_plotly_json() for ann in fig.layout.annotations[3:]]

    def _frame_anns(ti: int) -> list[dict]:
        t_pair = _panel_titles_at(evo, ti, spot_idx)
        dyn = [
            {**tpl, "text": txt}
            for tpl, txt in zip(title_templates, t_pair, strict=True)
        ]
        return [*dyn, *static_anns]

    anim_idx = list(range(n_anim_traces))
    fig.frames = [
        go.Frame(
            name=str(ti),
            data=_anatomy_frame_traces(
                evo,
                ti,
                spot_idx,
                ref_p2=ref_curves[0][ti] if ref_curves is not None else None,
                ref_p3=ref_curves[1][ti] if ref_curves is not None else None,
            ),
            traces=anim_idx,
            layout={
                "title": {"subtitle": {"text": _anatomy_subtitle(evo, ti, sx)}},
                "annotations": _frame_anns(ti),
            },
        )
        for ti in range(evo.times.size)
    ]

    layout = viz.base_layout(
        _anatomy_main_title(ts),
        _anatomy_subtitle(evo, init_idx, sx),
        "",
        "",
        height=_ANATOMY_HEIGHT,
        hovermode="x unified",
    )
    layout["margin"]["t"] = layout["margin"]["t"] + 54
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(**layout)

    finite_vals = np.concatenate([a[np.isfinite(a)] for a in y_arrays if a.size])
    y_low = float(np.min(finite_vals)) if finite_vals.size else 0.0
    y_high = float(np.max(finite_vals)) if finite_vals.size else 120.0
    pad_low = min(-10.0, y_low * 1.20) if y_low < 0.0 else -8.0
    pad_high = max(130.0, y_high * 1.18)

    for col_i in (1, 2, 3):
        fig.update_xaxes(
            **{
                **xaxis,
                "range": [float(x[0]), float(x[-1])],
                "autorange": False,
                "tickvals": _TICKS_X,
                "hoverformat": ".0f",
                "unifiedhovertitle": {
                    "text": f"<b>S<sub>t</sub>/S<sub>0</sub> = %{{x:.0f}}{NNBSP}%</b>"
                },
                "title": {
                    "text": (
                        "Spot courant S<sub>t</sub>/S<sub>0</sub> (% du spot initial)"
                        if col_i == 2
                        else ""
                    ),
                    "font": {"color": viz.INK_SECONDARY, "size": 12},
                },
            },
            row=1,
            col=col_i,
        )
        fig.update_yaxes(
            **{
                **yaxis,
                "range": [pad_low, pad_high],
                "autorange": False,
                "title": {
                    "text": (
                        f"Valeur à l’instant t ({_PCT_NOMINAL})" if col_i == 1 else ""
                    ),
                    "font": {"color": viz.INK_SECONDARY, "size": 12},
                },
            },
            row=1,
            col=col_i,
        )

    player(
        fig,
        evo.times,
        redraw=True,
        active=init_idx,
        step_labels=_step_labels(evo),
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


def anatomy_animated_table(evo: AnatomyEvolution, spot_pct: float) -> pd.DataFrame:
    """Time evolution of every building block at the selected spot ``S_t``."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    ts = evo.term_sheet
    rows: list[dict[str, float]] = []
    for ti in range(evo.times.size):
        bricks, opt_bricks, funding = frame_bricks(evo, ti, spot_idx)
        cost = float(evo.replication_cost[ti, spot_idx])
        est = float(evo.estimated_value[ti, spot_idx])
        row: dict[str, float] = {
            "Instant t (ans)": round(float(evo.times[ti]), 4),
            "Temps restant τ (ans)": round(float(evo.taus[ti]), 4),
            f"Zéro-coupon ({_PCT_NOMINAL})": bricks["Zéro-coupon"],
        }
        for key in evo.option_keys:
            _, full_lbl, _ = option_brick_meta(
                key,
                barrier_monitoring=ts.barrier_monitoring,
                ki_hit0=evo.scenario.ki_hit0,
            )
            row[f"{full_lbl} ({_PCT_NOMINAL})"] = opt_bricks[key]
        if ts.kind != "capital_protected":
            row[f"Coupons ({_PCT_NOMINAL})"] = bricks["Coupons"]
        row[f"Coût de réplication ({_PCT_NOMINAL})"] = cost
        row[f"Financement ({_PCT_NOMINAL})"] = -funding
        row[f"Valeur estimée ({_PCT_NOMINAL})"] = est
        rows.append(row)
    return pd.DataFrame(rows)


def anatomy_animated_example(evo: AnatomyEvolution, spot_pct: float) -> str:
    """One French sentence comparing the active state to maturity at ``S_t``."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    sx = float(evo.spots_pct[spot_idx])
    ti = initial_frame_index(evo)
    bricks, _, funding = frame_bricks(evo, ti, spot_idx)
    est_0 = float(evo.estimated_value[ti, spot_idx])
    est_end = float(evo.estimated_value[-1, spot_idx])
    zc_0 = bricks["Zéro-coupon"]
    zc_end = float(evo.zero_coupon[-1])
    t_str = _fmt_t(float(evo.times[ti]))
    return (
        f"À Sₜ = {_fmt_spot(sx)} ({evo.scenario.short_label}), la note vaut "
        f"{fr_num(est_0)}{NNBSP}% à t = {t_str} (zéro-coupon {fr_num(zc_0)}{NNBSP}%, "
        f"financement −{fr_num(funding)}{NNBSP}%) et converge vers "
        f"{fr_num(est_end)}{NNBSP}% à l’échéance (zéro-coupon {fr_num(zc_end)}{NNBSP}%)."
    )


# --- View 2: Animated Issuer Cascade Waterfall ------------------------------------


def _cascade_frame_data(
    evo: AnatomyEvolution, ti: int, spot_idx: int
) -> tuple[
    list[str],
    list[float],
    list[float],
    list[str],
    list[str],
    list[str],
    int,
    bool,
]:
    """Return ``(labels, values, bases, colors, text, hovers, cost_idx, inception)``."""
    ts = evo.term_sheet
    bricks, opt_bricks, funding = frame_bricks(evo, ti, spot_idx)
    inception = is_inception_frame(evo, ti, spot_idx)
    has_coupons = ts.kind != "capital_protected"

    labels: list[str] = ["Zéro-<br>coupon"]
    full_names: list[str] = ["Obligation zéro-coupon"]
    rep_vals: list[float] = [bricks["Zéro-coupon"]]
    for key in evo.option_keys:
        short_lbl, full_lbl, _ = option_brick_meta(
            key,
            barrier_monitoring=ts.barrier_monitoring,
            ki_hit0=evo.scenario.ki_hit0,
        )
        labels.append(short_lbl)
        full_names.append(full_lbl)
        rep_vals.append(opt_bricks[key])
    if has_coupons:
        labels.append("Coupons")
        full_names.append("Coupons restants")
        rep_vals.append(bricks["Coupons"])

    cost_idx = len(rep_vals)
    cost = sum(rep_vals)
    estimated = cost - funding
    closing = 100.0 - estimated

    bases: list[float] = []
    running = 0.0
    for v in rep_vals:
        bases.append(running)
        running += v
    bases.extend([0.0, cost, 0.0, estimated, 0.0])
    values = [*rep_vals, cost, -funding, estimated, closing, 100.0]

    if inception:
        labels.extend(
            [
                "Coût de<br>réplication",
                "Finan-<br>cement",
                "Valeur<br>estimée",
                "Marge<br>émetteur",
                "Prix<br>d’émission",
            ]
        )
        full_names.extend(
            [
                "Coût de réplication (taux sans risque)",
                "Financement émetteur",
                "Valeur estimée",
                "Marge émetteur à t = 0",
                "Prix d’émission",
            ]
        )
    else:
        if estimated < 100.0 - 1e-6:
            closing_short = "Décote<br>au pair"
            closing_full = (
                f"Complément au pair · décote (marge t = 0{NNBSP}: "
                f"{fr_num(evo.initial_margin)}{NNBSP}%)"
            )
        elif estimated > 100.0 + 1e-6:
            closing_short = "Surcote<br>au pair"
            closing_full = (
                f"Complément au pair · surcote (marge t = 0{NNBSP}: "
                f"{fr_num(evo.initial_margin)}{NNBSP}%)"
            )
        else:
            closing_short = "Complément<br>au pair"
            closing_full = (
                f"Complément au pair (marge t = 0{NNBSP}: "
                f"{fr_num(evo.initial_margin)}{NNBSP}%)"
            )
        labels.extend(
            [
                "Coût de<br>réplication",
                "Finan-<br>cement",
                "Valeur<br>estimée",
                closing_short,
                "Nominal",
            ]
        )
        full_names.extend(
            [
                "Coût de réplication (taux sans risque)",
                "Financement restant",
                "Valeur estimée (mark-to-market)",
                closing_full,
                "Nominal (pair)",
            ]
        )

    rep_keys = ["Zéro-coupon", *evo.option_keys] + (["Coupons"] if has_coupons else [])
    colors = (
        [
            viz.DIVERGING_WARM
            if (v < 0.0 or (v <= 0.0 and k in ("Put KI vendu", "Call plafond vendu")))
            else viz.DIVERGING_COOL
            for k, v in zip(rep_keys, rep_vals, strict=True)
        ]
        + [viz.TOTAL_FILL]
        + [viz.DIVERGING_COOL if -funding >= 0 else viz.DIVERGING_WARM]
        + [viz.TOTAL_FILL] * 3
    )
    text = [
        fr_num(rep_vals[0]),
        *(fr_signed(v) for v in rep_vals[1:]),
        f"<b>{fr_num(cost)}</b>",
        fr_signed(-funding),
        f"<b>{fr_num(estimated)}</b>",
        fr_signed(closing),
        f"<b>{fr_num(100.0)}</b>",
    ]
    hovers = [
        viz.hovertemplate("%{y:.2f}", _PCT_NOMINAL, context=name) for name in full_names
    ]
    return labels, values, bases, colors, text, hovers, cost_idx, inception


def _cascade_title_sub(
    evo: AnatomyEvolution, ti: int, spot_idx: int, estimated: float, inception: bool
) -> tuple[str, str]:
    s_pct = float(evo.spots_pct[spot_idx])
    spread_bp = 1e4 * evo.funding_spread
    t_str = _fmt_t(float(evo.times[ti]))
    tau_str = _fmt_t(float(evo.taus[ti]))
    m_cnt = int(evo.missed_per_time[ti])
    if inception:
        margin = 100.0 - estimated
        title = _fit_line(
            f"Valeur estimée {fr_pct(estimated / 100.0, 2)}, marge {fr_pct(margin / 100.0, 2)}",
            f"Est. {fr_pct(estimated / 100.0, 2)}, marge {fr_pct(margin / 100.0, 2)}",
            viz.TITLE_MAX_CHARS,
        )
    else:
        title = _fit_line(
            f"Valeur {fr_pct(estimated / 100.0, 2)} · t = {t_str} ({evo.scenario.short_label})",
            f"Valeur {fr_pct(estimated / 100.0, 2)} à t = {t_str}",
            viz.TITLE_MAX_CHARS,
        )
    status = _calendar_status(evo, ti)
    base_parts = [f"Sₜ = {_fmt_spot(s_pct)}", f"τ = {tau_str}"]
    if status:
        base_parts.append(status)
    if m_cnt > 0:
        base_parts.append(f"{m_cnt} mém.")
    line1 = _fit_candidates(
        [
            " · ".join([*base_parts, f"{fr_num(spread_bp, 0)}{NNBSP}pb"]),
            " · ".join(base_parts),
            f"Sₜ = {_fmt_spot(s_pct)} · {status}"
            if status
            else f"Sₜ = {_fmt_spot(s_pct)} · τ = {tau_str}",
            f"Sₜ = {_fmt_spot(s_pct)} · τ = {tau_str}",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    line2 = f"bleu{NNBSP}: ajoute · rouge{NNBSP}: retire ({_PCT_NOMINAL})"
    return title, f"{line1}<br>{line2}"


def _cascade_shapes_and_anns(
    values: list[float],
    bases: list[float],
    cost_idx: int,
    inception: bool,
) -> tuple[list[dict], list[dict]]:
    """Build phase bands, bar connectors, par line and phase annotations for one frame."""
    n = len(values)
    half = _WATERFALL_SLOT_FILL / 2.0
    ends = [b + v for b, v in zip(bases, values, strict=True)]
    phase3_lbl = "3. Marge et émission" if inception else "3. Écart au pair"
    phases = (
        (-0.45, cost_idx + 0.45, "1. Réplication sans risque", False),
        (cost_idx + 0.55, cost_idx + 2.45, "2. Financement", True),
        (cost_idx + 2.55, cost_idx + 4.45, phase3_lbl, False),
    )

    shapes: list[dict] = []
    anns: list[dict] = []
    for x0, x1, label, shaded in phases:
        if shaded:
            shapes.append(
                {
                    "type": "rect",
                    "xref": "x",
                    "yref": "paper",
                    "x0": x0,
                    "x1": x1,
                    "y0": 0.0,
                    "y1": 1.0,
                    "fillcolor": viz.fill_color(viz.INK_MUTED, 0.045),
                    "line": {"width": 0},
                    "layer": "below",
                }
            )
        anns.append(
            {
                "x": 0.5 * (x0 + x1),
                "y": 1.04,
                "xref": "x",
                "yref": "paper",
                "text": f"<b>{label}</b>",
                "showarrow": False,
                "yanchor": "bottom",
                "font": {"color": viz.INK_MUTED, "size": 11},
            }
        )

    for i, level in enumerate(ends[:-1]):
        shapes.append(
            {
                "type": "line",
                "xref": "x",
                "yref": "y",
                "x0": i + half,
                "x1": i + 1 - half,
                "y0": level,
                "y1": level,
                "line": {"color": viz.BASELINE, "width": 1},
                "layer": "below",
            }
        )

    shapes.append(
        {
            "type": "line",
            "xref": "paper",
            "yref": "y",
            "x0": 0.0,
            "x1": 1.0,
            "y0": 100.0,
            "y1": 100.0,
            "line": {"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
            "layer": "below",
        }
    )
    near_first = bool(ends) and abs(ends[0] - 100.0) < 10.0
    par_label = f"Prix d’émission 100{NNBSP}%" if inception else f"Nominal 100{NNBSP}%"
    anns.append(
        {
            "x": n - 0.54 if near_first else -0.46,
            "y": 100.0,
            "xref": "x",
            "yref": "y",
            "text": par_label,
            "showarrow": False,
            "xanchor": "right" if near_first else "left",
            "yanchor": "bottom",
            "yshift": 18 if near_first else 4,
            "font": {"color": viz.INK_MUTED, "size": 11},
            "bgcolor": viz.SURFACE,
        }
    )
    return shapes, anns


def issuer_waterfall_animated_figure(
    evo: AnatomyEvolution, spot_pct: float
) -> go.Figure:
    """Time-animated disaggregated issuer cascade at the chosen spot ``S_t``."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    init_idx = initial_frame_index(evo)

    all_frames = [
        _cascade_frame_data(evo, ti, spot_idx) for ti in range(evo.times.size)
    ]
    labels0, values0, bases0, colors0, text0, hovers0, cost_idx, inc0 = all_frames[
        init_idx
    ]
    n_bars = len(values0)
    x_pos = list(range(n_bars))
    hi_idx = cost_idx + 2

    def _bar_marker(vals: list[float], cols: list[str]) -> dict:
        line_cols = [viz.INK if i == hi_idx else viz.SURFACE for i in range(n_bars)]
        line_w = [
            2.0 if i == hi_idx else (0.5 if abs(v) < 2.0 else 2.0)
            for i, v in enumerate(vals)
        ]
        return {"color": cols, "line": {"color": line_cols, "width": line_w}}

    fig = go.Figure(
        go.Bar(
            x=x_pos,
            y=values0,
            base=bases0,
            meta="waterfall",
            width=_WATERFALL_SLOT_FILL,
            marker=_bar_marker(values0, colors0),
            text=text0,
            textposition="outside",
            textfont={"color": viz.INK, "size": 12, "family": viz.MONO_FAMILY},
            cliponaxis=False,
            constraintext="none",
            hovertemplate=hovers0,
        )
    )

    # Lock vertical bounds across all time frames.
    low = 0.0
    high = 100.0
    for _, vals, bases, _, _, _, _, _ in all_frames:
        ends = [b + v for b, v in zip(bases, vals, strict=True)]
        low = min(low, *ends, *bases)
        high = max(high, *ends, *bases)
    y_lo = low * 1.16 if low < 0.0 else 0.0
    y_hi = max(116.0, high * 1.18)

    shapes0, anns0 = _cascade_shapes_and_anns(values0, bases0, cost_idx, inc0)
    title0, sub0 = _cascade_title_sub(evo, init_idx, spot_idx, values0[hi_idx], inc0)

    frames: list[go.Frame] = []
    for ti, (lbls, vals, bases, cols, txt, hvs, c_idx, inc) in enumerate(all_frames):
        sh, an = _cascade_shapes_and_anns(vals, bases, c_idx, inc)
        t_txt, s_txt = _cascade_title_sub(evo, ti, spot_idx, vals[hi_idx], inc)
        frames.append(
            go.Frame(
                name=str(ti),
                data=[
                    go.Bar(
                        x=x_pos,
                        y=vals,
                        base=bases,
                        marker=_bar_marker(vals, cols),
                        text=txt,
                        hovertemplate=hvs,
                    )
                ],
                traces=[0],
                layout={
                    "title": {"text": t_txt, "subtitle": {"text": s_txt}},
                    "xaxis": {"ticktext": lbls},
                    "shapes": sh,
                    "annotations": an,
                },
            )
        )
    fig.frames = frames

    layout = viz.base_layout(
        title0,
        sub0,
        "Composante de la note",
        f"Montant ({_PCT_NOMINAL})",
        height=_WATERFALL_HEIGHT,
    )
    layout["margin"]["t"] = layout["margin"]["t"] + 26
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["yaxis"]["range"] = [y_lo, y_hi]
    layout["yaxis"]["autorange"] = False
    layout["xaxis"].update(
        range=[-0.55, n_bars - 0.45],
        autorange=False,
        tickmode="array",
        tickvals=x_pos,
        ticktext=labels0,
        tickangle=0,
        title={
            "text": "Composante de la note",
            "standoff": 14,
            "font": {"color": viz.INK_SECONDARY, "size": 12},
        },
        tickfont={"color": viz.INK_SECONDARY, "size": 11, "family": viz.FONT_FAMILY},
    )
    layout["shapes"] = shapes0
    layout["annotations"] = anns0
    fig.update_layout(**layout)

    player(
        fig,
        evo.times,
        redraw=True,
        active=init_idx,
        step_labels=_step_labels(evo),
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


def issuer_waterfall_animated_table(
    evo: AnatomyEvolution, spot_pct: float
) -> pd.DataFrame:
    """Tabular evolution of the cascade bricks at ``S_t`` across all time frames."""
    df = anatomy_animated_table(evo, spot_pct)
    est_col = f"Valeur estimée ({_PCT_NOMINAL})"
    df[f"Écart au pair ({_PCT_NOMINAL})"] = df[est_col] - 100.0
    return df


def issuer_waterfall_animated_example(evo: AnatomyEvolution, spot_pct: float) -> str:
    """One French sentence reading the issuer cascade at ``S_t``."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    sx = float(evo.spots_pct[spot_idx])
    ti = initial_frame_index(evo)
    bricks, _, funding = frame_bricks(evo, ti, spot_idx)
    est = float(evo.estimated_value[ti, spot_idx])
    est_end = float(evo.estimated_value[-1, spot_idx])
    opt_val = bricks["Options"]
    if is_inception_frame(evo, ti, spot_idx):
        return (
            f"À l’émission (Sₜ = {_fmt_spot(sx)}), la valeur estimée atteint "
            f"{fr_num(est)}{NNBSP}% (options {fr_signed(opt_val)}{NNBSP}%, "
            f"financement −{fr_num(funding)}{NNBSP}%), laissant une marge "
            f"émetteur de {fr_num(100.0 - est)}{NNBSP}%."
        )
    return (
        f"À t = {_fmt_t(float(evo.times[ti]))} et Sₜ = {_fmt_spot(sx)} "
        f"({evo.scenario.short_label}), la valeur estimée ressort à "
        f"{fr_num(est)}{NNBSP}% (financement restant −{fr_num(funding)}{NNBSP}%) "
        f"avant de tendre vers {fr_num(est_end)}{NNBSP}% à l’échéance."
    )


# --- View 3: Animated Funding Balance (Sources vs Uses) ---------------------------


def _balance_sides_at(
    evo: AnatomyEvolution, ti: int, spot_idx: int
) -> tuple[list[tuple[str, float, str, str]], list[tuple[str, float, str, str]], bool]:
    """Exact balanced positive stacks ``(sources, uses, inception)`` at ``(ti, spot_idx)``."""
    ts = evo.term_sheet
    bricks, opt_bricks, funding = frame_bricks(evo, ti, spot_idx)
    inception = is_inception_frame(evo, ti, spot_idx)
    zero = bricks["Zéro-coupon"]
    coupons = bricks["Coupons"]
    cost = zero + coupons + bricks["Options"]
    estimated = cost - funding

    sources: list[tuple[str, float, str, str]] = []
    uses: list[tuple[str, float, str, str]] = []

    if inception:
        margin = 100.0 - estimated
        sources.append(("Prix d’émission payé", 100.0, viz.TOTAL_FILL, viz.WHITE))
    else:
        margin = 0.0
        if estimated >= 1e-9:
            sources.append(
                ("Valeur de marché de la note", estimated, viz.TOTAL_FILL, viz.WHITE)
            )
        elif estimated <= -1e-9:
            uses.append(
                ("Valeur de marché de la note", -estimated, viz.TOTAL_FILL, viz.WHITE)
            )

    if zero >= 1e-9:
        uses.append(("Obligation zéro-coupon", zero, viz.SEQUENTIAL[10], viz.WHITE))

    for key in evo.option_keys:
        val = opt_bricks[key]
        if abs(val) < 1e-9:
            continue
        _, full_label, _ = option_brick_meta(
            key,
            barrier_monitoring=ts.barrier_monitoring,
            ki_hit0=evo.scenario.ki_hit0,
        )
        if val < 0.0:
            sources.append((full_label, -val, viz.DIVERGING_WARM, viz.WHITE))
        else:
            col = viz.SEQUENTIAL[4] if key == "Rappel anticipé" else viz.DIVERGING_COOL
            txt = viz.INK if key == "Rappel anticipé" else viz.WHITE
            uses.append((full_label, val, col, txt))

    if coupons > 1e-9:
        uses.append(("Coupons", coupons, viz.DIVERGING_COOL, viz.WHITE))

    if funding > 1e-9:
        sources.append(
            (
                "Financement émetteur",
                funding,
                viz.fill_color(viz.DIVERGING_WARM, 0.55),
                viz.INK,
            )
        )
    elif funding < -1e-9:
        uses.append(
            (
                "Coût de financement",
                -funding,
                viz.fill_color(viz.DIVERGING_COOL, 0.55),
                viz.INK,
            )
        )

    if inception:
        if margin >= 1e-9:
            uses.append(("Marge émetteur", margin, viz.TOTAL_FILL, viz.WHITE))
        elif margin <= -1e-9:
            sources.append(
                (
                    "Déficit émetteur",
                    -margin,
                    viz.fill_color(viz.INK_MUTED, 0.35),
                    viz.INK,
                )
            )
    return sources, uses, inception


def _side_callout_dicts(
    items: list[tuple[str, float, float]],
    *,
    bar_x: float,
    half_w: float,
    side: str,
    y_max: float,
) -> list[dict]:
    """Non-overlapping external annotation dicts for thin stacked segments."""
    if not items:
        return []
    min_gap = max(7.4, 0.072 * y_max)
    ys = [mid for _, _, mid in items]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    is_left = side == "left"
    x_edge = bar_x - half_w if is_left else bar_x + half_w
    x_text = bar_x - half_w - 0.10 if is_left else bar_x + half_w + 0.10
    return [
        {
            "x": x_edge,
            "y": raw_mid,
            "ax": x_text,
            "ay": y_pos,
            "xref": "x",
            "yref": "y",
            "axref": "x",
            "ayref": "y",
            "text": f"{label}{NNBSP}: <b>{fr_num(val)}{NNBSP}%</b>",
            "showarrow": True,
            "arrowhead": 0,
            "arrowwidth": 1,
            "arrowcolor": viz.INK_MUTED,
            "xanchor": "right" if is_left else "left",
            "align": "right" if is_left else "left",
            "font": {"color": viz.INK, "size": 11},
        }
        for (label, val, raw_mid), y_pos in zip(items, ys, strict=True)
    ]


def _balance_frame_payload(
    evo: AnatomyEvolution,
    ti: int,
    spot_idx: int,
    y_max: float,
) -> tuple[go.Bar, list[dict], str, str]:
    """Build single-trace stacked bar, annotations, title and subtitle for frame ``ti``."""
    sources, uses, inception = _balance_sides_at(evo, ti, spot_idx)
    total = sum(v for _, v, _, _ in sources)
    bar_w = 0.40
    half_w = bar_w / 2.0
    inside_floor = max(8.0, 0.075 * y_max)
    wrap_inside = {
        "Prix d’émission payé": "Prix d’émission<br>payé",
        "Valeur de marché de la note": "Valeur de marché<br>(dette émetteur)",
        "Obligation zéro-coupon": "Obligation<br>zéro-coupon",
        "Call ATM acheté": "Call ATM<br>acheté",
        "Put vanille activé (ATM vendu)": "Put vanille<br>activé",
    }

    xs: list[float] = []
    ys: list[float] = []
    bases: list[float] = []
    colors: list[str] = []
    line_colors: list[str] = []
    texts: list[str] = []
    txt_colors: list[str] = []
    labels: list[str] = []
    anns: list[dict] = []

    for col_idx, side_items, side_dir in (
        (0.0, sources, "left"),
        (1.0, uses, "right"),
    ):
        running = 0.0
        thin: list[tuple[str, float, float]] = []
        for label, val, color, txt_color in side_items:
            mid = running + 0.5 * val
            tall = val >= inside_floor
            xs.append(col_idx)
            ys.append(val)
            bases.append(running)
            colors.append(color)
            line_colors.append(
                viz.INK
                if label in ("Marge émetteur", "Valeur de marché de la note")
                else viz.SURFACE
            )
            texts.append(
                f"{wrap_inside.get(label, label)}<br><b>{fr_num(val)}{NNBSP}%</b>"
                if tall
                else ""
            )
            txt_colors.append(txt_color)
            labels.append(label)
            if not tall:
                thin.append((label, val, mid))
            running += val
        anns.extend(
            _side_callout_dicts(
                thin, bar_x=col_idx, half_w=half_w, side=side_dir, y_max=y_max
            )
        )
        anns.append(
            {
                "x": col_idx,
                "y": total,
                "xref": "x",
                "yref": "y",
                "text": f"<b>Total {fr_num(total)}{NNBSP}%</b>",
                "showarrow": False,
                "yanchor": "bottom",
                "yshift": 6,
                "font": {"color": viz.INK, "size": 12, "family": viz.MONO_FAMILY},
            }
        )

    anns.append(
        {
            "x": 0.5,
            "y": 100.0,
            "xref": "x",
            "yref": "y",
            "text": (
                f"Prix d’émission 100{NNBSP}%" if inception else f"Nominal 100{NNBSP}%"
            ),
            "showarrow": False,
            "xanchor": "center",
            "yanchor": "top",
            "yshift": -4,
            "font": {"color": viz.INK_MUTED, "size": 11},
            "bgcolor": viz.SURFACE,
        }
    )

    bar = go.Bar(
        x=xs,
        y=ys,
        base=bases,
        width=bar_w,
        showlegend=False,
        marker={"color": colors, "line": {"color": line_colors, "width": 2}},
        text=texts,
        textposition="inside",
        textangle=0,
        insidetextanchor="middle",
        constraintext="none",
        textfont={"color": txt_colors, "size": 11},
        customdata=labels,
        hovertemplate=viz.hovertemplate(
            "%{y:.2f}", _PCT_NOMINAL, context="%{customdata}"
        ),
    )

    s_pct = float(evo.spots_pct[spot_idx])
    t_str = _fmt_t(float(evo.times[ti]))
    tau_str = _fmt_t(float(evo.taus[ti]))
    spread_bp = 1e4 * evo.funding_spread
    if inception:
        extra = total - 100.0
        title = (
            f"Budget total {fr_num(total)}{NNBSP}% (+{fr_num(extra)}{NNBSP}% financés)"
            if extra > 0.05
            else f"Budget total {fr_num(total)}{NNBSP}% à l’émission"
        )
        title = _fit_line(
            title, f"Budget total {fr_num(total)}{NNBSP}%", viz.TITLE_MAX_CHARS
        )
    else:
        title = _fit_line(
            f"Bilan à t = {t_str} · Total {fr_num(total)}{NNBSP}%",
            f"Bilan t = {t_str} · {fr_num(total)}{NNBSP}%",
            viz.TITLE_MAX_CHARS,
        )
    m_cnt = int(evo.missed_per_time[ti])
    status = _calendar_status(evo, ti)
    l1_full = [f"Sₜ = {_fmt_spot(s_pct)}", f"τ = {tau_str}", evo.scenario.short_label]
    if status:
        l1_full.append(status)
    if m_cnt > 0:
        l1_full.append(f"{m_cnt} mém.")
    l1_mid = [f"Sₜ = {_fmt_spot(s_pct)}", evo.scenario.short_label]
    if status:
        l1_mid.append(status)
    l1_short = [f"Sₜ = {_fmt_spot(s_pct)}", f"τ = {tau_str}"]
    if status:
        l1_short.append(status)
    line1 = _fit_candidates(
        [
            " · ".join(l1_full),
            " · ".join(l1_mid),
            " · ".join(l1_short),
            f"Sₜ = {_fmt_spot(s_pct)} · {status}"
            if status
            else f"Sₜ = {_fmt_spot(s_pct)} · τ = {tau_str}",
            f"Sₜ = {_fmt_spot(s_pct)} · τ = {tau_str}",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    line2 = f"spread {fr_num(spread_bp, 0)}{NNBSP}pb · rouge{NNBSP}: vendu · bleu{NNBSP}: acheté"
    return bar, anns, title, f"{line1}<br>{line2}"


def funding_balance_animated_figure(
    evo: AnatomyEvolution, spot_pct: float
) -> go.Figure:
    """Time-animated Sources vs Uses balance at the chosen spot ``S_t``."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    init_idx = initial_frame_index(evo)

    totals = [
        sum(v for _, v, _, _ in _balance_sides_at(evo, ti, spot_idx)[0])
        for ti in range(evo.times.size)
    ]
    y_max = max(100.0, *totals)

    payloads = [
        _balance_frame_payload(evo, ti, spot_idx, y_max) for ti in range(evo.times.size)
    ]
    bar0, anns0, title0, sub0 = payloads[init_idx]

    fig = go.Figure(data=[bar0])
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
        layer="below",
    )

    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[bar],
            traces=[0],
            layout={
                "title": {"text": title, "subtitle": {"text": sub}},
                "annotations": anns,
            },
        )
        for ti, (bar, anns, title, sub) in enumerate(payloads)
    ]

    layout = viz.base_layout(
        title0,
        sub0,
        "Côté du bilan de structuration",
        f"Montant ({_PCT_NOMINAL})",
        height=_BALANCE_HEIGHT,
    )
    layout["barmode"] = "overlay"
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["xaxis"].update(
        range=[-1.18, 2.18],
        autorange=False,
        tickmode="array",
        tickvals=[0.0, 1.0],
        ticktext=["Ce qui finance<br>(sources)", "Ce qui est financé<br>(emplois)"],
        tickfont={"color": viz.INK, "size": 12, "family": viz.FONT_FAMILY},
        showgrid=False,
    )
    layout["yaxis"]["range"] = [0.0, y_max * 1.24]
    layout["yaxis"]["autorange"] = False
    layout["annotations"] = anns0
    fig.update_layout(**layout)

    player(
        fig,
        evo.times,
        redraw=True,
        active=init_idx,
        step_labels=_step_labels(evo),
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


def funding_balance_animated_table(
    evo: AnatomyEvolution, spot_pct: float
) -> pd.DataFrame:
    """Long Sources vs Uses balance table at ``S_t`` across every time frame."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    rows: list[tuple[float, str, str, float]] = []
    for ti in range(evo.times.size):
        t_val = round(float(evo.times[ti]), 4)
        sources, uses, _ = _balance_sides_at(evo, ti, spot_idx)
        for lab, val, _, _ in sources:
            rows.append((t_val, "Sources (ce qui finance)", lab, val))
        for lab, val, _, _ in uses:
            rows.append((t_val, "Emplois (ce qui est financé)", lab, val))
    return pd.DataFrame(
        rows,
        columns=["Instant t (ans)", "Côté", "Poste", f"Montant ({_PCT_NOMINAL})"],
    )


def funding_balance_animated_example(evo: AnatomyEvolution, spot_pct: float) -> str:
    """One French sentence reading the instantaneous funding balance at ``S_t``."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    sx = float(evo.spots_pct[spot_idx])
    ti = initial_frame_index(evo)
    sources, uses, inception = _balance_sides_at(evo, ti, spot_idx)
    total = sum(v for _, v, _, _ in sources)
    zc = next((v for lab, v, _, _ in uses if lab == "Obligation zéro-coupon"), 0.0)
    est = float(evo.estimated_value[ti, spot_idx])
    if inception:
        extra = total - 100.0
        return (
            f"À l’émission (Sₜ = {_fmt_spot(sx)}), le bilan s’équilibre à "
            f"{fr_num(total)}{NNBSP}% (+{fr_num(extra)}{NNBSP}% au-delà du pair) "
            f"pour couvrir le zéro-coupon ({fr_num(zc)}{NNBSP}%) et la marge "
            f"({fr_num(100.0 - est)}{NNBSP}%)."
        )
    return (
        f"À t = {_fmt_t(float(evo.times[ti]))} et Sₜ = {_fmt_spot(sx)} "
        f"({evo.scenario.short_label}), le bilan instantané s’équilibre à "
        f"{fr_num(total)}{NNBSP}% autour d’une valeur estimée de "
        f"{fr_num(est)}{NNBSP}% face à un zéro-coupon de {fr_num(zc)}{NNBSP}%."
    )


# --- View 4: Static Time Trajectory at Fixed S_t ----------------------------------


def _trajectory_leg_label(key: str, *, barrier_monitoring: str, ki_hit0: bool) -> str:
    """Concise legend label for an option leg on the time trajectory chart."""
    if key == "Put KI vendu" and ki_hit0:
        return "Put vanille activé"
    _, full_lbl, _ = option_brick_meta(
        key, barrier_monitoring=barrier_monitoring, ki_hit0=ki_hit0
    )
    short_map = {
        "Rappel anticipé (capital)": "Rappel anticipé",
        "Put down-and-in vendu": "Put KI vendu",
        "Put KI à maturité vendu": "Put KI vendu",
        "Call ATM acheté": "Call acheté",
        "Call au plafond vendu": "Call plafond vendu",
    }
    return short_map.get(full_lbl, full_lbl)


def anatomy_time_trajectory_figure(evo: AnatomyEvolution, spot_pct: float) -> go.Figure:
    """Full timeline ``t ∈ [0, T]`` at fixed ``S_t``: stacked bricks + cost/value lines."""
    ts = evo.term_sheet
    spot_idx = nearest_spot_index(evo, spot_pct)
    sx = float(evo.spots_pct[spot_idx])
    times = np.asarray(evo.times, dtype=np.float64)
    maturity = float(times[-1])
    zc = np.asarray(evo.zero_coupon, dtype=np.float64)
    cost = np.asarray(evo.replication_cost[:, spot_idx], dtype=np.float64)
    est = np.asarray(evo.estimated_value[:, spot_idx], dtype=np.float64)
    cpn = np.asarray(evo.coupons[:, spot_idx], dtype=np.float64)

    fig = go.Figure()
    pos_top = zc.copy()
    neg_bot = np.zeros_like(zc)

    # 1. Zero-coupon pull-to-par base of the positive stack.
    fig.add_trace(
        go.Scatter(
            x=times,
            y=zc,
            mode="lines",
            name="Obligation zéro-coupon",
            stackgroup="pos",
            line={"color": viz.SEQUENTIAL[10], "width": 1.0},
            fillcolor=viz.fill_color(viz.SEQUENTIAL[10], 0.22),
            hovertemplate=viz.hovertemplate(
                "%{y:.2f}", _PCT_NOMINAL, name="Zéro-coupon"
            ),
        )
    )

    # 2. Disaggregated option legs (positive legs stack up, negative legs stack down).
    mixed_legs: list[tuple[str, np.ndarray]] = []
    for key in evo.option_keys:
        leg = np.asarray(evo.option_legs[key][:, spot_idx], dtype=np.float64)
        lbl = _trajectory_leg_label(
            key, barrier_monitoring=ts.barrier_monitoring, ki_hit0=evo.scenario.ki_hit0
        )
        finite_leg = leg[np.isfinite(leg)]
        if finite_leg.size == 0:
            continue
        all_nonneg = bool(np.all(finite_leg >= -1e-6))
        all_nonpos = bool(np.all(finite_leg <= 1e-6))
        is_short_leg = key in ("Put KI vendu", "Call plafond vendu")
        if all_nonneg and not (all_nonpos and is_short_leg):
            vals = np.where(np.isfinite(leg), np.maximum(leg, 0.0), np.nan)
            col = viz.SEQUENTIAL[4] if key == "Rappel anticipé" else viz.DIVERGING_COOL
            alpha = 0.34 if key == "Rappel anticipé" else 0.26
            pos_top = np.where(np.isfinite(vals), pos_top + vals, pos_top)
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=vals,
                    mode="lines",
                    name=lbl,
                    stackgroup="pos",
                    line={"color": col, "width": 1.0},
                    fillcolor=viz.fill_color(col, alpha),
                    hovertemplate=viz.hovertemplate(
                        "+%{y:.2f}", _PCT_NOMINAL, name=lbl
                    ),
                )
            )
        elif all_nonpos:
            vals = np.where(np.isfinite(leg), np.minimum(leg, 0.0), np.nan)
            neg_bot = np.where(np.isfinite(vals), neg_bot + vals, neg_bot)
            fig.add_trace(
                go.Scatter(
                    x=times,
                    y=vals,
                    mode="lines",
                    name=lbl,
                    stackgroup="neg",
                    line={"color": viz.DIVERGING_WARM, "width": 1.0},
                    fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.24),
                    hovertemplate=viz.hovertemplate("%{y:.2f}", _PCT_NOMINAL, name=lbl),
                )
            )
        else:
            mixed_legs.append((lbl, leg))

    # 3. Remaining coupons (step-down on detachment dates) on top of positive stack.
    if ts.kind != "capital_protected":
        cpn_pos = np.where(np.isfinite(cpn), np.maximum(cpn, 0.0), np.nan)
        pos_top = np.where(np.isfinite(cpn_pos), pos_top + cpn_pos, pos_top)
        fig.add_trace(
            go.Scatter(
                x=times,
                y=cpn_pos,
                mode="lines",
                name="Coupons restants",
                stackgroup="pos",
                line={"color": viz.DIVERGING_COOL, "width": 1.1},
                fillcolor=viz.fill_color(viz.DIVERGING_COOL, 0.28),
                hovertemplate=viz.hovertemplate(
                    "+%{y:.2f}", _PCT_NOMINAL, name="Coupons"
                ),
            )
        )

    for lbl, leg in mixed_legs:
        fig.add_trace(
            go.Scatter(
                x=times,
                y=leg,
                mode="lines",
                name=lbl,
                line=viz.line_style(viz.SEQUENTIAL[6], "dot"),
                hovertemplate=viz.hovertemplate("%{y:+.2f}", _PCT_NOMINAL, name=lbl),
            )
        )

    # 4. Overlaid lines: risk-free replication cost + estimated value (r + spread)
    # with shaded funding gap shrinking to zero at maturity.
    fig.add_trace(
        go.Scatter(
            x=times,
            y=cost,
            mode="lines+markers",
            name="Coût de réplication",
            line={**viz.line_style(viz.INK, "solid"), "width": 2.6},
            marker={"color": viz.INK, "size": 5},
            hovertemplate=viz.hovertemplate(
                "%{y:.2f}", _PCT_NOMINAL, name="Coût sans risque"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=est,
            mode="lines+markers",
            name="Valeur estimée (r + spread)",
            line={**viz.line_style(viz.DIVERGING_WARM, "dash"), "width": 2.2},
            marker={"color": viz.DIVERGING_WARM, "size": 5, "symbol": "diamond"},
            fill="tonexty",
            fillcolor=viz.fill_color(viz.DIVERGING_WARM, 0.16),
            hovertemplate=viz.hovertemplate(
                "%{y:.2f}", _PCT_NOMINAL, name="Valeur estimée"
            ),
        )
    )

    # Reference lines and calendar markers (non-call zone + thinned observation dates).
    fig.add_hline(
        y=0.0,
        line={"color": viz.BASELINE, "width": 1.2},
        layer="below",
    )
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1.0, "dash": "dot"},
        layer="below",
        annotation_text=f"Pair 100{NNBSP}%",
        annotation_position="top right",
        annotation_font={"color": viz.INK_MUTED, "size": 10},
        annotation_bgcolor=viz.SURFACE,
    )
    fc = _first_call_time_of(evo)
    if ts.kind == "phoenix" and fc > 1e-6 and fc < maturity - 1e-6:
        fig.add_vrect(
            x0=0.0,
            x1=fc,
            fillcolor=viz.fill_color(viz.INK_MUTED, 0.06),
            line_width=0,
            layer="below",
        )
        fig.add_vline(
            x=fc,
            line={"color": viz.INK_MUTED, "width": 1.2, "dash": "dash"},
            layer="below",
            annotation_text="Premier rappel",
            annotation_position="top left",
            annotation_font={"color": viz.INK_SECONDARY, "size": 10},
            annotation_bgcolor=viz.SURFACE,
        )
    obs_markers = _thinned_obs_times(
        _obs_times_of(evo), maturity, first_call_time=fc, max_markers=5
    )
    for idx_o, t_obs in enumerate(obs_markers):
        kw: dict[str, object] = {}
        if idx_o == 0 and (fc <= 1e-6 or abs(float(t_obs) - fc) > 0.12 * maturity):
            kw = {
                "annotation_text": "Constats",
                "annotation_position": "bottom right",
                "annotation_font": {"color": viz.INK_MUTED, "size": 9.5},
                "annotation_bgcolor": viz.SURFACE,
            }
        fig.add_vline(
            x=float(t_obs),
            line={"color": viz.BASELINE, "width": 1.0, "dash": "dot"},
            layer="below",
            **kw,
        )

    spread_bp = 1e4 * evo.funding_spread
    title = _fit_candidates(
        [
            f"Trajectoire à Sₜ = {_fmt_spot(sx)} ({evo.scenario.short_label})",
            f"Trajectoire des composantes (Sₜ = {_fmt_spot(sx)})",
            "Trajectoire des composantes dans le temps",
        ],
        viz.TITLE_MAX_CHARS,
    )
    sub_l1 = _fit_candidates(
        [
            (
                f"Sₜ = {_fmt_spot(sx)} · {evo.scenario.short_label} · "
                f"spread {fr_num(spread_bp, 0)}{NNBSP}pb"
            ),
            f"Sₜ = {_fmt_spot(sx)} · {evo.scenario.short_label}",
            f"Sₜ = {_fmt_spot(sx)} · spread {fr_num(spread_bp, 0)}{NNBSP}pb",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    sub_l2 = f"Composantes empilées vs coût et estimée ({_PCT_NOMINAL})"
    layout = viz.base_layout(
        title,
        f"{sub_l1}<br>{sub_l2}",
        "Temps écoulé t (ans)",
        f"Valeur ({_PCT_NOMINAL})",
        height=_TRAJECTORY_HEIGHT,
        legend=True,
        hovermode="x unified",
        hover_title="<b>t = %{x:.2f} an</b>",
    )
    legend_right(layout, title="<b>Composantes</b>", right_margin=225)
    y_pool = [
        np.array([0.0, 100.0], dtype=np.float64),
        pos_top,
        neg_bot,
        cost,
        est,
        *(leg for _, leg in mixed_legs),
    ]
    finite_y = np.concatenate([a[np.isfinite(a)] for a in y_pool if a.size])
    y_lo = float(np.min(finite_y)) if finite_y.size else 0.0
    y_hi = float(np.max(finite_y)) if finite_y.size else 115.0
    pad_lo = min(-8.0, y_lo * 1.18) if y_lo < 0.0 else -5.0
    pad_hi = max(116.0, y_hi * 1.14)
    layout["xaxis"].update(range=[0.0, maturity], autorange=False)
    layout["yaxis"].update(range=[pad_lo, pad_hi], autorange=False)
    fig.update_layout(**layout)
    return fig


def anatomy_time_trajectory_table(
    evo: AnatomyEvolution, spot_pct: float
) -> pd.DataFrame:
    """Full timeline table of every brick, funding gap, and par gap at ``S_t``."""
    df = issuer_waterfall_animated_table(evo, spot_pct)
    statuses = [_calendar_status(evo, ti) for ti in range(evo.times.size)]
    df.insert(2, "Statut calendrier", statuses)
    return df


def anatomy_time_trajectory_example(evo: AnatomyEvolution, spot_pct: float) -> str:
    """One French sentence reading the pull-to-par and funding convergence at ``S_t``."""
    spot_idx = nearest_spot_index(evo, spot_pct)
    sx = float(evo.spots_pct[spot_idx])
    ti = initial_frame_index(evo)
    t_str = _fmt_t(float(evo.times[ti]))
    zc_0 = float(evo.zero_coupon[ti])
    zc_end = float(evo.zero_coupon[-1])
    est_0 = float(evo.estimated_value[ti, spot_idx])
    est_end = float(evo.estimated_value[-1, spot_idx])
    fund_0 = float(evo.funding[ti, spot_idx])
    return (
        f"À spot fixe Sₜ = {_fmt_spot(sx)} ({evo.scenario.short_label}), le "
        f"zéro-coupon remonte de {fr_num(zc_0)}{NNBSP}% à {fr_num(zc_end)}{NNBSP}%, "
        f"l’avantage de financement recule de {fr_num(fund_0)}{NNBSP}% à "
        f"0,00{NNBSP}%, et la valeur estimée passe de {fr_num(est_0)}{NNBSP}% "
        f"(t = {t_str}) à {fr_num(est_end)}{NNBSP}% à l’échéance."
    )
