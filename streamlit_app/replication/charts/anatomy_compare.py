"""
Multi-scenario animated and timeline comparison figures for « Structurer »
==========================================================================

Pure figure, table and worked-example builders (no Streamlit) comparing 2 to 4
``services.anatomy_evolution.AnatomyEvolution`` objects of one structured note:

1. ``anatomy_compare_curves_figure``: two stacked animated subplots sharing
   spot ``S_t / S_0`` — overlaid ``Valeur estimée`` curves above and exact
   pointwise differences ``Scénario − Référence`` below.
2. ``anatomy_compare_bricks_figure``: time-animated grouped bar chart at fixed
   spot ``S_t`` comparing every building block (``Zéro-coupon``, option legs,
   ``Coupons``, ``Financement``, ``Valeur estimée``) side by side.
3. ``anatomy_compare_trajectory_figure``: static two-panel timeline over
   ``t ∈ [0, T]`` at fixed ``S_t`` — ``Valeur estimée(t)`` above and
   ``Scénario(t) − Référence(t)`` below.

Every colour comes from ``charts/viz`` (zero hex literals here).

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
from streamlit_app.replication.charts.anatomy import option_brick_meta
from streamlit_app.replication.charts.anatomy_dynamic import (
    _align_curve_to_grid,
    _calendar_status,
    _first_call_time_of,
    _fit_candidates,
    _fmt_spot,
    _fmt_t,
    _obs_times_of,
    _step_labels,
    _thinned_obs_times,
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
)
from streamlit_app.replication.services.anatomy_evolution import (
    AnatomyEvolution,
    frame_bricks,
    initial_frame_index,
    nearest_spot_index,
)

__all__ = [
    "ANATOMY_COMPARE_TABLE_FORMATS",
    "ANATOMY_COMPARE_VIEWS",
    "anatomy_compare_bricks_figure",
    "anatomy_compare_curves_figure",
    "anatomy_compare_example",
    "anatomy_compare_table",
    "anatomy_compare_trajectory_figure",
]

ANATOMY_COMPARE_VIEWS: tuple[str, str, str] = (
    "Courbes et écart",
    "Composantes comparées",
    "Trajectoires dans le temps",
)

_PCT_NOMINAL = "% du nominal"
_TICKS_X = [20, 60, 100, 140, 180]
_FRAME_MS = 400
_CURVES_HEIGHT = 655
_BRICKS_HEIGHT = 595
_TRAJECTORY_HEIGHT = 560

ANATOMY_COMPARE_TABLE_FORMATS: dict[str, str] = {
    "Instant t (ans)": "fixed:2",
    "Temps restant τ (ans)": "fixed:2",
}

_FALLBACK_COLORS: tuple[str, ...] = (
    viz.CATEGORICAL[0],
    viz.CATEGORICAL[1],
    viz.CATEGORICAL[4],
    viz.MODEL_HUES[2],
)
_FALLBACK_DASHES: tuple[str, ...] = ("solid", "dash", "dot", "dashdot")
_FALLBACK_MARKERS: tuple[str, ...] = ("circle", "square", "diamond", "triangle-up")


# --- shared comparison helpers --------------------------------------------------


def _require_multiple(evos: Sequence[AnatomyEvolution]) -> None:
    if len(evos) < 2:
        raise ValueError(
            "La comparaison multi-scénarios exige au moins deux scénarios."
        )


def _scenario_style(sc_key: str, idx: int) -> tuple[str, str, str]:
    """Stable ``(colour, dash, marker)`` from ``viz`` entity map (zero hex literals)."""
    entity = f"scénario:{sc_key}"
    try:
        return viz.color_for(entity), viz.dash_for(entity), viz.marker_for(entity)
    except KeyError:
        slot = idx % len(_FALLBACK_COLORS)
        return (
            _FALLBACK_COLORS[slot],
            _FALLBACK_DASHES[slot],
            _FALLBACK_MARKERS[slot],
        )


def _time_index_map(base: AnatomyEvolution, other: AnatomyEvolution) -> list[int]:
    """For each frame in ``base.times``, nearest frame index in ``other.times``."""
    return [
        int(np.argmin(np.abs(other.times - float(t)))) for t in base.times
    ]


def _initial_compare_frame(evos: Sequence[AnatomyEvolution]) -> int:
    """Open on the most informative frame (peak memory if any, else max initial)."""
    base = evos[0]
    best = 0
    for evo in evos:
        ti = initial_frame_index(evo)
        t_target = float(evo.times[ti])
        mapped = int(np.argmin(np.abs(base.times - t_target)))
        best = max(best, mapped)
    return min(best, base.times.size - 1)


def _resolve_compare_spot(
    evos: Sequence[AnatomyEvolution], spot_pct: float
) -> tuple[float, bool]:
    """Return ``(effective_spot_pct, was_clamped)`` finite across all scenarios."""
    base = evos[0]

    def _all_finite_at(s_val: float) -> bool:
        for evo in evos:
            si = nearest_spot_index(evo, s_val)
            if not np.any(np.isfinite(evo.estimated_value[:, si])):
                return False
        return True

    if _all_finite_at(spot_pct):
        si0 = nearest_spot_index(base, spot_pct)
        return float(base.spots_pct[si0]), False

    candidates = (
        base.selectable_spots_pct
        if base.selectable_spots_pct.size > 0
        else base.spots_pct
    )
    valid = [float(s) for s in candidates if _all_finite_at(float(s))]
    if not valid:
        valid = [float(s) for s in base.spots_pct if _all_finite_at(float(s))]
    if not valid:
        return float(spot_pct), False
    chosen = min(valid, key=lambda s: abs(s - float(spot_pct)))
    return chosen, True


def _compare_title(
    evos: Sequence[AnatomyEvolution], prefix: str, short_fallback: str
) -> str:
    n = len(evos)
    if n == 2:
        raw = (
            f"{prefix} · {evos[0].scenario.short_label} vs "
            f"{evos[1].scenario.short_label}"
        )
        return _fit_candidates([raw, f"{prefix} ({n} scénarios)", short_fallback], viz.TITLE_MAX_CHARS)
    return _fit_candidates(
        [f"{prefix} · {n} scénarios", short_fallback], viz.TITLE_MAX_CHARS
    )


def _compare_subtitle_frame(
    evos: Sequence[AnatomyEvolution],
    ti: int,
    spot_pct: float,
    *,
    clamped: bool = False,
) -> str:
    base = evos[0]
    t_str = _fmt_t(float(base.times[ti]))
    tau_str = _fmt_t(float(base.taus[ti]))
    status = _calendar_status(base, ti)
    max_mem = max(
        int(e.missed_per_time[min(ti, e.missed_per_time.size - 1)]) for e in evos
    )
    l1_parts = [f"t = {t_str}", f"τ = {tau_str}"]
    if status:
        l1_parts.append(status)
    if max_mem > 0:
        l1_parts.append(f"jusqu’à {max_mem} mém.")
    l1_short = [f"t = {t_str}", f"τ = {tau_str}"]
    if status:
        l1_short.append(status)
    line1 = _fit_candidates(
        [
            " · ".join(l1_parts),
            " · ".join(l1_short),
            f"t = {t_str} · τ = {tau_str}",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    spread_bp = 1e4 * base.funding_spread
    ref_lbl = base.scenario.short_label
    s_tag = f"Sₜ = {_fmt_spot(spot_pct)}" + (" (commun)" if clamped else "")
    line2 = _fit_candidates(
        [
            f"{s_tag} · réf.{NNBSP}: {ref_lbl} · {fr_num(spread_bp, 0)}{NNBSP}pb",
            f"{s_tag} · réf.{NNBSP}: {ref_lbl}",
            f"Référence{NNBSP}: {ref_lbl} ({_PCT_NOMINAL})",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    return f"{line1}<br>{line2}"


def _add_spot_barriers(
    fig: go.Figure,
    evos: Sequence[AnatomyEvolution],
    spot_pct: float,
) -> None:
    """Add contract thresholds, excluded KI zone, and active ``S_t`` on 2 stacked rows."""
    base = evos[0]
    ts = base.base_term_sheet
    x_lo = float(base.spots_pct[0])
    all_uncapped = all(e.scenario.uncapped_override for e in evos)

    if ts.kind != "capital_protected" and any(e.scenario.mask_below_ki for e in evos):
        ki_x = 100.0 * float(ts.ki_barrier)
        for row_i in (1, 2):
            fig.add_vrect(
                x0=x_lo,
                x1=ki_x,
                fillcolor=viz.fill_color(viz.INK_MUTED, 0.08),
                line_width=0,
                layer="below",
                row=row_i,
                col=1,
            )
        if ki_x - x_lo >= 18.0:
            fig.add_annotation(
                x=0.5 * (x_lo + ki_x),
                y=0.5,
                yref="y domain",
                text="Zone KI<br>exclue",
                showarrow=False,
                xanchor="center",
                yanchor="middle",
                font={"color": viz.INK_MUTED, "size": 9.5},
                row=1,
                col=1,
            )

    lines: list[tuple[float, str, str, str]] = []
    if ts.kind == "capital_protected":
        lines.append((100.0, "S₀", "top left", "dot"))
        if ts.cap is not None and not all_uncapped:
            lines.append((100.0 * ts.cap, f"Plafond {fr_pct(ts.cap, 0)}", "top right", "dot"))
    else:
        ki_x = 100.0 * float(ts.ki_barrier)
        if ts.kind == "phoenix":
            cb_x = 100.0 * float(ts.coupon_barrier)
            if abs(cb_x - ki_x) < 1e-6:
                lines.append((ki_x, f"KI et cpn {fr_pct(ts.ki_barrier, 0)}", "bottom right", "solid"))
            else:
                lines.append((ki_x, f"KI {fr_pct(ts.ki_barrier, 0)}", "bottom left", "solid"))
                lines.append((cb_x, f"Cpn {fr_pct(ts.coupon_barrier, 0)}", "top left", "dot"))
            lines.append(
                (100.0 * float(ts.autocall_trigger), f"Rappel {fr_pct(ts.autocall_trigger, 0)}", "top right", "dot")
            )
        else:
            lines.append((ki_x, f"KI {fr_pct(ts.ki_barrier, 0)}", "bottom left", "solid"))

    for x_val, lbl, pos, dash in lines:
        for row_i in (1, 2):
            kw: dict[str, object] = {}
            if row_i == 1:
                kw = {
                    "annotation_text": lbl,
                    "annotation_position": pos,
                    "annotation_font": {"color": viz.INK_SECONDARY, "size": 10},
                    "annotation_bgcolor": viz.SURFACE,
                }
            fig.add_vline(
                x=x_val,
                line={"color": viz.INK_MUTED, "width": 1.0, "dash": dash},
                layer="below",
                row=row_i,
                col=1,
                **kw,
            )

    for row_i in (1, 2):
        kw_s: dict[str, object] = {}
        if row_i == 1:
            kw_s = {
                "annotation_text": f"Sₜ {_fmt_spot(spot_pct)}",
                "annotation_position": "bottom right",
                "annotation_font": {"color": viz.INK_SECONDARY, "size": 9.5},
                "annotation_bgcolor": viz.SURFACE,
            }
        fig.add_vline(
            x=float(spot_pct),
            line={"color": viz.INK_SECONDARY, "width": 1.2, "dash": "dashdot"},
            layer="below",
            row=row_i,
            col=1,
            **kw_s,
        )


def _add_time_calendar_markers(
    fig: go.Figure, base: AnatomyEvolution, maturity: float
) -> None:
    """Add non-call zone and thinned interior observation dates on 2 time rows."""
    ts = base.term_sheet
    fc = _first_call_time_of(base)
    if ts.kind == "phoenix" and fc > 1e-6 and fc < maturity - 1e-6:
        for row_i in (1, 2):
            fig.add_vrect(
                x0=0.0,
                x1=fc,
                fillcolor=viz.fill_color(viz.INK_MUTED, 0.06),
                line_width=0,
                layer="below",
                row=row_i,
                col=1,
            )
            kw: dict[str, object] = {}
            if row_i == 1:
                kw = {
                    "annotation_text": "Premier rappel",
                    "annotation_position": "top left",
                    "annotation_font": {"color": viz.INK_SECONDARY, "size": 10},
                    "annotation_bgcolor": viz.SURFACE,
                }
            fig.add_vline(
                x=fc,
                line={"color": viz.INK_MUTED, "width": 1.2, "dash": "dash"},
                layer="below",
                row=row_i,
                col=1,
                **kw,
            )

    obs_markers = _thinned_obs_times(
        _obs_times_of(base), maturity, first_call_time=fc, max_markers=5
    )
    for t_obs in obs_markers:
        for row_i in (1, 2):
            fig.add_vline(
                x=float(t_obs),
                line={"color": viz.BASELINE, "width": 1.0, "dash": "dot"},
                layer="below",
                row=row_i,
                col=1,
            )


# --- Compare View 1: Overlaid Value Curves + Pointwise Difference ----------------


def anatomy_compare_curves_figure(
    evos: Sequence[AnatomyEvolution], spot_pct: float
) -> go.Figure:
    """Animated 2-panel comparison: ``Valeur estimée`` above and ``Scénario − Réf.`` below."""
    _require_multiple(evos)
    base = evos[0]
    x = np.asarray(base.spots_pct, dtype=np.float64)
    n_t = base.times.size
    init_idx = _initial_compare_frame(evos)

    # Align every scenario's estimated value tensor onto base's (times, spots_pct).
    aligned_est: list[np.ndarray] = []
    for evo in evos:
        t_map = _time_index_map(base, evo)
        mat = np.vstack(
            [
                _align_curve_to_grid(evo.spots_pct, evo.estimated_value[t_map[ti]], x)
                for ti in range(n_t)
            ]
        )
        aligned_est.append(mat)

    ref_mat = aligned_est[0]
    diffs = [mat - ref_mat for mat in aligned_est[1:]]

    # Interpolated value at the requested active spot S_t for markers.
    sx_idx = nearest_spot_index(base, spot_pct)
    sx = float(x[sx_idx])
    styles = [_scenario_style(e.scenario.key, i) for i, e in enumerate(evos)]
    marker_colors = [st[0] for st in styles]
    marker_symbols = [st[2] for st in styles]

    def _spot_markers_at(ti: int) -> list[float]:
        return [float(mat[ti, sx_idx]) for mat in aligned_est]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.60, 0.40],
        vertical_spacing=0.09,
    )

    # Top panel: overlaid estimated_value curves + active S_t markers.
    for evo, mat, (color, dash, _sym) in zip(evos, aligned_est, styles, strict=True):
        lbl = evo.scenario.short_label
        fig.add_trace(
            go.Scatter(
                x=x,
                y=mat[init_idx],
                mode="lines",
                name=lbl,
                legendgroup=evo.scenario.key,
                showlegend=True,
                line={**viz.line_style(color, dash), "width": 2.3},
                hovertemplate=viz.hovertemplate("%{y:.2f}", _PCT_NOMINAL, name=lbl),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=[sx] * len(evos),
            y=_spot_markers_at(init_idx),
            mode="markers",
            name="Valeur à Sₜ",
            showlegend=False,
            marker={
                "color": marker_colors,
                "symbol": marker_symbols,
                "size": 8,
                "line": {"color": viz.SURFACE, "width": 2},
            },
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # Bottom panel: exact pointwise difference Scénario − Référence.
    fill_single = len(diffs) == 1
    for evo, d_mat, (color, dash, _sym) in zip(
        evos[1:], diffs, styles[1:], strict=True
    ):
        d_name = f"Δ {evo.scenario.short_label}"
        extra_kw: dict[str, object] = {}
        if fill_single:
            extra_kw["fill"] = "tozeroy"
            extra_kw["fillcolor"] = viz.fill_color(color, 0.14)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=d_mat[init_idx],
                mode="lines",
                name=d_name,
                legendgroup=evo.scenario.key,
                showlegend=False,
                line={**viz.line_style(color, dash), "width": 2.1},
                hovertemplate=viz.hovertemplate("%{y:+.2f}", _PCT_NOMINAL, name=d_name),
                **extra_kw,
            ),
            row=2,
            col=1,
        )

    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1.0, "dash": "dot"},
        layer="below",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=0.0,
        line={"color": viz.INK_SECONDARY, "width": 1.2},
        layer="below",
        row=2,
        col=1,
    )
    _add_spot_barriers(fig, evos, sx)

    # Build synchronised time frames across all traces.
    n_traces = len(fig.data)
    anim_idx = list(range(n_traces))
    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[go.Scatter(x=x, y=mat[ti]) for mat in aligned_est]
            + [go.Scatter(x=[sx] * len(evos), y=_spot_markers_at(ti))]
            + [go.Scatter(x=x, y=d_mat[ti]) for d_mat in diffs],
            traces=anim_idx,
            layout={
                "title": {
                    "subtitle": {"text": _compare_subtitle_frame(evos, ti, sx)}
                }
            },
        )
        for ti in range(n_t)
    ]

    # Locked vertical ranges across every time frame.
    top_vals = np.concatenate(
        [np.array([100.0]), *(m[np.isfinite(m)] for m in aligned_est)]
    )
    top_lo = float(np.min(top_vals))
    top_hi = float(np.max(top_vals))
    top_span = max(12.0, top_hi - top_lo)
    top_rng = [top_lo - 0.10 * top_span, top_hi + 0.14 * top_span]

    diff_vals = np.concatenate([d[np.isfinite(d)] for d in diffs])
    if diff_vals.size > 0:
        d_lo = min(0.0, float(np.min(diff_vals)))
        d_hi = max(0.0, float(np.max(diff_vals)))
        d_pad = max(1.5, 0.16 * max(abs(d_lo), abs(d_hi), 2.0))
        diff_rng = [d_lo - d_pad, d_hi + d_pad]
    else:
        diff_rng = [-2.0, 2.0]

    title = _compare_title(evos, "Valeur estimée", "Comparaison des courbes")
    layout = viz.base_layout(
        title,
        _compare_subtitle_frame(evos, init_idx, sx),
        "",
        "",
        height=_CURVES_HEIGHT,
        legend=True,
        hovermode="x unified",
        hover_title=f"<b>S<sub>t</sub>/S<sub>0</sub> = %{{x:.0f}}{NNBSP}%</b>",
    )
    legend_right(layout, title="<b>Scénarios</b>", right_margin=215)
    xaxis_style = layout.pop("xaxis")
    yaxis_style = layout.pop("yaxis")
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["margin"]["t"] = 104
    fig.update_layout(**layout)

    x_range = [float(x[0]), float(x[-1])]
    fig.update_xaxes(
        **{
            **xaxis_style,
            "range": x_range,
            "autorange": False,
            "tickvals": _TICKS_X,
            "hoverformat": ".0f",
        }
    )
    fig.update_xaxes(
        title={"text": "Spot courant S<sub>t</sub>/S<sub>0</sub> (% du spot initial)"},
        row=2,
        col=1,
    )
    fig.update_yaxes(**yaxis_style)
    fig.update_yaxes(
        title={"text": f"Valeur estimée ({_PCT_NOMINAL})"},
        range=top_rng,
        autorange=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title={"text": f"Δ vs {base.scenario.short_label} ({_PCT_NOMINAL})"},
        range=diff_rng,
        autorange=False,
        row=2,
        col=1,
    )

    player(
        fig,
        base.times,
        redraw=True,
        active=init_idx,
        step_labels=_step_labels(base),
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


# --- Compare View 2: Grouped Bricks Bar Chart at Fixed S_t -----------------------


def _union_option_keys(evos: Sequence[AnatomyEvolution]) -> list[str]:
    ordered: list[str] = []
    for evo in evos:
        for key in evo.option_keys:
            if key not in ordered:
                ordered.append(key)
    return ordered


def _brick_category_labels(
    evos: Sequence[AnatomyEvolution], opt_keys: list[str]
) -> list[str]:
    base = evos[0]
    ts = base.base_term_sheet
    has_hit = any(e.scenario.ki_hit0 for e in evos)
    has_non_hit = any(not e.scenario.ki_hit0 for e in evos)

    labels: list[str] = ["Zéro-<br>coupon"]
    for key in opt_keys:
        if key == "Put KI vendu" and has_hit and has_non_hit:
            labels.append("Put<br>(KI / activé)")
        else:
            short_lbl, _, _ = option_brick_meta(
                key,
                barrier_monitoring=ts.barrier_monitoring,
                ki_hit0=has_hit and not has_non_hit,
            )
            labels.append(short_lbl)
    if ts.kind != "capital_protected":
        labels.append("Coupons")
    labels.extend(["Finan-<br>cement", "Valeur<br>estimée"])
    return labels


def _bricks_vector_for(
    evo: AnatomyEvolution,
    ti: int,
    spot_idx: int,
    opt_keys: list[str],
    has_coupons: bool,
    *,
    decimals: int,
) -> tuple[list[float], list[str], list[str]]:
    bricks, opt_bricks, funding = frame_bricks(evo, ti, spot_idx)
    est = float(evo.estimated_value[ti, spot_idx])

    vals: list[float] = [bricks["Zéro-coupon"]]
    texts: list[str] = [fr_num(bricks["Zéro-coupon"], decimals)]
    contexts: list[str] = ["Obligation zéro-coupon"]

    for key in opt_keys:
        if key in opt_bricks:
            val = opt_bricks[key]
            _, full_lbl, _ = option_brick_meta(
                key,
                barrier_monitoring=evo.term_sheet.barrier_monitoring,
                ki_hit0=evo.scenario.ki_hit0,
            )
            vals.append(val)
            texts.append(fr_signed(val, decimals))
            contexts.append(full_lbl)
        else:
            vals.append(0.0)
            texts.append("0")
            contexts.append("Absent sur ce scénario")

    if has_coupons:
        cpn = bricks["Coupons"]
        vals.append(cpn)
        texts.append(fr_signed(cpn, decimals))
        contexts.append("Coupons restants")

    vals.extend([-funding, est])
    texts.extend([fr_signed(-funding, decimals), fr_num(est, decimals)])
    contexts.extend(["Financement émetteur", "Valeur estimée"])
    return vals, texts, contexts


def anatomy_compare_bricks_figure(
    evos: Sequence[AnatomyEvolution], spot_pct: float
) -> go.Figure:
    """Animated grouped bar chart comparing every building block at fixed ``S_t``."""
    _require_multiple(evos)
    base = evos[0]
    sx, clamped = _resolve_compare_spot(evos, spot_pct)
    n_t = base.times.size
    init_idx = _initial_compare_frame(evos)
    opt_keys = _union_option_keys(evos)
    has_coupons = base.base_term_sheet.kind != "capital_protected"
    cat_labels = _brick_category_labels(evos, opt_keys)
    x_pos = list(range(len(cat_labels)))
    text_dec = 1 if len(evos) <= 3 else 0

    t_maps = [_time_index_map(base, e) for e in evos]
    s_idxs = [nearest_spot_index(e, sx) for e in evos]
    styles = [_scenario_style(e.scenario.key, i) for i, e in enumerate(evos)]

    per_frame: list[list[tuple[list[float], list[str], list[str]]]] = []
    all_vals: list[float] = [0.0, 100.0]
    for ti in range(n_t):
        row_data: list[tuple[list[float], list[str], list[str]]] = []
        for evo, tm, si in zip(evos, t_maps, s_idxs, strict=True):
            vals, txts, ctxs = _bricks_vector_for(
                evo, tm[ti], si, opt_keys, has_coupons, decimals=text_dec
            )
            all_vals.extend(v for v in vals if np.isfinite(v))
            row_data.append((vals, txts, ctxs))
        per_frame.append(row_data)

    fig = go.Figure()
    for i, (evo, (color, _dash, _sym)) in enumerate(zip(evos, styles, strict=True)):
        vals0, txts0, ctxs0 = per_frame[init_idx][i]
        lbl = evo.scenario.short_label
        fig.add_trace(
            go.Bar(
                x=x_pos,
                y=vals0,
                name=lbl,
                marker=viz.bar_marker(color),
                text=txts0,
                textposition="outside",
                textfont={"color": viz.INK, "size": 10, "family": viz.MONO_FAMILY},
                cliponaxis=False,
                customdata=ctxs0,
                hovertemplate=viz.hovertemplate(
                    "%{y:.2f}",
                    _PCT_NOMINAL,
                    context="%{customdata}",
                    name=lbl,
                ),
            )
        )

    fig.add_hline(
        y=0.0, line={"color": viz.BASELINE, "width": 1.2}, layer="below"
    )
    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1.0, "dash": "dot"},
        layer="below",
    )
    fig.add_annotation(
        x=0.5,
        xref="paper",
        y=100.0,
        yanchor="bottom",
        yshift=4,
        text=f"Pair 100{NNBSP}%",
        showarrow=False,
        xanchor="center",
        font={"color": viz.INK_MUTED, "size": 10},
        bgcolor=viz.SURFACE,
    )

    trace_ids = list(range(len(evos)))
    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[
                go.Bar(
                    x=x_pos,
                    y=per_frame[ti][i][0],
                    text=per_frame[ti][i][1],
                    customdata=per_frame[ti][i][2],
                )
                for i in range(len(evos))
            ],
            traces=trace_ids,
            layout={
                "title": {
                    "subtitle": {
                        "text": _compare_subtitle_frame(
                            evos, ti, sx, clamped=clamped
                        )
                    }
                }
            },
        )
        for ti in range(n_t)
    ]

    y_lo_raw = min(all_vals)
    y_hi_raw = max(all_vals)
    y_lo = min(-8.0, y_lo_raw * 1.22) if y_lo_raw < 0.0 else 0.0
    y_hi = max(116.0, y_hi_raw * 1.18)

    title = _compare_title(evos, "Composantes comparées", "Composantes par scénario")
    layout = viz.base_layout(
        title,
        _compare_subtitle_frame(evos, init_idx, sx, clamped=clamped),
        "Composante de la note",
        f"Montant ({_PCT_NOMINAL})",
        height=_BRICKS_HEIGHT,
        legend=True,
    )
    legend_right(layout, title="<b>Scénarios</b>", right_margin=215)
    layout["barmode"] = "group"
    layout["bargap"] = 0.22
    layout["bargroupgap"] = 0.08
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["margin"]["t"] = 104
    layout["xaxis"].update(
        range=[-0.55, len(cat_labels) - 0.45],
        autorange=False,
        tickmode="array",
        tickvals=x_pos,
        ticktext=cat_labels,
        tickangle=0,
        tickfont={"color": viz.INK_SECONDARY, "size": 11, "family": viz.FONT_FAMILY},
    )
    layout["yaxis"].update(range=[y_lo, y_hi], autorange=False)
    fig.update_layout(**layout)

    player(
        fig,
        base.times,
        redraw=True,
        active=init_idx,
        step_labels=_step_labels(base),
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


# --- Compare View 3: Static Time Trajectories + Divergence over t ----------------


def anatomy_compare_trajectory_figure(
    evos: Sequence[AnatomyEvolution], spot_pct: float
) -> go.Figure:
    """Static 2-panel timeline at fixed ``S_t``: ``Valeur estimée(t)`` and ``Δ(t)``."""
    _require_multiple(evos)
    base = evos[0]
    sx, clamped = _resolve_compare_spot(evos, spot_pct)
    times = np.asarray(base.times, dtype=np.float64)
    maturity = float(times[-1])
    styles = [_scenario_style(e.scenario.key, i) for i, e in enumerate(evos)]

    series: list[np.ndarray] = []
    for evo in evos:
        si = nearest_spot_index(evo, sx)
        t_map = _time_index_map(base, evo)
        vals = np.array(
            [float(evo.estimated_value[t_map[ti], si]) for ti in range(times.size)],
            dtype=np.float64,
        )
        series.append(vals)

    ref_s = series[0]
    diffs = [s - ref_s for s in series[1:]]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.60, 0.40],
        vertical_spacing=0.09,
    )

    for evo, vals, (color, dash, sym) in zip(evos, series, styles, strict=True):
        lbl = evo.scenario.short_label
        fig.add_trace(
            go.Scatter(
                x=times,
                y=vals,
                mode="lines+markers",
                name=lbl,
                legendgroup=evo.scenario.key,
                showlegend=True,
                line={**viz.line_style(color, dash), "width": 2.3},
                marker=viz.marker_style(color, size=8, symbol=sym),
                hovertemplate=viz.hovertemplate("%{y:.2f}", _PCT_NOMINAL, name=lbl),
            ),
            row=1,
            col=1,
        )

    fill_single = len(diffs) == 1
    for evo, d_vals, (color, dash, sym) in zip(
        evos[1:], diffs, styles[1:], strict=True
    ):
        d_name = f"Δ {evo.scenario.short_label}"
        extra_kw: dict[str, object] = {}
        if fill_single:
            extra_kw["fill"] = "tozeroy"
            extra_kw["fillcolor"] = viz.fill_color(color, 0.14)
        fig.add_trace(
            go.Scatter(
                x=times,
                y=d_vals,
                mode="lines+markers",
                name=d_name,
                legendgroup=evo.scenario.key,
                showlegend=False,
                line={**viz.line_style(color, dash), "width": 2.1},
                marker=viz.marker_style(color, size=8, symbol=sym),
                hovertemplate=viz.hovertemplate("%{y:+.2f}", _PCT_NOMINAL, name=d_name),
                **extra_kw,
            ),
            row=2,
            col=1,
        )

    fig.add_hline(
        y=100.0,
        line={"color": viz.INK_MUTED, "width": 1.0, "dash": "dot"},
        layer="below",
        annotation_text=f"Pair 100{NNBSP}%",
        annotation_position="top right",
        annotation_font={"color": viz.INK_MUTED, "size": 10},
        annotation_bgcolor=viz.SURFACE,
        row=1,
        col=1,
    )
    fig.add_hline(
        y=0.0,
        line={"color": viz.INK_SECONDARY, "width": 1.2},
        layer="below",
        row=2,
        col=1,
    )
    _add_time_calendar_markers(fig, base, maturity)

    top_vals = np.concatenate(
        [np.array([100.0]), *(s[np.isfinite(s)] for s in series)]
    )
    t_lo, t_hi = float(np.min(top_vals)), float(np.max(top_vals))
    t_span = max(10.0, t_hi - t_lo)
    top_rng = [t_lo - 0.12 * t_span, t_hi + 0.14 * t_span]

    diff_vals = np.concatenate([d[np.isfinite(d)] for d in diffs])
    if diff_vals.size > 0:
        d_lo = min(0.0, float(np.min(diff_vals)))
        d_hi = max(0.0, float(np.max(diff_vals)))
        d_pad = max(1.5, 0.18 * max(abs(d_lo), abs(d_hi), 2.0))
        diff_rng = [d_lo - d_pad, d_hi + d_pad]
    else:
        diff_rng = [-2.0, 2.0]

    spread_bp = 1e4 * base.funding_spread
    s_tag = f"Sₜ = {_fmt_spot(sx)}" + (" (commun)" if clamped else "")
    ref_lbl = base.scenario.short_label
    sub_l1 = _fit_candidates(
        [
            f"{s_tag} · réf.{NNBSP}: {ref_lbl} · spread {fr_num(spread_bp, 0)}{NNBSP}pb",
            f"{s_tag} · réf.{NNBSP}: {ref_lbl}",
            f"Spot fixe {s_tag}",
        ],
        viz.SUBTITLE_MAX_CHARS,
    )
    sub_l2 = f"Valeur estimée et écart dans le temps ({_PCT_NOMINAL})"

    title = _compare_title(evos, "Trajectoires", "Trajectoires comparées")
    layout = viz.base_layout(
        title,
        f"{sub_l1}<br>{sub_l2}",
        "",
        "",
        height=_TRAJECTORY_HEIGHT,
        legend=True,
        hovermode="x unified",
        hover_title="<b>t = %{x:.2f} an</b>",
    )
    legend_right(layout, title="<b>Scénarios</b>", right_margin=215)
    xaxis_style = layout.pop("xaxis")
    yaxis_style = layout.pop("yaxis")
    layout["margin"]["t"] = 104
    fig.update_layout(**layout)

    fig.update_xaxes(**{**xaxis_style, "range": [0.0, maturity], "autorange": False})
    fig.update_xaxes(title={"text": "Temps écoulé t (ans)"}, row=2, col=1)
    fig.update_yaxes(**yaxis_style)
    fig.update_yaxes(
        title={"text": f"Valeur estimée ({_PCT_NOMINAL})"},
        range=top_rng,
        autorange=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title={"text": f"Δ vs {ref_lbl} ({_PCT_NOMINAL})"},
        range=diff_rng,
        autorange=False,
        row=2,
        col=1,
    )
    return fig


# --- Shared Table & Worked Example -----------------------------------------------


def anatomy_compare_table(
    evos: Sequence[AnatomyEvolution], spot_pct: float
) -> pd.DataFrame:
    """Aligned time table of ``Valeur estimée`` and ``Δ vs Référence`` at ``S_t``."""
    _require_multiple(evos)
    base = evos[0]
    sx, _ = _resolve_compare_spot(evos, spot_pct)
    n_t = base.times.size

    data: dict[str, np.ndarray] = {
        "Instant t (ans)": np.round(base.times, 4),
        "Temps restant τ (ans)": np.round(base.taus, 4),
    }
    si0 = nearest_spot_index(base, sx)
    ref_vals = np.asarray(base.estimated_value[:, si0], dtype=np.float64)
    data[f"{base.scenario.short_label} ({_PCT_NOMINAL})"] = ref_vals

    for evo in evos[1:]:
        si = nearest_spot_index(evo, sx)
        t_map = _time_index_map(base, evo)
        vals = np.array(
            [float(evo.estimated_value[t_map[ti], si]) for ti in range(n_t)],
            dtype=np.float64,
        )
        lbl = evo.scenario.short_label
        data[f"{lbl} ({_PCT_NOMINAL})"] = vals
        data[f"Δ {lbl} ({_PCT_NOMINAL})"] = vals - ref_vals
    return pd.DataFrame(data)


def anatomy_compare_example(
    evos: Sequence[AnatomyEvolution], spot_pct: float
) -> str:
    """One French sentence reading the peak divergence between compared scenarios."""
    _require_multiple(evos)
    base = evos[0]
    sx, _ = _resolve_compare_spot(evos, spot_pct)
    si0 = nearest_spot_index(base, sx)
    ref_vals = np.asarray(base.estimated_value[:, si0], dtype=np.float64)
    n_t = base.times.size

    best_abs = -1.0
    best_signed = 0.0
    best_ti = 0
    best_other = evos[1]
    best_end = 0.0
    for evo in evos[1:]:
        si = nearest_spot_index(evo, sx)
        t_map = _time_index_map(base, evo)
        vals = np.array(
            [float(evo.estimated_value[t_map[ti], si]) for ti in range(n_t)],
            dtype=np.float64,
        )
        diff = vals - ref_vals
        finite = np.isfinite(diff)
        if not np.any(finite):
            continue
        cand_ti = int(np.argmax(np.where(finite, np.abs(diff), -1.0)))
        cand_val = float(diff[cand_ti])
        if abs(cand_val) > best_abs:
            best_abs = abs(cand_val)
            best_signed = cand_val
            best_ti = cand_ti
            best_other = evo
            best_end = float(diff[-1]) if np.isfinite(diff[-1]) else 0.0

    if best_abs <= 1e-9:
        return (
            f"À spot fixe Sₜ = {_fmt_spot(sx)}, {best_other.scenario.short_label} "
            f"et {base.scenario.short_label} donnent une valeur estimée identique "
            "sur toute la durée de la note."
        )
    t_peak = _fmt_t(float(base.times[best_ti]))
    return (
        f"À spot fixe Sₜ = {_fmt_spot(sx)}, l’écart "
        f"({best_other.scenario.short_label} − {base.scenario.short_label}) "
        f"atteint {fr_signed(best_signed)}{NNBSP}% à t = {t_peak} avant de "
        f"finir à {fr_signed(best_end)}{NNBSP}% à l’échéance."
    )
