"""
Multi-scenario animated comparison figures for 3D Greeks in « Mesurer »
=======================================================================

Pure figure and analytics builders (no Streamlit) for comparing 2 to 4
``services.greeks_3d.Greeks3DSurface`` objects on the same Greek, synchronised
over elapsed time ``t``:

- ``compare_3d_figure``: side-by-side animated 3D surfaces sharing one locked
  z-axis range and one colour scale (1×2 for 2 scenarios, 2×2 for 3–4).
- ``compare_contours_figure``: side-by-side animated 2D contour maps sharing
  one colour scale with reference barriers and excluded zones.
- ``compare_diff_figure``: animated 3D surface + 2D contour twin of the exact
  CRN pointwise difference ``other − ref``, centred on 0 (diverging scale).
- ``compare_slices_figure``: animated 2D spot slices at a chosen vol shock
  ``Δσ`` superposing all selected scenarios on top and ``scenario − ref``
  differences below.
- ``compare_metrics``, ``compare_example``, ``compare_reading``, and
  ``compare_table``: quantitative summary, concrete reading, targeted
  pedagogical comparison and aligned table twin.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.greeks3d import (
    GREEK_META,
    GREEKS_3D_CAMERA,
    add_excluded_zone,
    add_market_vol_line,
    add_reference_lines,
    hover_template,
    initial_frame_index,
    signed_tensor,
    valid_spot_mask,
    z_bounds_many,
)
from streamlit_app.replication.charts.journeys import (
    PLAYER_BOTTOM_MARGIN,
    legend_right,
    player,
)
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_sig,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.services.greeks_3d import Greeks3DSurface
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "COMPARE_VIEWS",
    "CompareMetrics",
    "compare_3d_figure",
    "compare_contours_figure",
    "compare_diff_figure",
    "compare_example",
    "compare_metrics",
    "compare_reading",
    "compare_slices_figure",
    "compare_table",
    "compare_table_formats",
]

COMPARE_VIEWS: tuple[str, ...] = (
    "Surfaces 3D",
    "Cartes 2D",
    "Écart (B − A)",
    "Coupes 2D",
)

_FRAME_MS = 420
_SPOT_TITLE = "Spot (% de S₀)"
_DVOL_TITLE = "Choc de vol Δσ (pts)"


@dataclasses.dataclass(frozen=True)
class CompareMetrics:
    """Quantitative divergence summary between two scenarios on one Greek."""

    ref_label: str
    other_label: str
    greek: str
    unit: str
    decimals: int
    max_abs_diff: float
    signed_peak_diff: float
    peak_time: float
    peak_spot_pct: float
    peak_dvol_pts: float
    mean_abs_diff: float
    atm_diff_init: float
    atm_spot_pct: float
    init_time: float
    common_spot_lo: float
    common_spot_hi: float
    n_common_cells: int


def _scenario_entity(key: str) -> str:
    return f"scénario:{key}"


def _dvol_str(dv: float) -> str:
    if abs(dv) < 1e-9:
        return "0 pt"
    return f"{fr_signed(dv, 0)} {'pt' if abs(dv) == 1.0 else 'pts'}"


def _step_label(surf: Greeks3DSurface, ti: int) -> str:
    return fr_years(round(float(surf.times[ti]), 2))


def _compare_subtitle(
    surfaces: Sequence[Greeks3DSurface], ti: int, sign_text: str, greek: str
) -> str:
    base = surfaces[0]
    t_str = fr_years(round(float(base.times[ti]), 2))
    tau_str = fr_years(round(float(base.taus[ti]), 2))
    max_mem = max(int(s.missed_per_time[ti]) for s in surfaces)
    parts = [f"t = {t_str}", f"τ = {tau_str}"]
    if max_mem > 0:
        parts.append(f"jusqu’à {max_mem} cpn mém.")
    elif greek != "value":
        parts.append(sign_text)
    return " · ".join(parts)


def _trim_title(title: str, fallback: str) -> str:
    return title if viz.visible_length(title) <= viz.TITLE_MAX_CHARS else fallback


def _require_multiple(surfaces: Sequence[Greeks3DSurface]) -> None:
    if len(surfaces) < 2:
        raise ValueError("Comparison builders require at least two scenarios.")
    base = surfaces[0]
    for s in surfaces[1:]:
        if s.times.size != base.times.size or s.spots_pct.size != base.spots_pct.size:
            raise ValueError("Compared scenarios must share the same time and spot grid.")


def _scene_dict(
    x_range: list[float],
    y_range: list[float],
    z_range: list[float],
    z_short: str,
    revision: str,
) -> dict:
    base = viz.surface_layout(
        "",
        None,
        (_SPOT_TITLE, _DVOL_TITLE, z_short),
        scene_titles=("Spot (% S₀)", "Δσ (pts)", z_short),
    )["scene"]
    base["uirevision"] = revision
    base["camera"] = {k: dict(v) for k, v in GREEKS_3D_CAMERA.items()}
    base["xaxis"] = {**base["xaxis"], "range": x_range, "autorange": False}
    base["yaxis"] = {**base["yaxis"], "range": y_range, "autorange": False}
    base["zaxis"] = {**base["zaxis"], "range": z_range, "autorange": False}
    return base


# --- 1. Side-by-side synchronised 3D surfaces ------------------------------------


def compare_3d_figure(
    surfaces: Sequence[Greeks3DSurface],
    ts: TermSheet,
    greek: str = "delta",
    *,
    sign: float = -1.0,
    sign_text: str = "signe du desk",
) -> go.Figure:
    """Side-by-side animated 3D surfaces sharing one z-axis range and colour bar."""
    del ts
    _require_multiple(surfaces)
    n = len(surfaces)
    label, z_short, cb_title, decimals, z_unit, signed = GREEK_META[greek]
    tensors = [signed_tensor(s, greek, sign) for s in surfaces]
    z_lo, z_hi, c_bound = z_bounds_many(tensors, greek, signed)

    if signed:
        colors = viz.surface_coloraxis(cb_title, signed=True, bound=c_bound)
    else:
        colors = viz.surface_coloraxis(cb_title, signed=False, ramp=viz.SEQUENTIAL_PLUM)
        colors.update(cmin=z_lo, cmax=z_hi)

    n_cols = 2
    n_rows = (n + 1) // 2
    specs: list[list[dict | None]] = []
    titles: list[str] = []
    idx = 0
    for _r in range(n_rows):
        row_specs: list[dict | None] = []
        for _c in range(n_cols):
            if idx < n:
                row_specs.append({"type": "scene"})
                titles.append(surfaces[idx].scenario.short_label)
                idx += 1
            else:
                row_specs.append(None)
        specs.append(row_specs)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        specs=specs,
        subplot_titles=titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.08 if n_rows > 1 else 0.04,
    )

    init_idx = initial_frame_index(surfaces)
    ht = hover_template(label, z_unit, decimals, signed=signed)
    prepared: list[np.ndarray] = []

    for i, (surf, z_all) in enumerate(zip(surfaces, tensors, strict=True)):
        r, c = (i // n_cols) + 1, (i % n_cols) + 1
        mask = valid_spot_mask(z_all)
        x_trace = surf.spots_pct[mask] if np.any(mask) else surf.spots_pct
        z_valid = z_all[:, :, mask] if np.any(mask) else z_all
        prepared.append(z_valid)

        trace_colors = dict(colors)
        if i > 0:
            trace_colors["showscale"] = False
            trace_colors.pop("colorbar", None)
        fig.add_trace(
            go.Surface(
                x=x_trace,
                y=surf.dvol_pts,
                z=z_valid[init_idx],
                customdata=z_valid[init_idx],
                name=surf.scenario.short_label,
                **viz.surface_style(ht),
                **trace_colors,
            ),
            row=r,
            col=c,
        )

    base = surfaces[0]
    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[
                go.Surface(z=z_valid[ti], customdata=z_valid[ti])
                for z_valid in prepared
            ],
            traces=list(range(n)),
            layout={
                "title": {
                    "subtitle": {
                        "text": _compare_subtitle(surfaces, ti, sign_text, greek)
                    }
                }
            },
        )
        for ti in range(base.times.size)
    ]

    title_raw = (
        f"{label} · {surfaces[0].scenario.short_label} vs "
        f"{surfaces[1].scenario.short_label}"
        if n == 2
        else f"{label} · Comparaison ({n} scénarios)"
    )
    title = _trim_title(title_raw, f"{label} · Comparaison ({n} scénarios)")
    height = 640 if n_rows == 1 else 880
    layout = viz.base_layout(
        title,
        _compare_subtitle(surfaces, init_idx, sign_text, greek),
        "",
        "",
        height=height,
    )
    layout.pop("xaxis", None)
    layout.pop("yaxis", None)
    layout["margin"] = {
        "l": 36,
        "r": 76,
        "t": 108,
        "b": PLAYER_BOTTOM_MARGIN,
    }
    rev = (
        f"cmp3d|{greek}|{base.model}|"
        + ",".join(s.scenario.key for s in surfaces)
    )
    layout["uirevision"] = rev
    x_range = [float(base.spots_pct[0]), float(base.spots_pct[-1])]
    y_range = [float(base.dvol_pts[0]), float(base.dvol_pts[-1])]
    for i in range(n):
        s_key = "scene" if i == 0 else f"scene{i + 1}"
        layout[s_key] = _scene_dict(x_range, y_range, [z_lo, z_hi], z_short, rev)

    fig.update_layout(layout)
    for ann in fig.layout.annotations:
        ann.font = {"color": viz.INK, "size": 12, "family": viz.FONT_FAMILY}

    player(
        fig,
        base.times,
        redraw=True,
        active=init_idx,
        step_labels=[_step_label(base, ti) for ti in range(base.times.size)],
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


# --- 2. Side-by-side synchronised 2D contour maps --------------------------------


def compare_contours_figure(
    surfaces: Sequence[Greeks3DSurface],
    ts: TermSheet,
    greek: str = "delta",
    *,
    sign: float = -1.0,
    sign_text: str = "signe du desk",
) -> go.Figure:
    """Side-by-side animated 2D contour maps sharing one colour scale."""
    _require_multiple(surfaces)
    n = len(surfaces)
    label, _, cb_title, decimals, z_unit, signed = GREEK_META[greek]
    tensors = [signed_tensor(s, greek, sign) for s in surfaces]
    z_lo, z_hi, c_bound = z_bounds_many(tensors, greek, signed)

    if signed:
        colors = viz.surface_coloraxis(cb_title, signed=True, bound=c_bound)
    else:
        colors = viz.surface_coloraxis(cb_title, signed=False, ramp=viz.SEQUENTIAL_PLUM)
        colors.update(cmin=z_lo, cmax=z_hi)
    c_kw = viz.contour_colors(colors)

    if n <= 3:
        n_rows, n_cols = 1, n
    else:
        n_rows, n_cols = 2, 2

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[s.scenario.short_label for s in surfaces],
        horizontal_spacing=0.06 if n_cols <= 2 else 0.045,
        vertical_spacing=0.20 if n_rows > 1 else 0.06,
        shared_yaxes=True,
    )

    init_idx = initial_frame_index(surfaces)
    ht = hover_template(label, z_unit, decimals, signed=signed)
    prepared: list[np.ndarray] = []

    for i, (surf, z_all) in enumerate(zip(surfaces, tensors, strict=True)):
        r, c = (i // n_cols) + 1, (i % n_cols) + 1
        mask = valid_spot_mask(z_all)
        x_trace = surf.spots_pct[mask] if np.any(mask) else surf.spots_pct
        z_valid = z_all[:, :, mask] if np.any(mask) else z_all
        prepared.append(z_valid)

        trace_kw = dict(c_kw)
        if i == n - 1:
            trace_kw["showscale"] = True
            trace_kw["colorbar"] = colors["colorbar"]

        fig.add_trace(
            go.Contour(
                x=x_trace,
                y=surf.dvol_pts,
                z=z_valid[init_idx],
                **viz.contour_twin_style(ht, signed=signed),
                **trace_kw,
            ),
            row=r,
            col=c,
        )

        ax_num = "" if i == 0 else str(i + 1)
        xref_data = f"x{ax_num}"
        xref_dom = f"x{ax_num} domain"
        yref_data = f"y{ax_num}"
        yref_dom = f"y{ax_num} domain"

        if surf.scenario.mask_below_ki and ts.kind != "capital_protected":
            add_excluded_zone(
                fig,
                x_lo=float(surf.spots_pct[0]),
                x_hi=100.0 * float(ts.ki_barrier),
                xref=xref_data,
                yref=yref_dom,
                show_label=(n_cols <= 2),
            )
        add_market_vol_line(
            fig,
            surf.dvol_pts,
            xref=xref_dom,
            yref=yref_data,
            show_label=(i == 0),
        )
        add_reference_lines(
            fig,
            ts,
            surf.spots_pct,
            uncapped_override=surf.scenario.uncapped_override,
            xref=xref_data,
            yref=yref_dom,
            compact=True,
            show_labels=(n_cols <= 3),
        )

    base = surfaces[0]
    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[go.Contour(z=z_valid[ti]) for z_valid in prepared],
            traces=list(range(n)),
            layout={
                "title": {
                    "subtitle": {
                        "text": _compare_subtitle(surfaces, ti, sign_text, greek)
                    }
                }
            },
        )
        for ti in range(base.times.size)
    ]

    title_raw = (
        f"Cartes {label} · {surfaces[0].scenario.short_label} vs "
        f"{surfaces[1].scenario.short_label}"
        if n == 2
        else f"Cartes {label} · {n} scénarios"
    )
    title = _trim_title(title_raw, f"Cartes {label} · {n} scénarios")
    height = 560 if n_rows == 1 else 840
    layout = viz.base_layout(
        title,
        _compare_subtitle(surfaces, init_idx, sign_text, greek),
        "",
        "",
        height=height,
    )
    xaxis_style = layout.pop("xaxis")
    yaxis_style = layout.pop("yaxis")
    layout["margin"] = {
        "l": 64,
        "r": 76,
        "t": 116,
        "b": PLAYER_BOTTOM_MARGIN,
    }
    layout["uirevision"] = (
        f"cmp2d|{greek}|{base.model}|" + ",".join(s.scenario.key for s in surfaces)
    )
    fig.update_layout(layout)

    x_range = [float(base.spots_pct[0]), float(base.spots_pct[-1])]
    y_range = [float(base.dvol_pts[0]), float(base.dvol_pts[-1])]
    fig.update_xaxes(**xaxis_style, range=x_range, autorange=False)
    fig.update_yaxes(**{**yaxis_style, "showgrid": False}, range=y_range, autorange=False)
    for c_idx in range(1, n_cols + 1):
        fig.update_xaxes(title={"text": _SPOT_TITLE}, row=n_rows, col=c_idx)
    for r_idx in range(1, n_rows + 1):
        fig.update_yaxes(title={"text": _DVOL_TITLE}, row=r_idx, col=1)

    for ann in fig.layout.annotations:
        if ann.text in {s.scenario.short_label for s in surfaces}:
            ann.yshift = 24 if n_cols <= 2 else 8
            ann.font = {"color": viz.INK, "size": 12, "family": viz.FONT_FAMILY}

    player(
        fig,
        base.times,
        redraw=True,
        active=init_idx,
        step_labels=[_step_label(base, ti) for ti in range(base.times.size)],
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


# --- 3. Pointwise difference surface (B - A) ------------------------------------


def compare_diff_figure(
    ref: Greeks3DSurface,
    other: Greeks3DSurface,
    ts: TermSheet,
    greek: str = "delta",
    *,
    sign: float = -1.0,
    sign_text: str = "signe du desk",
) -> go.Figure:
    """Animated 3D surface + 2D contour of the exact difference ``other − ref``."""
    _require_multiple([ref, other])
    label, _, _, decimals, z_unit, _ = GREEK_META[greek]
    z_ref = signed_tensor(ref, greek, sign)
    z_other = signed_tensor(other, greek, sign)
    diff = z_other - z_ref

    z_lo, z_hi, c_bound = z_bounds_many([diff], greek, signed=True)
    x_full = ref.spots_pct
    y = ref.dvol_pts
    mask = valid_spot_mask(diff)
    x_trace = x_full[mask] if np.any(mask) else x_full
    z_valid = diff[:, :, mask] if np.any(mask) else diff

    z_short = f"Δ {label} ({z_unit})"
    cb_title = f"Δ {label}<br>({z_unit})"
    colors = viz.surface_coloraxis(cb_title, signed=True, bound=c_bound)
    ht = hover_template(f"Δ {label}", z_unit, decimals, signed=True)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=list(viz.SURFACE_COLUMN_WIDTHS),
        horizontal_spacing=viz.SURFACE_HORIZONTAL_SPACING,
    )

    init_idx = initial_frame_index([ref, other])

    fig.add_trace(
        go.Surface(
            x=x_trace,
            y=y,
            z=z_valid[init_idx],
            customdata=z_valid[init_idx],
            **viz.surface_style(ht),
            **colors,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Contour(
            x=x_trace,
            y=y,
            z=z_valid[init_idx],
            **viz.contour_twin_style(ht, signed=True),
            **viz.contour_colors(colors),
        ),
        row=1,
        col=2,
    )

    if (
        (ref.scenario.mask_below_ki or other.scenario.mask_below_ki)
        and ts.kind != "capital_protected"
    ):
        add_excluded_zone(
            fig,
            x_lo=float(x_full[0]),
            x_hi=100.0 * float(ts.ki_barrier),
            label="S ≤ KI<br>Exclu",
        )
    add_market_vol_line(fig, y)
    add_reference_lines(
        fig,
        ts,
        x_full,
        uncapped_override=(
            ref.scenario.uncapped_override and other.scenario.uncapped_override
        ),
    )

    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[
                go.Surface(z=z_valid[ti], customdata=z_valid[ti]),
                go.Contour(z=z_valid[ti]),
            ],
            traces=[0, 1],
            layout={
                "title": {
                    "subtitle": {
                        "text": _compare_subtitle([ref, other], ti, sign_text, greek)
                    }
                }
            },
        )
        for ti in range(ref.times.size)
    ]

    title_raw = (
        f"Δ {label} · {other.scenario.short_label} − {ref.scenario.short_label}"
    )
    title = _trim_title(title_raw, f"Écart {label} (B − A)")
    layout = viz.surface_layout(
        title,
        _compare_subtitle([ref, other], init_idx, sign_text, greek),
        (_SPOT_TITLE, _DVOL_TITLE, z_short),
        scene_titles=("Spot (% S₀)", "Δσ (pts)", z_short),
        height=650,
    )
    layout["margin"]["l"] = 36
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["margin"]["t"] = 96
    rev = f"cmpdiff|{ref.scenario.key}|{other.scenario.key}|{greek}|{ref.model}"
    layout["uirevision"] = rev
    layout["scene"]["uirevision"] = rev
    layout["scene"]["camera"] = {k: dict(v) for k, v in GREEKS_3D_CAMERA.items()}
    x_range = [float(x_full[0]), float(x_full[-1])]
    y_range = [float(y[0]), float(y[-1])]
    layout["xaxis"] = {**layout["xaxis"], "range": x_range, "autorange": False}
    layout["yaxis"] = {**layout["yaxis"], "range": y_range, "autorange": False}
    layout["scene"]["xaxis"] = {
        **layout["scene"]["xaxis"],
        "range": x_range,
        "autorange": False,
    }
    layout["scene"]["yaxis"] = {
        **layout["scene"]["yaxis"],
        "range": y_range,
        "autorange": False,
    }
    layout["scene"]["zaxis"] = {
        **layout["scene"]["zaxis"],
        "range": [z_lo, z_hi],
        "autorange": False,
    }
    fig.update_layout(layout)

    player(
        fig,
        ref.times,
        redraw=True,
        active=init_idx,
        step_labels=[_step_label(ref, ti) for ti in range(ref.times.size)],
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


# --- 4. Superposed 2D spot slices at chosen Δσ + differences below ---------------


def compare_slices_figure(
    surfaces: Sequence[Greeks3DSurface],
    ts: TermSheet,
    greek: str = "delta",
    *,
    dvol_idx: int | None = None,
    sign: float = -1.0,
    sign_text: str = "signe du desk",
) -> go.Figure:
    """Superposed animated 2D spot curves at one ``Δσ`` plus ``Scénario − Réf.``."""
    _require_multiple(surfaces)
    base = surfaces[0]
    iv = (
        int(np.argmin(np.abs(base.dvol_pts)))
        if dvol_idx is None
        else int(np.clip(dvol_idx, 0, base.dvol_pts.size - 1))
    )
    dv = float(base.dvol_pts[iv])
    dv_lbl = _dvol_str(dv)
    label, z_short, _, decimals, z_unit, signed = GREEK_META[greek]

    tensors = [signed_tensor(s, greek, sign)[:, iv, :] for s in surfaces]
    ref_t = tensors[0]
    diffs = [t - ref_t for t in tensors[1:]]

    # Locked y-axis ranges across all frames of the animation.
    top_lo, top_hi, _ = z_bounds_many([t[:, None, :] for t in tensors], greek, signed)
    diff_lo, diff_hi, _ = z_bounds_many(
        [d[:, None, :] for d in diffs], greek, signed=True
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.60, 0.40],
        vertical_spacing=0.09,
    )

    init_idx = initial_frame_index(surfaces)
    x_full = base.spots_pct
    fmt = f"%{{y:.{decimals}f}}"
    fmt_signed = f"%{{y:+.{decimals}f}}"

    top_valid_masks: list[np.ndarray] = []
    for surf, arr in zip(surfaces, tensors, strict=True):
        ent = _scenario_entity(surf.scenario.key)
        color = viz.color_for(ent)
        dash = viz.dash_for(ent)
        sym = viz.marker_for(ent)
        vmask = np.any(np.isfinite(arr), axis=0)
        top_valid_masks.append(vmask)
        x_v = x_full[vmask] if np.any(vmask) else x_full
        y_v = arr[init_idx, vmask] if np.any(vmask) else arr[init_idx]
        fig.add_trace(
            go.Scatter(
                x=x_v,
                y=y_v,
                name=surf.scenario.short_label,
                mode="lines+markers",
                line=viz.line_style(color, dash=dash),
                marker=viz.marker_style(color, size=7, symbol=sym),
                hovertemplate=viz.hovertemplate(
                    fmt, z_unit, name=surf.scenario.short_label
                ),
            ),
            row=1,
            col=1,
        )

    diff_valid_masks: list[np.ndarray] = []
    fill_mode = "tozeroy" if len(diffs) == 1 else None
    for surf, d_arr in zip(surfaces[1:], diffs, strict=True):
        ent = _scenario_entity(surf.scenario.key)
        color = viz.color_for(ent)
        dash = viz.dash_for(ent)
        sym = viz.marker_for(ent)
        vmask = np.any(np.isfinite(d_arr), axis=0)
        diff_valid_masks.append(vmask)
        x_v = x_full[vmask] if np.any(vmask) else x_full
        y_v = d_arr[init_idx, vmask] if np.any(vmask) else d_arr[init_idx]
        d_name = f"Δ {surf.scenario.short_label}"
        trace_kw: dict[str, object] = {}
        if fill_mode:
            trace_kw["fill"] = fill_mode
            trace_kw["fillcolor"] = viz.fill_color(color, 0.14)
        fig.add_trace(
            go.Scatter(
                x=x_v,
                y=y_v,
                name=d_name,
                showlegend=False,
                mode="lines+markers",
                line=viz.line_style(color, dash=dash),
                marker=viz.marker_style(color, size=6, symbol=sym),
                hovertemplate=viz.hovertemplate(fmt_signed, z_unit, name=d_name),
                **trace_kw,
            ),
            row=2,
            col=1,
        )

    # Shade excluded S <= KI band on 2D slices whenever any scenario masks below KI.
    if (
        ts.kind != "capital_protected"
        and any(s.scenario.mask_below_ki for s in surfaces)
    ):
        for xr, yr, lbl_on in (("x", "y domain", True), ("x2", "y2 domain", False)):
            add_excluded_zone(
                fig,
                x_lo=float(x_full[0]),
                x_hi=100.0 * float(ts.ki_barrier),
                xref=xr,
                yref=yr,
                show_label=lbl_on,
            )

    # Vertical reference barriers on both panels, labels only on top.
    add_reference_lines(
        fig,
        ts,
        x_full,
        uncapped_override=all(s.scenario.uncapped_override for s in surfaces),
        xref="x",
        yref="y domain",
        compact=False,
        show_labels=True,
    )
    add_reference_lines(
        fig,
        ts,
        x_full,
        uncapped_override=all(s.scenario.uncapped_override for s in surfaces),
        xref="x2",
        yref="y2 domain",
        compact=False,
        show_labels=False,
    )

    n_top = len(surfaces)
    n_tot = n_top + len(diffs)
    fig.frames = [
        go.Frame(
            name=str(ti),
            data=[
                go.Scatter(
                    x=x_full[m] if np.any(m) else x_full,
                    y=arr[ti, m] if np.any(m) else arr[ti],
                )
                for arr, m in zip(tensors, top_valid_masks, strict=True)
            ]
            + [
                go.Scatter(
                    x=x_full[m] if np.any(m) else x_full,
                    y=d_arr[ti, m] if np.any(m) else d_arr[ti],
                )
                for d_arr, m in zip(diffs, diff_valid_masks, strict=True)
            ],
            traces=list(range(n_tot)),
            layout={
                "title": {
                    "subtitle": {
                        "text": _compare_subtitle(surfaces, ti, sign_text, greek)
                    }
                }
            },
        )
        for ti in range(base.times.size)
    ]

    title_raw = f"Coupes {label} (Δσ = {dv_lbl})"
    title = _trim_title(title_raw, f"Coupes {label} selon le spot")
    layout = viz.base_layout(
        title,
        _compare_subtitle(surfaces, init_idx, sign_text, greek),
        "",
        "",
        height=660,
        legend=True,
        hovermode="x unified",
        hover_title=f"<b>S = %{{x:.1f}}{NNBSP}%</b>",
    )
    legend_right(layout, title="<b>Scénarios</b>")
    xaxis_style = layout.pop("xaxis")
    yaxis_style = layout.pop("yaxis")
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["margin"]["t"] = 96
    fig.update_layout(**layout)

    x_range = [float(x_full[0]), float(x_full[-1])]
    fig.update_xaxes(**xaxis_style, range=x_range, autorange=False)
    fig.update_xaxes(title={"text": _SPOT_TITLE}, row=2, col=1)
    fig.update_yaxes(**yaxis_style)
    fig.update_yaxes(
        title={"text": z_short},
        range=[top_lo, top_hi],
        autorange=False,
        zeroline=True,
        zerolinecolor=viz.BASELINE,
        zerolinewidth=1,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title={"text": f"Δ vs {base.scenario.short_label} ({z_unit})"},
        range=[diff_lo, diff_hi],
        autorange=False,
        zeroline=True,
        zerolinecolor=viz.INK_SECONDARY,
        zerolinewidth=1.2,
        row=2,
        col=1,
    )

    player(
        fig,
        base.times,
        redraw=True,
        active=init_idx,
        step_labels=[_step_label(base, ti) for ti in range(base.times.size)],
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


# --- Analytics, example, reading & aligned table twin ----------------------------


def compare_metrics(
    ref: Greeks3DSurface,
    other: Greeks3DSurface,
    greek: str = "delta",
    *,
    sign: float = -1.0,
) -> CompareMetrics:
    """Compute peak, mean, and ATM divergence between ``other`` and ``ref``."""
    _require_multiple([ref, other])
    _, _, _, decimals, unit, _ = GREEK_META[greek]
    z_ref = signed_tensor(ref, greek, sign)
    z_other = signed_tensor(other, greek, sign)
    diff = z_other - z_ref
    finite = np.isfinite(diff)
    n_cells = int(np.sum(finite))
    init_idx = initial_frame_index([ref, other])
    iv0 = int(np.argmin(np.abs(ref.dvol_pts)))
    i_atm = int(np.argmin(np.abs(ref.spots_pct - 100.0)))

    if n_cells == 0:
        return CompareMetrics(
            ref_label=ref.scenario.short_label,
            other_label=other.scenario.short_label,
            greek=greek,
            unit=unit,
            decimals=decimals,
            max_abs_diff=0.0,
            signed_peak_diff=0.0,
            peak_time=float(ref.times[0]),
            peak_spot_pct=float(ref.spots_pct[i_atm]),
            peak_dvol_pts=float(ref.dvol_pts[iv0]),
            mean_abs_diff=0.0,
            atm_diff_init=math.nan,
            atm_spot_pct=float(ref.spots_pct[i_atm]),
            init_time=float(ref.times[init_idx]),
            common_spot_lo=math.nan,
            common_spot_hi=math.nan,
            n_common_cells=0,
        )

    masked = np.where(finite, np.abs(diff), -1.0)
    ti, vi, si = np.unravel_index(int(np.argmax(masked)), diff.shape)
    signed_peak = float(diff[ti, vi, si])
    col_valid = np.any(finite, axis=(0, 1))
    valid_spots = ref.spots_pct[col_valid]
    atm_val = float(diff[init_idx, iv0, i_atm])

    return CompareMetrics(
        ref_label=ref.scenario.short_label,
        other_label=other.scenario.short_label,
        greek=greek,
        unit=unit,
        decimals=decimals,
        max_abs_diff=abs(signed_peak),
        signed_peak_diff=signed_peak,
        peak_time=float(ref.times[ti]),
        peak_spot_pct=float(ref.spots_pct[si]),
        peak_dvol_pts=float(ref.dvol_pts[vi]),
        mean_abs_diff=float(np.mean(np.abs(diff[finite]))),
        atm_diff_init=atm_val,
        atm_spot_pct=float(ref.spots_pct[i_atm]),
        init_time=float(ref.times[init_idx]),
        common_spot_lo=float(valid_spots[0]),
        common_spot_hi=float(valid_spots[-1]),
        n_common_cells=n_cells,
    )


def compare_example(
    ref: Greeks3DSurface,
    other: Greeks3DSurface,
    greek: str = "delta",
    *,
    sign: float = -1.0,
    actor: str = "le desk",
) -> str:
    """Read the largest divergence between ``other`` and ``ref`` in one sentence."""
    m = compare_metrics(ref, other, greek, sign=sign)
    if m.n_common_cells == 0:
        return "Aucun point commun entre ces deux scénarios."
    label = GREEK_META[greek][0].lower()
    t_str = fr_years(round(m.peak_time, 2))
    s_str = fr_trim(m.peak_spot_pct, 1)
    dv_str = _dvol_str(m.peak_dvol_pts)
    if m.max_abs_diff <= 1e-12:
        return (
            f"Sur tout le domaine commun, {other.scenario.short_label} et "
            f"{ref.scenario.short_label} donnent un {label} identique."
        )
    diff_str = fr_sig(m.signed_peak_diff, 2)
    if m.signed_peak_diff > 0 and not diff_str.startswith("+"):
        diff_str = "+" + diff_str
    article_label = "la valeur" if greek == "value" else f"le {label}"
    tail = "" if greek == "value" else f" pour {actor}"
    return (
        f"À t = {t_str}, S = {s_str}{NNBSP}% et Δσ = {dv_str}, l’écart "
        f"({other.scenario.short_label} − {ref.scenario.short_label}) sur "
        f"{article_label} culmine à {diff_str}{NNBSP}{m.unit}{tail}."
    )


def compare_reading(
    surfaces: Sequence[Greeks3DSurface], ts: TermSheet, greek: str = "delta"
) -> str:
    """Targeted pedagogical explanation of why the selected scenarios diverge."""
    _require_multiple(surfaces)
    keys = {s.scenario.key for s in surfaces}
    ki_txt = f"{fr_num(100.0 * ts.ki_barrier, 0)}{NNBSP}%"
    cb_txt = f"{fr_num(100.0 * ts.coupon_barrier, 0)}{NNBSP}%"
    cap_txt = f"{fr_num(100.0 * ts.cap, 0)}{NNBSP}%" if ts.cap is not None else ""

    if ts.kind == "capital_protected" and {"active", "uncapped"} <= keys:
        return (
            f"Comparer «\u00a0Avec plafond\u00a0» et «\u00a0Sans plafond\u00a0» "
            f"isole directement le call vendu à {cap_txt}{NNBSP}: au-dessus du "
            "fixing, il écrase le delta, inverse le signe du gamma et fait "
            "basculer le vega."
        )

    parts: list[str] = []
    has_intact = bool(keys & {"ki_intact", "memory_loaded"})
    has_hit = bool(keys & {"ki_hit", "ki_hit_memory"})
    has_mem = bool(keys & {"memory_loaded", "ki_hit_memory"})
    has_nomem = bool(keys & {"ki_intact", "ki_hit", "european"})

    if has_intact and has_hit:
        domain_note = (
            f" (écart mesuré sur le domaine commun S > {ki_txt})"
            if any(s.scenario.mask_below_ki for s in surfaces)
            else ""
        )
        parts.append(
            f"Passer de «\u00a0KI intacte\u00a0» à «\u00a0KI touchée\u00a0» efface "
            f"la discontinuité sur {ki_txt} et transforme le put down-and-in en put "
            f"vanille à 100{NNBSP}%, ce qui lisse fortement les pics près de la "
            f"barrière{domain_note}."
        )
    if has_mem and has_nomem:
        parts.append(
            f"L’ajout des coupons en mémoire amplifie le saut digital autour du "
            f"seuil de coupon ({cb_txt}) dès les premières dates d’observation, "
            "creusant l’écart sur les sensibilités au voisinage de ce niveau."
        )
    if not parts:
        label = GREEK_META[greek][0].lower()
        parts.append(
            f"Les {len(surfaces)} scénarios partagent la même grille et les mêmes "
            f"tirages Monte-Carlo (CRN){NNBSP}: l’écart sur le {label} isole "
            "l’effet pur du changement d’état de la note."
        )
    return " ".join(parts)


def compare_table(
    surfaces: Sequence[Greeks3DSurface],
    greek: str = "delta",
    *,
    sign: float = -1.0,
) -> pd.DataFrame:
    """Aligned table at market vol (``Δσ = 0``) for all selected scenarios + diffs."""
    _require_multiple(surfaces)
    base = surfaces[0]
    iv0 = int(np.argmin(np.abs(base.dvol_pts)))
    t_grid, s_grid = np.meshgrid(base.times, base.spots_pct, indexing="ij")
    tau_grid, _ = np.meshgrid(base.taus, base.spots_pct, indexing="ij")
    _, _, _, _, unit, _ = GREEK_META[greek]

    data: dict[str, np.ndarray] = {
        "Instant t (ans)": t_grid.ravel(),
        "Temps restant τ (ans)": tau_grid.ravel(),
        "Spot (% de S₀)": s_grid.ravel(),
    }
    ref_vals = signed_tensor(base, greek, sign)[:, iv0, :].ravel()
    data[f"{base.scenario.short_label} ({unit})"] = ref_vals
    for surf in surfaces[1:]:
        vals = signed_tensor(surf, greek, sign)[:, iv0, :].ravel()
        data[f"{surf.scenario.short_label} ({unit})"] = vals
        data[f"Δ {surf.scenario.short_label} ({unit})"] = vals - ref_vals
    return pd.DataFrame(data)


def compare_table_formats(
    surfaces: Sequence[Greeks3DSurface], greek: str = "delta"
) -> dict[str, str]:
    """Per-column ``table_view`` format map matching ``compare_table``."""
    _require_multiple(surfaces)
    _, _, _, decimals, unit, _ = GREEK_META[greek]
    fmt = f"fixed:{decimals}"
    out: dict[str, str] = {
        "Instant t (ans)": "fixed:2",
        "Temps restant τ (ans)": "fixed:2",
        "Spot (% de S₀)": "trimmed:1",
        f"{surfaces[0].scenario.short_label} ({unit})": fmt,
    }
    for surf in surfaces[1:]:
        out[f"{surf.scenario.short_label} ({unit})"] = fmt
        out[f"Δ {surf.scenario.short_label} ({unit})"] = fmt
    return out
