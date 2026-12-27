"""
Animated 3D scenario Greeks figure & targeted guides for the « Mesurer » tab
=============================================================================

Pure figure and pedagogical-guide builders (no Streamlit) for
``services.greeks_3d.Greeks3DSurface``. Follows the shared 3D surface chrome of
``charts/viz/surface.py`` and the playback controls of ``charts/journeys.py``:

- Left (60 %): ``go.Surface`` of ``(Spot % S0, Δσ vol pts) -> Greek`` animated
  over elapsed time ``t`` with floor contours and a camera locked via
  ``uirevision`` during playback.
- Right (40 %): synchronised 2D ``go.Contour`` twin sharing the exact colour
  scale and range, with collision-free barrier / autocall / cap reference lines,
  a horizontal baseline at ``Δσ = 0`` (current market volatility), and a clear
  shaded region whenever ``S <= KI`` is excluded by a continuous intact barrier.
- Hover tooltips use native ``%{z}`` formatting (matching ``buckets3d.py`` and
  ``surfaces.py``) so WebGL ``gl3d`` surface traces never display ``"-"`` on
  boundary rows/columns, and all-NaN columns (``S <= KI``) are stripped from
  trace data while locking the axis range so ``"NaN"`` never appears on hover.
- Signed Greeks (Delta, Gamma, Vega) use the symmetric diverging scale centred
  on 0 (blue negative, red positive) so sign flips stand out immediately.
  Note value uses the unsigned plum ramp (Ruling R37 on Mesurer).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import html
from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.utils.constants.replication import GREEKS_3D_GAMMA_CLIP_PCTL
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import PLAYER_BOTTOM_MARGIN, player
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
    "GREEKS_3D_CAMERA",
    "GREEKS_3D_FORMATS",
    "GREEK_3D_KEYS",
    "GREEK_3D_LABELS",
    "GreekGuide",
    "add_excluded_zone",
    "add_market_vol_line",
    "add_reference_lines",
    "greek_3d_guide",
    "greek_3d_guide_html",
    "greeks_3d_example",
    "greeks_3d_figure",
    "greeks_3d_reading",
    "greeks_3d_table",
    "hover_template",
    "initial_frame_index",
    "signed_tensor",
    "valid_spot_mask",
    "z_bounds_many",
]

GREEK_3D_KEYS: tuple[str, ...] = ("delta", "gamma", "vega", "value")
GREEK_3D_LABELS: dict[str, str] = {
    "delta": "Delta",
    "gamma": "Gamma",
    "vega": "Vega",
    "value": "Valeur",
}

_HEIGHT = 650
_FRAME_MS = 420
_SPOT_TITLE = "Spot (% de S₀)"
_DVOL_TITLE = "Choc de vol Δσ (pts)"
# Shifted slightly right & pulled back vs SURFACE_CAMERA so the left z-axis
# title never clips on the scene viewport edge (single or 2-column compare).
GREEKS_3D_CAMERA: dict[str, dict[str, float]] = {
    "eye": {"x": -1.32, "y": -2.18, "z": 1.18},
    "center": {"x": 0.06, "y": 0.0, "z": -0.14},
    "up": {"x": 0.0, "y": 0.0, "z": 1.0},
}

# (label, short_z, colorbar_title, decimals, hover_unit, signed)
GREEK_META: dict[str, tuple[str, str, str, int, str, bool]] = {
    "delta": (
        "Delta",
        "Delta (%/pt)",
        "Delta<br>% nominal<br>/ pt spot",
        3,
        "%/pt",
        True,
    ),
    "gamma": (
        "Gamma",
        "Gamma (%/pt²)",
        "Gamma<br>% nominal<br>/ pt²",
        4,
        "%/pt²",
        True,
    ),
    "vega": (
        "Vega",
        "Vega (%/pt)",
        "Vega<br>% nominal<br>/ pt vol",
        3,
        "%/pt",
        True,
    ),
    "value": (
        "Valeur",
        "V (%)",
        "Valeur<br>(% nominal)",
        1,
        "%",
        False,
    ),
}

GREEKS_3D_FORMATS: dict[str, str] = {
    "Instant t (ans)": "fixed:2",
    "Temps restant τ (ans)": "fixed:2",
    "Spot (% de S₀)": "trimmed:1",
    "Valeur (%)": "fixed:2",
    "Delta (% / pt)": "fixed:3",
    "Gamma (% / pt²)": "fixed:4",
    "Vega (% / pt)": "fixed:3",
}


@dataclasses.dataclass(frozen=True)
class GreekGuide:
    """Structured targeted explanation for one Greek in the animated 3D relief."""

    greek: str
    title: str
    formula: str
    unit: str
    definition: str
    spot_cue: str
    vol_cue: str
    time_cue: str
    scenario_cue: str
    viewpoint_cue: str


def signed_tensor(
    surf: Greeks3DSurface, greek: str, sign: float
) -> np.ndarray:
    """Return the ``(n_time, n_vol, n_spot)`` array in the active viewpoint sign."""
    if greek == "value":
        return np.asarray(surf.values, dtype=np.float64)
    if greek == "delta":
        return sign * np.asarray(surf.delta, dtype=np.float64)
    if greek == "gamma":
        return sign * np.asarray(surf.gamma, dtype=np.float64)
    if greek == "vega":
        return sign * np.asarray(surf.vega, dtype=np.float64)
    raise ValueError(f"Unknown 3D Greek {greek!r}, expected one of {GREEK_3D_KEYS}")


def valid_spot_mask(z_all: np.ndarray) -> np.ndarray:
    """Boolean mask of spot columns containing at least one finite cell."""
    return np.asarray(np.any(np.isfinite(z_all), axis=(0, 1)), dtype=bool)


def hover_template(label: str, unit: str, decimals: int, *, signed: bool = False) -> str:
    """Native Plotly ``%{z}`` hover template (100 % reliable on WebGL ``gl3d``)."""
    z_fmt = f"+.{decimals}f" if signed else f".{decimals}f"
    return (
        f"S = %{{x:.1f}}{NNBSP}%, Δσ = %{{y:.0f}} pts, "
        f"<b>{label} = %{{z:{z_fmt}}}{NNBSP}{unit}</b><extra></extra>"
    )


def z_bounds_many(
    tensors: Sequence[np.ndarray], greek: str, signed: bool
) -> tuple[float, float, float]:
    """Locked ``(z_lo, z_hi, color_bound)`` across one or more ``(t, v, s)`` tensors.

    For signed Greeks, the colour scale stays symmetric around 0
    (``[-c_bound, +c_bound]``) capped at a high percentile so early frames keep
    vivid contrast, while the 3D z-axis spans the full unclipped data range
    (keeping 0 visible with headroom) so ``%{z}`` hover always shows exact values.
    """
    pieces = [t[np.isfinite(t)] for t in tensors if t.size]
    finite = np.concatenate(pieces) if pieces else np.array([], dtype=np.float64)
    if finite.size == 0:
        return (-1.0, 1.0, 1.0) if signed else (0.0, 100.0, 100.0)
    if not signed:
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        span = max(hi - lo, 1.0)
        return (max(0.0, lo - 0.05 * span), hi + 0.05 * span, hi)
    abs_vals = np.abs(finite)
    raw_max = float(np.max(abs_vals))
    if raw_max <= 1e-12:
        return (-1.0, 1.0, 1.0)
    if greek == "gamma":
        pctl = float(np.percentile(abs_vals, GREEKS_3D_GAMMA_CLIP_PCTL))
        c_bound = pctl if pctl > 1e-12 else raw_max
        # Keep the locked z-axis legible at t = 0 even when maturity pin spikes
        # tower 15x higher than early frames (exact values remain on %{z} hover).
        cap_z = 2.2 * c_bound
        raw_lo = max(float(np.min(finite)), -cap_z)
        raw_hi = min(float(np.max(finite)), cap_z)
        ref_scale = max(abs(raw_lo), abs(raw_hi), c_bound)
        z_lo = min(1.05 * raw_lo, -0.14 * ref_scale)
        z_hi = max(1.05 * raw_hi, 0.14 * ref_scale)
        return (z_lo, z_hi, c_bound)
    pctl = float(np.percentile(abs_vals, 99.5))
    c_bound = pctl if pctl > 1e-12 else raw_max
    raw_lo = float(np.min(finite))
    raw_hi = float(np.max(finite))
    z_lo = min(1.05 * raw_lo, -0.14 * raw_max)
    z_hi = max(1.05 * raw_hi, 0.14 * raw_max)
    return (z_lo, z_hi, c_bound)


def initial_frame_index(surfaces: Sequence[Greeks3DSurface]) -> int:
    """Opening frame index: peak memory frame if any scenario uses memory, else 0."""
    for surf in surfaces:
        if surf.scenario.missed_cap > 0 and np.any(surf.missed_per_time > 0):
            return int(np.argmax(surf.missed_per_time))
    return 0


def _reference_levels(
    ts: TermSheet,
    spots_pct: np.ndarray,
    *,
    uncapped_override: bool = False,
) -> list[tuple[float, str]]:
    """Sorted ``(spot_pct, label)`` vertical reference markers inside ``spots_pct``."""
    lo, hi = float(spots_pct[0]), float(spots_pct[-1])
    out: list[tuple[float, str]] = []
    if ts.kind == "capital_protected":
        if lo <= 100.0 <= hi:
            out.append((100.0, f"Fixing 100{NNBSP}%"))
        if ts.cap is not None and not uncapped_override:
            cap_pct = 100.0 * float(ts.cap)
            if lo <= cap_pct <= hi:
                out.append((cap_pct, f"Plafond {fr_num(cap_pct, 0)}{NNBSP}%"))
        return sorted(out, key=lambda item: item[0])
    ki_pct = 100.0 * float(ts.ki_barrier)
    if ts.kind == "phoenix":
        cb_pct = 100.0 * float(ts.coupon_barrier)
        ac_pct = 100.0 * float(ts.autocall_trigger)
        same_ki_cb = abs(cb_pct - ki_pct) < 4.0
        if lo <= ki_pct <= hi:
            ki_lbl = (
                f"KI & cpn {fr_num(ki_pct, 0)}{NNBSP}%"
                if same_ki_cb
                else f"KI {fr_num(ki_pct, 0)}{NNBSP}%"
            )
            out.append((ki_pct, ki_lbl))
        if (
            not same_ki_cb
            and abs(cb_pct - ac_pct) >= 4.0
            and lo <= cb_pct <= hi
        ):
            out.append((cb_pct, f"Cpn {fr_num(cb_pct, 0)}{NNBSP}%"))
        if lo <= ac_pct <= hi:
            out.append((ac_pct, f"Rappel {fr_num(ac_pct, 0)}{NNBSP}%"))
    elif lo <= ki_pct <= hi:
        out.append((ki_pct, f"KI {fr_num(ki_pct, 0)}{NNBSP}%"))
    return sorted(out, key=lambda item: item[0])


def add_market_vol_line(
    fig: go.Figure,
    dvol_pts: np.ndarray,
    *,
    xref: str = "x domain",
    yref: str = "y",
    show_label: bool = True,
) -> None:
    """Draw the horizontal ``Δσ = 0`` baseline on one 2D subplot."""
    if not (float(dvol_pts[0]) <= 0.0 <= float(dvol_pts[-1])):
        return
    fig.add_shape(
        type="line",
        x0=0.0,
        x1=1.0,
        y0=0.0,
        y1=0.0,
        xref=xref,
        yref=yref,
        line={"color": viz.INK_SECONDARY, "width": 1.2, "dash": "dot"},
    )
    if show_label:
        fig.add_annotation(
            x=0.99,
            y=0.0,
            xref=xref,
            yref=yref,
            text="Vol marché",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            yshift=3,
            font={"color": viz.INK_SECONDARY, "size": 10},
            bgcolor=viz.SURFACE,
        )


def add_excluded_zone(
    fig: go.Figure,
    *,
    x_lo: float,
    x_hi: float,
    label: str = "S ≤ KI<br>Exclu",
    xref: str = "x",
    yref: str = "y domain",
    show_label: bool = True,
) -> None:
    """Shade an impossible spot band (``S <= KI`` on intact continuous barrier)."""
    if x_hi <= x_lo:
        return
    fig.add_shape(
        type="rect",
        x0=x_lo,
        x1=x_hi,
        y0=0.0,
        y1=1.0,
        xref=xref,
        yref=yref,
        fillcolor=viz.fill_color(viz.INK_MUTED, 0.14),
        line={"width": 0},
        layer="below",
    )
    if show_label:
        fig.add_annotation(
            x=0.5 * (x_lo + x_hi),
            y=0.5,
            xref=xref,
            yref=yref,
            text=label,
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            font={"color": viz.INK_MUTED, "size": 9},
        )


def add_reference_lines(
    fig: go.Figure,
    ts: TermSheet,
    spots_pct: np.ndarray,
    *,
    uncapped_override: bool = False,
    xref: str = "x",
    yref: str = "y domain",
    compact: bool = False,
    show_labels: bool = True,
) -> None:
    """Draw vertical product barriers with collision-free top labels."""
    levels = _reference_levels(ts, spots_pct, uncapped_override=uncapped_override)
    lo, hi = float(spots_pct[0]), float(spots_pct[-1])
    span = max(hi - lo, 1.0)
    char_w = 0.024 if compact else 0.017
    row_right: list[float] = [-1.0, -1.0]

    for idx, (lvl, txt) in enumerate(levels):
        fig.add_shape(
            type="line",
            x0=lvl,
            x1=lvl,
            y0=0.0,
            y1=1.0,
            xref=xref,
            yref=yref,
            line={"color": viz.INK, "width": 1.3, "dash": "dash"},
        )
        if not show_labels:
            continue
        frac = (lvl - lo) / span
        width = len(txt) * char_w + 0.015
        # Anchor the leftmost marker to its left when there is space, and the
        # rightmost marker to its left if extending right would clip the frame.
        if frac >= width and (idx == 0 or frac + width > 1.02):
            anchor = "right"
        else:
            anchor = "left"
        left_edge = frac - width if anchor == "right" else frac
        right_edge = frac if anchor == "right" else frac + width

        tier = 0
        if left_edge < row_right[0] + 0.015:
            tier = 1
            if left_edge < row_right[1] + 0.015:
                tier = 0 if row_right[0] <= row_right[1] else 1
        row_right[tier] = max(row_right[tier], right_edge)

        fig.add_annotation(
            x=lvl,
            y=1.0,
            xref=xref,
            yref=yref,
            text=txt,
            showarrow=False,
            xanchor=anchor,
            yanchor="bottom",
            xshift=3 if anchor == "left" else -3,
            yshift=2 + 14 * tier,
            font={"color": viz.INK, "size": 9 if compact else 10},
            bgcolor=viz.SURFACE,
        )


def _frame_subtitle(
    surf: Greeks3DSurface, ti: int, sign_text: str, greek: str
) -> str:
    """Compact dynamic subtitle fitting the 55-char budget."""
    t_str = fr_years(round(float(surf.times[ti]), 2))
    tau_str = fr_years(round(float(surf.taus[ti]), 2))
    m_cnt = int(surf.missed_per_time[ti])
    parts = [f"t = {t_str}", f"τ = {tau_str}"]
    if m_cnt > 0:
        parts.append(f"{m_cnt} cpn mém.")
    if greek != "value":
        candidate = " · ".join([*parts, sign_text])
        if viz.visible_length(candidate) <= viz.SUBTITLE_MAX_CHARS:
            return candidate
        parts.append("desk" if "desk" in sign_text.lower() else "invest.")
    return " · ".join(parts)


def _chart_title(surf: Greeks3DSurface, greek: str) -> str:
    """Short title (<= 44 chars) naming the Greek and active scenario."""
    label = GREEK_META[greek][0]
    title = f"{label} 3D · {surf.scenario.short_label}"
    if viz.visible_length(title) > viz.TITLE_MAX_CHARS:
        return f"{label} 3D ({surf.model})"
    return title


def _step_label(surf: Greeks3DSurface, ti: int) -> str:
    return fr_years(round(float(surf.times[ti]), 2))


def greeks_3d_figure(
    surf: Greeks3DSurface,
    ts: TermSheet,
    greek: str = "delta",
    *,
    sign: float = 1.0,
    sign_text: str = "signe du desk",
) -> go.Figure:
    """Build the animated 3D surface + 2D contour figure for one Greek and scenario."""
    if surf.times.size == 0:
        raise ValueError("greeks_3d_figure needs at least one time frame.")
    label, z_short, cb_title, decimals, z_unit, signed = GREEK_META[greek]
    z_all = signed_tensor(surf, greek, sign)
    z_lo, z_hi, c_bound = z_bounds_many([z_all], greek, signed)

    x_full = surf.spots_pct
    y = surf.dvol_pts
    mask = valid_spot_mask(z_all)
    x_trace = x_full[mask] if np.any(mask) else x_full
    z_valid = z_all[:, :, mask] if np.any(mask) else z_all

    ht = hover_template(label, z_unit, decimals, signed=signed)
    if signed:
        colors = viz.surface_coloraxis(cb_title, signed=True, bound=c_bound)
    else:
        colors = viz.surface_coloraxis(cb_title, signed=False, ramp=viz.SEQUENTIAL_PLUM)
        colors.update(cmin=z_lo, cmax=z_hi)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=list(viz.SURFACE_COLUMN_WIDTHS),
        horizontal_spacing=viz.SURFACE_HORIZONTAL_SPACING,
    )

    init_idx = initial_frame_index([surf])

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
            **viz.contour_twin_style(ht, signed=signed),
            **viz.contour_colors(colors),
        ),
        row=1,
        col=2,
    )

    if surf.scenario.mask_below_ki and ts.kind != "capital_protected":
        add_excluded_zone(
            fig,
            x_lo=float(x_full[0]),
            x_hi=100.0 * float(ts.ki_barrier),
        )
    add_market_vol_line(fig, y)
    add_reference_lines(
        fig,
        ts,
        x_full,
        uncapped_override=surf.scenario.uncapped_override,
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
                    "subtitle": {"text": _frame_subtitle(surf, ti, sign_text, greek)}
                }
            },
        )
        for ti in range(surf.times.size)
    ]

    layout = viz.surface_layout(
        _chart_title(surf, greek),
        _frame_subtitle(surf, init_idx, sign_text, greek),
        (_SPOT_TITLE, _DVOL_TITLE, z_short),
        scene_titles=("Spot (% S₀)", "Δσ (pts)", z_short),
        height=_HEIGHT,
    )
    layout["margin"]["l"] = 36
    layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["margin"]["t"] = 96
    revision = f"greeks3d|{surf.scenario.key}|{greek}|{surf.model}"
    layout["uirevision"] = revision
    layout["scene"]["uirevision"] = revision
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
        surf.times,
        redraw=True,
        active=init_idx,
        step_labels=[_step_label(surf, ti) for ti in range(surf.times.size)],
        prefix=f"Instant t{NNBSP}: ",
        suffix="",
        frame_ms=_FRAME_MS,
    )
    return fig


def greeks_3d_table(
    surf: Greeks3DSurface, *, sign: float = 1.0
) -> pd.DataFrame:
    """Long table at current market vol (``Δσ = 0``) across every time frame."""
    iv0 = int(np.argmin(np.abs(surf.dvol_pts)))
    t_grid, s_grid = np.meshgrid(surf.times, surf.spots_pct, indexing="ij")
    tau_grid, _ = np.meshgrid(surf.taus, surf.spots_pct, indexing="ij")
    return pd.DataFrame(
        {
            "Instant t (ans)": t_grid.ravel(),
            "Temps restant τ (ans)": tau_grid.ravel(),
            "Spot (% de S₀)": s_grid.ravel(),
            "Valeur (%)": surf.values[:, iv0, :].ravel(),
            "Delta (% / pt)": (sign * surf.delta[:, iv0, :]).ravel(),
            "Gamma (% / pt²)": (sign * surf.gamma[:, iv0, :]).ravel(),
            "Vega (% / pt)": (sign * surf.vega[:, iv0, :]).ravel(),
        }
    )


def greeks_3d_example(
    surf: Greeks3DSurface,
    greek: str = "delta",
    *,
    sign: float = 1.0,
    actor: str = "le desk",
) -> str:
    """Read the most extreme finite cell across the animation in one French sentence."""
    z_all = signed_tensor(surf, greek, sign)
    finite = np.isfinite(z_all)
    if not np.any(finite):
        return "Surface vide sur ce scénario."
    masked = np.where(finite, np.abs(z_all), -1.0)
    ti, vi, si = np.unravel_index(int(np.argmax(masked)), z_all.shape)
    val = float(z_all[ti, vi, si])
    t_str = fr_years(round(float(surf.times[ti]), 2))
    spot_str = fr_trim(float(surf.spots_pct[si]), 1)
    dv = float(surf.dvol_pts[vi])
    if abs(dv) < 1e-9:
        dv_str = "0 pt"
    else:
        dv_str = f"{fr_signed(dv, 0)} {'pt' if abs(dv) == 1.0 else 'pts'}"
    label, _, _, _, unit, _ = GREEK_META[greek]
    if greek == "value":
        return (
            f"À t = {t_str}, S = {spot_str}{NNBSP}% et Δσ = {dv_str}, la valeur "
            f"culmine à {fr_num(val, 1)}{NNBSP}% du nominal."
        )
    return (
        f"À t = {t_str}, S = {spot_str}{NNBSP}% et Δσ = {dv_str}, le {label.lower()} "
        f"atteint son pic à {fr_sig(val, 2)}{NNBSP}{unit} pour {actor}."
    )


def _scenario_greek_insight(
    surf: Greeks3DSurface, ts: TermSheet, greek: str, *, sign: float = 1.0
) -> str:
    """Product- and scenario-specific reading tailored to the chosen Greek and sign."""
    sc = surf.scenario
    is_desk = sign < 0
    ki_txt = f"{fr_num(100.0 * ts.ki_barrier, 0)}{NNBSP}%"
    cb_txt = f"{fr_num(100.0 * ts.coupon_barrier, 0)}{NNBSP}%"
    ac_txt = f"{fr_num(100.0 * ts.autocall_trigger, 0)}{NNBSP}%"
    cap_txt = f"{fr_num(100.0 * ts.cap, 0)}{NNBSP}%" if ts.cap is not None else ""

    if ts.kind == "capital_protected":
        if sc.uncapped_override or ts.cap is None:
            delta_txt = (
                f"Sans plafond, le delta du desk descend de façon monotone de 0 vers "
                f"−{fr_num(ts.participation_rate, 2)} au-dessus du fixing 100{NNBSP}%."
                if is_desk
                else (
                    f"Sans plafond, le delta monte de façon monotone de 0 vers "
                    f"{fr_num(ts.participation_rate, 2)} au-dessus du fixing 100{NNBSP}%."
                )
            )
            by_greek = {
                "delta": delta_txt,
                "gamma": (
                    f"Call ATM{NNBSP}: le gamma garde un seul signe partout "
                    f"({'négatif pour le desk' if is_desk else 'positif pour l’investisseur'}) "
                    f"et culmine autour de 100{NNBSP}%."
                ),
                "vega": (
                    f"Sans call vendu en haut, le vega reste de même signe sur tout "
                    f"le spot, avec un extremum près du fixing 100{NNBSP}%."
                ),
                "value": (
                    f"Sous 100{NNBSP}%, la protection actualisée forme un plancher. "
                    f"Au-dessus, la valeur progresse sans borne avec la participation."
                ),
            }
        else:
            delta_txt = (
                f"Call spread 100{NNBSP}% / {cap_txt}{NNBSP}: le delta du desk se "
                f"creuse entre le fixing et le plafond, puis revient vers 0 au-dessus de {cap_txt}."
                if is_desk
                else (
                    f"Call spread 100{NNBSP}% / {cap_txt}{NNBSP}: le delta culmine entre "
                    f"le fixing et le plafond, puis retombe vers 0 au-dessus de {cap_txt}."
                )
            )
            gamma_txt = (
                f"Le call vendu au plafond inverse le signe du gamma du desk entre "
                f"100{NNBSP}% (gamma négatif, call vendu) et {cap_txt} (gamma positif, call racheté)."
                if is_desk
                else (
                    f"Le call vendu au plafond inverse le signe du gamma entre "
                    f"100{NNBSP}% (convexité acheteuse) et {cap_txt} (convexité vendeuse)."
                )
            )
            by_greek = {
                "delta": delta_txt,
                "gamma": gamma_txt,
                "vega": (
                    f"Le vega change de signe à mi-chemin entre 100{NNBSP}% et "
                    f"le plafond {cap_txt} sous l’effet du call vendu."
                ),
                "value": (
                    f"La valeur est encadrée par le plancher de protection sous "
                    f"100{NNBSP}% et le remboursement plafonné au-dessus de {cap_txt}."
                ),
            }
        return by_greek[greek]

    if ts.kind == "reverse_convertible":
        if sc.ki_hit0:
            by_greek = {
                "delta": (
                    f"Barrière KI déjà franchie{NNBSP}: la note équivaut à un put vanille "
                    f"à 100{NNBSP}% et le delta reste borné entre 0 et 1 en valeur absolue."
                ),
                "gamma": (
                    f"La discontinuité en {ki_txt} a disparu. Le gamma devient lisse, "
                    f"de signe constant, centré sur ATM (100{NNBSP}%)."
                ),
                "vega": (
                    f"Put vanille pur{NNBSP}: le vega ne change plus de signe et "
                    f"atteint son extremum autour du fixing 100{NNBSP}%."
                ),
                "value": (
                    f"Sans protection conditionnelle, la valeur suit le sous-jacent "
                    f"sous 100{NNBSP}% et converge vers le pair plus les coupons au-dessus."
                ),
            }
        elif ts.barrier_monitoring == "maturity":
            delta_move = "se creuse fortement" if is_desk else "se raidit fortement"
            by_greek = {
                "delta": (
                    f"Barrière KI européenne (échéance){NNBSP}: le delta {delta_move} "
                    f"autour de {ki_txt}, car seul le niveau final détermine l’exercice du put."
                ),
                "gamma": (
                    f"Un pic de gamma très aigu se forme sur la barrière {ki_txt} "
                    f"et s’intensifie à l’approche de l’échéance (risque de pin)."
                ),
                "vega": (
                    f"Le vega atteint un extremum marqué près de {ki_txt} car la hausse "
                    f"de volatilité modifie directement la probabilité de finir sous la barrière."
                ),
                "value": (
                    f"La discontinuité en {ki_txt} sépare le remboursement au pair au-dessus "
                    f"de la barrière de l’exposition pleine au sous-jacent à l’échéance."
                ),
            }
        else:
            delta_move = "se creuse fortement" if is_desk else "se raidit fortement"
            by_greek = {
                "delta": (
                    f"Put down-and-in intact{NNBSP}: le delta {delta_move} juste "
                    f"au-dessus de {ki_txt}, car un franchissement entraîne une perte immédiate."
                ),
                "gamma": (
                    f"Un pic de gamma très aigu se forme sur la barrière {ki_txt} "
                    f"et s’intensifie à l’approche de l’échéance (risque de pin)."
                ),
                "vega": (
                    f"Le vega atteint un extremum marqué près de {ki_txt} car la hausse "
                    f"de volatilité augmente directement la probabilité de franchir la barrière."
                ),
                "value": (
                    f"La discontinuité en {ki_txt} sépare le remboursement au pair au-dessus "
                    f"de la barrière de l’exposition pleine au sous-jacent en dessous."
                ),
            }
        return by_greek[greek]

    # Phoenix Autocallable
    non_call = ""
    if ts.first_call_time > 1e-6:
        non_call = (
            f" Avant {fr_years(ts.first_call_time)}, la période non rappelable "
            "maintient la sensibilité active au-dessus du seuil de rappel."
        )
    if sc.key == "ki_hit":
        by_greek = {
            "delta": (
                f"KI déjà touchée{NNBSP}: la discontinuité en {ki_txt} disparaît, le delta "
                f"s’étale comme un put à 100{NNBSP}% tout en restant sensible au "
                f"seuil de coupon ({cb_txt}) et au rappel ({ac_txt})."
            ),
            "gamma": (
                f"Sans discontinuité KI, le gamma reste modéré en bas et se concentre "
                f"autour du seuil de coupon ({cb_txt}) et du rappel ({ac_txt})."
            ),
            "vega": (
                f"Le vega reste dominé par le put vanille activé en bas et "
                f"s’inverse vers le seuil de rappel ({ac_txt})."
            ),
            "value": (
                f"Sous 100{NNBSP}%, la note porte déjà la perte en capital du put "
                f"vanille, amortie par les coupons payés au-dessus de {cb_txt}."
            ),
        }
    elif sc.key == "memory_loaded":
        by_greek = {
            "delta": (
                f"Avec des coupons accumulés en mémoire, le saut digital au seuil "
                f"de coupon ({cb_txt}) s’ajoute à la discontinuité KI ({ki_txt}) et "
                "amplifie nettement l’amplitude du delta."
            ),
            "gamma": (
                f"Les coupons en mémoire créent une seconde crête de gamma très "
                f"marquée sur {cb_txt}, en plus du risque de pin sur la barrière KI ({ki_txt})."
            ),
            "vega": (
                f"L’effet mémoire renforce le levier digital autour de {cb_txt} "
                "et accentue la bascule de signe du vega avec le régime de volatilité."
            ),
            "value": (
                f"Dès que le spot dépasse {cb_txt}, les coupons mémorisés sont "
                "rattrapés d’un bloc, ce qui rehausse brutalement la surface."
            ),
        }
    elif sc.key == "ki_hit_memory":
        by_greek = {
            "delta": (
                f"Capital déjà exposé (KI touchée) et coupons en mémoire{NNBSP}: "
                f"le delta combine l’exposition actions du put à 100{NNBSP}% et "
                f"le fort saut digital autour de {cb_txt}."
            ),
            "gamma": (
                f"La discontinuité KI est absente, mais les coupons en mémoire produisent "
                f"un pic de gamma marqué sur le seuil de coupon ({cb_txt})."
            ),
            "vega": (
                f"Le vega reflète la compétition entre le put vanille activé et "
                f"l’option digitale de rattrapage des coupons en {cb_txt}."
            ),
            "value": (
                f"La valeur réunit la perte en capital sous 100{NNBSP}% et le "
                f"rattrapage massif de coupons dès que le spot repasse au-dessus de {cb_txt}."
            ),
        }
    else:
        delta_dir = "se creuse" if is_desk else "grimpe"
        by_greek = {
            "delta": (
                f"Double non-linéarité{NNBSP}: le delta {delta_dir} près de la barrière KI "
                f"({ki_txt}) puis revient vers zéro au-dessus du rappel ({ac_txt})."
            ),
            "gamma": (
                f"Les crêtes de gamma se forment sur la barrière KI ({ki_txt}) "
                f"et changent de signe vers le seuil de rappel ({ac_txt}) à l’approche "
                "des dates d’observation."
            ),
            "vega": (
                f"Le vega bascule de signe entre le bas (put KI en {ki_txt}) et "
                f"le haut (rappel en {ac_txt}) autour du régime de «\u00a0peak vega\u00a0»."
            ),
            "value": (
                f"La surface combine la discontinuité KI en {ki_txt}, la marche de coupon "
                f"en {cb_txt} et le plafonnement par rappel anticipé en {ac_txt}."
            ),
        }
    return by_greek[greek] + non_call


def greek_3d_guide(
    surf: Greeks3DSurface,
    ts: TermSheet,
    greek: str = "delta",
    *,
    actor: str = "le desk",
    sign: float = -1.0,
) -> GreekGuide:
    """Build targeted pedagogical guidance for one Greek on the 3D animated relief."""
    is_desk = sign < 0
    if greek == "delta":
        vp = (
            "En signe du desk (position courte sur la note), un delta bleu (négatif) "
            "indique qu’une hausse du spot fait perdre de la valeur au desk, qu’il "
            "couvre en achetant le sous-jacent."
            if is_desk
            else (
                "En signe de l’investisseur (position longue), un delta rouge (positif) "
                f"mesure le gain en{NNBSP}% du nominal pour une hausse de 1{NNBSP}% du "
                "spot initial."
            )
        )
        return GreekGuide(
            greek="delta",
            title="Delta — Sensibilité directionnelle au spot",
            formula="Δ = ∂V / ∂S",
            unit="% nominal / pt de spot",
            definition=(
                f"Variation de la valeur de la note pour un mouvement de +1{NNBSP}% "
                "du spot initial. C’est le ratio d’actions à détenir pour neutraliser "
                "le risque directionnel."
            ),
            spot_cue=(
                "Situe les zones de forte exposition actions (discontinuité KI, seuils "
                "de coupon) et les zones plates où la note est rappelée ou plafonnée."
            ),
            vol_cue=(
                f"La pente selon Δσ révèle le vanna (∂Δ / ∂σ){NNBSP}: une volatilité "
                "plus haute étale et adoucit les transitions autour des barrières."
            ),
            time_cue=(
                f"L’animation dans le temps montre le charm (∂Δ / ∂t){NNBSP}: à "
                "l’approche des dates clés et de l’échéance, le delta se concentre "
                "en mur étroit."
            ),
            scenario_cue=_scenario_greek_insight(surf, ts, "delta", sign=sign),
            viewpoint_cue=vp,
        )
    if greek == "gamma":
        vp = (
            "En signe du desk, une zone bleue (gamma négatif) signale un coût "
            "de rebalancement lors de grands mouvements. Une zone rouge (gamma "
            "positif) protège le desk contre les sauts du spot."
            if is_desk
            else (
                "En signe de l’investisseur, un gamma rouge (positif) est une "
                "convexité favorable, tandis qu’un gamma bleu (négatif) traduit "
                "une concavité défavorable près d’une barrière ou d’un plafond."
            )
        )
        return GreekGuide(
            greek="gamma",
            title="Gamma — Convexité et risque de pin",
            formula="Γ = ∂²V / ∂S²",
            unit="% nominal / pt²",
            definition=(
                "Vitesse à laquelle le delta change lorsque le spot bouge. Un gamma "
                "élevé impose de réajuster fréquemment la couverture en actions."
            ),
            spot_cue=(
                "Repère les crêtes positives (rouge) et les fossés négatifs (bleu) "
                "autour des barrières, où le delta bascule brutalement."
            ),
            vol_cue=(
                f"La variation selon Δσ illustre le zomma (∂Γ / ∂σ){NNBSP}: une "
                "baisse de volatilité aiguise les pics de gamma, une hausse les aplatit."
            ),
            time_cue=(
                f"La lecture temporelle révèle le color (∂Γ / ∂t){NNBSP}: le gamma "
                "explose juste avant les observations et l’échéance (pin risk)."
            ),
            scenario_cue=_scenario_greek_insight(surf, ts, "gamma", sign=sign),
            viewpoint_cue=vp,
        )
    if greek == "vega":
        vp = (
            "En signe du desk, une zone rouge (vega positif, long vega) gagne "
            "si la volatilité implicite monte. Une zone bleue (court vega) perd "
            "en cas de choc de volatilité haussier."
            if is_desk
            else (
                "En signe de l’investisseur, un vega bleu (négatif) signifie que "
                "la note perd de la valeur quand la volatilité monte (options vendues), "
                "et inversement en zone rouge."
            )
        )
        return GreekGuide(
            greek="vega",
            title="Vega — Sensibilité au régime de volatilité",
            formula="ν = ∂V / ∂σ",
            unit="% nominal / pt de vol",
            definition=(
                "Impact sur la valeur de la note d’un choc parallèle de +1 point "
                "de volatilité implicite sur toute la surface."
            ),
            spot_cue=(
                "Met en évidence les inversions de signe du vega (ex. «\u00a0peak vega\u00a0» "
                "sur autocall) où une couverture statique change d’efficacité."
            ),
            vol_cue=(
                f"La pente selon Δσ montre le volga / vomma (∂ν / ∂σ){NNBSP}: le "
                "niveau de volatilité déplace le point d’inflexion et déforme l’exposition."
            ),
            time_cue=(
                f"L’animation révèle le veta (∂ν / ∂t){NNBSP}: la valeur temps "
                "s’érode avec le temps restant et le vega s’éteint près de l’échéance."
            ),
            scenario_cue=_scenario_greek_insight(surf, ts, "vega", sign=sign),
            viewpoint_cue=vp,
        )
    # value
    del actor
    return GreekGuide(
        greek="value",
        title="Valeur — Prix mark-to-market de la note",
        formula="V(S, Δσ, t)",
        unit="% du nominal",
        definition=(
            "Valeur actualisée de la note en pourcentage du nominal (toujours "
            "positive, indépendante du point de vue desk ou investisseur)."
        ),
        spot_cue=(
            "La pente locale selon le spot donne le delta, et la courbure donne "
            "directement le gamma (creux concave ou bosse convexe)."
        ),
        vol_cue=(
            f"La pente selon Δσ matérialise le vega{NNBSP}: une surface qui descend "
            "quand Δσ augmente traduit un produit vendeur de volatilité."
        ),
        time_cue=(
            "En avançant le temps (thêta, ∂V / ∂t), la surface se raidit et "
            "converge exactement vers le profil de remboursement à l’échéance."
        ),
        scenario_cue=_scenario_greek_insight(surf, ts, "value"),
        viewpoint_cue=(
            f"La palette prune mesure un niveau positif en{NNBSP}% du nominal, jamais "
            "un signe de P&L. Utilisez Delta, Gamma ou Vega pour lire le signe du book."
        ),
    )


def greek_3d_guide_html(
    guide: GreekGuide, *, extra_note: str | None = None
) -> str:
    """Render ``GreekGuide`` as a compact, scannable HTML card matching app styles."""
    extra_block = ""
    if extra_note:
        extra_block = (
            '<div class="rep-greek-guide-compare">'
            f"<strong>Comparaison{NNBSP}:</strong> {html.escape(extra_note)}"
            "</div>"
        )
    return (
        '<div class="rep-greek-guide">'
        '<div class="rep-greek-guide-head">'
        f'<span class="rep-greek-guide-title">{html.escape(guide.title)}</span>'
        '<span class="rep-greek-guide-badges">'
        f'<span class="rep-greek-badge">{html.escape(guide.formula)}</span>'
        f'<span class="rep-greek-unit">{html.escape(guide.unit)}</span>'
        "</span>"
        "</div>"
        f'<p class="rep-greek-guide-def">{html.escape(guide.definition)}</p>'
        '<div class="rep-greek-guide-grid">'
        '<div class="rep-greek-cue">'
        '<span class="rep-greek-cue-kicker">Axe Spot (S)</span>'
        f"<span>{html.escape(guide.spot_cue)}</span>"
        "</div>"
        '<div class="rep-greek-cue">'
        '<span class="rep-greek-cue-kicker">Axe Volatilité (Δσ)</span>'
        f"<span>{html.escape(guide.vol_cue)}</span>"
        "</div>"
        '<div class="rep-greek-cue">'
        '<span class="rep-greek-cue-kicker">Dynamique (temps t)</span>'
        f"<span>{html.escape(guide.time_cue)}</span>"
        "</div>"
        "</div>"
        '<div class="rep-greek-guide-foot">'
        f"<strong>Sur ce scénario{NNBSP}:</strong> "
        f"<span>{html.escape(guide.scenario_cue)}</span> "
        f"<span>{html.escape(guide.viewpoint_cue)}</span>"
        "</div>"
        f"{extra_block}"
        "</div>"
    )


def greeks_3d_reading(
    surf: Greeks3DSurface, ts: TermSheet, greek: str = "delta"
) -> str:
    """Concise pedagogical reading tying the active scenario to the 3D relief."""
    return f"{surf.scenario.description} {_scenario_greek_insight(surf, ts, greek)}"
