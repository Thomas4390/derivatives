"""
3D model-risk surface figure ΔV(S, τ) for the « Pricer » tab
============================================================

Pure Plotly builder (no Streamlit) for
``services.model_risk_surface.ModelRiskSurface``. Follows the shared 3D surface
chrome of ``charts/viz/surface.py``:

- Left (60 %): ``go.Surface`` of ``(Spot % S0, remaining maturity τ) -> ΔV``
  reading directly from ``z`` (never ``customdata``) with floor contours and a
  reference dot marking today's inception point ``(S0, T)``.
- Right (40 %): synchronised 2D ``go.Contour`` twin (``hoverongaps=False``)
  sharing the exact colour scale and range, with non-overlapping product
  threshold lines (KI, coupon, autocall or fixing/cap) and the ``t = 0`` dot
  linking back to the Pricer tab's headline KPI strip.
- Pair mode uses the symmetric diverging scale centred on 0 (blue: ``B < A``,
  red: ``B > A``) with a 0,25 % floor so near-identical models stay visibly
  flat and pale. Dispersion mode (``max − min``) uses ``SEQUENTIAL_PLUM``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_app.replication.charts import viz
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.services.model_risk_surface import ModelRiskSurface
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "model_risk_surface_example",
    "model_risk_surface_figure",
    "model_risk_surface_formats",
    "model_risk_surface_reading",
    "model_risk_surface_table",
]

_SPOT_TITLE = "Spot (% de S₀)"
_TAU_TITLE = "Temps restant τ (ans)"
_HEIGHT = 600
# Minimum axis/colour half-span (% of notional) so near-identical models stay
# visibly flat and neutral rather than amplifying tiny MC noise.
_MIN_SPAN_PCT = 0.25


def _inception_indices(surf: ModelRiskSurface) -> tuple[int, int]:
    """Indices ``(it, ispot)`` of today's inception point ``(τ = T, S = 100 %)``."""
    it = int(surf.taus.size - 1)
    ispot = int(np.argmin(np.abs(surf.spots_pct - 100.0)))
    return it, ispot


def _peak_indices(surf: ModelRiskSurface) -> tuple[int, int]:
    """Indices ``(it, ispot)`` of the largest ``|ΔV|`` cell on the grid."""
    z = np.asarray(surf.diff, dtype=np.float64)
    finite = np.isfinite(z)
    if not np.any(finite):
        return (0, 0)
    masked = np.where(finite, np.abs(z), -1.0)
    ti, si = np.unravel_index(int(np.argmax(masked)), z.shape)
    return int(ti), int(si)


def _reference_levels(
    ts: TermSheet, surf: ModelRiskSurface
) -> list[tuple[float, str, str]]:
    """Non-overlapping vertical threshold lines ``(spot_pct, label, anchor)``."""
    lo, hi = float(surf.spots_pct[0]), float(surf.spots_pct[-1])
    out: list[tuple[float, str, str]] = []
    if ts.kind == "capital_protected":
        if lo <= 100.0 <= hi:
            out.append((100.0, f"Fixing 100{NNBSP}%", "right"))
        if ts.cap is not None:
            cap_pct = 100.0 * float(ts.cap)
            if lo <= cap_pct <= hi:
                out.append((cap_pct, f"Plafond {fr_num(cap_pct, 0)}{NNBSP}%", "right"))
        return out
    ki_pct = 100.0 * float(ts.ki_barrier)
    if ts.kind == "phoenix":
        cb_pct = 100.0 * float(ts.coupon_barrier)
        ac_pct = 100.0 * float(ts.autocall_trigger)
        same_ki_cb = abs(cb_pct - ki_pct) < 4.0
        show_cb = not same_ki_cb and abs(cb_pct - ac_pct) >= 4.0 and lo <= cb_pct <= hi
        ki_anchor = "right" if show_cb and abs(cb_pct - ki_pct) <= 18.0 else "left"
        if lo <= ki_pct <= hi:
            ki_lbl = (
                f"KI & cpn {fr_num(ki_pct, 0)}{NNBSP}%"
                if same_ki_cb
                else f"KI {fr_num(ki_pct, 0)}{NNBSP}%"
            )
            out.append((ki_pct, ki_lbl, ki_anchor))
        if show_cb:
            out.append((cb_pct, f"Cpn {fr_num(cb_pct, 0)}{NNBSP}%", "left"))
        if lo <= ac_pct <= hi:
            ac_anchor = "left" if (hi - ac_pct) >= 12.0 else "right"
            out.append((ac_pct, f"Rappel {fr_num(ac_pct, 0)}{NNBSP}%", ac_anchor))
        return out
    if lo <= ki_pct <= hi:
        out.append((ki_pct, f"KI {fr_num(ki_pct, 0)}{NNBSP}%", "left"))
    return out


def _titles(surf: ModelRiskSurface) -> tuple[str, str]:
    """Title (<= 44 chars) and subtitle (<= 55 chars) complying with viz budgets."""
    ti, si = _peak_indices(surf)
    peak = float(surf.diff[ti, si]) if surf.diff.size else 0.0
    if surf.mode == "pair":
        title = f"Écart {surf.model_b} − {surf.model_a}"
        if viz.visible_length(title) > viz.TITLE_MAX_CHARS:
            title = "Écart entre modèles"
        subtitle = f"ΔV(S, τ) en{NNBSP}% nominal · pic {fr_signed(peak, 2)}{NNBSP}%"
        return title, subtitle
    title = f"Dispersion ({len(surf.models)} modèles)"
    subtitle = f"max − min sur V(S, τ) · pic {fr_num(peak, 2)}{NNBSP}%"
    return title, subtitle


def model_risk_surface_figure(surf: ModelRiskSurface, ts: TermSheet) -> go.Figure:
    """Build the 3D surface + 2D contour figure for ``ΔV(S, τ)`` or dispersion."""
    x = np.asarray(surf.spots_pct, dtype=np.float64)
    y = np.asarray(surf.taus, dtype=np.float64)
    z = np.asarray(surf.diff, dtype=np.float64)
    finite = z[np.isfinite(z)]

    if surf.mode == "pair":
        raw_max = float(np.max(np.abs(finite))) if finite.size else 0.0
        bound = max(raw_max, _MIN_SPAN_PCT)
        z_range = [-1.05 * bound, 1.05 * bound]
        cb_title = f"ΔV ({surf.model_b}<br>− {surf.model_a})<br>% nominal"
        z_short = "ΔV (%)"
        colors = viz.surface_coloraxis(cb_title, signed=True, bound=bound)
        hover = (
            f"S = %{{x:.1f}}{NNBSP}%, τ = %{{y:.2f}} ans, "
            f"<b>ΔV = %{{z:+.2f}}{NNBSP}%</b><extra></extra>"
        )
    else:
        raw_max = float(np.max(finite)) if finite.size else 0.0
        hi = max(raw_max, _MIN_SPAN_PCT)
        z_range = [0.0, 1.05 * hi]
        cb_title = "Dispersion<br>max − min<br>(% nominal)"
        z_short = "Écart (%)"
        colors = viz.surface_coloraxis(cb_title, signed=False, ramp=viz.SEQUENTIAL_PLUM)
        colors.update(cmin=0.0, cmax=hi)
        hover = (
            f"S = %{{x:.1f}}{NNBSP}%, τ = %{{y:.2f}} ans, "
            f"<b>Dispersion = %{{z:.2f}}{NNBSP}%</b><extra></extra>"
        )

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        column_widths=list(viz.SURFACE_COLUMN_WIDTHS),
        horizontal_spacing=viz.SURFACE_HORIZONTAL_SPACING,
    )
    fig.add_trace(
        go.Surface(x=x, y=y, z=z, **viz.surface_style(hover), **colors),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Contour(
            x=x,
            y=y,
            z=z,
            hoverongaps=False,
            **viz.contour_twin_style(hover, signed=(surf.mode == "pair")),
            **viz.contour_colors(colors),
        ),
        row=1,
        col=2,
    )

    # Mark today's inception coordinate (S0 = 100 %, τ = T) on both panels.
    it0, is0 = _inception_indices(surf)
    s0_x = float(x[is0])
    t0_y = float(y[it0])
    z0_val = float(z[it0, is0])
    if np.isfinite(z0_val):
        z0_fmt = (
            f"{fr_signed(z0_val, 2)}{NNBSP}%"
            if surf.mode == "pair"
            else f"{fr_num(z0_val, 2)}{NNBSP}%"
        )
        z0_lbl = "Écart" if surf.mode == "pair" else "Dispersion"
        t0_hover = (
            f"<b>Aujourd’hui (S₀, T)</b><br>"
            f"S = {fr_trim(s0_x, 1)}{NNBSP}%, τ = {fr_years(round(t0_y, 2))}<br>"
            f"{z0_lbl} = <b>{z0_fmt}</b><extra></extra>"
        )
        z0_lift = z0_val + 0.02 * (z_range[1] - z_range[0])
        fig.add_trace(
            go.Scatter3d(
                x=[s0_x],
                y=[t0_y],
                z=[z0_lift],
                mode="markers",
                marker={
                    "size": 5,
                    "color": viz.INK,
                    "line": {"color": viz.WHITE, "width": 1.5},
                },
                name="t = 0",
                hovertemplate=t0_hover,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[s0_x],
                y=[t0_y],
                mode="markers",
                marker={
                    "size": 8,
                    "color": viz.INK,
                    "line": {"color": viz.WHITE, "width": 1.5},
                },
                cliponaxis=False,
                name="t = 0",
                hovertemplate=t0_hover,
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.add_annotation(
            x=s0_x,
            y=t0_y,
            xref="x",
            yref="y",
            text="<b>t = 0</b>",
            showarrow=False,
            xanchor="right",
            yanchor="top",
            xshift=-6,
            yshift=-7,
            font={"color": viz.INK, "size": 10},
            bgcolor="rgba(255,255,255,0.88)",
            borderpad=2,
        )

    for lvl, txt, anchor in _reference_levels(ts, surf):
        fig.add_shape(
            type="line",
            x0=lvl,
            x1=lvl,
            y0=0.0,
            y1=1.0,
            xref="x",
            yref="y domain",
            line={"color": viz.INK, "width": 1.4, "dash": "dash"},
        )
        fig.add_annotation(
            x=lvl,
            y=1.0,
            xref="x",
            yref="y domain",
            text=txt,
            showarrow=False,
            xanchor=anchor,
            yanchor="bottom",
            xshift=4 if anchor == "left" else -6,
            yshift=6,
            font={"color": viz.INK, "size": 10},
            bgcolor=viz.SURFACE,
        )

    title, subtitle = _titles(surf)
    layout = viz.surface_layout(
        title,
        subtitle,
        (_SPOT_TITLE, _TAU_TITLE, z_short),
        scene_titles=("Spot (% S₀)", "τ (ans)", z_short),
        height=_HEIGHT,
    )
    x_range = [float(x[0]), float(x[-1])]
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
        "range": z_range,
        "autorange": False,
    }
    fig.update_layout(layout)
    return fig


def model_risk_surface_example(surf: ModelRiskSurface) -> str:
    """Contrast the peak model-risk point on ``(S, τ)`` against today's ``(S₀, T)``."""
    ti, si = _peak_indices(surf)
    it0, is0 = _inception_indices(surf)
    peak = float(surf.diff[ti, si])
    at0 = float(surf.diff[it0, is0])
    spot_str = fr_trim(float(surf.spots_pct[si]), 1)
    tau_str = fr_years(round(float(surf.taus[ti]), 2))
    t0_str = fr_years(round(float(surf.taus[it0]), 2))
    if surf.mode == "pair":
        return (
            f"À S = {spot_str}{NNBSP}% et τ = {tau_str}, l’écart "
            f"{surf.model_b} − {surf.model_a} culmine à "
            f"{fr_signed(peak, 2)}{NNBSP}% du nominal "
            f"(contre {fr_signed(at0, 2)}{NNBSP}% à S₀ et τ = {t0_str})."
        )
    return (
        f"À S = {spot_str}{NNBSP}% et τ = {tau_str}, la dispersion entre les "
        f"{len(surf.models)} modèles atteint {fr_num(peak, 2)}{NNBSP}% du nominal "
        f"(contre {fr_num(at0, 2)}{NNBSP}% à S₀ et τ = {t0_str})."
    )


def model_risk_surface_reading(surf: ModelRiskSurface, ts: TermSheet) -> str:
    """Two-sentence pedagogical reading tying the model pair and payoff to the relief."""
    ti, si = _peak_indices(surf)
    peak_abs = abs(float(surf.diff[ti, si])) if surf.diff.size else 0.0
    if peak_abs < 0.10:
        if surf.mode == "pair":
            return (
                f"{surf.model_b} et {surf.model_a} restent presque confondus sur "
                "toute la grille (écart maximal sous 0,10\u202f% du nominal). "
                "Sur ce marché calibré, le changement de modèle ne déplace "
                "pratiquement pas la valorisation."
            )
        return (
            "Les modèles comparés restent très proches sur toute la grille "
            "(dispersion maximale sous 0,10\u202f% du nominal). "
            "Le risque de modèle demeure marginal sur cette structure."
        )
    if surf.mode == "dispersion":
        lead = (
            "Les zones sombres localisent les régimes (spot, maturité restante) "
            "où les modèles calibrés sur les mêmes vanilles divergent le plus."
        )
    else:
        pair = {surf.model_a, surf.model_b}
        if "GBM" in pair and "Merton" in pair:
            lead = (
                f"La comparaison {surf.model_b} − {surf.model_a} oppose la "
                "volatilité plate de GBM à la diffusion plus calme de Merton "
                "complétée par des sauts baissiers rares, très sensibles aux "
                "courtes maturités."
            )
        elif "GBM" in pair:
            lead = (
                f"La comparaison {surf.model_b} − {surf.model_a} isole "
                "l’impact du skew négatif et de la volatilité variable face à "
                "la volatilité plate de GBM."
            )
        elif pair & {"Bates", "Merton"}:
            lead = (
                f"L’écart {surf.model_b} − {surf.model_a} mesure le poids des "
                "sauts de prix et du smile à courte maturité dans la valorisation."
            )
        else:
            lead = (
                f"L’écart {surf.model_b} − {surf.model_a} oppose deux "
                "dynamiques calibrées sur la même surface mais dont la "
                "variance initiale et la persistance de volatilité diffèrent, "
                "surtout à court horizon."
            )
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            tail = (
                "Sur un capital protégé plafonné, le skew inverse le signe "
                "entre le fixing S₀ (call acheté, vallée) et le plafond "
                "(call vendu, crête), avant de s’aplatir aux extrêmes."
            )
        else:
            tail = (
                "Sans barrière ni plafond, le skew négatif valorise davantage "
                "le call à S₀ dès que le spot dépasse le fixing (strike dans "
                "la monnaie), et la divergence ne s’éteint que très bas sous "
                "S₀ ou près de l’échéance."
            )
    elif ts.kind == "reverse_convertible":
        if ts.barrier_monitoring == "maturity":
            tail = (
                "En barrière européenne (évaluée uniquement à l’échéance), "
                "l’écart reste marqué de part et d’autre de la barrière KI, "
                "puis s’efface aux extrêmes où le remboursement devient "
                "certain ou linéaire."
            )
        else:
            tail = (
                "L’écart forme un relief autour de la barrière KI (crête "
                "juste au bord, vallée plus haut). Sous celle-ci en suivi "
                "continu, la barrière s’efface au profit d’un put ATM vendu "
                f"à 100{NNBSP}%, dont le risque de modèle ne s’éteint vraiment "
                "que très bas ou près de l’échéance."
            )
    else:
        if ts.barrier_monitoring == "maturity":
            tail = (
                "En barrière européenne à l’échéance, les crêtes longent les "
                "barrières KI et coupon sans s’éteindre immédiatement sous la "
                "KI en cours de vie, puis la surface s’aplatit au-dessus du "
                "rappel anticipé."
            )
        else:
            tail = (
                "Les crêtes longent les barrières KI et coupon (où un rebond "
                "ou un régime calme change l’issue). Sous la KI, la note "
                "conserve un put ATM vendu, les coupons et le rappel, et le "
                "relief ne s’aplatit vraiment qu’au-dessus du rappel anticipé "
                "ou près de l’échéance."
            )
    return f"{lead} {tail}"


def model_risk_surface_table(surf: ModelRiskSurface) -> pd.DataFrame:
    """Long table of the ``(τ, Spot)`` grid for the accessible table view."""
    tau_grid, spot_grid = np.meshgrid(surf.taus, surf.spots_pct, indexing="ij")
    if surf.mode == "pair":
        return pd.DataFrame(
            {
                _TAU_TITLE: tau_grid.ravel(),
                _SPOT_TITLE: spot_grid.ravel(),
                f"V {surf.model_b} (%)": surf.values_by_model[surf.model_b].ravel(),
                f"V {surf.model_a} (%)": surf.values_by_model[surf.model_a].ravel(),
                f"Écart {surf.model_b} − {surf.model_a} (%)": surf.diff.ravel(),
            }
        )
    stack = np.stack([surf.values_by_model[m] for m in surf.models], axis=0)
    return pd.DataFrame(
        {
            _TAU_TITLE: tau_grid.ravel(),
            _SPOT_TITLE: spot_grid.ravel(),
            "Min modèles (%)": np.min(stack, axis=0).ravel(),
            "Max modèles (%)": np.max(stack, axis=0).ravel(),
            "Dispersion (%)": surf.diff.ravel(),
        }
    )


def model_risk_surface_formats(surf: ModelRiskSurface) -> dict[str, str]:
    """Column formats matching ``model_risk_surface_table(surf)``."""
    base: dict[str, str] = {
        _TAU_TITLE: "fixed:2",
        _SPOT_TITLE: "trimmed:1",
    }
    if surf.mode == "pair":
        base[f"V {surf.model_b} (%)"] = "fixed:2"
        base[f"V {surf.model_a} (%)"] = "fixed:2"
        base[f"Écart {surf.model_b} − {surf.model_a} (%)"] = "fixed:2"
    else:
        base["Min modèles (%)"] = "fixed:2"
        base["Max modèles (%)"] = "fixed:2"
        base["Dispersion (%)"] = "fixed:2"
    return base
