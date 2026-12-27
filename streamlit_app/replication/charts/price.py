"""
Charts and tables of the « Pricer » tab
=======================================

Pure builders (no Streamlit): Monte-Carlo convergence under the models compared,
model-risk attribution by brick (Options and Coupons) against a baseline model,
variance-reduction factor and time split of each technique, and the validation table
(closed forms and the « prix = somme des briques » identity) with its z-score
status badges. Each chart has its ``*_example``: one point of the drawn data,
read in clear under the chart. Chrome, colours and hover text come from
``charts/viz``.

Colour decisions (dataviz-spec Ruling R24)
------------------------------------------
- Convergence carries each model compared in its entity hue (GBM teal,
  Heston orange, the four others in ``viz.MODEL_HUES``), the variance factor
  the default pair. The techniques sit on the category axis, never on a hue.
- Attribution compares signed brick deltas against the baseline model:
  ``Δ Options`` takes the warm diverging pole, ``Δ Coupons`` the cool diverging
  pole, and the net ``Δ Prix ± IC 95 %`` marker sits in primary ink.
- With several models, the title and the example read the dearest against
  the cheapest: the first size at which their intervals stop overlapping.
- The time split stacks the engine (secondary ink) and the Python draw
  (muted ink): cost components, not series, so they take neutral inks.
- The convergence band is the model hue at 10 % (``viz.fill_color``), drawn
  between a lower and an upper trace (``fill="tonexty"``) that stay out of
  the unified hover.
- Status colours appear only in the validation table, always with an icon
  and a label (``viz.status_badge``).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from backend.utils.constants.replication import PRICING_Z_95
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import PLAYER_BOTTOM_MARGIN, player
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_pct, fr_signed
from streamlit_app.replication.services.pricing import PriceResult, paired_std_error
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "ATTRIBUTION_FORMATS",
    "METHOD_LABELS",
    "TOGGLE_LABELS",
    "Z_CRITICAL",
    "Z_WARNING",
    "attribution_example",
    "attribution_figure",
    "attribution_table",
    "best_single",
    "convergence_example",
    "convergence_figure",
    "convergence_table",
    "time_example",
    "time_figure",
    "time_table",
    "validation_frame",
    "variance_example",
    "variance_figure",
    "variance_table",
    "with_efficiency",
    "z_status",
]

TOGGLE_LABELS: dict[str, str] = {
    "antithetic": "Antithétiques",
    "sobol": "Sobol",
    "control_variate": "Variable de contrôle",
}
METHOD_LABELS: dict[frozenset[str], str] = {
    frozenset(): "Standard",
    frozenset({"antithetic"}): TOGGLE_LABELS["antithetic"],
    frozenset({"sobol"}): TOGGLE_LABELS["sobol"],
    frozenset({"control_variate"}): TOGGLE_LABELS["control_variate"],
    frozenset(TOGGLE_LABELS): "Les trois",
}
_REFERENCE = METHOD_LABELS[frozenset()]
Z_WARNING = 2.0
Z_CRITICAL = 3.0
_PRICE_AXIS = "Prix (% du nominal)"
_IDENTITY_TOL = 1e-9

# --- convergence --------------------------------------------------------------------


def _extremes(curves: dict[str, pd.DataFrame], i: int) -> tuple[str, str]:
    """Dearest and cheapest models at row ``i`` of the curves."""
    hi = max(curves, key=lambda m: curves[m].price.iloc[i])
    lo = min(curves, key=lambda m: curves[m].price.iloc[i])
    return hi, lo


def _apart_row(curves: dict[str, pd.DataFrame]) -> int | None:
    """First row at which the dearest and the cheapest models' intervals stop
    overlapping (with two models, the two of them), ``None`` if never."""
    if len(curves) < 2:
        return None
    for i in range(min(len(c) for c in curves.values())):
        hi, lo = _extremes(curves, i)
        if curves[hi].ci_low.iloc[i] > curves[lo].ci_high.iloc[i]:
            return i
    return None


def _convergence_title(curves: dict[str, pd.DataFrame]) -> str:
    last = max(int(df.n_paths.iloc[-1]) for df in curves.values())
    if len(curves) < 2:
        return f"IC à 95{NNBSP}% à {fr_num(last, 0)} trajectoires"
    i = _apart_row(curves)
    if i is None:
        return f"IC encore chevauchants à {fr_num(last, 0)} trajectoires"
    first = max(int(c.n_paths.iloc[i]) for c in curves.values())
    who = "Modèles" if len(curves) == 2 else "Extrêmes"
    return f"{who} distincts dès {fr_num(first, 0)} trajectoires"


def _scale_curves(
    curves: dict[str, pd.DataFrame], notional: float
) -> dict[str, pd.DataFrame]:
    scale = 100.0 / float(notional)
    if abs(scale - 1.0) <= 1e-12:
        return curves
    return {
        m: df.assign(
            price=df.price * scale,
            ci_low=df.ci_low * scale,
            ci_high=df.ci_high * scale,
            std_error=df.std_error * scale if "std_error" in df.columns else 0.0,
        )
        for m, df in curves.items()
    }


def convergence_figure(
    curves: dict[str, pd.DataFrame], *, notional: float = 100.0
) -> go.Figure:
    """Price ± 95 % interval against the number of paths, one band per model.

    ``curves`` maps a model name to a ``pricing.convergence_curve`` frame. The
    x-axis is logarithmic, so the 1/√N narrowing reads as a steady funnel.
    Playable step by step from the smallest N to the largest, opening on the
    final frame so the full funnel is immediately visible.
    """
    curves = _scale_curves(curves, notional)
    fig = go.Figure()
    models = list(curves.items())
    for model, df in models:
        x = df.n_paths.to_numpy(dtype=np.float64)
        band = {"mode": "lines", "line": {"width": 0}, "hoverinfo": "skip"}
        fig.add_trace(go.Scatter(x=x, y=df.ci_low, showlegend=False, **band))
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df.ci_high,
                fill="tonexty",
                fillcolor=viz.fill_color(model),
                showlegend=False,
                **band,
            )
        )
        half = df.ci_high - df.price
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df.price,
                customdata=np.column_stack([half]),
                mode="lines+markers",
                name=model,
                line=viz.line_style(viz.color_for(model)),
                marker=viz.marker_style(viz.color_for(model)),
                hovertemplate=f"<b>{model}{NNBSP}: %{{y:.2f}}{NNBSP}%</b>"
                f" ± %{{customdata[0]:.2f}}<extra></extra>",
            )
        )
    sizes = sorted({int(n) for df in curves.values() for n in df.n_paths})
    if len(sizes) >= 2:
        frames = []
        for idx, limit in enumerate(sizes):
            frame_data = []
            for _, df in models:
                sub = df[df.n_paths <= limit]
                x_s = sub.n_paths.to_numpy(dtype=np.float64)
                half_s = (sub.ci_high - sub.price).to_numpy(dtype=np.float64)
                frame_data.append(go.Scatter(x=x_s, y=sub.ci_low))
                frame_data.append(go.Scatter(x=x_s, y=sub.ci_high))
                frame_data.append(
                    go.Scatter(
                        x=x_s,
                        y=sub.price,
                        customdata=np.column_stack([half_s]),
                    )
                )
            frames.append(
                go.Frame(
                    name=str(idx),
                    data=frame_data,
                    traces=list(range(3 * len(models))),
                )
            )
        fig.frames = frames
        player(
            fig,
            np.arange(len(sizes), dtype=np.float64),
            redraw=False,
            step_labels=[fr_num(n, 0) for n in sizes],
            prefix=f"Trajectoires{NNBSP}: ",
            suffix="",
            frame_ms=650,
        )
    layout = viz.base_layout(
        _convergence_title(curves),
        f"Prix ± IC à 95{NNBSP}% selon le nombre de trajectoires",
        "Nombre de trajectoires (échelle log)",
        _PRICE_AXIS,
        height=560 if len(sizes) >= 2 else viz.CHART_HEIGHT,
        legend=len(curves) >= 2,
        hovermode="x unified",
        hover_title="<b>%{x:,.0f} trajectoires</b>",
    )
    if len(sizes) >= 2:
        layout["margin"]["b"] = PLAYER_BOTTOM_MARGIN
    layout["legend"]["traceorder"] = "normal"
    lo = min(float(df.ci_low.min()) for df in curves.values())
    hi = max(float(df.ci_high.max()) for df in curves.values())
    pad = 0.08 * max(hi - lo, 0.5)
    layout["yaxis"]["range"] = [lo - pad, hi + pad]
    layout["xaxis"].update(
        type="log",
        tickvals=sizes,
        ticktext=[fr_num(n, 0) for n in sizes],
        range=[math.log10(sizes[0]) - 0.15, math.log10(sizes[-1]) + 0.15],
    )
    fig.update_layout(**layout)
    return fig


def convergence_example(
    curves: dict[str, pd.DataFrame], *, notional: float = 100.0
) -> str:
    """One point of the convergence chart, read in clear.

    With several models, the dearest against the cheapest, at the first size
    at which their intervals stop overlapping (the title's criterion), else at
    the last size. With one model, its interval at the first and last sizes.
    """
    curves = _scale_curves(curves, notional)
    if len(curves) < 2:
        ref, df = next(iter(curves.items()))
        first, last = df.iloc[0], df.iloc[-1]
        return (
            f"À {fr_num(first.n_paths, 0)} trajectoires, le prix {ref} vaut "
            f"{fr_num(first.price)}{NNBSP}% ± {fr_num(first.ci_high - first.price)} pt. "
            f"À {fr_num(last.n_paths, 0)}, l’intervalle tombe à "
            f"± {fr_num(last.ci_high - last.price)} pt."
        )
    apart = _apart_row(curves)
    i = min(len(c) for c in curves.values()) - 1 if apart is None else apart
    hi, lo = _extremes(curves, i)
    h, low = curves[hi].iloc[i], curves[lo].iloc[i]
    gap = fr_num(h.price - low.price)
    head = (
        f"À {fr_num(max(h.n_paths, low.n_paths), 0)} trajectoires, le plus cher, "
        f"{hi}, vaut {fr_num(h.price)}{NNBSP}% ± {fr_num(h.ci_high - h.price)} pt, "
        f"le moins cher, {lo}, {fr_num(low.price)}{NNBSP}% ± "
        f"{fr_num(low.ci_high - low.price)} pt{NNBSP}: "
    )
    if apart is not None:
        return (
            head + "leurs intervalles ne se chevauchent plus, "
            f"l’écart de {gap} pt entre les modèles n’est plus du bruit."
        )
    return (
        head + "leurs intervalles se chevauchent encore, "
        f"l’écart de {gap} pt entre les modèles reste dans le bruit."
    )


def convergence_table(
    curves: dict[str, pd.DataFrame], *, notional: float = 100.0
) -> pd.DataFrame:
    """Plotted values of the convergence chart."""
    curves = _scale_curves(curves, notional)
    frames = [
        pd.DataFrame(
            {
                "Modèle": model,
                "Trajectoires": df.n_paths.astype(int),
                _PRICE_AXIS: df.price,
                "IC bas (% du nominal)": df.ci_low,
                "IC haut (% du nominal)": df.ci_high,
                "Erreur type (pt)": df.std_error,
            }
        )
        for model, df in curves.items()
    ]
    return pd.concat(frames, ignore_index=True)


# --- brick attribution ----------------------------------------------------------------


def _signed_2(value: float) -> str:
    return fr_signed(float(value), 2)


ATTRIBUTION_FORMATS: dict[str, str | Callable[[float], str]] = {
    "Écart total (% du nominal)": _signed_2,
    f"± IC 95{NNBSP}% (pts)": "fixed:2",
    "Δ Options (% du nominal)": _signed_2,
    "Δ Coupons (% du nominal)": _signed_2,
}


def _attribution_frame(
    results: Mapping[str, PriceResult], notional: float, baseline: str = "GBM"
) -> tuple[str, pd.DataFrame]:
    """Brick deltas and combined 95 % half-width vs ``baseline``, in % of notional."""
    if len(results) < 2:
        raise ValueError("Au moins deux modèles sont nécessaires pour l’attribution.")
    if notional <= 0.0:
        raise ValueError("Le nominal doit être strictement positif.")
    base_name = baseline if baseline in results else next(iter(results))
    base = results[base_name]
    scale = 100.0 / notional
    rows = [
        {
            "model": model,
            "d_options": (res.bricks["Options"] - base.bricks["Options"]) * scale,
            "d_coupons": (res.bricks["Coupons"] - base.bricks["Coupons"]) * scale,
            "d_total": (res.price - base.price) * scale,
            "ci_95": PRICING_Z_95 * paired_std_error(base, res) * scale,
        }
        for model, res in results.items()
        if model != base_name
    ]
    df = (
        pd.DataFrame(rows)
        .sort_values("d_total", ascending=True, kind="mergesort")
        .reset_index(drop=True)
    )
    return base_name, df


def _attribution_title(df: pd.DataFrame, base_name: str) -> str:
    top = df.loc[df.d_total.abs().idxmax()]
    if abs(float(top.d_total)) < 0.005:
        return f"Écarts négligeables face à {base_name}"
    driver = (
        "options"
        if abs(float(top.d_options)) >= abs(float(top.d_coupons))
        else "coupons"
    )
    return f"Les {driver} portent l’écart ({top.model})"


def attribution_figure(
    results: Mapping[str, PriceResult], notional: float, baseline: str = "GBM"
) -> go.Figure:
    """Horizontal diverging stacked bar chart of model-risk gaps by brick.

    Each model other than ``baseline`` (or the first model if ``baseline`` is
    absent) is decomposed into ``Δ Options`` and ``Δ Coupons`` in % of notional,
    with the net ``Δ Prix ± IC 95 %`` overlaid as an ink diamond and error bar.
    """
    base_name, df = _attribution_frame(results, notional, baseline)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df.d_options,
            y=df.model,
            orientation="h",
            name="Δ Options",
            marker=viz.bar_marker(viz.DIVERGING_WARM),
            hovertemplate=f"<b>Δ Options{NNBSP}: %{{x:+.2f}}{NNBSP}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df.d_coupons,
            y=df.model,
            orientation="h",
            name="Δ Coupons",
            marker=viz.bar_marker(viz.DIVERGING_COOL),
            hovertemplate=f"<b>Δ Coupons{NNBSP}: %{{x:+.2f}}{NNBSP}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.d_total,
            y=df.model,
            customdata=np.column_stack([df.ci_95]),
            mode="markers",
            name=f"Δ Prix ± IC 95{NNBSP}%",
            marker=viz.marker_style(viz.INK, size=9, symbol="diamond"),
            error_x={
                "type": "data",
                "array": df.ci_95.to_numpy(dtype=np.float64),
                "visible": True,
                "color": viz.INK,
                "thickness": 1.5,
                "width": 4,
            },
            hovertemplate=f"<b>Δ Prix{NNBSP}: %{{x:+.2f}}{NNBSP}%</b>"
            " ± %{customdata[0]:.2f} pt<extra></extra>",
        )
    )
    pos = np.maximum(0.0, df.d_options) + np.maximum(0.0, df.d_coupons)
    neg = np.minimum(0.0, df.d_options) + np.minimum(0.0, df.d_coupons)
    x_lo = float(min(0.0, float(neg.min()), float((df.d_total - df.ci_95).min())))
    x_hi = float(max(0.0, float(pos.max()), float((df.d_total + df.ci_95).max())))
    pad = 0.14 * max(x_hi - x_lo, 0.2)
    ref_anchor = "right" if abs(x_lo) > abs(x_hi) else "left"
    fig.add_shape(
        type="line",
        x0=0.0,
        x1=0.0,
        y0=0.0,
        y1=1.0,
        xref="x",
        yref="y domain",
        line={"color": viz.INK_MUTED, "width": 1.2, "dash": "dash"},
        layer="below",
    )
    fig.add_annotation(
        x=0.0,
        y=1.0,
        xref="x",
        yref="y domain",
        text=f"Référence {base_name}",
        showarrow=False,
        xanchor=ref_anchor,
        yanchor="bottom",
        xshift=-4 if ref_anchor == "right" else 4,
        yshift=4,
        font={"color": viz.INK_SECONDARY, "size": 11},
        bgcolor=viz.SURFACE,
    )
    height = max(300, min(420, 210 + 34 * len(df)))
    layout = viz.base_layout(
        _attribution_title(df, base_name),
        f"Écart au prix {base_name} (% du nominal), par composante",
        f"Écart au prix {base_name} (% du nominal)",
        "",
        height=height,
        legend=True,
        hovermode="y unified",
    )
    layout["margin"]["t"] = layout["margin"]["t"] + 16
    layout["barmode"] = "relative"
    layout["bargap"] = 0.38
    layout["legend"]["traceorder"] = "normal"
    layout["xaxis"].update(showgrid=True, range=[x_lo - pad, x_hi + pad])
    layout["yaxis"].update(
        showgrid=False, categoryorder="array", categoryarray=df.model.tolist()
    )
    fig.update_layout(**layout)
    return fig


def attribution_example(
    results: Mapping[str, PriceResult], notional: float, baseline: str = "GBM"
) -> str:
    """The model with the largest absolute gap against ``baseline``, read in clear."""
    base_name, df = _attribution_frame(results, notional, baseline)
    top = df.loc[df.d_total.abs().idxmax()]
    return (
        f"Face à {base_name}, le plus grand écart est sous {top.model}{NNBSP}: "
        f"{fr_signed(float(top.d_total))}{NNBSP}% du nominal "
        f"(± {fr_num(float(top.ci_95))} pt d’IC à 95{NNBSP}%), "
        f"dont {fr_signed(float(top.d_options))}{NNBSP}% sur les options "
        f"et {fr_signed(float(top.d_coupons))}{NNBSP}% sur les coupons."
    )


def attribution_table(
    results: Mapping[str, PriceResult], notional: float, baseline: str = "GBM"
) -> pd.DataFrame:
    """Plotted values of the brick-attribution chart."""
    _, df = _attribution_frame(results, notional, baseline)
    return pd.DataFrame(
        {
            "Modèle": df.model,
            "Écart total (% du nominal)": df.d_total,
            f"± IC 95{NNBSP}% (pts)": df.ci_95,
            "Δ Options (% du nominal)": df.d_options,
            "Δ Coupons (% du nominal)": df.d_coupons,
        }
    )


# --- variance reduction ---------------------------------------------------------------


def with_efficiency(methods: pd.DataFrame) -> pd.DataFrame:
    """Add the variance-reduction factor and the engine-time efficiency, per model.

    ``variance_factor`` is ``SE_ref² / SE²`` at equal N: the method effect,
    deterministic under the fixed seed. ``se2_engine`` is ``SE² × engine_s``
    and ``efficiency_gain`` is ``se2_engine_ref / se2_engine``. Both use the
    engine time only, so the Python draw of the Sobol' normals (an
    implementation cost, not the method's) stays out. The reference is the
    « Standard » row of the same model.
    """
    out = methods.copy()
    out["se2_engine"] = out.std_error**2 * out.engine_s
    ref = out[out.method == _REFERENCE].set_index("model")
    out["variance_factor"] = out.model.map(ref.std_error) ** 2 / out.std_error**2
    out["efficiency_gain"] = out.model.map(ref.se2_engine) / out.se2_engine
    return out


def best_single(methods: pd.DataFrame, model: str | None = None) -> pd.Series:
    """Single technique (not « Standard », not « Les trois ») with the largest
    variance factor, over every model or over ``model`` only."""
    rows = methods[methods.method.isin(TOGGLE_LABELS.values())]
    if model is not None:
        rows = rows[rows.model == model]
    return rows.loc[rows.variance_factor.idxmax()]


def _factor_text(factor: float) -> str:
    return fr_num(factor, 0 if factor >= 10.0 else 1)


def _variance_title(methods: pd.DataFrame) -> str:
    """« Heston : variable de contrôle, variance ÷ 2,6 », shortened to fit."""
    best = best_single(methods)
    factor = _factor_text(best.variance_factor)
    name = best.method.lower()
    for word in ("variance", "var."):
        title = f"{best.model}{NNBSP}: {name}, {word} ÷ {factor}"
        if viz.visible_length(title) <= viz.TITLE_MAX_CHARS:
            break
    return title


def variance_figure(methods: pd.DataFrame) -> go.Figure:
    """Variance-reduction factor of each technique at equal N (dot plot).

    ``methods`` comes from ``with_efficiency``. The factor is the number of
    plain paths one technique path is worth, read against « Standard = 1 ».
    """
    order = list(dict.fromkeys(methods.method))[::-1]  # « Standard » on top
    fig = go.Figure()
    for model, df in methods.groupby("model", sort=False):
        df = df.set_index("method").loc[[m for m in order if m in set(df.method)]]
        fig.add_trace(
            go.Scatter(
                x=df.variance_factor,
                y=df.index,
                mode="markers",
                orientation="h",  # dodges the two models inside a category
                name=str(model),
                marker=viz.marker_style(viz.color_for(str(model)), size=11),
                customdata=np.column_stack([df.std_error]),
                hovertemplate=viz.hovertemplate(
                    "÷ %{x:.2f}",
                    context="%{y}, erreur type %{customdata[0]:.4f} pt",
                    name=str(model),
                ),
            )
        )
    viz.add_reference_line(fig, x=1.0, label="Standard = 1", position="top right")
    n = int(methods.n_paths.max())
    layout = viz.base_layout(
        _variance_title(methods),
        f"Variance standard / variance, à {fr_num(n, 0)} trajectoires",
        "Facteur de réduction de variance (×)",
        "Technique",
        legend=methods.model.nunique() >= 2,
    )
    high = float(methods.variance_factor.max())
    layout["xaxis"].update(range=[0.0, 1.15 * max(high, 1.0)], showgrid=True)
    layout["yaxis"].update(showgrid=False, categoryorder="array", categoryarray=order)
    layout["yaxis"]["title"]["standoff"] = 16
    layout["scattermode"] = "group"
    layout["scattergap"] = 0.55
    fig.update_layout(**layout)
    return fig


def variance_example(methods: pd.DataFrame) -> str:
    """The point of the winning technique (the title's), read in clear."""
    best = best_single(methods)
    ref = methods[(methods.model == best.model) & (methods.method == _REFERENCE)]
    factor = _factor_text(best.variance_factor)
    return (
        f"Le point {best.model} de « {best.method} » est à {factor}{NNBSP}: "
        f"à nombre de trajectoires égal, l’erreur type passe de "
        f"{fr_num(float(ref.std_error.iloc[0]), 4)} à {fr_num(best.std_error, 4)} pt. "
        f"Une de ses trajectoires vaut {factor} trajectoires standard."
    )


def variance_table(methods: pd.DataFrame) -> pd.DataFrame:
    """Plotted values of the variance-factor chart."""
    return pd.DataFrame(
        {
            "Modèle": methods.model,
            "Technique": methods.method,
            "Erreur type (pt)": methods.std_error,
            "Facteur de variance (×)": methods.variance_factor,
        }
    )


_TIME_PARTS = (
    ("engine_s", "moteur", "Moteur"),
    ("sampling_s", "tirage Python", "Tirage Sobol"),
)


def _time_title(methods: pd.DataFrame) -> str:
    sobol = methods[methods.method == TOGGLE_LABELS["sobol"]]
    if sobol.empty or float(sobol.elapsed_s.max()) <= 0.0:
        return "Temps de calcul par technique"
    row = sobol.loc[sobol.elapsed_s.idxmax()]
    share = float(row.sampling_s / row.elapsed_s)
    return f"Sobol{NNBSP}: {fr_pct(share, 0)} du temps au tirage Sobol"


def time_figure(methods: pd.DataFrame) -> go.Figure:
    """Engine time and Python draw time of each technique, stacked, per model.

    The y-axis is a two-level category (model, technique). Sobol' pays the
    Python transform of its normals, an implementation cost of this app, not
    a property of the method.
    """
    models = list(dict.fromkeys(methods.model))
    techniques = list(dict.fromkeys(methods.method))
    # Plotly stacks categories from the bottom: reverse, so GBM · Standard leads.
    rows = methods.assign(
        _m=methods.model.map(models.index), _t=methods.method.map(techniques.index)
    ).sort_values(["_m", "_t"], ascending=False)
    y = [rows.model.tolist(), rows.method.tolist()]
    fig = go.Figure()
    for column, entity, label in _TIME_PARTS:
        fig.add_trace(
            go.Bar(
                x=1e3 * rows[column],
                y=y,
                orientation="h",
                name=label,
                marker=viz.bar_marker(viz.color_for(entity)),
                hovertemplate=viz.hovertemplate(
                    "%{x:.1f}", "ms", context="%{y}", name=label
                ),
            )
        )
    n = int(methods.n_paths.max())
    layout = viz.base_layout(
        _time_title(methods),
        f"Temps par technique, {fr_num(n, 0)} trajectoires",
        "Temps de calcul (ms)",
        "Modèle et technique",
        legend=True,
        height=viz.CHART_HEIGHT + 60,
    )
    layout["barmode"] = "stack"
    layout["legend"]["traceorder"] = "normal"
    # The two-level y labels push the plot right: anchor the title on the card.
    layout["title"].update(xref="container", x=0.03)
    layout["bargap"] = 0.35
    layout["yaxis"].update(showgrid=False)
    layout["yaxis"]["title"]["standoff"] = 16
    layout["xaxis"].update(showgrid=True)
    fig.update_layout(**layout)
    return fig


def time_example(methods: pd.DataFrame) -> str:
    """The bar of the title (the slowest Sobol run, else the slowest run), read."""
    sobol = methods[methods.method == TOGGLE_LABELS["sobol"]]
    rows = sobol if not sobol.empty else methods
    row = rows.loc[rows.elapsed_s.idxmax()]
    engine, draw = 1e3 * float(row.engine_s), 1e3 * float(row.sampling_s)
    return (
        f"Sous {row.model}, la barre «\u00a0{row.method}\u00a0» fait "
        f"{fr_num(engine + draw, 1)} ms{NNBSP}: {fr_num(engine, 1)} ms de moteur et "
        f"{fr_num(draw, 1)} ms de tirage Sobol."
    )


def time_table(methods: pd.DataFrame) -> pd.DataFrame:
    """Plotted values of the time chart."""
    return pd.DataFrame(
        {
            "Modèle": methods.model,
            "Technique": methods.method,
            "Moteur (ms)": 1e3 * methods.engine_s,
            "Tirage Sobol (ms)": 1e3 * methods.sampling_s,
        }
    )


# --- validation -------------------------------------------------------------------------


def z_status(z: float) -> viz.StatusBadge:
    """Badge of a z-score: |z| < 2 conforme, < 3 à surveiller, else rejeté."""
    size = abs(z)
    if size < Z_WARNING:
        return viz.status_badge("good")
    if size < Z_CRITICAL:
        return viz.status_badge("warning")
    return viz.status_badge("critical")


def _check_label(raw: str, ts: TermSheet) -> str:
    if raw == "Zéro-coupon":
        return "Zéro-coupon (contrôle d’actualisation)"
    if raw.startswith("Put européen + digital vendus"):
        return (
            f"Put européen + digital vendus, barrière {fr_pct(ts.ki_barrier, 0)} "
            "(composante Options)"
        )
    if raw.startswith("Put down-and-in"):
        return (
            f"Put down-and-in vendu, barrière {fr_pct(ts.ki_barrier, 0)} "
            "(composante Options, Reiner-Rubinstein et correction BGK)"
        )
    if raw.startswith("Put à la barrière"):
        return f"Put à la barrière ({fr_pct(ts.ki_barrier, 0)})"
    if raw.startswith("Call au plafond") and ts.cap is not None:
        return f"Call au plafond ({fr_pct(ts.cap, 0)})"
    return raw


def _z_text(z: float) -> str:
    return "∞" if math.isinf(z) else fr_num(z, 2)


def validation_frame(
    checks: pd.DataFrame, results: dict[str, PriceResult], ts: TermSheet
) -> pd.DataFrame:
    """French validation table: the bricks identity, then the closed forms.

    ``checks`` is ``pricing.closed_form_checks``. The identity rows compare each
    model's price with the sum of its three priced bricks: an exact identity,
    not a statistical test. The zero-coupon row is deterministic.
    """
    rows = []
    for model, res in results.items():
        bricks = sum(v for k, v in res.bricks.items() if k != "Marge émetteur")
        diff = res.price - bricks
        exact = abs(diff) <= _IDENTITY_TOL * max(1.0, abs(res.price))
        badge = viz.status_badge("good" if exact else "critical")
        rows.append(
            {
                "Contrôle": f"Prix = somme des composantes ({model})",
                "Monte-Carlo": fr_num(res.price, 4),
                "Référence": fr_num(bricks, 4),
                "Écart": fr_num(diff, 4),
                "Erreur type": "identité",
                "z": "—",
                "Statut": badge.text,
            }
        )
    for row in checks.itertuples(index=False):
        deterministic = row.instrument == "Zéro-coupon"
        rows.append(
            {
                "Contrôle": _check_label(row.instrument, ts),
                "Monte-Carlo": fr_num(row.mc_price, 4),
                "Référence": fr_num(row.closed_form, 4),
                "Écart": fr_num(row.mc_price - row.closed_form, 4),
                "Erreur type": "déterministe"
                if deterministic
                else fr_num(row.std_error, 4),
                "z": "—" if deterministic else _z_text(row.z_score),
                "Statut": z_status(row.z_score).text,
            }
        )
    return pd.DataFrame(rows)
