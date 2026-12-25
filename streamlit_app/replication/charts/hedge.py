"""
Charts of the « Couvrir » tab
=============================

Pure figure builders (no Streamlit): the positions table, the challenge of
the hand-built hedge (its three criteria and the corrigé), the vega buckets of
the note before and after the hedge, the cost-weight sweep revealed by the
prediction, the Derman-Ergener-Kani case study and the delta-hedge
rebalancing study, each with the data frame of its table-view twin.

Units
-----
Buckets come per 1.00 of vol (``Sensitivities.bucket_vega``) and are shown per
vol point (÷ 100), in % of the nominal, as in Mesurer. Prices, half-spreads
and costs are in % of the nominal (nominal 100, spot 100). The DEK study runs
on a spot of 100, so its errors read in % of the spot. The rebalancing study
returns ``pnl_std_pct_premium`` as a FRACTION: the tables multiply it by 100.

Colour decisions (dataviz-spec Ruling R24)
------------------------------------------
- Before/after: avant (note seule) muted ink, après (résiduel) violet. The
  Heston heatmaps share one symmetric diverging colour axis, blue negative.
- Cost sweep: one series, the residual, in the « après » violet.
- DEK: « erreur sur la barrière » ink, « erreur de prix » secondary ink dashed.
- Rebalancing: cost levels as an ordinal violet ramp (tokens), direct labels.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.hedging import HedgePortfolio
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import HEDGE_QTY_ZERO_TOL
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journeys import legend_right, obs_axis_ticks
from streamlit_app.replication.charts.measure import (
    _interval_labels,
    _intervals,
    _pct_levels,
)
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_sig,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.services.backtest import HedgeSpotProfile
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "BOOK_MAP_FORMATS",
    "BUCKET_FORMATS",
    "CHALLENGE_MAX_COST",
    "CHALLENGE_MAX_OPTIONS",
    "CHALLENGE_MIN_REDUCTION",
    "DEK_FORMATS",
    "DEK_INTERVAL_FORMATS",
    "POSITIONS_FORMATS",
    "PROFILE_FORMATS",
    "REBAL_FORMATS",
    "SWEEP_FORMATS",
    "Criterion",
    "book_map_example",
    "book_map_figure",
    "book_map_table",
    "bucket_example",
    "bucket_figure",
    "bucket_table",
    "challenge_checks",
    "challenge_table",
    "cost_label",
    "dek_interval_figure",
    "dek_interval_table",
    "dek_sweep_figure",
    "dek_sweep_table",
    "frontier_book_example",
    "pick_corrige",
    "positions_table",
    "profile_example",
    "profile_figure",
    "profile_table",
    "rebal_figure",
    "rebal_table",
    "residual_reduction",
    "sweep_example",
    "sweep_figure",
    "sweep_table",
]

_PER_POINT = 0.01
_VEGA_UNIT = "% nominal / pt de vol"
_AVANT, _APRES = "Avant (note seule)", "Après (résiduel)"

POSITIONS_FORMATS: dict[str, str] = {
    "Strike (% spot)": "integer",
    "Échéance (années)": "trimmed:2",
    "Quantité": "significant:3",
    "Prix (%)": "fixed:2",
    "Demi-fourchette (%)": "fixed:3",
    "Coût (%)": "significant:2",
}
BUCKET_FORMATS: dict[str, str] = {
    "Strike (% spot)": "integer",
    "Échéance (années)": "fixed:2",
    _AVANT: "significant:2",
    _APRES: "significant:2",
    "Erreur type": "significant:2",
}
SWEEP_FORMATS: dict[str, str] = {
    "Poids du coût": "trimmed:2",
    "Options": "integer",
    "Coût (% nominal)": "fixed:3",
    "Résidu (% note)": "percent:1",
}
DEK_FORMATS: dict[str, str] = {
    "Options": "integer",
    "Erreur moyenne (% spot)": "significant:3",
    "Erreur de prix (% spot)": "significant:3",
}
DEK_INTERVAL_FORMATS: dict[str, str] = {
    "Échéance (années)": "trimmed:3",
    "Quantité": "fixed:3",
    "Erreur max (% spot)": "significant:3",
}
REBAL_FORMATS: dict[str, str] = {
    "Rebalancement (jours)": "integer",
    "Rebalancements par an": "trimmed:1",
    "Coût par transaction": "percent:1",
    "Écart type (% de la prime)": "percent:1",
    "P&L moyen (% de la prime)": "percent:2",
}
PROFILE_FORMATS: dict[str, str] = {
    "Spot (% spot)": "trimmed:1",
    "Valeur note (%)": "fixed:2",
    "Valeur couverture (%)": "fixed:2",
    "Écart valeur (%)": "fixed:2",
    "Delta note (% / pt)": "fixed:3",
    "Delta couverture (% / pt)": "fixed:3",
    "Delta résiduel (% / pt)": "fixed:3",
}
BOOK_MAP_FORMATS: dict[str, str] = {
    "Strike (% spot)": "integer",
    "Échéance (années)": "trimmed:2",
    "Quantité": "significant:3",
    "|Quantité|": "significant:3",
    "Prix (%)": "fixed:2",
    "Coût (%)": "significant:2",
}


# --- positions --------------------------------------------------------------------


def positions_table(
    hp: HedgePortfolio, spot: float, *, notional: float = 100.0
) -> pd.DataFrame:
    """One row per option (by maturity, then strike), then the underlying leg.

    ``Quantité > 0`` means buy (the desk is short the note). The underlying has
    no quoted spread here, so its half-spread and cost are missing (« — »).
    Monetary columns are normalized to ``%`` of ``notional``.
    """
    scale = 100.0 / float(notional)
    rows = [
        {
            "Type": "Call" if inst.is_call else "Put",
            "Strike (% spot)": 100.0 * inst.strike / spot,
            "Échéance (années)": inst.maturity,
            "Quantité": float(q),
            "Sens": (
                "—"
                if abs(float(q)) <= HEDGE_QTY_ZERO_TOL
                else ("achat" if q > 0 else "vente")
            ),
            "Prix (%)": scale * inst.price,
            "Demi-fourchette (%)": scale * inst.half_spread,
            "Coût (%)": scale * inst.half_spread * abs(float(q)),
        }
        for inst, q in zip(hp.instruments, hp.quantities, strict=True)
    ]
    rows.sort(key=lambda r: (r["Échéance (années)"], r["Strike (% spot)"]))
    u = float(hp.underlying_qty)
    rows.append(
        {
            "Type": "Sous-jacent",
            "Strike (% spot)": np.nan,
            "Échéance (années)": np.nan,
            "Quantité": u,
            "Sens": (
                "—" if abs(u) <= HEDGE_QTY_ZERO_TOL else ("achat" if u > 0 else "vente")
            ),
            "Prix (%)": scale * spot,
            "Demi-fourchette (%)": np.nan,
            "Coût (%)": np.nan,
        }
    )
    return pd.DataFrame(rows)


# --- buckets before / after --------------------------------------------------------


def residual_reduction(before: np.ndarray, after: np.ndarray) -> float:
    """``1 - ||after|| / ||before||`` on the buckets, 0 for a zero target."""
    norm = float(np.linalg.norm(before))
    return 1.0 - float(np.linalg.norm(after)) / norm if norm > 0.0 else 0.0


# --- challenge of the hand-built hedge ---------------------------------------------

CHALLENGE_MIN_REDUCTION = 0.70  # share of the bucket vega removed
CHALLENGE_MAX_OPTIONS = 3
CHALLENGE_MAX_COST = 0.30  # set-up cost, % of the nominal


@dataclasses.dataclass(frozen=True)
class Criterion:
    """One line of the challenge: what is asked, the value reached, met or not."""

    label: str
    value: str
    ok: bool


def challenge_checks(
    before: np.ndarray, after: np.ndarray, quantities: np.ndarray, cost: float
) -> tuple[Criterion, Criterion, Criterion]:
    """The three criteria of the challenge, for one book.

    The reduction is ``residual_reduction`` (the tile and the chart title), shown
    with one decimal so a book just short of the target never reads as on it. A
    leg within ``HEDGE_QTY_ZERO_TOL`` of zero is no option. ``cost`` is in % of
    the nominal.
    """
    red = residual_reduction(before, after)
    n = int(
        np.count_nonzero(
            np.abs(np.asarray(quantities, dtype=np.float64)) > HEDGE_QTY_ZERO_TOL
        )
    )
    return (
        Criterion(
            f"Vega par bucket retiré, au moins {fr_pct(CHALLENGE_MIN_REDUCTION, 0)}",
            fr_pct(red, 1),
            red >= CHALLENGE_MIN_REDUCTION,
        ),
        Criterion(
            f"Options, {CHALLENGE_MAX_OPTIONS} au plus",
            str(n),
            n <= CHALLENGE_MAX_OPTIONS,
        ),
        Criterion(
            f"Coût de mise en place, sous {fr_num(CHALLENGE_MAX_COST, 2)}{NNBSP}% "
            "du nominal",
            f"{fr_num(cost, 3)}{NNBSP}%",
            cost < CHALLENGE_MAX_COST,
        ),
    )


def pick_corrige(
    books: Sequence[HedgePortfolio],
    before: np.ndarray,
    *,
    notional: float = 100.0,
) -> int:
    """Index of the corrigé among optimiser books: the most criteria met, then
    the most vega removed."""
    scale = 100.0 / float(notional)

    def score(hp: HedgePortfolio) -> tuple[int, float]:
        after = np.asarray(hp.residual_buckets)
        checks = challenge_checks(before, after, hp.quantities, scale * hp.cost)
        return sum(c.ok for c in checks), residual_reduction(before, after)

    return max(range(len(books)), key=lambda i: score(books[i]))


def challenge_table(
    mine: Sequence[Criterion], corrige: Sequence[Criterion]
) -> pd.DataFrame:
    """The student's book against the corrigé, one row per criterion."""

    def cell(c: Criterion) -> str:
        return f"{'✓' if c.ok else '✗'} {c.value}"

    return pd.DataFrame(
        {
            "Critère": [c.label for c in mine],
            "Votre book": [cell(c) for c in mine],
            "Corrigé": [cell(c) for c in corrige],
        }
    )


def _title(before: np.ndarray, after: np.ndarray) -> str:
    red = residual_reduction(before, after)
    if red >= 0.005:  # « 0 % » once rounded: said in words
        return f"La couverture retire {fr_pct(red, 0)} du vega par bucket"
    if red > -0.005:
        return "La couverture ne retire aucun vega par bucket"
    return f"Le résidu dépasse la note de {fr_pct(-red, 0)}"


def bucket_table(
    before: np.ndarray,
    after: np.ndarray,
    se: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
    model: str,
    *,
    notional: float = 100.0,
) -> pd.DataFrame:
    """Long table of the buckets before and after, per vol point in % of notional."""
    scale = _PER_POINT * (100.0 / float(notional))
    b = scale * np.asarray(before, dtype=np.float64)
    a = scale * np.asarray(after, dtype=np.float64).reshape(b.shape)
    e = scale * np.asarray(se, dtype=np.float64).reshape(b.shape)
    if b.ndim == 2:
        mats = np.asarray(market.maturities, dtype=np.float64)
        tt, kk = np.meshgrid(mats, _pct_levels(market), indexing="ij")
        head = {"Échéance (années)": tt.ravel(), "Strike (% spot)": kk.ravel()}
    else:
        mats, n = _intervals(market, maturity)
        n = min(n, b.size)
        b, a, e = b[:n], a[:n], e[:n]
        labels = (
            _interval_labels(mats, n)
            if n == len(_intervals(market, maturity)[0][:n]) and b.size > 1
            else ["Parallèle"]
            if b.size == 1
            else _interval_labels(mats, n)
        )
        head = {"Intervalle (années)": labels}
    return pd.DataFrame(
        {**head, _AVANT: b.ravel(), _APRES: a.ravel(), "Erreur type": e.ravel()}
    )


def bucket_example(table: pd.DataFrame, model: str) -> str | None:
    """One bucket read off the chart: the largest |vega| before, then after.

    ``table`` is ``bucket_table`` built on the values as shown (sign of the
    point of view, per vol point). ``None`` when the note has no vega.
    """
    before = table[_AVANT].to_numpy(dtype=np.float64)
    after = table[_APRES].to_numpy(dtype=np.float64)
    if not before.size or not np.any(before):
        return None
    i = int(np.argmax(np.abs(before)))
    b, a = float(before[i]), float(after[i])
    d = max(3, 1 - int(np.floor(np.log10(abs(b)))))  # two significant digits
    if "Strike (% spot)" in table.columns:
        k = float(table["Strike (% spot)"].iloc[i])
        t = float(table["Échéance (années)"].iloc[i])
        where = f"La cellule K = {fr_num(k, 0)}{NNBSP}%, T = {fr_years(t)}"
    else:
        raw_iv = str(table["Intervalle (années)"].iloc[i])
        if "–" in raw_iv:
            lo, hi = raw_iv.split("–")
            unit = "an" if float(hi.replace(",", ".")) < 2 else "ans"
            where = f"L’intervalle de {lo} à {hi} {unit}"
        else:
            where = "Le vega parallèle"
    if fr_num(a, d) == fr_num(b, d):
        return (
            f"{where} garde son vega de {fr_num(b, d)} : la couverture n’y touche pas."
        )
    move = f"{where} passe de {fr_num(b, d)} à {fr_num(a, d)}"
    if abs(a) >= abs(b):
        return (
            f"{move} : le résiduel y dépasse la note de "
            f"{fr_pct(abs(a) / abs(b) - 1.0, 0)}."
        )
    share = fr_pct(1.0 - abs(a) / abs(b), 0)
    if a * b < 0.0:
        return f"{move} : la couverture en retire {share} et change son signe."
    return f"{move} : la couverture en retire {share}."


def _gbm_figure(table: pd.DataFrame, market: SyntheticMarket, maturity: float):
    mats, n = _intervals(market, maturity)
    edges = np.concatenate([[0.0], mats[:n]])
    mids = 0.5 * (edges[:-1] + edges[1:])
    span = float(edges[-1])
    width = 0.5 * viz.capped_bar_width(mids, span=span, plot_px=900.0, fill=0.8)
    err = table["Erreur type"].to_numpy()
    fig = go.Figure()
    for col, entity, offset in ((_AVANT, "avant", -width), (_APRES, "après", 0.0)):
        fig.add_trace(
            go.Bar(
                x=mids,
                y=table[col].to_numpy(),
                width=width,
                offset=offset,
                name=col,
                text=table["Intervalle (années)"],
                textposition="none",
                marker=viz.bar_marker(viz.color_for(entity)),
                error_y={
                    "type": "data",
                    "array": err,
                    "color": viz.INK_SECONDARY,
                    "thickness": 1,
                    "width": 2,
                },
                customdata=err,
                hovertemplate=viz.hovertemplate(
                    "%{y:.3f}",
                    _VEGA_UNIT,
                    context="intervalle %{text} an<br>erreur type %{customdata:.3f}",
                    name=col,
                ),
            )
        )
    layout = viz.base_layout(
        _title(table[_AVANT].to_numpy(), table[_APRES].to_numpy()),
        "Vega en vol forward par intervalle, ± 1 erreur type",
        "Maturité (années), une paire de barres par intervalle",
        "Vega (% nominal / pt de vol)",
        legend=True,
    )
    tickvals, ticktext = obs_axis_ticks(mats[:n], include_zero=True, max_ticks=14)
    layout["xaxis"]["tickmode"] = "array"
    layout["xaxis"]["tickvals"] = tickvals
    layout["xaxis"]["ticktext"] = ticktext
    layout["xaxis"]["range"] = [0.0, span]
    layout["barmode"] = "overlay"
    fig.update_layout(**layout)
    return fig


def _heston_figure(
    before: np.ndarray,
    after: np.ndarray,
    se: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
) -> go.Figure:
    levels = _pct_levels(market)
    mats = np.asarray(market.maturities, dtype=np.float64)
    # One bound for both panels: a residual larger than the note (possible in
    # min-variance mode) must saturate nothing.
    bound = float(max(np.max(np.abs(before)), np.max(np.abs(after)))) or 1.0
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=(_AVANT, _APRES),
    )
    style = viz.heatmap_style(colorbar_title="Vega<br>% nominal<br>/ pt de vol")
    for col, z in enumerate((before, after), start=1):
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=levels,
                y=mats,
                customdata=se,
                coloraxis="coloraxis",
                xgap=style["xgap"],
                ygap=style["ygap"],
                name=(_AVANT, _APRES)[col - 1],
                hovertemplate=viz.hovertemplate(
                    "%{z:.2g}",
                    _VEGA_UNIT,
                    context=f"K %{{x:.0f}}{NNBSP}% · T %{{y:.2f}} an<br>"
                    "erreur type %{customdata:.2g}",
                    name=(_AVANT, _APRES)[col - 1],
                ),
            ),
            row=1,
            col=col,
        )
    layout = viz.base_layout(
        _title(before, after),
        "Vega par cotation K×T, même échelle. Bleu : négatif",
        "Strike (% du spot)",
        "Échéance (années)",
        height=460,
    )
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    yaxis["showgrid"] = False
    fig.update_layout(
        **layout,
        coloraxis={
            "colorscale": style["colorscale"],
            "cmin": -bound,
            "cmax": bound,
            "cmid": 0,
            "colorbar": style["colorbar"],
        },
    )
    fig.update_xaxes(**{**xaxis, "tickvals": list(levels[::2])})
    fig.update_yaxes(**yaxis)
    fig.update_yaxes(title=None, row=1, col=2)
    fig.update_annotations(font={"color": viz.INK_SECONDARY, "size": 12})
    if maturity < mats[-1]:  # the buckets beyond it are hedged, not held
        line = {"color": viz.INK_SECONDARY, "width": 1, "dash": "solid"}
        for col in (1, 2):
            fig.add_hline(y=maturity, line=line, row=1, col=col)
        fig.add_annotation(
            x=1.0,
            xref="x2 domain",
            y=maturity,
            yref="y2",
            text="Échéance de la note",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"color": viz.INK_SECONDARY, "size": 11},
            bgcolor=viz.SURFACE,
        )
    return fig


def bucket_figure(
    before: np.ndarray,
    after: np.ndarray,
    se: np.ndarray,
    market: SyntheticMarket,
    maturity: float,
    model: str,
    *,
    notional: float = 100.0,
) -> go.Figure:
    """Note buckets against the residual: two heatmaps (Heston) or bars (GBM)."""
    scale = _PER_POINT * (100.0 / float(notional))
    b = scale * np.asarray(before, dtype=np.float64)
    if b.ndim == 2:
        return _heston_figure(
            b,
            scale * np.asarray(after, dtype=np.float64).reshape(b.shape),
            scale * np.asarray(se, dtype=np.float64).reshape(b.shape),
            market,
            maturity,
        )
    table = bucket_table(before, after, se, market, maturity, model, notional=notional)
    return _gbm_figure(table, market, maturity)


# --- cost sweep (prediction) -------------------------------------------------------


def sweep_table(df: pd.DataFrame) -> pd.DataFrame:
    """Cost weight, options kept, set-up cost and residual (% of the note norm)."""
    return pd.DataFrame(
        {
            "Poids du coût": df.cost_weight,
            "Options": df.n_options.astype(int),
            "Coût (% nominal)": df.cost,
            "Résidu (% note)": 100.0 * df.residual,
        }
    )


def sweep_example(df: pd.DataFrame, current: float) -> str | None:
    """The point of the frontier at the current cost weight, read in words."""
    hit = np.flatnonzero(np.isclose(df.cost_weight.to_numpy(), current))
    if not hit.size:
        return None
    row = df.iloc[int(hit[0])]
    n = int(row.n_options)
    return (
        f"Au poids {fr_trim(current, 2)}, l’optimiseur garde {n} "
        f"option{'s' if n > 1 else ''} pour un coût de {fr_num(float(row.cost), 3)}"
        f"{NNBSP}% du nominal, et laisse {fr_pct(float(row.residual), 1)} de la "
        "norme des buckets en résidu."
    )


def _trend(df: pd.DataFrame, current: float) -> str:
    """What the set-up cost does when the weight doubles (or moves from 0 to 1)."""
    weights, cost = df.cost_weight.to_numpy(), df.cost.to_numpy()
    target = 2.0 * current if current > 0.0 else 1.0
    c0 = cost[np.isclose(weights, current)]
    c1 = cost[np.isclose(weights, target)]
    if c0.size and not c1.size:
        order = np.argsort(weights)
        higher = [cost[i] for i in order if weights[i] > current + 1e-12]
        if higher:
            c1 = np.array([higher[0]])
    if not (c0.size and c1.size) or float(c1[0]) < float(c0[0]) - 1e-9:
        return "le coût baisse"
    if float(c1[0]) > float(c0[0]) + 1e-9:
        return "le coût remonte"
    return "le coût ne bouge pas"


def frontier_book_example(
    df: pd.DataFrame,
    *,
    book_cost: float,
    book_residual: float,
    n_options: int,
    mode: str,
) -> str:
    """Compare the active book against the closest-cost point on the frontier."""
    if df.empty:
        return (
            f"Le book compte {n_options} option{'s' if n_options > 1 else ''} pour "
            f"un coût de {fr_num(book_cost, 3)}{NNBSP}% et un résidu de "
            f"{fr_pct(book_residual, 1)}."
        )
    idx = int(np.argmin(np.abs(df.cost.to_numpy(dtype=np.float64) - book_cost)))
    ref = df.iloc[idx]
    label = "Votre book" if mode == "manual" else "Le book actif"
    opt_word = "option" if n_options <= 1 else "options"
    return (
        f"{label} ({n_options} {opt_word}) coûte {fr_num(book_cost, 3)}{NNBSP}% "
        f"pour un résidu de {fr_pct(book_residual, 1)}, face à "
        f"{fr_pct(float(ref.residual), 1)} sur la frontière à coût proche "
        f"({fr_num(float(ref.cost), 3)}{NNBSP}%)."
    )


def _pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by set-up cost ascending and keep the monotone non-dominated envelope."""
    ordered = df.sort_values(
        ["cost", "residual"], ascending=[True, True], kind="stable"
    )
    keep: list[int] = []
    best_res = float("inf")
    for pos, res in enumerate(ordered.residual.to_numpy(dtype=np.float64)):
        if res < best_res - 1e-12 or not keep:
            keep.append(pos)
            best_res = float(res)
    return ordered.iloc[keep]


def _sparse_step_labels(
    bx: np.ndarray,
    by: np.ndarray,
    bnums: list[str],
    x_span: float,
    y_span: float,
    min_dist: float = 0.06,
) -> list[str]:
    """Suppress crowded intermediate step numbers while keeping step 0 and last."""
    n = len(bnums)
    if n <= 2:
        return bnums
    out = [""] * n
    out[0] = bnums[0]
    out[-1] = bnums[-1]
    last_x, last_y = float(bx[0]), float(by[0])
    end_x, end_y = float(bx[-1]), float(by[-1])
    xs = max(x_span, 1e-6)
    ys = max(y_span, 1e-6)
    for i in range(1, n - 1):
        d_prev = float(np.hypot((bx[i] - last_x) / xs, (by[i] - last_y) / ys))
        d_end = float(np.hypot((bx[i] - end_x) / xs, (by[i] - end_y) / ys))
        if d_prev >= min_dist and d_end >= min_dist:
            out[i] = bnums[i]
            last_x, last_y = float(bx[i]), float(by[i])
    return out


def sweep_figure(
    df: pd.DataFrame,
    current: float,
    max_instruments: int,
    *,
    book_steps: Sequence[tuple[int, float, float, str]] | None = None,
    show_challenge_zone: bool = False,
    highlight_weights: bool = True,
) -> go.Figure:
    """Residual against set-up cost, one point per cost weight (a frontier).

    When ``book_steps`` is given (``(step, cum_cost, residual_ratio, label)``),
    the stepwise trajectory of the active book is overlaid on the frontier so
    the student sees each added position move in the cost-residual plane.
    """
    color = viz.color_for("après")
    frontier = _pareto_frontier(df)
    fx = frontier.cost.to_numpy(dtype=np.float64)
    fy = 100.0 * frontier.residual.to_numpy(dtype=np.float64)
    x = df.cost.to_numpy(dtype=np.float64)
    y = 100.0 * df.residual.to_numpy(dtype=np.float64)
    fig = go.Figure(
        go.Scatter(
            x=fx,
            y=fy,
            mode="lines+markers",
            name="Frontière optimiseur" if book_steps is not None else "après",
            line=viz.line_style(color),
            marker=viz.marker_style(color),
            customdata=np.stack([frontier.cost_weight, frontier.n_options], axis=1),
            hovertemplate=viz.hovertemplate(
                f"%{{y:.1f}}{NNBSP}% de la note",
                context="poids du coût %{customdata[0]:g}<br>"
                "%{customdata[1]:.0f} options, coût %{x:.3f}",
            ),
        )
    )
    if show_challenge_zone:
        target_res = 100.0 * (1.0 - CHALLENGE_MIN_REDUCTION)
        fig.add_shape(
            type="rect",
            x0=0.0,
            x1=CHALLENGE_MAX_COST,
            y0=0.0,
            y1=target_res,
            fillcolor=viz.fill_color("Trajectoire du book", 0.08),
            line={
                "color": viz.color_for("Trajectoire du book"),
                "width": 1,
                "dash": "dot",
            },
            layer="below",
        )
        fig.add_annotation(
            x=0.5 * CHALLENGE_MAX_COST,
            y=0.14 * target_res,
            text="Zone du défi",
            showarrow=False,
            font={"color": viz.color_for("Trajectoire du book"), "size": 11},
        )
    all_x = (
        np.concatenate([x, np.array([s[1] for s in book_steps], dtype=float)])
        if book_steps
        else x
    )
    all_y = (
        np.concatenate([y, np.array([100.0 * s[2] for s in book_steps], dtype=float)])
        if book_steps
        else y
    )
    x_hi = max(
        float(np.max(all_x)) if all_x.size else 0.3,
        CHALLENGE_MAX_COST if show_challenge_zone else 0.1,
        0.05,
    )
    y_hi = max(float(np.max(all_y)) if all_y.size else 100.0, 100.0)
    if book_steps:
        bx = np.array([s[1] for s in book_steps], dtype=np.float64)
        by = np.array([100.0 * s[2] for s in book_steps], dtype=np.float64)
        blabels = [s[3] for s in book_steps]
        bnums = _sparse_step_labels(bx, by, [str(s[0]) for s in book_steps], x_hi, y_hi)
        bcustom = [[int(s[0]), s[3]] for s in book_steps]
        if len(book_steps) > 1:
            fig.add_trace(
                go.Scatter(
                    x=bx,
                    y=by,
                    mode="lines+markers+text",
                    name="Trajectoire du book",
                    text=bnums,
                    textposition="bottom center" if highlight_weights else "top center",
                    textfont={"color": viz.INK_SECONDARY, "size": 10},
                    cliponaxis=False,
                    line=viz.line_style(viz.color_for("Trajectoire du book")),
                    marker=viz.marker_style(
                        viz.color_for("Trajectoire du book"), size=8
                    ),
                    customdata=bcustom,
                    hovertemplate=viz.hovertemplate(
                        f"%{{y:.1f}}{NNBSP}% de la note",
                        context="étape %{customdata[0]} · %{customdata[1]}<br>"
                        f"coût %{{x:.3f}}{NNBSP}%",
                        name="Trajectoire du book",
                    ),
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[float(bx[-1])],
                y=[float(by[-1])],
                mode="markers",
                name="Book actuel",
                cliponaxis=False,
                marker=viz.marker_style(
                    viz.color_for("Book actuel"),
                    size=12,
                    symbol=viz.marker_for("Book actuel"),
                ),
                customdata=[[int(book_steps[-1][0]), blabels[-1]]],
                hovertemplate=viz.hovertemplate(
                    f"%{{y:.1f}}{NNBSP}% de la note",
                    context="étape %{customdata[0]} · %{customdata[1]}<br>"
                    f"coût %{{x:.3f}}{NNBSP}%",
                    name="Book actuel",
                ),
            )
        )
    if highlight_weights:
        w_pair = (current, 2.0 * current) if current > 0.0 else (0.0, 1.0)
        frontier_w = frontier.cost_weight.to_numpy(dtype=np.float64)
        hits: list[tuple[float, int, bool]] = []
        for w in w_pair:
            hit = np.flatnonzero(np.isclose(df.cost_weight.to_numpy(), w))
            if hit.size:
                i_hit = int(hit[0])
                on_front = bool(np.any(np.isclose(frontier_w, w)))
                hits.append((w, i_hit, on_front))
        close = (
            len(hits) == 2
            and abs(float(x[hits[1][1]]) - float(x[hits[0][1]])) / x_hi < 0.28
            and abs(float(y[hits[1][1]]) - float(y[hits[0][1]])) / y_hi < 0.24
        )
        for idx_w, (w, i, on_front) in enumerate(hits):
            n_opt = int(df.n_options.iloc[i])
            opt_word = "option" if n_opt <= 1 else "options"
            label_txt = f"poids {fr_trim(w, 2)}\u202f: {n_opt} {opt_word}"
            if not on_front:
                # Connect any dominated highlighted point to the frontier so its
                # marker and label never float detached in empty space.
                dom_mask = (fx <= float(x[i]) + 1e-12) & (fy <= float(y[i]) + 1e-12)
                if np.any(dom_mask):
                    cand_ix = np.flatnonzero(dom_mask)
                    dists = np.hypot(
                        (fx[cand_ix] - float(x[i])) / max(x_hi, 1e-6),
                        (fy[cand_ix] - float(y[i])) / max(y_hi, 1e-6),
                    )
                    ref_k = int(cand_ix[int(np.argmin(dists))])
                    fig.add_trace(
                        go.Scatter(
                            x=[float(fx[ref_k]), float(x[i])],
                            y=[float(fy[ref_k]), float(y[i])],
                            mode="lines+markers",
                            showlegend=False,
                            line={"color": viz.INK_MUTED, "width": 1, "dash": "dot"},
                            marker={
                                "color": viz.INK_MUTED,
                                "size": [0, 7],
                                "symbol": "circle-open",
                            },
                            hoverinfo="skip",
                        )
                    )
                label_txt += " (hors frontière)"
            if close and idx_w == 1:
                viz.direct_label(
                    fig,
                    float(x[i]),
                    float(y[i]),
                    label_txt,
                    xanchor="right",
                    yanchor="top",
                    xshift=-8,
                    yshift=-10,
                )
            else:
                viz.direct_label(
                    fig,
                    float(x[i]),
                    float(y[i]),
                    label_txt,
                    xanchor="left",
                    yanchor="bottom",
                    xshift=8,
                    yshift=10,
                )
    if book_steps is not None and not highlight_weights:
        title = (
            "Frontière coût–résiduel et votre book"
            if show_challenge_zone
            else "Position du book face à la frontière"
        )
        subtitle = "Frontière de l’optimiseur et étapes d’ajout du book"
    else:
        n0, n1 = int(df.n_options.iloc[0]), int(df.n_options.iloc[-1])
        trend = _trend(df, current)
        if n1 < n0:
            title = f"Plus le coût pèse, moins d’options\u202f: {n0} → {n1}"
        elif n0 >= max_instruments:
            cand = f"Plafond de {max_instruments} options, {trend}"
            if viz.visible_length(cand) > viz.TITLE_MAX_CHARS:
                cand = f"Plafond de {max_instruments} options, coût inchangé"
            title = cand
        else:
            title = f"Même nombre d’options, {trend}"
        subtitle = "Résidu contre coût, un point par poids du coût"
    has_legend = book_steps is not None
    layout = viz.base_layout(
        title,
        subtitle,
        "Coût de mise en place (% du nominal)",
        "Résidu (% de la norme des buckets)",
        legend=has_legend,
    )
    if has_legend:
        legend_right(layout, title="<b>Séries</b>")
    if book_steps:
        layout["xaxis"]["range"] = [-0.04 * x_hi, 1.08 * x_hi]
        layout["yaxis"]["range"] = [0.0, 1.16 * y_hi]
    else:
        layout["yaxis"]["rangemode"] = "tozero"
        layout["xaxis"]["rangemode"] = "tozero"
    fig.update_layout(**layout)
    return fig


# --- DEK case study ----------------------------------------------------------------


def dek_sweep_table(df: pd.DataFrame) -> pd.DataFrame:
    """The plotted errors against n (the max error is in the strip view)."""
    return pd.DataFrame(
        {
            "Options": df.n_options.astype(int),
            "Erreur moyenne (% spot)": df.mean_barrier_error,
            "Erreur de prix (% spot)": df.price_error,
        }
    )


def dek_sweep_figure(df: pd.DataFrame) -> go.Figure:
    """Mean barrier error and price error against n, log-log (slope ≈ −1)."""
    n = df.n_options.to_numpy()
    fig = go.Figure()
    series = (
        (
            "erreur moyenne sur la barrière",
            "erreur sur la barrière",
            "mean_barrier_error",
        ),
        ("erreur de prix", "erreur de prix", "price_error"),
    )
    for name, entity, col in series:
        color = viz.color_for(entity)
        y = df[col].to_numpy()
        fig.add_trace(
            go.Scatter(
                x=n,
                y=y,
                name=name,
                mode="lines+markers",
                line=viz.line_style(color, viz.dash_for(entity)),
                marker=viz.marker_style(color, symbol=viz.marker_for(entity)),
                hovertemplate=viz.hovertemplate("%{y:.3g}", "% du spot", name=name),
            )
        )
    first = float(df.mean_barrier_error.iloc[0])
    last = float(df.mean_barrier_error.iloc[-1])
    if last > 0.0 and first > 0.0:
        title = (
            f"Erreur moyenne divisée par {fr_num(first / last, 0)} "
            f"de {int(n[0])} à {int(n[-1])}"
        )
    else:
        title = f"Erreur de réplication de {int(n[0])} à {int(n[-1])} puts"
    layout = viz.base_layout(
        title,
        "Erreurs de la réplication statique, échelles log",
        "Nombre de puts sur la barrière",
        "Erreur (% du spot)",
        legend=True,
        hovermode="x unified",
        hover_title="<b>%{x} puts</b>",
    )
    legend_right(layout, title="<b>Mesure</b>")
    layout["xaxis"].update(type="log", tickvals=list(n), ticktext=[str(v) for v in n])
    values = np.concatenate([df.mean_barrier_error, df.price_error])
    pos = values[np.isfinite(values) & (values > 0.0)]
    if pos.size:
        ticks = _log_ticks(float(pos.min()), float(pos.max()))
        layout["yaxis"].update(
            type="log", tickvals=ticks, ticktext=[fr_trim(v, 3) for v in ticks]
        )
    else:
        layout["yaxis"].update(type="linear")
    fig.update_layout(**layout)
    return fig


def _log_ticks(lo: float, hi: float) -> list[float]:
    """1-2-5 ticks covering ``[lo, hi]``, so every tick label is a full value."""
    if lo <= 0.0 or hi <= 0.0 or not (np.isfinite(lo) and np.isfinite(hi)):
        return []
    out = []
    for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1):
        out += [m * 10.0**e for m in (1.0, 2.0, 5.0)]
    return [v for v in out if lo / 1.5 <= v <= hi * 1.5]


def dek_interval_table(strip: pd.DataFrame) -> pd.DataFrame:
    """The strip of one replication: maturity, quantity, max barrier error."""
    return pd.DataFrame(
        {
            "Échéance (années)": strip.maturity,
            "Quantité": strip.quantity,
            "Erreur max (% spot)": strip.barrier_error,
        }
    )


def dek_interval_figure(strip: pd.DataFrame, gap: float) -> go.Figure:
    """Largest barrier error inside each interval, the corner (B, T) last.

    ``gap`` is ``K - B``, the jump of the true price at the corner.
    """
    t = strip.maturity.to_numpy()
    T = float(t[-1])
    starts = np.concatenate([[0.0], t[:-1]])
    mids = 0.5 * (starts + t)
    color = viz.color_for("erreur sur la barrière")
    fig = go.Figure(
        go.Bar(
            x=mids,
            y=strip.barrier_error.to_numpy(),
            width=viz.capped_bar_width(mids, span=T, fill=0.8),
            name="erreur sur la barrière",
            marker=viz.bar_marker(color),
            customdata=np.stack([starts, t], axis=1),
            hovertemplate=viz.hovertemplate(
                "%{y:.3g}",
                "% du spot",
                context="entre %{customdata[0]:.3f} et %{customdata[1]:.3f} an",
            ),
        )
    )
    viz.add_reference_line(
        fig, y=gap, label=f"K − B = {fr_num(gap, 0)}", position="top left"
    )
    put_word = "put" if len(strip) == 1 else "puts"
    layout = viz.base_layout(
        "L’erreur maximale se loge près de l’échéance",
        f"Erreur max par intervalle, {len(strip)} {put_word} sur la barrière",
        "Temps (années)",
        "Erreur max sur la barrière (% du spot)",
    )
    layout["xaxis"]["range"] = [0.0, T]
    layout["yaxis"]["range"] = [0.0, 1.1 * gap]
    fig.update_layout(**layout)
    return fig


# --- rebalancing study -------------------------------------------------------------


def cost_label(cost: float) -> str:
    """Entity name of a proportional cost level (registered in the tokens)."""
    return "sans coût" if cost == 0.0 else f"coût {fr_num(100.0 * cost, 1)}{NNBSP}%"


def rebal_table(df: pd.DataFrame) -> pd.DataFrame:
    """The study with fractions turned into percentages (×100)."""
    return pd.DataFrame(
        {
            "Rebalancement (jours)": df.rebalance_every.astype(int),
            "Rebalancements par an": df.rebalances_per_year,
            "Coût par transaction": 100.0 * df.cost,
            "Écart type (% de la prime)": 100.0 * df.pnl_std_pct_premium,
            "P&L moyen (% de la prime)": 100.0 * df.pnl_mean / df.premium,
        }
    )


_LABEL_GAP_PX = 24


def _end_labels(fig: go.Figure, ends: list[tuple[float, float, str]]) -> None:
    """End labels for every line, with leader lines when the ends converge.

    The labels are spread vertically apart, pushing the top lines into the
    open space above their curves and the lowest line cleanly below so converging
    ends never cross the zero-cost curve. The x axis is log: annotations take
    ``log10`` of the coordinate.
    """
    ordered = sorted(ends, reverse=True)
    n = len(ordered)
    if n == 3:
        ays = (-32, -26, 26)
    else:
        mid = 0.5 * (n - 1)
        ays = tuple(round((k - mid) * _LABEL_GAP_PX) for k in range(n))
    for k, (y, x, name) in enumerate(ordered):
        fig.add_annotation(
            x=float(np.log10(x)),
            y=y,
            text=name,
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor=viz.BASELINE,
            ax=-28,
            ay=ays[k],
            xanchor="right",
            yanchor="middle",
            font={"color": viz.INK, "size": 11},
            bgcolor=viz.SURFACE,
        )


def rebal_figure(df: pd.DataFrame) -> go.Figure:
    """Std of the hedged P&L against rebalancings a year, one line per cost."""
    fig = go.Figure()
    ends = []
    for cost, rows in df.sort_values("rebalances_per_year").groupby("cost"):
        name = cost_label(float(cost))
        color = viz.color_for(name)
        x = rows.rebalances_per_year.to_numpy()
        y = 100.0 * rows.pnl_std_pct_premium.to_numpy()
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=name,
                mode="lines+markers",
                line=viz.line_style(color, viz.dash_for(name)),
                marker=viz.marker_style(color, symbol=viz.marker_for(name)),
                hovertemplate=viz.hovertemplate(
                    f"%{{y:.1f}}{NNBSP}% de la prime", name=name
                ),
            )
        )
        ends.append((float(y[-1]), float(x[-1]), name))
    _end_labels(fig, ends)
    free = df[df.cost == 0.0].sort_values("rebalances_per_year")
    ratio = float(free.pnl_std.iloc[0] / free.pnl_std.iloc[-1])
    layout = viz.base_layout(
        f"Rebalancer chaque jour\u202f: écart type ÷ {fr_num(ratio, 1)}",
        "Écart type du P&L d’un call vendu couvert en delta",
        "Rebalancements par an (échelle log)",
        "Écart type du P&L (% de la prime)",
        legend=True,
        hovermode="x unified",
        hover_title="<b>%{x:,.0f} rebalancements par an</b>",
    )
    legend_right(layout, title="<b>Coût</b>")
    xs = sorted(df.rebalances_per_year.unique())
    layout["xaxis"].update(type="log", tickvals=xs, ticktext=[fr_num(v, 0) for v in xs])
    layout["yaxis"]["rangemode"] = "tozero"
    fig.update_layout(**layout)
    return fig


# --- spot value & delta profile (note vs constructed hedge) -------------------------


def profile_table(profile: HedgeSpotProfile) -> pd.DataFrame:
    """Spot profile of rebased value and delta: sold note vs. constructed hedge."""
    nv = np.asarray(profile.note_values, dtype=np.float64)
    hv = np.asarray(profile.hedge_values, dtype=np.float64)
    nd = np.asarray(profile.note_delta, dtype=np.float64)
    hd = np.asarray(profile.hedge_delta, dtype=np.float64)
    return pd.DataFrame(
        {
            "Spot (% spot)": np.asarray(profile.spots_pct, dtype=np.float64),
            "Valeur note (%)": nv,
            "Valeur couverture (%)": hv,
            "Écart valeur (%)": hv - nv,
            "Delta note (% / pt)": nd,
            "Delta couverture (% / pt)": hd,
            "Delta résiduel (% / pt)": hd - nd,
        }
    )


def profile_example(profile: HedgeSpotProfile) -> str:
    """The spot level of largest |value gap| between note and hedge, or at 100 %."""
    x = np.asarray(profile.spots_pct, dtype=np.float64)
    if x.size == 0:
        return "Profil vide."
    nv = np.asarray(profile.note_values, dtype=np.float64)
    hv = np.asarray(profile.hedge_values, dtype=np.float64)
    nd = np.asarray(profile.note_delta, dtype=np.float64)
    hd = np.asarray(profile.hedge_delta, dtype=np.float64)
    gap = np.abs(hv - nv)
    k = int(np.argmax(gap)) if np.any(gap > 0) else int(np.argmin(np.abs(x - 100.0)))
    return (
        f"À S = {fr_trim(float(x[k]), 1)}{NNBSP}% du spot initial, la note varie de "
        f"{fr_signed(float(nv[k]), 2)}{NNBSP}% et la couverture de "
        f"{fr_signed(float(hv[k]), 2)}{NNBSP}% (delta {fr_signed(float(nd[k]), 2)} "
        f"contre {fr_signed(float(hd[k]), 2)}{NNBSP}%/pt)."
    )


def _ki_level_label(ts: TermSheet, ki_pct: float) -> str:
    base = f"Barrière KI {fr_num(ki_pct, 0)}{NNBSP}%"
    return f"{base} (échéance)" if ts.barrier_monitoring == "maturity" else base


def profile_figure(profile: HedgeSpotProfile, ts: TermSheet) -> go.Figure:
    """Two stacked panels: rebased value V(S) - V(S0) and delta(S), note vs. hedge."""
    x = np.asarray(profile.spots_pct, dtype=np.float64)
    nv = np.asarray(profile.note_values, dtype=np.float64)
    hv = np.asarray(profile.hedge_values, dtype=np.float64)
    nd = np.asarray(profile.note_delta, dtype=np.float64)
    hd = np.asarray(profile.hedge_delta, dtype=np.float64)
    if x.size > 1:
        order = np.argsort(x, kind="stable")
        x, nv, hv, nd, hd = x[order], nv[order], hv[order], nd[order], hd[order]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.55, 0.45],
    )
    series_val = (
        ("Passif de la note (cible)", "Note vendue", nv),
        ("Couverture construite", "Couverture construite", hv),
    )
    series_del = (
        ("Passif de la note (cible)", "Note vendue", nd),
        ("Couverture construite", "Couverture construite", hd),
    )
    for row, unit, fmt, pairs in (
        (1, "% du nominal", "%{y:+.2f}", series_val),
        (2, "% / pt", "%{y:+.3f}", series_del),
    ):
        for idx, (name, token, y) in enumerate(pairs):
            color = viz.color_for(token)
            dash = viz.dash_for(token)
            extra: dict[str, object] = {}
            if idx == 1:
                extra["fill"] = "tonexty"
                extra["fillcolor"] = viz.fill_color(token, 0.14)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    name=name,
                    legendgroup=name,
                    showlegend=(row == 1),
                    mode="lines+markers",
                    line=viz.line_style(color, dash),
                    marker=viz.marker_style(color, size=7),
                    hovertemplate=viz.hovertemplate(fmt, unit, name=name),
                    **extra,
                ),
                row=row,
                col=1,
            )

    lo, hi = (float(np.min(x)), float(np.max(x))) if x.size else (50.0, 130.0)
    markers: list[tuple[float, str, str]] = []
    if ts.kind == "capital_protected":
        if lo <= 100.0 <= hi:
            markers.append((100.0, f"Fixing 100{NNBSP}%", "top left"))
        if ts.cap is not None:
            cap_pct = 100.0 * float(ts.cap)
            if lo <= cap_pct <= hi:
                markers.append(
                    (cap_pct, f"Plafond {fr_num(cap_pct, 0)}{NNBSP}%", "top right")
                )
    else:
        ki = 100.0 * float(ts.ki_barrier)
        if lo <= ki <= hi:
            markers.append((ki, _ki_level_label(ts, ki), "top left"))
    if ts.kind == "phoenix":
        ac = 100.0 * float(ts.autocall_trigger)
        if lo <= ac <= hi:
            markers.append(
                (ac, f"Seuil de rappel {fr_num(ac, 0)}{NNBSP}%", "top right")
            )

    strikes = np.asarray(profile.option_strikes_pct, dtype=np.float64)
    in_range = strikes[(strikes >= lo) & (strikes <= hi)] if x.size else np.zeros(0)
    for k_pct in in_range:
        k_val = float(k_pct)
        if any(abs(k_val - m_x) < 1e-6 for m_x, _, _ in markers):
            continue
        for row in (1, 2):
            fig.add_vline(
                x=k_val,
                line={"color": viz.BASELINE, "width": 1, "dash": "dot"},
                layer="below",
                row=row,
                col=1,
            )
    if in_range.size > 0 and x.size > 0:
        fig.add_trace(
            go.Scatter(
                x=in_range,
                y=np.interp(in_range, x, hv),
                mode="markers",
                name="Strikes du book",
                marker=viz.marker_style(viz.INK, size=9, symbol="diamond"),
                # The strike is the spot of the header: no second x line.
                hovertemplate=viz.hovertemplate(
                    "%{y:+.2f}", "% du nominal", name="Strikes du book"
                ),
            ),
            row=1,
            col=1,
        )

    for x_val, label, pos in markers:
        for row in (1, 2):
            kw: dict[str, object] = {}
            if row == 1:
                kw = {
                    "annotation_text": label,
                    "annotation_position": pos,
                    "annotation_font": {"color": viz.INK_SECONDARY, "size": 11},
                    "annotation_bgcolor": viz.SURFACE,
                    "annotation_bordercolor": viz.GRID,
                    "annotation_borderwidth": 1,
                    "annotation_borderpad": 2,
                }
            fig.add_vline(
                x=x_val,
                line={"color": viz.INK_SECONDARY, "width": 1, "dash": "dash"},
                layer="below",
                row=row,
                col=1,
                **kw,
            )

    layout = viz.base_layout(
        "Note vendue vs couverture selon le spot",
        f"Valeur rebasée en S₀ et delta sous {profile.model}",
        "",
        "",
        height=580,
        legend=True,
        hovermode="x unified",
        hover_title=f"<b>spot %{{x:g}}{NNBSP}%</b>",
    )
    legend_right(layout, title="<b>Séries</b>")
    xaxis, yaxis = layout.pop("xaxis"), layout.pop("yaxis")
    fig.update_layout(**layout)
    fig.update_xaxes(**xaxis)
    fig.update_xaxes(title={"text": "Spot (% du spot initial)"}, row=2, col=1)
    fig.update_yaxes(**yaxis)
    val_all = np.concatenate([nv, hv])
    v_lo, v_hi = (
        (float(np.nanmin(val_all)), float(np.nanmax(val_all)))
        if val_all.size
        else (-10.0, 10.0)
    )
    v_span = max(v_hi - v_lo, 5.0)
    for row, y_title in ((1, "Valeur rebasée (% nominal)"), (2, "Delta (% / pt)")):
        y_kw: dict[str, object] = {}
        if row == 1:
            y_kw["range"] = [v_lo - 0.10 * v_span, v_hi + 0.24 * v_span]
        fig.update_yaxes(
            title={"text": y_title},
            zeroline=True,
            zerolinecolor=viz.BASELINE,
            zerolinewidth=1,
            row=row,
            col=1,
            **y_kw,
        )
    return fig


# --- hedge book map (Strike x Maturity bubble chart) --------------------------------


_OPTION_SYMBOL: dict[str, str] = {"Call": "circle", "Put": "diamond"}


def book_map_table(
    hp: HedgePortfolio, spot: float, *, notional: float = 100.0
) -> pd.DataFrame:
    """One row per nonzero option in the hedge book, sorted by maturity then strike."""
    scale = 100.0 / float(notional)
    rows = [
        {
            "Type": "Call" if inst.is_call else "Put",
            "Sens": "Achat" if float(q) > 0 else "Vente",
            "Strike (% spot)": 100.0 * inst.strike / spot,
            "Échéance (années)": float(inst.maturity),
            "Quantité": float(q),
            "|Quantité|": abs(float(q)),
            "Prix (%)": scale * float(inst.price),
            "Coût (%)": scale * float(inst.half_spread) * abs(float(q)),
        }
        for inst, q in zip(hp.instruments, hp.quantities, strict=True)
        if abs(float(q)) > HEDGE_QTY_ZERO_TOL
    ]
    rows.sort(key=lambda r: (r["Échéance (années)"], r["Strike (% spot)"]))
    if not rows:
        return pd.DataFrame(
            columns=[
                "Type",
                "Sens",
                "Strike (% spot)",
                "Échéance (années)",
                "Quantité",
                "|Quantité|",
                "Prix (%)",
                "Coût (%)",
            ]
        )
    return pd.DataFrame(rows)


def book_map_example(
    hp: HedgePortfolio, spot: float, *, notional: float = 100.0
) -> str:
    """The largest |quantity| option leg read from the hedge book map."""
    table = book_map_table(hp, spot, notional=notional)
    if table.empty:
        return "Aucune option dans le book."
    i = int(np.argmax(table["|Quantité|"].to_numpy(dtype=np.float64)))
    row = table.iloc[i]
    side = "achat" if float(row["Quantité"]) > 0 else "vente"
    return (
        f"La plus grosse ligne est {side} de {fr_sig(float(row['|Quantité|']), 2)} "
        f"{str(row['Type']).lower()} K = {fr_num(float(row['Strike (% spot)']), 0)}"
        f"{NNBSP}%, T = {fr_years(float(row['Échéance (années)']))}."
    )


def book_map_figure(
    hp: HedgePortfolio,
    market: SyntheticMarket,
    ts: TermSheet,
) -> go.Figure:
    """Bubble map of the hedge book: strike (% spot) x maturity, size |q|."""
    table = book_map_table(hp, market.spot, notional=ts.notional)
    levels = _pct_levels(market)
    lo_k, hi_k = float(np.min(levels)), float(np.max(levels))
    mats = np.asarray(market.maturities, dtype=np.float64)
    mats_in = mats[mats <= float(ts.maturity) + 1e-12]
    if mats_in.size == 0:
        mats_in = mats[:1]
    tickvals, ticktext = obs_axis_ticks(mats_in, include_zero=False, max_ticks=14)

    fig = go.Figure()
    n_opts = len(table)
    if n_opts > 0:
        max_q = float(table["|Quantité|"].max()) or 1.0
        for side, opt_type, label in (
            ("Achat", "Call", "Achat · Call"),
            ("Achat", "Put", "Achat · Put"),
            ("Vente", "Call", "Vente · Call"),
            ("Vente", "Put", "Vente · Put"),
        ):
            sub = table[(table["Sens"] == side) & (table["Type"] == opt_type)]
            if sub.empty:
                continue
            qs = sub["|Quantité|"].to_numpy(dtype=np.float64)
            sizes = (14.0 + 28.0 * np.sqrt(qs / max_q)).tolist()
            color = viz.color_for(side)
            symbol = _OPTION_SYMBOL[opt_type]
            marker = {
                **viz.marker_style(color, symbol=symbol),
                "size": sizes,
                "sizemode": "diameter",
                "opacity": 0.85,
            }
            custom = np.column_stack(
                [sub["Quantité"].to_numpy(), sub["Coût (%)"].to_numpy()]
            )
            fig.add_trace(
                go.Scatter(
                    x=sub["Strike (% spot)"].to_numpy(),
                    y=sub["Échéance (années)"].to_numpy(),
                    mode="markers",
                    name=label,
                    marker=marker,
                    cliponaxis=False,
                    customdata=custom,
                    hovertemplate=viz.hovertemplate(
                        "%{customdata[0]:+.3f}",
                        "contrats",
                        context=f"K %{{x:.0f}}{NNBSP}% · T %{{y:.2f}} an<br>"
                        f"coût %{{customdata[1]:.3f}}{NNBSP}%",
                        name=label,
                    ),
                )
            )
        if ts.kind != "capital_protected":
            ki = 100.0 * float(ts.ki_barrier)
            if lo_k <= ki <= hi_k:
                viz.add_reference_line(
                    fig,
                    x=ki,
                    label=_ki_level_label(ts, ki),
                    position="top right",
                )
        if ts.kind == "phoenix":
            ac = 100.0 * float(ts.autocall_trigger)
            if lo_k <= ac <= hi_k:
                viz.add_reference_line(
                    fig,
                    x=ac,
                    label=f"Seuil de rappel {fr_num(ac, 0)}{NNBSP}%",
                    position="top right",
                )
        title = f"Carte du book{NNBSP}: {n_opts} option{'s' if n_opts > 1 else ''}"
    else:
        title = f"Carte du book{NNBSP}: aucune option"
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="Aucune option dans le book",
            showarrow=False,
            font={"color": viz.INK_SECONDARY, "size": 13},
        )

    layout = viz.base_layout(
        title,
        "Taille selon |q|, couleur Achat/Vente, forme Call/Put",
        "Strike (% du spot)",
        "Échéance (mois / ans)",
        legend=True,
    )
    legend_right(layout, title="<b>Positions</b>")
    layout["xaxis"]["tickvals"] = list(levels)
    layout["xaxis"]["range"] = [lo_k - 5.0, hi_k + 5.0]
    t_max = float(mats_in[-1])
    layout["yaxis"].update(
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        range=[-0.12 * t_max, t_max * 1.16],
    )
    fig.update_layout(**layout)
    return fig
