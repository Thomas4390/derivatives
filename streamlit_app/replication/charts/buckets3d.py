"""
3D view of the Heston vega buckets
==================================

The K×T vega buckets drawn as a relief, one scene per panel (« Note » on
Mesurer, « Avant » and « Après » on Couvrir). Every panel shares one colour
scale and one vertical range, so a residual flattened by the hedge reads as a
flat sheet next to the note's relief. The 2D heatmap stays one click away
(« Carte »), with its exact values in the hover and the table twin.

``bucket_example`` reads the cell of largest |vega| in one sentence, the
example shown under the relief and under the map alike.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.market.synthetic import SyntheticMarket
from streamlit_app.replication.charts import viz
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_sig, fr_years

__all__ = ["BUCKET_SURFACE_HEIGHT", "bucket_example", "bucket_surface_figure"]

BUCKET_SURFACE_HEIGHT = 520
# Closer than the note surface camera: the buckets fill their scene.
_CAMERA_EYE = {"x": -0.95, "y": -1.6, "z": 0.95}
_PER_POINT = 0.01  # per 1.00 of vol -> per point of vol
_Z_TITLE = "Vega (%/pt)"


def bucket_example(
    bucket: np.ndarray,
    market: SyntheticMarket,
    actor: str,
    *,
    notional: float = 100.0,
) -> str:
    """The cell of largest |vega| read in one sentence, from ``actor``'s side.

    ``bucket`` is per 1.00 of vol and already in the actor's sign, shape
    ``(n_T, n_K)``. The sentence quotes the cell per point of vol in % of
    ``notional``.
    """
    factor = _PER_POINT * (100.0 / float(notional))
    z = factor * np.asarray(bucket, dtype=np.float64)
    z = z.reshape(np.asarray(market.maturities).size, -1)
    if not np.any(z):
        return "Tous les buckets valent zéro : la note ne dépend d’aucune cotation."
    i, j = np.unravel_index(int(np.argmax(np.abs(z))), z.shape)
    level = 100.0 * float(market.strikes[j]) / market.spot
    value = float(z[i, j])
    verb = "gagne" if value > 0 else "perd"
    return (
        f"La cellule K = {fr_num(level, 0)}{NNBSP}%, "
        f"T = {fr_years(float(market.maturities[i]))} vaut {fr_sig(value, 2)}{NNBSP}% "
        f"du nominal par point de vol{NNBSP}: si la vol de cette option monte d’un "
        f"point, {actor} {verb} {fr_sig(abs(value), 2)}{NNBSP}% du nominal."
    )


def bucket_surface_figure(
    panels: Sequence[tuple[str, np.ndarray]],
    market: SyntheticMarket,
    title: str,
    subtitle: str,
    *,
    notional: float = 100.0,
) -> go.Figure:
    """One 3D relief per ``(panel title, buckets)``, buckets per 1.00 of vol.

    The z range and the diverging scale (neutral at 0) are shared by every
    panel. Strikes in % of the spot, maturities in years.
    """
    factor = _PER_POINT * (100.0 / float(notional))
    levels = 100.0 * np.asarray(market.strikes, dtype=np.float64) / market.spot
    mats = np.asarray(market.maturities, dtype=np.float64)
    zs = [
        factor * np.asarray(z, dtype=np.float64).reshape(mats.size, -1)
        for _, z in panels
    ]
    bound = max(float(np.max(np.abs(z))) for z in zs) or 1.0
    n = len(panels)
    fig = make_subplots(
        rows=1,
        cols=n,
        specs=[[{"type": "scene"}] * n],
        subplot_titles=[name for name, _ in panels] if n > 1 else None,
        horizontal_spacing=0.02,
    )
    hover = viz.surface_hovertemplate(
        ("K", ".0f", "%"), ("T", ".2f", "ans"), ("vega", ".2g", "%/pt")
    )
    colors = viz.surface_coloraxis(
        "Vega<br>% nominal<br>/ pt de vol", signed=True, bound=bound
    )
    for k, z in enumerate(zs):
        trace_colors = dict(colors) if k == n - 1 else {**colors, "showscale": False}
        fig.add_trace(
            go.Surface(
                x=levels, y=mats, z=z, **viz.surface_style(hover), **trace_colors
            ),
            row=1,
            col=k + 1,
        )
    layout = viz.surface_layout(
        title,
        subtitle,
        ("Strike (% du spot)", "Échéance (années)", _Z_TITLE),
        scene_titles=("K (% spot)", "T (ans)", _Z_TITLE),
        height=BUCKET_SURFACE_HEIGHT,
    )
    scene = layout.pop("scene")
    layout.pop("xaxis")  # scenes only: no cartesian axes to draw
    layout.pop("yaxis")
    scene["zaxis"] = {**scene["zaxis"], "range": [-1.05 * bound, 1.05 * bound]}
    scene["xaxis"] = {**scene["xaxis"], "tickvals": list(levels[::2])}
    scene["camera"] = {**scene["camera"], "eye": dict(_CAMERA_EYE)}
    for k in range(n):
        layout["scene" if k == 0 else f"scene{k + 1}"] = scene
    fig.update_layout(layout)
    for note in fig.layout.annotations:  # the panel titles, in the chart ink
        note.font = {"color": viz.INK, "size": 13}
    return fig
