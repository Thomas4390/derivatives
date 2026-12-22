"""
Shared data-visualisation layer of the replication app
======================================================

Single source of truth for every chart of the app, split in three modules and
re-exported here, so charts write ``from ... charts import viz`` then
``viz.color_for(...)``:

- ``tokens.py``: colour tokens, the Ruling R24 entity map, status badges and
  colour scales. The only file of ``charts/`` and ``tabs/`` with hex literals.
- ``layout.py``: the light Plotly chrome (``base_layout``), mark specs, French
  hover text, reference lines, direct labels and the title character budget.
- ``surface.py``: the 3D surface chrome (scene, fixed camera, shared colour
  axis, floor contours, the 2D contour twin), Task 15b.

Both are pure: they import Plotly and the French formatter, never Streamlit.
The Streamlit table-view twin lives in ``components/table_view.py``. Tokens
follow ``.superpowers/sdd/2026-11-30-replication-app/dataviz-spec.md``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from streamlit_app.replication.charts.viz import layout, surface, tokens
from streamlit_app.replication.charts.viz.layout import *
from streamlit_app.replication.charts.viz.surface import *
from streamlit_app.replication.charts.viz.tokens import *

# The submodule attribute form lets static tools read the union.
__all__ = tokens.__all__ + layout.__all__ + surface.__all__
