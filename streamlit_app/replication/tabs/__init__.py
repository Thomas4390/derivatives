"""The five tabs of the replication app, in stage order.

Each module exposes ``render(state: ReplicationState) -> None``.
"""

from __future__ import annotations

from streamlit_app.replication.tabs import backtest, hedge, measure, price, structure

TAB_LABELS: tuple[str, ...] = (
    "1 · Structurer",
    "2 · Pricer",
    "3 · Mesurer",
    "4 · Couvrir",
    "5 · Backtester",
)
TAB_MODULES = (structure, price, measure, hedge, backtest)

__all__ = ["TAB_LABELS", "TAB_MODULES"]
