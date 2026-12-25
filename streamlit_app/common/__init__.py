"""Shared modules used by multiple Streamlit apps (options_greeks, simulation, calibration, replication)."""

from streamlit_app.common.plotly_fullscreen_fix import inject_plotly_fullscreen_fix

__all__ = ["inject_plotly_fullscreen_fix"]
