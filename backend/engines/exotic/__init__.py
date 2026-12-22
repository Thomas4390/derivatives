"""
Exotic options pricing engines (analytical, Fourier COS, Monte Carlo).

Author: Thomas Vaudescal
Created: 2026
"""

from backend.engines.exotic._fourier_terminal import ExoticFourierEngine
from backend.engines.exotic._registry import lookup
from backend.engines.exotic.engine import ExoticAnalyticEngine
from backend.engines.exotic.mc_engine import ExoticMonteCarloEngine

# Populate EXOTIC_PRICER_REGISTRY with all closed-form exotic pricers (core +
# Haug catalog) as a side effect so ExoticAnalyticEngine dispatches uniformly.
from backend.engines.exotic import _advanced_registration  # noqa: E402, F401

__all__ = [
    "ExoticAnalyticEngine",
    "ExoticMonteCarloEngine",
    "ExoticFourierEngine",
    "lookup",
]
