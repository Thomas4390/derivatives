"""
AAD Engine
==========

Pricing engine with Greeks via Adjoint Algorithmic Differentiation (JAX).

Requires JAX: install with ``uv pip install -e ".[aad]"``

Public entry points:
- ``AADEngine``: JAX AAD pricing engine
- ``enable_jax_x64`` / ``ensure_jax_x64`` / ``configure_jax``: idempotent JAX
  x64 + device setup helpers (avoids importing private ``_jax_config``)
- ``get_device``, ``has_gpu``, ``device_info``: JAX device inspection
- ``MarketIVData``, ``market_iv_data_from_arrays``,
  ``market_iv_data_from_option_market_data``: lazy re-exports for JAX
  calibration market data (avoids importing private ``calibration._market_iv``)

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import Any

try:
    import jax
except ImportError as e:
    raise ImportError(
        "AADEngine requires JAX. Install with: uv pip install -e '.[aad]'"
    ) from e

# Centralized JAX config (x64, device detection) -- must precede all JAX usage
from backend.engines.aad._jax_config import device_info, get_device, has_gpu
from backend.engines.aad.aad_engine import AADEngine

_MARKET_IV_EXPORTS = frozenset(
    {
        "MarketIVData",
        "market_iv_data_from_arrays",
        "market_iv_data_from_option_market_data",
    }
)


def enable_jax_x64() -> None:
    """Idempotently enable 64-bit floating-point precision in JAX."""
    jax.config.update("jax_enable_x64", True)


ensure_jax_x64 = enable_jax_x64


def configure_jax() -> jax.Device:
    """Ensure JAX x64 & device configuration is initialized and return the active device."""
    enable_jax_x64()
    return get_device()


def __getattr__(name: str) -> Any:
    if name in _MARKET_IV_EXPORTS:
        from backend.engines.aad.calibration import _market_iv

        return getattr(_market_iv, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AADEngine",
    "MarketIVData",
    "configure_jax",
    "device_info",
    "enable_jax_x64",
    "ensure_jax_x64",
    "get_device",
    "has_gpu",
    "market_iv_data_from_arrays",
    "market_iv_data_from_option_market_data",
]
