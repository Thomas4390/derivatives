"""
JAX Configuration
==================

Centralized JAX setup: x64 precision, device detection, logging.

Import this module before any other JAX code::

    from backend.engines.aad._jax_config import get_device, has_gpu

This module is safe to import multiple times; jax.config.update is idempotent.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import os
import pathlib

from backend.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 0. Ensure NVIDIA pip-installed libs are discoverable (needed for CUDA wheels)
# ---------------------------------------------------------------------------
def _preload_nvidia_libs() -> None:
    """Pre-load NVIDIA shared libs from pip packages so JAX can find them.

    When jax[cuda12] is installed via pip, the CUDA libraries live inside
    the nvidia-* pip packages. JAX's plugin initialization does dlopen()
    at import time, but LD_LIBRARY_PATH may not include these directories.
    We pre-load the critical libraries via ctypes so they are already in
    the process's link map when JAX tries to find them.
    """
    import ctypes

    try:
        import nvidia  # noqa: F401

        nvidia_base = pathlib.Path(nvidia.__path__[0])
        lib_dirs = sorted({str(p.parent) for p in nvidia_base.rglob("lib/*.so*")})
        if lib_dirs:
            # Also set env var for any subprocess or late dlopen
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            new_dirs = [d for d in lib_dirs if d not in existing]
            if new_dirs:
                os.environ["LD_LIBRARY_PATH"] = ":".join(
                    new_dirs + ([existing] if existing else [])
                )
            # Pre-load critical libraries in dependency order
            for lib_dir in lib_dirs:
                for so in sorted(pathlib.Path(lib_dir).glob("*.so*")):
                    if so.is_symlink():
                        continue
                    try:
                        ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                    except OSError as exc:
                        logger.debug(
                            "Could not preload %s: %s", so, exc
                        )
    except ImportError:
        pass


_preload_nvidia_libs()

# Disable CUDA command buffer and limit GPU memory pre-allocation
# to avoid OOM on consumer GPUs (< 24GB VRAM)
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")

import jax  # noqa: E402 -- must come after LD_LIBRARY_PATH patch

# ---------------------------------------------------------------------------
# 1. Enable 64-bit precision (must happen before any JAX computation)
# ---------------------------------------------------------------------------
jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------------------
# Persistent compilation cache — avoids JIT recompilation across sessions
# ---------------------------------------------------------------------------
import tempfile

_cache_dir = os.environ.get(
    "JAX_CACHE_DIR",
    os.path.join(tempfile.gettempdir(), "jax_cache_derivatives"),
)
os.makedirs(_cache_dir, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", _cache_dir)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

# ---------------------------------------------------------------------------
# 2. Device detection
# ---------------------------------------------------------------------------


def _detect_device() -> jax.Device:
    """Detect the best available JAX device, preferring GPU over CPU."""
    try:
        gpu_devices = jax.devices("gpu")
        if gpu_devices:
            device = gpu_devices[0]
            logger.info("JAX device: %s (%s)", device, device.platform)
            return device
    except RuntimeError:
        pass

    cpu_devices = jax.devices("cpu")
    device = cpu_devices[0]
    logger.info("JAX device: %s (no GPU available, using CPU)", device)
    return device


JAX_DEVICE: jax.Device = _detect_device()


def get_device() -> jax.Device:
    """Return the active JAX device (GPU if available, else CPU)."""
    return JAX_DEVICE


def has_gpu() -> bool:
    """Return True if a GPU device is available."""
    return JAX_DEVICE.platform != "cpu"


def device_info() -> dict[str, str]:
    """Return device metadata for diagnostics."""
    return {
        "platform": JAX_DEVICE.platform,
        "device_kind": str(JAX_DEVICE.device_kind),
    }
