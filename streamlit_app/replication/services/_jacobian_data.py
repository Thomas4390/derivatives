"""
Shipped Heston calibration Jacobian of the synthetic market (ruling R35)
========================================================================

The default synthetic market (``make_synthetic_market()``) is deterministic,
so its calibration Jacobian (``_sens_heston.compute_calibration_jacobian``,
about 30 s cold on two cores) is shipped as data:
``backend/market/synthetic_heston_jacobian.npz``. The file stores the five
arrays of ``CalibrationJacobian`` and the ``synthetic_market_digest`` of the
market they belong to, so it only ever serves that market.

Regenerate it after a change of the market or the calibration with::

    uv run python -m streamlit_app.replication.services._jacobian_data

``tests/replication/test_shipped_heston.py`` recomputes it and fails on drift.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import backend.market
from backend.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["JACOBIAN_FIELDS", "JACOBIAN_FILE", "load_jacobian", "save_jacobian"]

JACOBIAN_FILE = Path(backend.market.__file__).parent / "synthetic_heston_jacobian.npz"
JACOBIAN_FIELDS: tuple[str, ...] = ("theta_star", "d_ivs", "d_spot", "d_rate", "d_div")


def load_jacobian(
    digest: str, path: Path = JACOBIAN_FILE
) -> dict[str, np.ndarray] | None:
    """The shipped arrays when ``path`` exists and belongs to ``digest``, else None."""
    if not path.exists():
        logger.warning("shipped Heston Jacobian %s is missing", path)
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["digest"]) != digest:
            logger.warning("shipped Heston Jacobian belongs to another market")
            return None
        return {
            name: np.array(data[name], dtype=np.float64) for name in JACOBIAN_FIELDS
        }


def save_jacobian(
    arrays: dict[str, np.ndarray], digest: str, path: Path = JACOBIAN_FILE
) -> None:
    """Write ``arrays`` (``JACOBIAN_FIELDS``) and ``digest`` to ``path``."""
    np.savez(path, digest=np.array(digest), **{k: arrays[k] for k in JACOBIAN_FIELDS})


if __name__ == "__main__":
    import logging

    from backend.market import make_synthetic_market
    from streamlit_app.replication.services import _sens_heston
    from streamlit_app.replication.services._calibration import synthetic_market_digest

    logging.basicConfig(level=logging.INFO)
    market = make_synthetic_market()
    jac = _sens_heston.compute_calibration_jacobian(market)
    save_jacobian(
        {k: getattr(jac, k) for k in JACOBIAN_FIELDS}, synthetic_market_digest(market)
    )
    logger.info("wrote %s", JACOBIAN_FILE)
