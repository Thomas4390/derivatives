"""
Volatility Bumping Utility
===========================

Shared utility for creating volatility-bumped model copies.

Provides a unified interface for bumping volatility across all model types:
- GBM: bump sigma directly
- Merton: bump sigma (preserves jump params)
- Heston/Bates: bump in vol space then convert to variance → v0_new = (sqrt(v0) + h)^2
- GARCH family: bump sigma0 (initial volatility)

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.core.interfaces import Model, VolBumpable


def create_vol_bumped_model(
    model: Model, vol_bump: float, *, parallel_theta: bool = False
) -> Model | None:
    """
    Create a model with bumped volatility, preserving all other parameters.

    Delegates polymorphically to :meth:`VolBumpable.with_bumped_vol` so every
    model family (GBM, Merton, Heston, Bates, physical GARCH, and risk-neutral
    discrete GARCH) applies its own mathematically appropriate vol shift.

    Parameters
    ----------
    model : Model
        Original model instance
    vol_bump : float
        Absolute volatility bump (e.g., 0.01 for 1%)
    parallel_theta : bool, default False
        When True, also shift long-run variance in parallel where applicable.

    Returns
    -------
    Model or None
        New model with bumped volatility, or None if model does not implement
        :class:`VolBumpable`.
    """
    if isinstance(model, VolBumpable):
        return model.with_bumped_vol(vol_bump, parallel_theta=parallel_theta)
    return None


def create_vol_bumped_pair(
    model: Model, vol_bump: float, *, parallel_theta: bool = False
) -> tuple[Model | None, Model | None]:
    """
    Create a pair of models bumped up and down by vol_bump.

    Parameters
    ----------
    model : Model
        Original model instance
    vol_bump : float
        Absolute volatility bump size (positive)
    parallel_theta : bool, default False
        When True, also shift long-run variance in parallel where applicable.

    Returns
    -------
    tuple of (Model or None, Model or None)
        (model_up, model_down) with volatility bumped by +/- vol_bump
    """
    model_up = create_vol_bumped_model(
        model, vol_bump, parallel_theta=parallel_theta
    )
    model_down = create_vol_bumped_model(
        model, -vol_bump, parallel_theta=parallel_theta
    )
    return model_up, model_down
