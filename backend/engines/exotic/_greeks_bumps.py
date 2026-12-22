"""
Volatility-bump helper for model-dependent exotic Greeks (vega).

Vega bumps the model's volatility *level*. Spot/rate/maturity bumps are
model-agnostic (they live on ``MarketEnvironment`` / the simulation horizon), but
"the vol" is model-specific, so this helper returns a fresh model with the vol
nudged by ``dv`` (vol points), or ``None`` when the model has no scalar vol level
(e.g. GARCH variants — their conditional variance is a path, so a single vega is
ill-defined and the caller reports vega = 0).

- GBM / Merton: bump the diffusion ``sigma`` directly.
- Heston / Bates: bump the vol level ``sqrt(v0)`` and square back to ``v0`` so a
  ``dv`` move in vol maps to the initial variance.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.core.interfaces import Model, SDECapable, VolBumpable


def bump_model_vol(model: Model, dv: float) -> Model | None:
    """Return ``model`` with its volatility level moved by ``dv``, or ``None``.

    Delegates polymorphically to :meth:`VolBumpable.with_bumped_vol` for
    continuous-time SDE models (GBM, Merton, Heston, Bates). Discrete-time
    GARCH models expose path-dependent conditional variance rather than a
    single scalar vol level for exotic vega, so this helper returns ``None``
    for them (reporting vega = 0).

    Parameters
    ----------
    model : Model
        A frozen-dataclass model.
    dv : float
        Volatility bump in vol points (may be negative).

    Returns
    -------
    Model or None
        Bumped model, or ``None`` if the model exposes no scalar vol level.
    """
    if isinstance(model, VolBumpable) and isinstance(model, SDECapable):
        try:
            return model.with_bumped_vol(dv)
        except (TypeError, ValueError):
            return None
    return None
