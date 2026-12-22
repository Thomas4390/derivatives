"""
Models of the replication app
=============================

Pure service (no Streamlit): the six models the app offers, their French
labels and one-line descriptions, and each model calibrated on the synthetic
market with its fit error.

* ``ALL_MODEL_NAMES``: the labels, in the order the app lists them.
* ``DEFAULT_MODEL_PAIR``: the two models compared by default.
* ``calibrated_model(name, market, T=...)``: the model fitted on ``market``.
  GBM is the ATM implied vol of maturity ``T`` (as ``pricing.calibrate_models``),
  Heston and the four others are fitted on the whole surface, with shipped
  parameters for the default market (``_calibration``).
* ``fit_rmse(name)``: the root mean square implied-vol gap of the model on the
  market, in vol (0.01 is one vol point). The default market reads the shipped
  ``SYNTH_<MODEL>_RMSE_IV``. GBM is measured as the app uses it, each maturity
  at its own ATM vol, so its error is the smile it cannot produce.

The market is generated from a Heston truth: Heston and Bates (which nests
Heston) fit it almost exactly, the other models less well, by design.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.core.interfaces import Model
from backend.market.synthetic import SyntheticMarket
from backend.models.gbm import GBMModel
from backend.utils.constants.replication import (
    SYNTH_BATES_RMSE_IV,
    SYNTH_GBM_RMSE_IV,
    SYNTH_HESTON_NANDI_RMSE_IV,
    SYNTH_HESTON_RMSE_IV,
    SYNTH_MARKET_DIGEST,
    SYNTH_MERTON_RMSE_IV,
    SYNTH_NGARCH_Q_RMSE_IV,
)
from streamlit_app.replication.services import _calibration

__all__ = [
    "ALL_MODEL_NAMES",
    "DEFAULT_MODEL_PAIR",
    "KERNEL_KEYS",
    "MODEL_DESCRIPTIONS",
    "calibrated_model",
    "fit_rmse",
]

ALL_MODEL_NAMES: tuple[str, ...] = (
    "GBM",
    "Heston",
    "Merton",
    "Bates",
    "Heston-Nandi",
    "NGARCH-Q",
)
DEFAULT_MODEL_PAIR: tuple[str, str] = ("GBM", "Heston")

# Label -> kernel name of backend.accel (backend.hedging.backtest.kernel_model).
KERNEL_KEYS: dict[str, str] = {
    "GBM": "gbm",
    "Heston": "heston",
    "Merton": "merton",
    "Bates": "bates",
    "Heston-Nandi": "heston_nandi",
    "NGARCH-Q": "ngarch_q",
}

# What each model adds to GBM, in one sentence.
MODEL_DESCRIPTIONS: dict[str, str] = {
    "GBM": (
        "Le modèle de Black-Scholes\u202f: une volatilité constante, sans smile ni sauts, "
        "la référence des autres modèles."
    ),
    "Heston": (
        "Ajoute une variance aléatoire qui revient vers sa moyenne et baisse quand le "
        "sous-jacent monte, d’où le smile et le skew."
    ),
    "Merton": (
        "Ajoute des sauts de prix log-normaux à la diffusion de GBM\u202f: des queues "
        "épaisses et un smile marqué aux maturités courtes."
    ),
    "Bates": (
        "Réunit la variance aléatoire de Heston et les sauts de Merton\u202f: le skew des "
        "maturités longues et les queues épaisses des courtes."
    ),
    "Heston-Nandi": (
        "Un GARCH journalier\u202f: la variance du lendemain réagit au choc du jour, plus "
        "fort à la baisse, avec une formule fermée pour les vanilles."
    ),
    "NGARCH-Q": (
        "Un GARCH journalier non affine\u202f: la variance réagit aux chocs avec une "
        "asymétrie, sans formule fermée, les vanilles se valorisent par Monte-Carlo."
    ),
}

_SHIPPED_RMSE: dict[str, float] = {
    "GBM": SYNTH_GBM_RMSE_IV,
    "Heston": SYNTH_HESTON_RMSE_IV,
    "Merton": SYNTH_MERTON_RMSE_IV,
    "Bates": SYNTH_BATES_RMSE_IV,
    "Heston-Nandi": SYNTH_HESTON_NANDI_RMSE_IV,
    "NGARCH-Q": SYNTH_NGARCH_Q_RMSE_IV,
}


def _check(name: str) -> None:
    if name not in KERNEL_KEYS:
        raise ValueError(
            f"Modèle inconnu «\u00a0{name}\u00a0» (valeurs admises\u202f: {', '.join(ALL_MODEL_NAMES)})."
        )


def calibrated_model(
    name: str, market: SyntheticMarket, *, T: float | None = None
) -> Model:
    """Model ``name`` calibrated on ``market``.

    ``T`` is required for GBM only: its volatility is the ATM implied vol of
    maturity ``T``. The other models are fitted on every quote, memoised per
    market, and shipped for the default market.
    """
    _check(name)
    if name == "GBM":
        if T is None:
            raise ValueError("GBM needs the maturity T: its vol is the ATM IV at T")
        return GBMModel(sigma=market.atm_vol(T))
    if name == "Heston":
        return _calibration.calibrate_heston(market)
    return _calibration.calibrate_model(KERNEL_KEYS[name], market)


def fit_rmse(name: str, market: SyntheticMarket | None = None) -> float:
    """Root mean square IV gap of model ``name`` on ``market``, in vol.

    ``None`` or the default market read the shipped value, any other market is
    calibrated and measured (NGARCH-Q prices its surface by Monte-Carlo).
    """
    _check(name)
    if (
        market is None
        or _calibration.synthetic_market_digest(market) == SYNTH_MARKET_DIGEST
    ):
        return _SHIPPED_RMSE[name]
    if name == "GBM":
        return _calibration.gbm_rmse_iv(market)
    return _calibration.fit_rmse_iv(calibrated_model(name, market), market)
