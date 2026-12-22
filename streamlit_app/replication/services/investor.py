"""
Investor view of a note
=======================

Pure service (no Streamlit): what the buyer of the note receives, path by path,
on the normals of ``pricing.price`` (same model, grid, seed and engine).

The note is simulated with a ``NoteSpec`` built at ``rate=0``: every
``obs_df`` is one, so the engine returns undiscounted coupons and undiscounted
call redemptions. The redemption of a note alive at maturity is still paid
with ``exp(-r T)`` by the engine (it uses the drift rate), so it is scaled back
by ``exp(r T)``. Per path:

- life ``stop_step * dt``, the call date or the maturity,
- redemption: the capital repaid, the flows minus the coupons,
- simple annualised return ``(flows / notional - 1) / life``.

Each path ends in one of three outcomes: called at an observation date, repaid
at par (or above, for a capital protected note) at maturity, or repaid with a
capital loss at maturity. Their probabilities sum to one.

The paths follow the risk-neutral measure (drift at the risk-free rate). For an
equity index that is a prudent assumption: the real-world drift carries a risk
premium, so losses are likely overstated and returns understated.

The summary follows the PRIIPs key information document: three performance
scenarios (unfavourable, moderate, favourable) read as percentiles of the
annualised return (``INVESTOR_SCENARIO_PERCENTILES``).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from backend.accel.note_spec import note_spec_from_product
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    INVESTOR_HIST_BINS,
    INVESTOR_LOSS_TOL,
    INVESTOR_SCENARIO_PERCENTILES,
    PRICING_SEED,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.services._pricing_mc import simulate
from streamlit_app.replication.services.pricing import (
    SERVICE_DEFAULT_PATHS,
    _simulation,
)
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = ["SCENARIO_NAMES", "InvestorView", "investor_view"]

SCENARIO_NAMES: tuple[str, ...] = ("Défavorable", "Médian", "Favorable")


@dataclasses.dataclass(frozen=True)
class InvestorView:
    """What the investor receives, summarised over the paths.

    Returns and losses are fractions (0.08 is 8 %), lives in years.

    Attributes
    ----------
    model : str
        ``"GBM"`` or ``"Heston"``.
    n_paths : int
        Paths simulated.
    expected_life : float
        Mean life of the note, call date or maturity.
    call_probability : float
        Probability of an early call.
    mean_annual_return : float
        Mean simple annualised return.
    loss_probability : float
        Probability that the capital repaid falls below the notional.
    mean_loss_given_loss : float
        Mean capital loss, as a fraction of the notional, over the losing paths
        (NaN when no path loses).
    scenarios : dict[str, float]
        ``SCENARIO_NAMES`` to the matching percentile of the annualised return.
    hist_edges : np.ndarray
        Bin edges of the annualised return, zero among them.
    hist_shares : np.ndarray
        Share of the paths in each bin (sums to one).
    call_times : np.ndarray
        Observation dates of the note, in years.
    call_prob_by_date : np.ndarray
        Probability of a call at each of ``call_times`` (sums to
        ``call_probability``).
    par_probability : float
        Probability that the note lives to maturity and repays its capital
        without loss. With the calls and ``loss_probability`` it sums to one.
    """

    model: str
    n_paths: int
    expected_life: float
    call_probability: float
    mean_annual_return: float
    loss_probability: float
    mean_loss_given_loss: float
    scenarios: dict[str, float]
    hist_edges: np.ndarray
    hist_shares: np.ndarray
    call_times: np.ndarray
    call_prob_by_date: np.ndarray
    par_probability: float


def _edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """About ``n_bins`` equal bins over ``values``.

    Every edge is a multiple of the width, so zero is an edge whenever the
    values straddle it: the loss zone is made of whole bins.
    """
    lo, hi = float(values.min()), float(values.max())
    width = (hi - lo) / n_bins if hi > lo else max(abs(hi), 1e-3) / n_bins
    first = math.floor(lo / width)
    if first * width > lo:  # rounding of the division
        first -= 1
    last = max(math.ceil(hi / width), first + 1)
    if last * width < hi:
        last += 1
    return width * np.arange(first, last + 1, dtype=np.float64)


def investor_view(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    n_paths: int = SERVICE_DEFAULT_PATHS,
    seed: int = PRICING_SEED,
) -> InvestorView:
    """Life, return and capital-loss profile of ``ts`` for its buyer."""
    sim = _simulation(ts, market, model_name)
    spec = note_spec_from_product(ts.build_note(), sim.n_steps, 0.0)
    samples = simulate([spec], sim, n_paths, seed, frozenset())

    notional = ts.notional
    capital = samples.pv[0] - samples.coupon_pv
    capital = np.where(samples.called, capital, capital * math.exp(sim.r * sim.T))
    flows = capital + samples.coupon_pv
    life = samples.stop_step * (sim.T / sim.n_steps)
    annual = (flows / notional - 1.0) / life

    lost = capital < notional * (1.0 - INVESTOR_LOSS_TOL)
    loss_probability = float(lost.mean())
    mean_loss = (
        float(((notional - capital[lost]) / notional).mean())
        if lost.any()
        else math.nan
    )
    early_called = samples.called & (samples.stop_step < sim.n_steps)
    times = np.asarray(
        ts.build_note().observation_schedule.times, dtype=np.float64
    )
    steps = spec.obs_steps
    call_by_date = np.array(
        [float((early_called & (samples.stop_step == int(s))).mean()) for s in steps],
        dtype=np.float64,
    )
    percentiles = np.percentile(annual, INVESTOR_SCENARIO_PERCENTILES)
    edges = _edges(annual, INVESTOR_HIST_BINS)
    counts, _ = np.histogram(annual, bins=edges)
    logger.debug(
        "%s %s investor view: life %.2f y, loss %.3f",
        ts.kind,
        model_name,
        float(life.mean()),
        loss_probability,
    )
    return InvestorView(
        model=model_name,
        n_paths=samples.n_paths,
        expected_life=float(life.mean()),
        call_probability=float(early_called.mean()),
        mean_annual_return=float(annual.mean()),
        loss_probability=loss_probability,
        mean_loss_given_loss=mean_loss,
        scenarios=dict(zip(SCENARIO_NAMES, map(float, percentiles), strict=True)),
        hist_edges=edges,
        hist_shares=counts / counts.sum(),
        call_times=times,
        call_prob_by_date=call_by_date,
        par_probability=float((~early_called & ~lost).mean()),
    )
