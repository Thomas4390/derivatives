"""
Hedging of structured notes: vanilla hedge optimizer (bucket matching and
minimum variance), optimizer convergence trace, Derman-Ergener-Kani static
replication of a knock-in put, the delta-hedge rebalancing study, state-based
vanilla repricing, combined stress grid, and the residual P&L backtest and
stress (``backend.hedging.backtest``). Sign convention and objective in
``backend.hedging.optimizer``.
"""

from __future__ import annotations

from backend.hedging import stress_grid
from backend.hedging._repricing import (
    VOL_FLOOR,
    heston_skew_shift,
    heston_vol_shift,
    ngarch_vanilla_prices,
    quoted_iv_or,
    start_variance,
    vanilla_deltas,
    vanilla_price_grid,
    vanilla_prices,
    vol_shifted,
)
from backend.hedging.backtest import (
    SHIFTED_FAMILIES,
    SHOCK_NAMES,
    BacktestResult,
    book_payoffs_with_market_spot,
    grid_steps,
    kernel_model,
    note_delta,
    note_values,
    run_backtest,
    shift_first_step,
    stress,
)
from backend.hedging.delta_hedge import rebalancing_study
from backend.hedging.dynamic_stress import (
    DynamicStressGridValues,
    dynamic_stress_grid,
    stress_elapsed_steps,
)
from backend.hedging.optimizer import (
    HedgeInstrument,
    HedgePortfolio,
    hedge_universe,
    instrument_steps,
    match_buckets,
    min_variance,
)
from backend.hedging.optimizer_trace import OptimizerStep, trace_match_buckets
from backend.hedging.static_replication import dek_replication
from backend.hedging.stress_grid import (
    StressGridValues,
)
from backend.hedging.stress_grid import (
    stress_grid as compute_stress_grid,
)
from backend.hedging.vanilla_state import (
    VanillaValues,
    conditional_value_regression,
    vanilla_values,
)

__all__ = [
    "SHIFTED_FAMILIES",
    "SHOCK_NAMES",
    "VOL_FLOOR",
    "BacktestResult",
    "DynamicStressGridValues",
    "HedgeInstrument",
    "HedgePortfolio",
    "OptimizerStep",
    "StressGridValues",
    "VanillaValues",
    "book_payoffs_with_market_spot",
    "compute_stress_grid",
    "conditional_value_regression",
    "dek_replication",
    "dynamic_stress_grid",
    "grid_steps",
    "hedge_universe",
    "heston_skew_shift",
    "heston_vol_shift",
    "instrument_steps",
    "kernel_model",
    "match_buckets",
    "min_variance",
    "ngarch_vanilla_prices",
    "note_delta",
    "note_values",
    "quoted_iv_or",
    "rebalancing_study",
    "run_backtest",
    "shift_first_step",
    "start_variance",
    "stress",
    "stress_elapsed_steps",
    "stress_grid",
    "trace_match_buckets",
    "vanilla_deltas",
    "vanilla_price_grid",
    "vanilla_prices",
    "vanilla_values",
    "vol_shifted",
]
