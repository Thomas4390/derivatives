"""
Replication-App Constants
=========================

Integer identifiers and numerical floors shared by the reference Numba kernels
(``backend.accel.numba_kernels``), their Rust twin and the JAX payoff. Every
implementation must use these exact values.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import Final

# --- note kinds (``NoteSpec.kind_id``) ---
NOTE_KIND_PHOENIX: Final[int] = 0
NOTE_KIND_REVERSE_CONVERTIBLE: Final[int] = 1
NOTE_KIND_CAPITAL_PROTECTED: Final[int] = 2

NOTE_KIND_IDS: Final[dict[str, int]] = {
    "phoenix": NOTE_KIND_PHOENIX,
    "reverse_convertible": NOTE_KIND_REVERSE_CONVERTIBLE,
    "capital_protected": NOTE_KIND_CAPITAL_PROTECTED,
}

# --- adjusted-return (AR) / decrement index modes (``NoteSpec.decrement_mode``) ---
DECREMENT_NONE: Final[int] = 0
DECREMENT_PERCENT: Final[int] = 1
DECREMENT_POINTS: Final[int] = 2

DECREMENT_MODE_IDS: Final[dict[str, int]] = {
    "none": DECREMENT_NONE,
    "percent": DECREMENT_PERCENT,
    "points": DECREMENT_POINTS,
}

# --- model identifiers (``model`` tuple of the kernels) ---
MODEL_GBM: Final[int] = 0
MODEL_HESTON: Final[int] = 1

# --- B1 kernels ---
# Jump-diffusion and daily GARCH models of the kernels (Rust twin 0.3.0).
MODEL_MERTON: Final[int] = 2
MODEL_BATES: Final[int] = 3
MODEL_HESTON_NANDI: Final[int] = 4
MODEL_NGARCH_Q: Final[int] = 5
# The GARCH models are daily: their grid step must be 1 / 252 year to
# GARCH_KERNEL_DT_ATOL, and ``var_stop`` annualises the daily ``h`` with it.
GARCH_KERNEL_STEPS_PER_YEAR: Final[int] = 252
GARCH_KERNEL_DT_ATOL: Final[float] = 1e-9
# Cap of the Poisson inversion (jumps in one step). Reached only when
# Phi(z) rounds to 1, never for a realistic intensity times step.
MERTON_MAX_JUMPS_PER_STEP: Final[int] = 200

MODEL_IDS: Final[dict[str, int]] = {
    "gbm": MODEL_GBM,
    "heston": MODEL_HESTON,
    "merton": MODEL_MERTON,
    "bates": MODEL_BATES,
    "heston_nandi": MODEL_HESTON_NANDI,
    "ngarch_q": MODEL_NGARCH_Q,
}

# Number of parameters each model expects in its ``np.ndarray``:
# GBM ``[sigma]``, Heston ``[v0, kappa, theta, alpha, rho]``, Merton
# ``[sigma, lam, mu_j, sigma_j]``, Bates ``[v0, kappa, theta, alpha, rho, lam,
# mu_j, sigma_j]``, Heston-Nandi and NGARCH-Q ``[omega, alpha, beta, gamma, h0]``.
MODEL_N_PARAMS: Final[dict[str, int]] = {
    "gbm": 1,
    "heston": 5,
    "merton": 4,
    "bates": 8,
    "heston_nandi": 5,
    "ngarch_q": 5,
}

# Normals consumed per time step: GBM 1, Heston 2 (asset then variance),
# Merton 3 (diffusion, jump count, jump size), Bates 4 (asset, variance, jump
# count, jump size), Heston-Nandi and NGARCH-Q 1.
MODEL_NORMALS_PER_STEP: Final[dict[str, int]] = {
    "gbm": 1,
    "heston": 2,
    "merton": 3,
    "bates": 4,
    "heston_nandi": 1,
    "ngarch_q": 1,
}

# --- per-path RNG seed (splitmix64, see ``backend.accel.numba_kernels``) ---
SPLITMIX64_GAMMA: Final[int] = 0x9E3779B97F4A7C15
SPLITMIX64_MUL1: Final[int] = 0xBF58476D1CE4E5B9
SPLITMIX64_MUL2: Final[int] = 0x94D049BB133111EB

# --- delta hedge ---
# At or below this time to expiry the hedge ratio is frozen (no rebalancing).
DELTA_HEDGE_MIN_TAU: Final[float] = 1e-12

# --- JAX payoffs (``backend.engines.aad.note_payoffs``) ---
# Relative tolerance between ``NoteSpec.obs_df[-1]`` and ``exp(-rate * T)``
# when ``heston_payoff_fn`` checks that its rate matches the spec.
JAX_RATE_CONSISTENCY_RTOL: Final[float] = 1e-12
# Bucket edges may fall short of the horizon by this much (rounding).
JAX_BUCKET_EDGE_ATOL: Final[float] = 1e-12

# --- Synthetic Heston market (backend.market.synthetic) ----------------------

# "Truth" Heston parameters the synthetic surface is generated from. They violate
# the Feller condition (2 kappa theta = 0.15 < alpha^2 = 0.36), as equity-like
# calibrations usually do.
HESTON_TRUTH_V0: Final[float] = 0.04
HESTON_TRUTH_KAPPA: Final[float] = 1.5
HESTON_TRUTH_THETA: Final[float] = 0.05
HESTON_TRUTH_ALPHA: Final[float] = 0.6
HESTON_TRUTH_RHO: Final[float] = -0.7

SYNTH_SPOT: Final[float] = 100.0
SYNTH_RATE: Final[float] = 0.03
SYNTH_DIVIDEND_YIELD: Final[float] = 0.0

# Strikes: 60 % to 140 % of the spot in steps of 10 % (9 strikes, ATM in the middle).
SYNTH_STRIKE_PCT_MIN: Final[int] = 60
SYNTH_STRIKE_PCT_MAX: Final[int] = 140
SYNTH_STRIKE_PCT_STEP: Final[int] = 10

# Maturities: quarterly, 0.25 to 5 years (20 expiries).
SYNTH_MATURITY_STEP: Final[float] = 0.25
SYNTH_N_MATURITIES: Final[int] = 20

# Half bid-ask spread in price: base * spot * (1 + slope |ln(K/S)|) * sqrt(T), floored.
SYNTH_HALF_SPREAD_BASE: Final[float] = 0.002
SYNTH_HALF_SPREAD_SKEW_SLOPE: Final[float] = 2.0
SYNTH_HALF_SPREAD_FLOOR: Final[float] = 0.01

# COS terms: N = 256 matches N = 1024 to ~1e-14 in price on the whole grid
# (N = 128, the pricer default, is only good to ~5e-8).
SYNTH_COS_N: Final[int] = 384

# Price tolerance of the implied-volatility inversion, 1e-4 below the 1e-8 repricing bar.
SYNTH_IV_PRICE_TOL: Final[float] = 1e-12

# --- Term sheet validation (streamlit_app.replication.services.termsheet) ----

# Longest note maturity: the horizon of the synthetic surface (5 years).
TERMSHEET_MAX_MATURITY: Final[float] = SYNTH_MATURITY_STEP * SYNTH_N_MATURITIES

# Capital protection level above this is not a credible note (120 % of notional).
TERMSHEET_MAX_PROTECTION: Final[float] = 1.2

# Same slack as ``ObservationSchedule.from_frequency`` when it tests ``t <= maturity``.
TERMSHEET_OBS_TOLERANCE: Final[float] = 1e-10

# --- Pricing service (streamlit_app.replication.services.pricing) ------------

# Simulation grid: 252 steps per year, so every observation frequency of the term
# sheet (monthly to annual) falls exactly on the grid.
PRICING_STEPS_PER_YEAR: Final[int] = 252

# Base seed of the pricing service. With no variance reduction the engine draws
# its own per-path streams from it, so every call reuses the same normals.
PRICING_SEED: Final[int] = 20261130

# Explicit normals (variance reduction) are drawn and priced in chunks of at most
# this many bytes, so a 5-year Heston note at 256 000 paths stays in memory.
PRICING_CHUNK_BYTES: Final[int] = 64 * 2**20

# Independent Owen scrambles of the Sobol' sequence. The standard error is the
# spread of the replicate means (one scramble alone has no valid sample error).
PRICING_SOBOL_REPLICATES: Final[int] = 16

# convergence_curve caps the Sobol' sample sizes here (normals drawn in Python).
PRICING_SOBOL_MAX_PATHS: Final[int] = 65_536

# Uniforms are clipped to [eps, 1 - eps] before the inverse normal CDF.
PRICING_SOBOL_CLIP: Final[float] = 1e-12

# Two-sided 95 % normal quantile for the confidence interval of the price.
PRICING_Z_95: Final[float] = 1.959963984540054

# Heston calibration on the synthetic surface. The truth violates the Feller
# condition, a soft Feller penalty (weight 10) pushes rho to -1 and misses the
# surface, so the penalty is off. COS terms match the surface generator.
HESTON_CALIB_FELLER_WEIGHT: Final[float] = 0.0
HESTON_CALIB_COS_N: Final[int] = SYNTH_COS_N

# Ruling R32: the Heston calibration of make_synthetic_market() (the default,
# deterministic market), shipped so the app compiles no calibration at startup.
# (v0, kappa, theta, alpha, rho), the output of _calibration.fit_heston. The
# market is recognised by _calibration.synthetic_market_digest(), any other
# market is calibrated.
# tests/replication/test_shipped_heston.py recalibrates and fails on drift.
SYNTH_HESTON_CALIBRATED: Final[tuple[float, float, float, float, float]] = (
    0.039999999978790626,
    1.5000000169943797,
    0.04999999994271935,
    0.6000000034432522,
    -0.7000000000698817,
)
# Decimals kept when hashing the market quotes (robust to last-ulp noise).
SYNTH_DIGEST_DECIMALS: Final[int] = 10
# synthetic_market_digest(make_synthetic_market()), so that recognising the
# default market does not build it a second time.
SYNTH_MARKET_DIGEST: Final[str] = (
    "ab5bd6a9e7a564f25d66e205106df9c40476634c09da2542e608b93345b0a631"
)

# fair_coupon brackets the annual coupon rate in [0, this].
FAIR_COUPON_MAX_RATE: Final[float] = 5.0

# Ruling R31: the Structurer tab shows a preview priced on this many paths, with
# its standard error. The Pricer tab keeps its own default, PRICER_DEFAULT_PATHS.
STRUCTURE_PREVIEW_PATHS: Final[int] = 20_000
# Default path count of the Pricer tab (a power of two, for Sobol'). The
# Structurer caption cites it (ruling R36).
PRICER_DEFAULT_PATHS: Final[int] = 65_536

# --- Sensitivities service (streamlit_app.replication.services.sensitivities) --

# AAD grid: 48 steps per year, a multiple of 12, so monthly to annual observation
# dates stay on the grid. Coarser than the 252/yr pricing grid: a continuously
# monitored knock-in is checked weekly-ish (48/yr) in the Greeks.
SENS_STEPS_PER_YEAR: Final[int] = 48
# Ruling R34: the Heston Greeks compile once on a fixed grid, padded to the
# longest note (TERMSHEET_MAX_MATURITY years at SENS_STEPS_PER_YEAR) with at
# most SENS_MAX_OBS observations (monthly over that maturity), so a new maturity
# or frequency reuses the compiled program.
SENS_MAX_STEPS: Final[int] = round(SENS_STEPS_PER_YEAR * TERMSHEET_MAX_MATURITY)
SENS_MAX_OBS: Final[int] = round(12 * TERMSHEET_MAX_MATURITY)
# Paths of the AAD Greeks (spec benchmark K3 uses 20 000).
SENS_N_PATHS: Final[int] = 20_000
# Default seed of the Greeks (common normals across every bump).
SENS_SEED: Final[int] = 20261130
# Sigmoid width of the smoothed payoff, in performance units (S / S0).
SENS_SMOOTHING_EPS: Final[float] = 0.01
# Relative spot bump of gamma (central difference of the AAD delta). The
# pathwise delta jumps at payoff kinks (CPN strike and cap), so the variance of
# the difference grows like 1 / bump: 1 % keeps it moderate and stays at the
# smoothing width.
SENS_SPOT_BUMP_REL: Final[float] = 0.01
# Central-difference bumps of the Heston parameters (v0, kappa, theta, alpha,
# rho), relative to their calibrated values, on the pricer's normals:
# dV/dtheta, d2V/dv0^2 and d2V/dS dv0. The pathwise (AAD) dV/dtheta of the
# full-truncation scheme has heavy tails (see
# streamlit_app.replication.services._sens_heston). v0 takes half its value:
# d2V/dv0^2 is a second difference and smaller bumps leave it noise-dominated
# (on the 5-year CPN, 20 000 paths: about +-1000 at 5 %, +-10 at 50 %, against
# -9.5 by COS). The rho bump is also capped at half the distance to +-1.
SENS_HESTON_PARAM_BUMPS_REL: Final[tuple[float, ...]] = (0.5, 0.04, 0.1, 0.04, 0.04)
# Numerical rank: singular values above this fraction of the largest one.
SENS_RANK_RTOL: Final[float] = 1e-8
# Benchmark AAD vs finite differences: 52 steps per year (at least one step per
# bucket for 52 buckets), central vol bump, best of this many warm repeats.
SENS_BENCH_STEPS_PER_YEAR: Final[int] = 52
SENS_BENCH_VOL_BUMP: Final[float] = 0.01
SENS_BENCH_REPEATS: Final[int] = 3

# --- Digital scene (cash-or-nothing call, GBM) ---
DIGITAL_SPOT: Final[float] = 100.0
DIGITAL_STRIKE: Final[float] = 100.0
DIGITAL_MATURITY: Final[float] = 1.0
DIGITAL_SIGMA: Final[float] = 0.20
DIGITAL_RATE: Final[float] = 0.03
DIGITAL_N_STEPS: Final[int] = 12
DIGITAL_N_PATHS: Final[int] = 200_000
# Central finite-difference spot bump, relative.
DIGITAL_FD_BUMP_REL: Final[float] = 0.01
# Standard errors by batch means: the paths are split into this many equal
# blocks (antithetic pairs kept together), each block gives one estimate.
SENS_SE_BLOCKS: Final[int] = 20
# Benchmark: central vol bump of the finite differences of the smoothed JAX
# payoff that max_abs_diff compares the AAD with (same function, same normals,
# so only truncation O(h^2) and rounding O(1e-16 V / h) remain).
SENS_BENCH_SMOOTH_FD_BUMP: Final[float] = 1e-4

# --- Hedging (backend.hedging) ---
# Bucket matching defaults. The objective is dimensionless (see
# backend.hedging.optimizer): the ridge weighs each quantity times its column
# norm relative to the target norm, and the cost term is the total half-spread
# cost in units of the target's P&L when every bucket moves by HEDGE_COST_VOL_REF
# against the desk (HEDGE_COST_VOL_REF times the L1 norm of the target), squared.
# 3 vol points is a typical one-month move of implied vol. With the defaults the
# presets end with 3 % to 24 % of their bucket norm unhedged for a set-up cost of
# 0.05 to 0.85 % of notional (task-8 report). 1 vol point made the cost dominate
# (25 % to 50 % left), the cost of a full hedge being close to that P&L.
HEDGE_RIDGE: Final[float] = 1e-3
HEDGE_COST_WEIGHT: Final[float] = 1.0
HEDGE_MAX_INSTRUMENTS: Final[int] = 8
HEDGE_COST_VOL_REF: Final[float] = 0.03
# Generalised least squares: bucket standard errors are floored at this fraction
# of the largest one (GBM buckets beyond the note maturity have SE exactly 0).
HEDGE_SE_FLOOR_REL: Final[float] = 0.01
# Scaled quantities below this fraction of the largest one count as zero.
HEDGE_QTY_ZERO_TOL: Final[float] = 1e-10
# Derman-Ergener-Kani: barrier error evaluated on this many points per interval
# between consecutive replicating maturities. Spot of the case study.
DEK_ERROR_POINTS_PER_INTERVAL: Final[int] = 16
DEK_SPOT: Final[float] = 100.0
# Delta-hedge rebalancing study: daily grid, fixed seed.
REBAL_STEPS_PER_YEAR: Final[int] = 252
REBAL_SEED: Final[int] = 20261130

# --- Backtest, stress and model risk (backend.hedging.backtest) ---
# Book replay: 20 000 paths, seed 11 (task-9 brief), on the pricing grid
# (PRICING_STEPS_PER_YEAR) so that a continuously monitored knock-in is checked
# daily, exactly as in the price the note was sold at.
BACKTEST_N_PATHS: Final[int] = 20_000
BACKTEST_SEED: Final[int] = 11
# min_variance hedges are fitted in-sample on their paths: the model-risk service
# fits them on this seed, never the replay seed, so the backtest is out of sample.
BACKTEST_FIT_SEED: Final[int] = 20261201
# Reported quantiles of the P&L and VaR / CVaR confidence levels.
BACKTEST_QUANTILES: Final[tuple[float, ...]] = (0.01, 0.05, 0.5, 0.95, 0.99)
BACKTEST_VAR_LEVELS: Final[tuple[float, ...]] = (0.95, 0.99)
# Stress repricing of the note by Monte-Carlo, common normals before / after.
STRESS_N_PATHS: Final[int] = 20_000
STRESS_SEED: Final[int] = 20261130
# Relative spot bump of the static note delta (central difference, same normals).
STRESS_DELTA_BUMP_REL: Final[float] = 0.01
# Heston skew mapping: slope of the implied vol in ln K measured between these
# strikes (fractions of the spot) at the note maturity, rho moved by a central
# difference of that slope with this step, and kept inside +-STRESS_RHO_MAX.
STRESS_SKEW_STRIKES: Final[tuple[float, float]] = (0.9, 1.1)
STRESS_RHO_FD_STEP: Final[float] = 0.02
STRESS_RHO_MAX: Final[float] = 0.999
# Shocked vols (GBM sigma, quoted IVs, Heston sqrt(v0) and sqrt(theta)) floored here.
STRESS_VOL_FLOOR: Final[float] = 1e-4

# --- Pedagogical surfaces (Task 15b, streamlit_app.replication.services.surfaces) ---

# Note value V(S, tau): spot axis from 50 % to 130 % of the fixing S0 in steps of
# 5 %, so the barriers of the presets (60 %, 70 %, 100 %) are grid columns.
SURFACE_SPOT_MIN: Final[float] = 0.50
SURFACE_SPOT_MAX: Final[float] = 1.30
SURFACE_N_SPOTS: Final[int] = 17
# Remaining-time axis: this many nodes from one grid step to the maturity.
SURFACE_N_TAUS: Final[int] = 12
# Grid of the surface: the Greeks grid (48 steps per year, a multiple of 12), so
# the remaining observation dates fall on grid steps for every node of tau.
SURFACE_STEPS_PER_YEAR: Final[int] = SENS_STEPS_PER_YEAR
# Preview size (ruling R31 style): one set of normals for the whole grid
# (common random numbers), cold in well under 3 s on 2 threads.
SURFACE_N_PATHS: Final[int] = 8_192
SURFACE_SEED: Final[int] = PRICING_SEED

# Stress sliders of the Backtester and the combined stress grid: the grid spans
# exactly the slider ranges, STRESS_GRID_N points per axis (0 in the middle).
STRESS_VOL_RANGE_PTS: Final[int] = 10
STRESS_SKEW_RANGE_PTS: Final[int] = 40
STRESS_SPOT_RANGE_PCT: Final[int] = 30
STRESS_GRID_N: Final[int] = 9
# The grid reprices the note 81 times on the pricing grid: a preview size, with
# the standard error of each cell stated (the 1-D table keeps STRESS_N_PATHS).
# 4 096 paths took 2.8 to 4.1 s cold on 2 threads for the 5-year CPN under
# Heston (load 26 to 35), 2 048 take 1.6 s (Task 15b report).
STRESS_GRID_PATHS: Final[int] = 2_048
# Time-animated 3D combined stress grid in the Backtester tab.
STRESS_ANIM_MAX_FRAMES: Final[int] = 14
STRESS_ANIM_PATHS: Final[int] = 2_048

# --- A1 issuer funding ---

# Funding spread of the issuer over the risk-free rate, 100 bp. The estimated
# value of a note discounts its cash flows at this funding rate, not at the
# risk-free rate. The CSA (Staff Notice 44-305, 2015) asks for the estimated
# value on the cover page of a structured note prospectus. The SEC letter of
# 2012 to issuers notes that this value may rest on the issuer's internal
# funding rate, below its secondary-market credit spread.
ISSUER_FUNDING_SPREAD_DEFAULT: Final[float] = 0.010
# Range and step of the Structurer field, in basis points.
ISSUER_FUNDING_SPREAD_MAX_BP: Final[int] = 300
ISSUER_FUNDING_SPREAD_STEP_BP: Final[int] = 10
# Investor view: PRIIPs-style scenarios (unfavourable, moderate, favourable) are
# these percentiles of the simple annualised return, and the histogram of that
# return has about this many bins.
INVESTOR_SCENARIO_PERCENTILES: Final[tuple[float, float, float]] = (10.0, 50.0, 90.0)
INVESTOR_HIST_BINS: Final[int] = 60
# A path loses capital when its redemption falls below the notional by more than
# this relative tolerance (the undiscounting round trip is not exact).
INVESTOR_LOSS_TOL: Final[float] = 1e-9
# --- B2 calibrated models ---
# Vectorised repricing of a vanilla from the state (S, var, tau) of each path
# (backend.hedging.vanilla_state). COS: this many terms, a window of
# REPRICE_COS_L standard deviations of the log-return around its mean, the
# window widths rounded up to powers of REPRICE_COS_WIDTH_RATIO so that paths
# share their frequencies, and paths priced by blocks of REPRICE_COS_CHUNK.
REPRICE_COS_N: Final[int] = 512
REPRICE_COS_L: Final[float] = 16.0
REPRICE_COS_WIDTH_RATIO: Final[float] = 2.0**0.25
REPRICE_COS_CHUNK: Final[int] = 4_096
# Frequency step of the numerical first two cumulants of the log-return.
REPRICE_CUMULANT_DU: Final[float] = 1e-3
# Merton series: terms kept until the Poisson tail falls below this mass.
REPRICE_MERTON_TAIL: Final[float] = 1e-14

# Calibration of Merton, Bates, Heston-Nandi and NGARCH-Q on every quote of the
# synthetic market (streamlit_app/replication/services/_calibration.py), with
# the backend calibrators. One start each: the seeded start already sits in the
# right basin. Bates runs without the Feller penalty, as Heston
# (HESTON_CALIB_FELLER_WEIGHT): the truth violates it. NGARCH-Q follows the
# policy of the calibration app (single seeded start, budget floor, polish).
CALIB_N_RESTARTS: Final[int] = 1
NGARCH_CALIB_N_PATHS: Final[int] = 20_000
NGARCH_CALIB_MC_SEED: Final[int] = 12_345
NGARCH_CALIB_MAX_NFEV: Final[int] = 300
NGARCH_CALIB_POLISH_NFEV: Final[int] = 100
# Fit error of NGARCH-Q: its surface priced by Monte-Carlo on a fresh seed.
NGARCH_RMSE_N_PATHS: Final[int] = 40_000
NGARCH_RMSE_SEED: Final[int] = 2_027

# Shipped calibrations of make_synthetic_market(), bound to SYNTH_MARKET_DIGEST
# (as SYNTH_HESTON_CALIBRATED): the output of _calibration.fit_<model>, in the
# order of the model fields. tests/replication/test_shipped_models.py refits
# and fails on drift.
# Merton (sigma, lam, alpha_j, sigma_j): a low diffusion vol and rare large
# down jumps mimic the Heston skew.
SYNTH_MERTON_CALIBRATED: Final[tuple[float, ...]] = (
    0.11905232984926326,
    0.12022977836015293,
    -0.49217784598626824,
    0.28884991288973966,
)
# Bates (v0, kappa, theta, alpha, rho, lam, alpha_j, sigma_j): Bates nests
# Heston and recovers the truth, lam sits on its lower bound (0.001) and the
# jump size is then unidentified.
SYNTH_BATES_CALIBRATED: Final[tuple[float, ...]] = (
    0.039996279224834896,
    1.5019794206023338,
    0.04999823343122796,
    0.6006501482543212,
    -0.7000651009663739,
    0.0010000499809208665,
    -0.0027148606787502083,
    0.010758288313894424,
)
# Heston-Nandi (omega, alpha, beta, gamma, h0), per trading day. Beta, gamma and
# h0 are bounded so variance stays persistent on up-moves and all 180 quotes
# price cleanly with finite implied vols and a full-rank Jacobian.
SYNTH_HESTON_NANDI_CALIBRATED: Final[tuple[float, ...]] = (
    1.000000000000028e-09,
    3.2875192746232927e-06,
    0.82,
    219.9999999999996,
    0.00013207877350224616,
)
# NGARCH-Q (omega, alpha, beta, gamma, h0), per trading day. The initial
# variance h0 is bounded around the shortest-maturity ATM implied variance so
# it stays consistent with short-term market vol (about 20 % annualised vol).
SYNTH_NGARCH_Q_CALIBRATED: Final[tuple[float, ...]] = (
    2.3956356661528547e-06,
    0.06772172103549869,
    0.6987090634353859,
    1.8237569422195001,
    0.0001600340520431602,
)
# Fit error of each model on the default market, root mean square IV gap in vol
# (_calibration.fit_rmse_iv, GBM: _calibration.gbm_rmse_iv).
SYNTH_GBM_RMSE_IV: Final[float] = 0.04681441013419469
SYNTH_HESTON_RMSE_IV: Final[float] = 1.375292859590e-08
SYNTH_MERTON_RMSE_IV: Final[float] = 0.018427169943551463
SYNTH_BATES_RMSE_IV: Final[float] = 1.682716946549e-05
SYNTH_HESTON_NANDI_RMSE_IV: Final[float] = 0.02548194590046187
SYNTH_NGARCH_Q_RMSE_IV: Final[float] = 0.01425182111850002
# --- C4 optimizer trace ---
# KKT tolerance of the cold-start BVLS replay, the default of lsq_linear.
HEDGE_TRACE_BVLS_TOL: Final[float] = 1e-10

# --- Animated 3D scenario Greeks (streamlit_app.replication.services.greeks_3d) ---
# Preview MC size (even for antithetic CRN), time/vol/spot grids for the
# animated (Spot x dVol -> Greek, played over time t) surfaces in Mesurer.
GREEKS_3D_N_PATHS: Final[int] = 8_192
GREEKS_3D_SEED: Final[int] = SENS_SEED
GREEKS_3D_STEPS_PER_YEAR: Final[int] = SURFACE_STEPS_PER_YEAR
GREEKS_3D_SPOT_STEP_PCT: Final[float] = 2.5
GREEKS_3D_DVOL_MIN_PTS: Final[float] = -8.0
GREEKS_3D_DVOL_MAX_PTS: Final[float] = 12.0
GREEKS_3D_DVOL_STEP_PTS: Final[float] = 2.0
GREEKS_3D_MAX_FRAMES: Final[int] = 16
GREEKS_3D_GAMMA_CLIP_PCTL: Final[float] = 98.0

# --- Pricing 3D model-risk surface (streamlit_app.replication.services.model_risk_surface) ---
# Daily-grid (252 steps/yr) coupled-CRN MC preview for ΔV(S, τ) = V_B - V_A and
# multi-model dispersion (max - min) in the Pricer tab.
MODEL_RISK_SURFACE_N_PATHS: Final[int] = 4_096
MODEL_RISK_SURFACE_N_TAUS: Final[int] = 16
MODEL_RISK_SURFACE_SEED: Final[int] = 202604
MODEL_RISK_SURFACE_SPOT_STEP_PCT: Final[float] = 2.5

# --- Dynamic anatomy evolution (streamlit_app.replication.services.anatomy_evolution) ---
# Daily-grid (252 steps/yr) antithetic CRN preview for the time-animated
# anatomy equation, issuer cascade and funding balance in Structurer.
ANATOMY_ANIM_N_PATHS: Final[int] = 16_384
ANATOMY_ANIM_SEED: Final[int] = PRICING_SEED
ANATOMY_ANIM_MAX_INTERIOR_FRAMES: Final[int] = 15
ANATOMY_ANIM_SPOT_MIN_PCT: Final[float] = 20.0
ANATOMY_ANIM_SPOT_MAX_PCT: Final[float] = 180.0
ANATOMY_ANIM_SPOT_STEP_PCT: Final[float] = 5.0
