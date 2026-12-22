"""
Numba kernels of the batched exotic Greeks grid (fallback of the Rust path).

One small ``@njit`` price wrapper per registry family maps a flat parameter
row ``p`` onto the family's existing scalar closed form (the same kernel the
registry adapter closure calls). A generic stencil kernel then applies the
central finite differences of ``backend.engines.exotic._registry.fd_greeks``
to every (spot, column) cell, where a column carries its own maturity,
volatility and parameter row.

The price wrapper reaches the stencil as a first-class function argument, so
Numba compiles one specialisation per family, on its first use only. No
``fastmath`` on the stencil: it must reproduce the per-cell arithmetic.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numba import njit, prange

from backend.engines.exotic.asian_arithmetic import asian_arithmetic_tw_price
from backend.engines.exotic.binary_barrier import binary_barrier_price
from backend.engines.exotic.discrete_barrier import discrete_barrier_price
from backend.engines.exotic.double_barrier import double_barrier_price
from backend.engines.exotic.log_contract import log_contract_price, log_option_price
from backend.engines.exotic.partial_barrier import partial_time_barrier_price
from backend.engines.exotic.power_ext import capped_power_price, powered_price
from backend.engines.exotic.supershare import supershare_price

# Number of Greeks per cell: price, delta, gamma, vega, theta, rho.
N_FIRST_ORDER = 6
# Width of a parameter row (double barrier: 7 contract terms + series length).
N_PARAMS = 8


# =============================================================================
# Price wrappers: (S, sigma, T, r, q, p) -> price, one per registry family
# =============================================================================


@njit(cache=True)
def _price_double_barrier(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return double_barrier_price(
        s, p[0], p[1], p[2], t, r, q, sigma, p[3] != 0.0, p[4] != 0.0, p[5], p[6]
    )


@njit(cache=True)
def _price_discrete_barrier(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return discrete_barrier_price(
        s,
        p[0],
        p[1],
        t,
        r,
        q,
        sigma,
        p[2] != 0.0,
        p[3] != 0.0,
        p[4] != 0.0,
        int(p[5]),
        p[6],
    )


@njit(cache=True)
def _price_partial_barrier(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return partial_time_barrier_price(s, p[0], p[1], p[2], t, r, q, sigma, int(p[3]))


@njit(cache=True)
def _price_binary_barrier(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return binary_barrier_price(s, p[0], p[1], p[2], t, r, q, sigma, int(p[3]))


@njit(cache=True)
def _price_supershare(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return supershare_price(s, p[0], p[1], t, r, q, sigma)


@njit(cache=True)
def _price_powered(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return powered_price(s, p[0], t, r, q, sigma, int(p[1]), p[2] != 0.0)


@njit(cache=True)
def _price_capped_power(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return capped_power_price(s, p[0], t, r, q, sigma, p[1], p[2], p[3] != 0.0)


@njit(cache=True)
def _price_log_contract(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return log_contract_price(s, p[0], t, r, q, sigma)


@njit(cache=True)
def _price_log_option(s, sigma, t, r, q, p):  # pragma: no cover - njit
    return log_option_price(s, p[0], t, r, q, sigma)


@njit(cache=True)
def _price_arithmetic_asian(s, sigma, t, r, q, p):  # pragma: no cover - njit
    # Fresh option (p[2] == 0): the realized average tracks the bumped spot,
    # exactly as the registry adapter closure does.
    sa = p[2] if p[2] > 0.0 else s
    return asian_arithmetic_tw_price(s, sa, p[0], t, p[1], r, q, sigma, p[3] != 0.0)


# =============================================================================
# Finite-difference stencil over a (spot, column) grid
# =============================================================================


def _fd_grid(
    price_fn, spots, taus, sigmas, params, r, q, ds_rel, dv, dt, dr, sigma_floor
):
    """First-order Greeks ``(n, m, 6)`` of one family over the spot ladder.

    Compiled twice (below): parallel over spots for the kernel-bound families,
    serial for the cheap ones, whose parallel twin costs more JIT on the first
    call than it saves per 2D chain (exotic_grid.md). ``prange`` is a plain
    ``range`` in the serial build.

    No ``cache=True``: the first-class ``price_fn`` type is not stable across
    processes, so every process would miss the cache and append a new entry.
    """
    n = spots.shape[0]
    m = taus.shape[0]
    out = np.zeros((n, m, 6))
    for i in prange(n):
        s0 = spots[i]
        if s0 <= 0.0:
            continue
        d_s = s0 * ds_rel
        for j in range(m):
            t0 = taus[j]
            sig0 = sigmas[j]
            if t0 <= 0.0 or sig0 <= 0.0:
                continue
            p = params[j]
            sig_dn = max(sig0 - dv, sigma_floor)
            has_theta = dt < t0
            price = price_fn(s0, sig0, t0, r, q, p)
            p_up = price_fn(s0 + d_s, sig0, t0, r, q, p)
            p_dn = price_fn(s0 - d_s, sig0, t0, r, q, p)
            p_vu = price_fn(s0, sig0 + dv, t0, r, q, p)
            p_vd = price_fn(s0, sig_dn, t0, r, q, p)
            p_ru = price_fn(s0, sig0, t0, r + dr, q, p)
            p_rd = price_fn(s0, sig0, t0, r - dr, q, p)
            out[i, j, 0] = price
            out[i, j, 1] = (p_up - p_dn) / (2.0 * d_s)
            out[i, j, 2] = (p_up - 2.0 * price + p_dn) / (d_s * d_s)
            out[i, j, 3] = (p_vu - p_vd) / (2.0 * dv) / 100.0
            if has_theta:
                out[i, j, 4] = price_fn(s0, sig0, t0 - dt, r, q, p) - price
            out[i, j, 5] = (p_ru - p_rd) / (2.0 * dr) / 100.0
    return out


fd_grid_parallel = njit(parallel=True)(_fd_grid)
fd_grid_serial = njit(_fd_grid)

# Family code -> njit price wrapper. Codes are shared with the Rust kernel.
PRICE_WRAPPERS: dict[int, Callable[..., float]] = {
    0: _price_double_barrier,
    1: _price_discrete_barrier,
    2: _price_partial_barrier,
    3: _price_binary_barrier,
    4: _price_supershare,
    5: _price_powered,
    6: _price_capped_power,
    7: _price_log_contract,
    8: _price_log_option,
    9: _price_arithmetic_asian,
}
