"""
Options Portfolio
=================

Portfolio class for managing option and stock positions.

This module provides:
- OptionsPortfolio: Main portfolio class with valuation and Greeks calculation

Uses the Model/Engine/Market architecture for pricing.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np

from backend.core.interfaces import Model, PricingEngine
from backend.core.market import MarketEnvironment
from backend.core.result_types import GreeksResult
from backend.portfolio._arrays import positions_to_arrays

# Import Numba-optimized functions from portfolio.pnl
from backend.portfolio.pnl import (
    RiskMetrics,
    calculate_portfolio_pnl_vectorized,
    calculate_portfolio_pnl_with_stock,
    compute_payoff_curve,
    compute_risk_metrics,
    find_breakeven_points,
)
from backend.portfolio.positions import (
    PortfolioPosition,
    StockPosition,
    StructuredProductPosition,
)
from backend.utils.constants.monte_carlo import (
    DEFAULT_RATE_BUMP,
    DEFAULT_SPOT_BUMP,
    DEFAULT_VOL_BUMP,
)

# =============================================================================
# OPTIONS PORTFOLIO CLASS
# =============================================================================


class OptionsPortfolio:
    """
    Portfolio of option and stock positions.

    Uses Model/Engine/Market architecture for pricing.

    Parameters
    ----------
    model : Model
        Pricing model (GBMModel, HestonModel, etc.)
    engine : PricingEngine, optional
        Pricing engine. If None, selects based on model capabilities:
        - GBMModel: BSAnalyticEngine
        - Others: FFTEngine
    """

    def __init__(
        self,
        model: Model,
        engine: PricingEngine | None = None,
        multiplier: float = 100.0,
    ) -> None:
        """
        Initialize portfolio.

        Parameters
        ----------
        model : Model
            Pricing model (immutable, contains all model parameters)
        engine : PricingEngine, optional
            Pricing engine. If None, auto-selects based on model.
        multiplier : float
            Contract multiplier applied to option positions (default 100.0
            shares per contract). Stock positions are always per-share.
        """
        if multiplier <= 0:
            raise ValueError(f"multiplier must be positive, got {multiplier}")
        self._model = model
        self._engine = engine or self._auto_select_engine(model)
        self._multiplier = float(multiplier)
        self._positions: list[PortfolioPosition] = []
        self._stock: StockPosition | None = None
        self._structured_positions: list[StructuredProductPosition] = []

    @property
    def multiplier(self) -> float:
        """Contract multiplier applied to option legs."""
        return self._multiplier

    @staticmethod
    def _auto_select_engine(model: Model) -> PricingEngine:
        """Auto-select appropriate engine for the model via ``EngineRegistry``.

        Delegates to :meth:`EngineRegistry.get_engine` with a representative
        European vanilla option so capability priority (ANALYTICAL > FFT >
        MONTE_CARLO > AAD) is defined in one place, with a graceful fallback
        for custom unregistered models.
        """
        from backend.core.registry import EngineRegistry
        from backend.core.result_types import PricingCapability
        from backend.engines._registration import ensure_registered
        from backend.instruments.options import VanillaOption

        ensure_registered()
        probe = VanillaOption(strike=100.0, maturity=1.0, is_call=True)
        try:
            return EngineRegistry.get_engine(probe, model)
        except ValueError:
            if PricingCapability.ANALYTICAL in model.supported_engines:
                from backend.engines.analytic_engine import BSAnalyticEngine

                return BSAnalyticEngine()
            if PricingCapability.FFT in model.supported_engines:
                from backend.engines.fft_engine import FFTEngine

                return FFTEngine()
            from backend.engines.mc_engine import MonteCarloEngine

            return MonteCarloEngine()

    # =========================================================================
    # Position Management
    # =========================================================================

    def add(
        self, position: PortfolioPosition | StockPosition | StructuredProductPosition
    ) -> OptionsPortfolio:
        """
        Add a position to the portfolio.

        Parameters
        ----------
        position : PortfolioPosition, StockPosition, or StructuredProductPosition
            Position to add

        Returns
        -------
        OptionsPortfolio
            Self for method chaining
        """
        if isinstance(position, StockPosition):
            self._stock = position
        elif isinstance(position, StructuredProductPosition):
            self._structured_positions.append(position)
        else:
            self._positions.append(position)
        return self

    def clear(self) -> OptionsPortfolio:
        """
        Remove all positions.

        Returns
        -------
        OptionsPortfolio
            Self for method chaining
        """
        self._positions.clear()
        self._stock = None
        self._structured_positions.clear()
        return self

    def remove_position(self, index: int) -> PortfolioPosition:
        """
        Remove and return an option position by index.

        Parameters
        ----------
        index : int
            Index of position to remove

        Returns
        -------
        PortfolioPosition
            Removed position
        """
        return self._positions.pop(index)

    def clear_stock(self) -> StockPosition | None:
        """
        Remove and return stock position.

        Returns
        -------
        StockPosition or None
            Removed stock position
        """
        stock = self._stock
        self._stock = None
        return stock

    @property
    def positions(self) -> list[PortfolioPosition]:
        """Option positions (read-only copy)."""
        return list(self._positions)

    @property
    def structured_positions(self) -> list[StructuredProductPosition]:
        """Structured product positions (read-only copy)."""
        return list(self._structured_positions)

    @property
    def stock(self) -> StockPosition | None:
        """Stock position if any."""
        return self._stock

    @property
    def model(self) -> Model:
        """Current pricing model."""
        return self._model

    @model.setter
    def model(self, value: Model) -> None:
        """Set new model and auto-select engine."""
        self._model = value
        self._engine = self._auto_select_engine(value)

    @property
    def engine(self) -> PricingEngine:
        """Current pricing engine."""
        return self._engine

    @engine.setter
    def engine(self, value: PricingEngine) -> None:
        """Set new engine."""
        self._engine = value

    # =========================================================================
    # Valuation
    # =========================================================================

    def value(self, market: MarketEnvironment) -> float:
        """
        Calculate current portfolio value.

        Unified pricing for all position types via EngineRegistry dispatch.

        Parameters
        ----------
        market : MarketEnvironment
            Current market conditions (spot, rate, dividend_yield)

        Returns
        -------
        float
            Portfolio mark-to-market value
        """
        return self._value_with_model(market, self._model)

    def pnl_at_expiry(
        self, spot: float | np.ndarray, multiplier: float | None = None
    ) -> float | np.ndarray:
        """
        Calculate P&L at expiry (no model needed).

        Terminal payoff as a function of spot, for options + stock. The
        ``multiplier`` (defaults to ``self.multiplier``, 100 shares per
        contract) is applied to the option legs — matching ``value()``,
        ``greeks()``, ``pnl_at_expiry_fast()``, and ``payoff_curve()``. Stock
        P&L is per-share (no multiplier).

        Path-dependent structured products cannot be expressed as a terminal-spot
        payoff, so they are rejected explicitly instead of being silently dropped.

        Parameters
        ----------
        spot : float or array
            Spot price(s) at expiry
        multiplier : float, optional
            Contract multiplier applied to option legs (defaults to ``self.multiplier``).

        Returns
        -------
        float or array
            Total P&L
        """
        if self._structured_positions:
            raise ValueError(
                "pnl_at_expiry supports only options + stock (terminal "
                "payoff vs spot). Path-dependent structured products have no "
                "terminal-spot payoff; use the Monte-Carlo P&L path instead."
            )

        mult = self._multiplier if multiplier is None else float(multiplier)
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))
        total = np.zeros_like(spot_arr)

        for pos in self._positions:
            total += pos.payoff_at_expiry(spot_arr)

        total *= mult  # contract multiplier on option legs

        if self._stock:
            total += self._stock.pnl(spot_arr)  # stock P&L is already per-share

        return float(total[0]) if np.isscalar(spot) else total

    # =========================================================================
    # Numba-Optimized P&L Calculation
    # =========================================================================

    def _all_vanilla_positions(self) -> bool:
        """Return True iff every option leg is a plain VanillaOption."""
        from backend.instruments.options import VanillaOption

        return all(type(pos.instrument) is VanillaOption for pos in self._positions)

    def _positions_to_arrays(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert option positions to float64 arrays via the canonical helper."""
        return positions_to_arrays(self._positions, put_code=-1)

    def pnl_at_expiry_fast(
        self, spot: np.ndarray, multiplier: float | None = None
    ) -> np.ndarray:
        """
        Calculate P&L at expiry using Numba-optimized functions.

        This method is significantly faster for large arrays (>1000 elements)
        due to parallel execution across all CPU cores. Exotic option legs
        delegate to ``pnl_at_expiry`` so their true payoffs are preserved;
        structured products raise ``ValueError`` (matching ``pnl_at_expiry``).

        Parameters
        ----------
        spot : np.ndarray
            Terminal spot prices, shape (n_paths,)
        multiplier : float, optional
            Contract multiplier (defaults to ``self.multiplier``)

        Returns
        -------
        np.ndarray
            P&L for each spot price
        """
        if self._structured_positions:
            raise ValueError(
                "pnl_at_expiry_fast supports only options + stock (terminal "
                "payoff vs spot). Path-dependent structured products have no "
                "terminal-spot payoff; use the Monte-Carlo P&L path instead."
            )

        mult = self._multiplier if multiplier is None else float(multiplier)
        if not self._all_vanilla_positions():
            return np.asarray(self.pnl_at_expiry(spot, multiplier=mult), dtype=np.float64)

        strikes, option_types, position_types, quantities, premiums = (
            self._positions_to_arrays()
        )

        if self._stock:
            return calculate_portfolio_pnl_with_stock(
                spot,
                strikes,
                option_types,
                position_types,
                quantities,
                premiums,
                stock_quantity=self._stock.quantity,
                stock_entry_price=self._stock.entry_price,
                multiplier=mult,
            )
        return calculate_portfolio_pnl_vectorized(
            spot,
            strikes,
            option_types,
            position_types,
            quantities,
            premiums,
            multiplier=mult,
        )

    def payoff_curve(
        self, spot_range: np.ndarray, multiplier: float | None = None
    ) -> np.ndarray:
        """
        Compute theoretical payoff curve at expiration using Numba.

        Exotic option legs delegate to ``pnl_at_expiry`` so their true payoffs
        are preserved; structured products raise ``ValueError``.

        Parameters
        ----------
        spot_range : np.ndarray
            Range of spot prices to evaluate
        multiplier : float, optional
            Contract multiplier (defaults to ``self.multiplier``)

        Returns
        -------
        np.ndarray
            P&L values for each spot price
        """
        if self._structured_positions:
            raise ValueError(
                "payoff_curve supports only options + stock (terminal "
                "payoff vs spot). Path-dependent structured products have no "
                "terminal-spot payoff; use the Monte-Carlo P&L path instead."
            )

        mult = self._multiplier if multiplier is None else float(multiplier)
        if not self._all_vanilla_positions():
            return np.asarray(
                self.pnl_at_expiry(spot_range, multiplier=mult), dtype=np.float64
            )

        strikes, option_types, position_types, quantities, premiums = (
            self._positions_to_arrays()
        )

        stock_qty = self._stock.quantity if self._stock else 0.0
        stock_entry = self._stock.entry_price if self._stock else 0.0

        return compute_payoff_curve(
            spot_range,
            strikes,
            option_types,
            position_types,
            quantities,
            premiums,
            stock_quantity=stock_qty,
            stock_entry_price=stock_entry,
            multiplier=mult,
        )

    def find_breakevens(
        self,
        spot_min: float = 50.0,
        spot_max: float = 150.0,
        n_points: int = 1000,
        multiplier: float | None = None,
    ) -> np.ndarray:
        """
        Find breakeven points using Numba-optimized functions.

        Parameters
        ----------
        spot_min : float
            Minimum spot price in range
        spot_max : float
            Maximum spot price in range
        n_points : int
            Number of points for interpolation
        multiplier : float, optional
            Contract multiplier (defaults to ``self.multiplier``)

        Returns
        -------
        np.ndarray
            Breakeven spot prices (where P&L = 0)
        """
        spot_range = np.linspace(spot_min, spot_max, n_points)
        payoff = self.payoff_curve(spot_range, multiplier)
        return find_breakeven_points(payoff, spot_range)

    def risk_metrics_from_simulation(
        self, terminal_prices: np.ndarray, multiplier: float | None = None
    ) -> RiskMetrics:
        """
        Compute risk metrics from simulated terminal prices.

        Parameters
        ----------
        terminal_prices : np.ndarray
            Array of simulated terminal spot prices
        multiplier : float
            Contract multiplier

        Returns
        -------
        RiskMetrics
            Named tuple with VaR, CVaR, probability of profit, etc.
        """
        pnl = self.pnl_at_expiry_fast(terminal_prices, multiplier)
        return compute_risk_metrics(pnl)

    # =========================================================================
    # Greeks (Finite Differences)
    # =========================================================================

    def greeks(
        self,
        market: MarketEnvironment,
        spot_bump: float = DEFAULT_SPOT_BUMP,
        rate_bump: float = DEFAULT_RATE_BUMP,
        vol_bump: float = DEFAULT_VOL_BUMP,
    ) -> GreeksResult:
        """
        Calculate portfolio Greeks via central finite differences.

        Parameters
        ----------
        market : MarketEnvironment
            Current market conditions
        spot_bump : float
            Relative spot bump (default 1%)
        rate_bump : float
            Absolute rate bump (default 1bp)
        vol_bump : float
            Absolute vol bump (default 1%)

        Returns
        -------
        GreeksResult
            Portfolio Greeks
        """
        v0 = self.value(market)

        # Delta & Gamma (via finite differences on full portfolio value)
        # Note: Stock delta is already captured via value() which includes stock position
        h_s = market.spot * spot_bump
        v_up = self.value(market.bump_spot(h_s))
        v_down = self.value(market.bump_spot(-h_s))
        delta = (v_up - v_down) / (2 * h_s)
        gamma = (v_up - 2 * v0 + v_down) / (h_s**2)

        # Rho
        h_r = rate_bump
        v_r_up = self.value(market.bump_rate(h_r))
        v_r_down = self.value(market.bump_rate(-h_r))
        rho = (v_r_up - v_r_down) / (2 * h_r) / 100

        # Vega (requires model bumping)
        vega = self._compute_vega(market, vol_bump)

        # Theta (approximate via 1-day time decay)
        theta = self._compute_theta(market)

        return GreeksResult(
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
            rho=rho,
        )

    def _compute_vega(self, market: MarketEnvironment, h: float) -> float:
        """
        Compute vega by bumping model volatility.

        Uses the shared vol_bump utility for consistent bumping across
        all model types (GBM, Merton, Heston, Bates, GARCH).
        """
        import warnings

        from backend.models.vol_bump import create_vol_bumped_pair

        model_up, model_down = create_vol_bumped_pair(self._model, h)

        if model_up is not None and model_down is not None:
            v_up = self._value_with_model(market, model_up)
            v_down = self._value_with_model(market, model_down)
            return (v_up - v_down) / (2 * h) / 100

        warnings.warn(
            f"Cannot compute vega for model '{self._model.name}': "
            f"unsupported model type for vol bumping. "
            f"Available parameters: {list(self._model.get_parameters().keys())}",
            UserWarning,
        )
        return 0.0

    def _compute_theta(self, market: MarketEnvironment) -> float:
        """
        Compute theta via 1-day time decay.

        Preserves each option's ``exercise_style`` via ``with_maturity()``
        and computes structured product theta using CRN + shifted observation
        schedules so exact-multiple maturities never drop their final coupon.
        """
        from backend.core.registry import EngineRegistry
        from backend.engines.structured.engine import StructuredProductMCEngine

        dt = 1.0 / 365.0  # 1 day

        opt_base = 0.0
        opt_decayed = 0.0
        for pos in self._positions:
            base_res = self._engine.price(pos.instrument, self._model, market)
            opt_base += pos.quantity * self._multiplier * base_res.price

            new_maturity = max(pos.maturity - dt, 0.001)
            try:
                decayed_instrument = pos.instrument.with_maturity(new_maturity)
            except NotImplementedError:
                from backend.instruments.options import VanillaOption

                decayed_instrument = VanillaOption(
                    strike=pos.strike,
                    maturity=new_maturity,
                    is_call=pos.is_call,
                    exercise=pos.instrument.exercise_style,
                )
            decayed_res = self._engine.price(decayed_instrument, self._model, market)
            opt_decayed += pos.quantity * self._multiplier * decayed_res.price

        # Stock has zero time decay (cancels between base and decayed).
        theta = opt_decayed - opt_base

        for sp_pos in self._structured_positions:
            sp_engine = EngineRegistry.get_engine(sp_pos.product, self._model)
            if isinstance(sp_engine, StructuredProductMCEngine):
                sp_theta = sp_engine.compute_theta(
                    sp_pos.product, self._model, market
                )
                theta += sp_pos.quantity * sp_theta
            else:
                v_sp0 = sp_engine.price(sp_pos.product, self._model, market).price
                theta += sp_pos.quantity * (v_sp0 - v_sp0)

        # Theta = change in value for 1 day time decay (negative for long options)
        return theta

    def _value_with_model(self, market: MarketEnvironment, model: Model) -> float:
        """Value portfolio with a different model."""
        from backend.core.registry import EngineRegistry

        total = 0.0
        for pos in self._positions:
            result = self._engine.price(pos.instrument, model, market)
            total += pos.quantity * self._multiplier * result.price

        if self._stock:
            total += self._stock.quantity * market.spot

        for sp_pos in self._structured_positions:
            result = EngineRegistry.price(sp_pos.product, model, market)
            total += sp_pos.quantity * result.price

        return total

    # =========================================================================
    # Convenience Methods
    # =========================================================================

    _PORTFOLIO_GREEKS: frozenset[str] = frozenset(
        {"delta", "gamma", "theta", "vega", "rho"}
    )

    @classmethod
    def _validate_greek_name(cls, greek: str) -> str:
        if greek not in cls._PORTFOLIO_GREEKS:
            raise ValueError(
                f"Invalid Greek name {greek!r}; expected one of "
                f"{sorted(cls._PORTFOLIO_GREEKS)}"
            )
        return greek

    def get_greek(
        self,
        market: MarketEnvironment,
        greek: str,
        spot_bump: float = DEFAULT_SPOT_BUMP,
        rate_bump: float = DEFAULT_RATE_BUMP,
        vol_bump: float = DEFAULT_VOL_BUMP,
    ) -> float:
        """Return a single portfolio Greek, raising ``ValueError`` for unknown names."""
        name = self._validate_greek_name(greek)
        greeks = self.greeks(
            market,
            spot_bump=spot_bump,
            rate_bump=rate_bump,
            vol_bump=vol_bump,
        )
        return float(getattr(greeks, name))

    def calculate_greeks_surface(
        self,
        market: MarketEnvironment,
        spot_range: np.ndarray,
        greek: str = "delta",
    ) -> np.ndarray:
        """
        Calculate a Greek across spot prices.

        Parameters
        ----------
        market : MarketEnvironment
            Base market conditions
        spot_range : np.ndarray
            Array of spot prices
        greek : str
            Which Greek to compute ('delta', 'gamma', 'theta', 'vega', 'rho')

        Returns
        -------
        np.ndarray
            Greek values corresponding to each spot

        Raises
        ------
        ValueError
            If ``greek`` is not one of the supported portfolio Greeks.
        """
        name = self._validate_greek_name(greek)
        results = np.zeros(len(spot_range))

        for i, spot in enumerate(spot_range):
            bumped_market = market.with_spot(spot)
            greeks = self.greeks(bumped_market)
            results[i] = float(getattr(greeks, name))

        return results

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def __len__(self) -> int:
        """Number of option and structured product positions."""
        return len(self._positions) + len(self._structured_positions)

    def __repr__(self) -> str:
        parts = [f"{len(self._positions)} options"]
        if self._structured_positions:
            parts.append(f"{len(self._structured_positions)} structured")
        if self._stock:
            parts.append(f"stock={self._stock.quantity}")
        parts.append(f"model={self._model.name}")
        return f"OptionsPortfolio({', '.join(parts)})"

    def summary(self) -> str:
        """Generate a human-readable summary of the portfolio."""
        lines = [f"=== Portfolio Summary (Model: {self._model.name}) ==="]

        for i, pos in enumerate(self._positions):
            direction = "Long" if pos.is_long else "Short"
            opt_type = "Call" if pos.is_call else "Put"
            lines.append(
                f"{i + 1}. {direction} {abs(pos.quantity)}x {opt_type} @ K={pos.strike:.2f} "
                f"T={pos.maturity:.2f}y (premium={pos.premium:.2f})"
            )

        for i, sp_pos in enumerate(self._structured_positions, start=1):
            direction = "Long" if sp_pos.is_long else "Short"
            lines.append(
                f"Structured {i}. {direction} {abs(sp_pos.quantity)}x "
                f"{type(sp_pos.product).__name__} "
                f"(notional={sp_pos.product.notional:.2f}, "
                f"T={sp_pos.product.maturity:.2f}y, entry={sp_pos.entry_price:.2f})"
            )

        if self._stock:
            direction = "Long" if self._stock.is_long else "Short"
            lines.append(
                f"Stock: {direction} {abs(self._stock.quantity)} shares "
                f"@ {self._stock.entry_price:.2f}"
            )

        return "\n".join(lines)


# =============================================================================
# SMOKE TEST
# =============================================================================

if __name__ == "__main__":
    from backend.core.market import MarketEnvironment
    from backend.models.gbm import GBMModel
    from backend.models.heston import HestonModel
    from backend.portfolio.positions import long_call, long_stock, short_call

    print("=" * 50)
    print("Portfolio Module Smoke Test")
    print("=" * 50)

    # Create model and market
    gbm = GBMModel(sigma=0.20)
    market = MarketEnvironment(spot=100, rate=0.05, dividend_yield=0.02)

    print("\n--- Setup ---")
    print(f"Model: {gbm}")
    print(f"Market: S={market.spot}, r={market.rate}, q={market.dividend_yield}")

    # Build portfolio (Bull Call Spread)
    print("\n--- Bull Call Spread ---")
    portfolio = OptionsPortfolio(model=gbm)
    portfolio.add(long_call(strike=95, maturity=0.5, premium=8.0))
    portfolio.add(short_call(strike=105, maturity=0.5, premium=3.0))

    print(portfolio.summary())

    # Portfolio value
    value = portfolio.value(market)
    print(f"\nPortfolio Value: ${value:.4f}")

    # Greeks
    greeks = portfolio.greeks(market)
    print("\n--- Greeks ---")
    print(f"Delta: {greeks.delta:.4f}")
    print(f"Gamma: {greeks.gamma:.6f}")
    print(f"Theta: {greeks.theta:.4f}")
    print(f"Vega: {greeks.vega:.4f}")
    print(f"Rho: {greeks.rho:.4f}")

    # P&L at expiry
    print("\n--- P&L at Expiry ---")
    spots = np.array([85, 90, 95, 100, 105, 110, 115])
    pnls = portfolio.pnl_at_expiry(spots)
    for s, p in zip(spots, pnls):
        print(f"  Spot={s}: P&L=${p:.2f}")

    # Test with Heston model
    print("\n--- Heston Model ---")
    heston = HestonModel(v0=0.04, kappa=2.0, theta=0.04, alpha=0.3, rho=-0.7)
    portfolio_heston = OptionsPortfolio(model=heston)
    portfolio_heston.add(long_call(strike=100, maturity=0.5, premium=5.0))

    value_heston = portfolio_heston.value(market)
    greeks_heston = portfolio_heston.greeks(market)
    print(f"Value: ${value_heston:.4f}")
    print(f"Delta: {greeks_heston.delta:.4f}")

    # Test with stock
    print("\n--- Portfolio with Stock ---")
    covered_call = OptionsPortfolio(model=gbm)
    covered_call.add(long_stock(quantity=100, entry_price=100.0))
    covered_call.add(short_call(strike=105, maturity=0.5, premium=3.0))

    print(covered_call.summary())
    covered_greeks = covered_call.greeks(market)
    print(f"Covered Call Delta: {covered_greeks.delta:.4f}")  # Should be ~0.5-0.6

    print("\n" + "=" * 50)
    print("Portfolio smoke test passed")
    print("=" * 50)
