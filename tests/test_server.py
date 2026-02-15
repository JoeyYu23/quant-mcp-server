"""Tests for quant-mcp-server core tools.

Uses real market data via yfinance. Tests may be slow (~30s each).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.core import (
    backtest_strategy,
    compare_stocks,
    efficient_frontier,
    get_stock_data,
    optimize_portfolio,
    portfolio_risk_report,
    screen_stocks,
    technical_analysis,
)


class TestGetStockData:
    def test_valid_ticker(self):
        result = get_stock_data("AAPL", period="1mo")
        assert "error" not in result
        assert result["ticker"] == "AAPL"
        assert result["current_price"] > 0
        assert "%" in result["period_return"]
        assert len(result["recent_prices"]) <= 5

    def test_invalid_ticker(self):
        result = get_stock_data("INVALIDTICKER123XYZ")
        assert "error" in result

    def test_has_sector_info(self):
        result = get_stock_data("MSFT", period="1mo")
        assert result.get("sector") is not None


class TestCompareStocks:
    def test_two_stocks(self):
        result = compare_stocks(["AAPL", "MSFT"], period="3mo")
        assert "error" not in result
        assert len(result["stocks"]) == 2
        assert "correlation_matrix" in result

    def test_too_few_tickers(self):
        result = compare_stocks(["AAPL"])
        assert "error" in result

    def test_too_many_tickers(self):
        result = compare_stocks([f"T{i}" for i in range(11)])
        assert "error" in result


class TestTechnicalAnalysis:
    def test_valid_analysis(self):
        result = technical_analysis("AAPL", period="6mo")
        assert "error" not in result
        assert result["overall_signal"] in ("BULLISH", "BEARISH", "NEUTRAL")
        assert "rsi_14" in result["indicators"]
        assert "macd" in result["indicators"]
        assert "bollinger_upper" in result["indicators"]

    def test_invalid_ticker(self):
        result = technical_analysis("INVALIDTICKER123XYZ")
        assert "error" in result


class TestPortfolioRiskReport:
    def test_equal_weight(self):
        result = portfolio_risk_report(["AAPL", "MSFT", "GOOGL"], period="6mo")
        assert "error" not in result
        assert "sharpe_ratio" in result
        assert "var_95_daily" in result
        assert "cvar_95_daily" in result
        assert "max_drawdown" in result
        assert "risk_contribution" in result

    def test_custom_weights(self):
        result = portfolio_risk_report(
            ["AAPL", "MSFT"], weights=[0.7, 0.3], period="6mo"
        )
        assert "error" not in result

    def test_bad_weights(self):
        result = portfolio_risk_report(["AAPL", "MSFT"], weights=[0.5, 0.3])
        assert "error" in result


class TestOptimizePortfolio:
    def test_max_sharpe(self):
        result = optimize_portfolio(
            ["AAPL", "MSFT", "GOOGL"], objective="max_sharpe", period="1y"
        )
        assert "error" not in result
        assert "optimal_weights" in result
        assert "sharpe_ratio" in result
        assert "equal_weight_comparison" in result

    def test_min_variance(self):
        result = optimize_portfolio(
            ["AAPL", "MSFT", "GOOGL"], objective="min_variance", period="1y"
        )
        assert "error" not in result

    def test_risk_parity(self):
        result = optimize_portfolio(
            ["AAPL", "MSFT", "GOOGL"], objective="risk_parity", period="1y"
        )
        assert "error" not in result

    def test_invalid_objective(self):
        result = optimize_portfolio(["AAPL", "MSFT"], objective="invalid")
        assert "error" in result

    def test_too_few_tickers(self):
        result = optimize_portfolio(["AAPL"])
        assert "error" in result


class TestScreenStocks:
    def test_basic_screen(self):
        result = screen_stocks(["AAPL", "MSFT", "GOOGL", "AMZN", "META"])
        assert "error" not in result
        assert result["total_screened"] == 5
        assert result["passed"] > 0

    def test_market_cap_filter(self):
        result = screen_stocks(["AAPL", "MSFT"], min_market_cap=100)
        assert "error" not in result

    def test_sector_filter(self):
        result = screen_stocks(
            ["AAPL", "MSFT", "JPM", "XOM"], sector="Technology"
        )
        assert "error" not in result
        for stock in result["stocks"]:
            assert "technology" in stock["sector"].lower()


class TestBacktestStrategy:
    def test_equal_weight(self):
        result = backtest_strategy(
            ["AAPL", "MSFT"],
            start_date="2023-01-01",
            end_date="2024-01-01",
        )
        assert "error" not in result
        assert result["initial_capital"] == 100000
        assert result["final_value"] > 0
        assert "sharpe_ratio" in result
        assert "yearly_returns" in result

    def test_custom_weights(self):
        result = backtest_strategy(
            ["AAPL", "MSFT", "GOOGL"],
            weights=[0.5, 0.3, 0.2],
            start_date="2023-01-01",
        )
        assert "error" not in result

    def test_bad_frequency(self):
        result = backtest_strategy(
            ["AAPL", "MSFT"],
            rebalance_frequency="yearly",
            start_date="2023-01-01",
        )
        assert "error" in result


class TestEfficientFrontier:
    def test_basic_frontier(self):
        result = efficient_frontier(
            ["AAPL", "MSFT", "GOOGL"], num_points=10, period="1y"
        )
        assert "error" not in result
        assert len(result["frontier"]) > 0
        assert result["max_sharpe_portfolio"] is not None
        assert result["min_variance_portfolio"] is not None

    def test_too_few_tickers(self):
        result = efficient_frontier(["AAPL"])
        assert "error" in result
