"""Quant MCP Server — quantitative financial analysis tools for AI assistants.

Thin MCP wrapper over tools/core.py. Each tool delegates to a pure function
that is independently testable.
"""

from __future__ import annotations

from fastmcp import FastMCP

from tools import core

mcp = FastMCP(
    "Quant MCP Server",
    instructions=(
        "Quantitative financial analysis tools: portfolio optimization, "
        "risk metrics, technical indicators, and stock screening. "
        "Use these tools to analyze stocks, build portfolios, and backtest strategies."
    ),
)


@mcp.tool
def get_stock_data(ticker: str, period: str = "6mo") -> dict:
    """Get price data and basic statistics for a single stock.

    Args:
        ticker: Stock ticker symbol (e.g. "AAPL", "MSFT").
        period: Data period — "1mo", "3mo", "6mo", "1y", "2y", "5y", "max".
    """
    return core.get_stock_data(ticker, period)


@mcp.tool
def compare_stocks(tickers: list[str], period: str = "1y") -> dict:
    """Compare multiple stocks side by side on key metrics.

    Args:
        tickers: List of ticker symbols (2-10 tickers).
        period: Data period — "1mo", "3mo", "6mo", "1y", "2y", "5y".
    """
    return core.compare_stocks(tickers, period)


@mcp.tool
def technical_analysis(ticker: str, period: str = "6mo") -> dict:
    """Run technical analysis: RSI, MACD, Bollinger Bands, moving averages,
    and generate a composite bullish/bearish/neutral signal.

    Args:
        ticker: Stock ticker symbol.
        period: Data period — "3mo", "6mo", "1y", "2y".
    """
    return core.technical_analysis(ticker, period)


@mcp.tool
def portfolio_risk_report(
    tickers: list[str],
    weights: list[float] | None = None,
    period: str = "1y",
) -> dict:
    """Generate a comprehensive risk report for a portfolio.

    Args:
        tickers: List of ticker symbols in the portfolio.
        weights: Portfolio weights (must sum to 1). Defaults to equal weight.
        period: Historical data period — "6mo", "1y", "2y", "5y".
    """
    return core.portfolio_risk_report(tickers, weights, period)


@mcp.tool
def optimize_portfolio(
    tickers: list[str],
    objective: str = "max_sharpe",
    period: str = "2y",
    risk_free_rate: float = 0.04,
) -> dict:
    """Optimize portfolio allocation using mean-variance optimization.

    Args:
        tickers: List of ticker symbols (2-15 tickers).
        objective: "max_sharpe", "min_variance", "risk_parity", or "max_return".
        period: Historical data period — "1y", "2y", "5y".
        risk_free_rate: Annual risk-free rate (default 0.04 = 4%).
    """
    return core.optimize_portfolio(tickers, objective, period, risk_free_rate)


@mcp.tool
def screen_stocks(
    tickers: list[str],
    min_market_cap: float | None = None,
    max_pe_ratio: float | None = None,
    min_dividend_yield: float | None = None,
    min_return_1y: float | None = None,
    max_volatility_1y: float | None = None,
    sector: str | None = None,
) -> dict:
    """Screen a list of stocks by fundamental and performance criteria.

    Args:
        tickers: Candidate ticker symbols to screen (up to 30).
        min_market_cap: Minimum market cap in billions (e.g. 10 = $10B).
        max_pe_ratio: Maximum trailing P/E ratio.
        min_dividend_yield: Minimum dividend yield (e.g. 0.02 = 2%).
        min_return_1y: Minimum 1-year total return (e.g. 0.10 = 10%).
        max_volatility_1y: Maximum 1-year annualized volatility.
        sector: Filter by sector name (e.g. "Technology").
    """
    return core.screen_stocks(
        tickers, min_market_cap, max_pe_ratio,
        min_dividend_yield, min_return_1y, max_volatility_1y, sector,
    )


@mcp.tool
def backtest_strategy(
    tickers: list[str],
    weights: list[float] | None = None,
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    rebalance_frequency: str = "monthly",
    initial_capital: float = 100000,
    transaction_cost_bps: float = 10,
) -> dict:
    """Backtest a portfolio strategy over a historical period.

    Args:
        tickers: List of ticker symbols.
        weights: Portfolio weights (must sum to 1). Defaults to equal weight.
        start_date: Backtest start date (YYYY-MM-DD).
        end_date: Backtest end date (YYYY-MM-DD). Defaults to today.
        rebalance_frequency: "daily", "weekly", "monthly", "quarterly".
        initial_capital: Starting capital in USD.
        transaction_cost_bps: Transaction cost in basis points per trade.
    """
    return core.backtest_strategy(
        tickers, weights, start_date, end_date,
        rebalance_frequency, initial_capital, transaction_cost_bps,
    )


@mcp.tool
def efficient_frontier(
    tickers: list[str],
    num_points: int = 20,
    period: str = "2y",
    risk_free_rate: float = 0.04,
) -> dict:
    """Compute the efficient frontier for a set of assets.

    Args:
        tickers: List of ticker symbols (2-10).
        num_points: Number of points on the frontier (5-50).
        period: Historical data period.
        risk_free_rate: Annual risk-free rate.
    """
    return core.efficient_frontier(tickers, num_points, period, risk_free_rate)


if __name__ == "__main__":
    mcp.run()
