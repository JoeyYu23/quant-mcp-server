# Quant MCP Server

MCP server for quantitative financial analysis. Unlike basic data-fetching MCP servers, this one provides **real quant analysis** — portfolio optimization, risk metrics, technical indicators, and stock screening.

Built with [FastMCP](https://github.com/jlowin/fastmcp) + [yfinance](https://github.com/ranaroussi/yfinance) + NumPy/SciPy.

## Tools

| Tool | Description |
|------|-------------|
| `get_stock_data` | Price stats, fundamentals, sector info for a single stock |
| `compare_stocks` | Side-by-side comparison with correlation matrix (2-10 stocks) |
| `technical_analysis` | RSI, MACD, Bollinger Bands, SMA/EMA with composite signal |
| `portfolio_risk_report` | VaR, CVaR, Sharpe, Sortino, max drawdown, beta, risk contribution |
| `optimize_portfolio` | Mean-variance optimization: max Sharpe, min variance, risk parity |
| `screen_stocks` | Filter by market cap, P/E, dividend yield, return, volatility, sector |
| `backtest_strategy` | Historical backtest with rebalancing and transaction costs |
| `efficient_frontier` | Compute the efficient frontier with optimal portfolio identification |

## Quick Start

```bash
# Install
pip install fastmcp yfinance numpy pandas scipy

# Run (stdio mode for Claude Desktop)
python server.py

# Or HTTP mode
fastmcp run server.py:mcp --transport http --port 8000
```

### Claude Desktop Config

Add to `~/.claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "quant": {
      "command": "python",
      "args": ["/path/to/quant-mcp-server/server.py"]
    }
  }
}
```

## Example Queries

Once connected, you can ask Claude:

- "Analyze AAPL technically — is it bullish or bearish?"
- "Optimize a portfolio of AAPL, MSFT, GOOGL, AMZN for max Sharpe"
- "Run a risk report on my portfolio: 40% SPY, 30% QQQ, 30% TLT"
- "Backtest equal-weight MAG7 from 2020 to 2025 with monthly rebalancing"
- "Screen S&P 500 tech stocks with P/E under 30 and 1Y return above 20%"
- "Show me the efficient frontier for NVDA, AMD, INTC, TSM"

## Architecture

```
server.py          Thin MCP wrapper — registers tools via @mcp.tool
tools/core.py      Pure business logic — independently testable functions
tests/             24 tests covering all 8 tools
```

## Testing

```bash
pip install pytest
python -m pytest tests/ -v
```

24 tests covering all tools, including edge cases and input validation.

## Tech Stack

- **Protocol**: MCP (Model Context Protocol) via FastMCP
- **Data**: yfinance (Yahoo Finance API)
- **Math**: NumPy, SciPy (optimization), pandas
- **Python**: 3.10+

## License

MIT
