# CLAUDE.md

Guidance for Claude Code when working with this repository.

## On Session Start

1. Read `.memory/CONTEXT.md` to load project context.
2. Create session log: `.memory/sessions/YYYY-MM-DD-<topic>.md` — record all significant Q&A exchanges with timestamps (`### [HH:MM] User` → prompt, `### [HH:MM] Claude` → response summary + decisions + files modified).
3. At session end: add Session Summary (completed, decisions, next steps) and update `.memory/DECISIONS.md` if new decisions were made.


## What This Is

This is an **MCP server** (Model Context Protocol) that provides quantitative financial analysis tools to AI assistants like Claude. It exposes 8 tools for portfolio optimization, risk analysis, technical indicators, stock screening, backtesting, and efficient frontier computation.

## Where to Look

| When you need to... | Look at |
|---------------------|---------|
| See which tools are exposed | `server.py` — thin MCP wrapper with `@mcp.tool` decorators |
| Read/modify analysis logic | `tools/core.py` — all pure business logic (no MCP dependencies) |
| Run or write tests | `tests/test_server.py` — 24 tests covering all 8 tools |
| Check dependencies | `pyproject.toml` — FastMCP, yfinance, NumPy, pandas, SciPy |
| Understand the tools | `README.md` — tool table and example queries |

## Rules for AI

- Do NOT add "Co-Authored-By" lines in git commit messages
- `server.py` is a **thin wrapper only** — it delegates to `tools/core.py`. Never put business logic in `server.py`.
- `tools/core.py` functions are **pure** (no MCP dependency). They take plain Python args and return dicts. Keep it that way for testability.
- All tools return `{"error": "..."}` on validation failure — never raise exceptions from tool functions.
- Tests use **real market data** via yfinance and can be slow (~30s each). Tests may fail if Yahoo Finance is down or tickers are delisted.
- Valid periods for yfinance: `"1mo"`, `"3mo"`, `"6mo"`, `"1y"`, `"2y"`, `"5y"`, `"10y"`, `"max"`.

## Tools Exposed

| Tool | Description | Key Args |
|------|-------------|----------|
| `get_stock_data` | Price stats + fundamentals for one stock | `ticker`, `period` |
| `compare_stocks` | Side-by-side comparison with correlation matrix | `tickers` (2-10), `period` |
| `technical_analysis` | RSI, MACD, Bollinger Bands, composite signal | `ticker`, `period` |
| `portfolio_risk_report` | VaR, CVaR, Sharpe, Sortino, max DD, beta | `tickers`, `weights`, `period` |
| `optimize_portfolio` | Mean-variance optimization (4 objectives) | `tickers`, `objective`, `period` |
| `screen_stocks` | Filter by fundamentals + performance | `tickers` (up to 30), filters |
| `backtest_strategy` | Historical backtest with rebalancing + costs | `tickers`, `weights`, date range |
| `efficient_frontier` | Compute efficient frontier with optimal portfolios | `tickers`, `num_points`, `period` |

## Commands Quick Reference

```bash
# Install dependencies
pip install -e ".[dev]"

# Run server (stdio mode — for Claude Desktop)
python server.py

# Run server (HTTP mode — for remote access)
fastmcp run server.py:mcp --transport http --port 8000

# Run tests
python -m pytest tests/ -v

# Lint
ruff check .
```

## How to Register in Claude Desktop

Add to `~/.claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "quant": {
      "command": "python",
      "args": ["/absolute/path/to/quant-mcp-server/server.py"]
    }
  }
}
```

For Claude Code, add to `.claude/settings.local.json`:

```json
{
  "mcpServers": {
    "quant": {
      "command": "python",
      "args": ["/absolute/path/to/quant-mcp-server/server.py"]
    }
  }
}
```

## How to Test Manually

```bash
# Test a single tool via FastMCP CLI
fastmcp run server.py:mcp --transport http --port 8000

# In another terminal, call a tool
curl -X POST http://localhost:8000/tools/get_stock_data \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "period": "1mo"}'
```

## Tech Stack

- **Protocol:** MCP via FastMCP (>= 2.0.0)
- **Market Data:** yfinance (Yahoo Finance API, no key needed)
- **Math:** NumPy, SciPy (scipy.optimize.minimize for portfolio optimization), pandas
- **Python:** 3.10+
- **Linting:** ruff
- **Testing:** pytest

## Architecture

```
server.py          @mcp.tool decorators — one per tool, delegates to core
tools/core.py      Pure functions: get_stock_data(), compare_stocks(), etc.
tools/__init__.py  Empty (package marker)
tests/             24 pytest tests covering all 8 tools + edge cases
```

The separation between `server.py` and `tools/core.py` is intentional:
- `server.py` handles MCP registration and docstrings
- `tools/core.py` has zero MCP imports, making functions independently testable
- Adding a new tool: (1) write function in `core.py`, (2) add `@mcp.tool` wrapper in `server.py`, (3) add tests
