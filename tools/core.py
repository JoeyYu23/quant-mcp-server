"""Core quantitative analysis functions.

Pure business logic with no MCP dependencies. Each function takes plain
Python arguments and returns a dict — making them independently testable.
"""

from __future__ import annotations

import warnings
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=FutureWarning)

VALID_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_finite(val: float) -> bool:
    return not (np.isnan(val) or np.isinf(val))


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 and _is_finite(b) else default


def _fetch_prices(
    tickers: list[str],
    period: str = "1y",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices for *tickers*."""
    kwargs: dict[str, Any] = {}
    if start and end:
        kwargs["start"] = start
        kwargs["end"] = end
    else:
        kwargs["period"] = period

    data = yf.download(tickers, progress=False, auto_adjust=True, **kwargs)
    if data.empty:
        raise ValueError(f"No price data returned for {tickers}")

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    elif "Close" in data.columns:
        prices = data[["Close"]]
    else:
        prices = data

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    return prices.dropna(how="all").ffill()


def _annual_returns_cov(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Annualized returns and covariance from daily prices."""
    daily_ret = prices.pct_change().dropna()
    return daily_ret.mean() * 252, daily_ret.cov() * 252


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _fmt_num(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}"


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def get_stock_data(ticker: str, period: str = "6mo") -> dict:
    """Price data and basic statistics for a single stock."""
    if not ticker or not ticker.strip():
        return {"error": "Ticker symbol cannot be empty"}
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period, auto_adjust=True)
    if hist.empty or len(hist) < 2:
        return {"error": f"No data found for {ticker}"}

    close = hist["Close"]
    daily_ret = close.pct_change().dropna()
    info = stock.info

    return {
        "ticker": ticker,
        "period": period,
        "current_price": round(float(close.iloc[-1]), 2),
        "period_return": _fmt_pct((close.iloc[-1] / close.iloc[0]) - 1),
        "annualized_volatility": _fmt_pct(float(daily_ret.std() * np.sqrt(252))),
        "max_price": round(float(close.max()), 2),
        "min_price": round(float(close.min()), 2),
        "avg_volume": int(hist["Volume"].mean()),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "dividend_yield": info.get("dividendYield"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "recent_prices": [
            {"date": d.strftime("%Y-%m-%d"), "close": round(float(p), 2)}
            for d, p in close.tail(5).items()
        ],
    }


def compare_stocks(tickers: list[str], period: str = "1y") -> dict:
    """Compare multiple stocks side by side."""
    if len(tickers) < 2:
        return {"error": "Need at least 2 tickers to compare"}
    if len(tickers) > 10:
        return {"error": "Maximum 10 tickers allowed"}

    try:
        prices = _fetch_prices(tickers, period=period)
    except Exception as e:
        return {"error": f"Failed to fetch price data: {e}"}
    daily_ret = prices.pct_change().dropna()

    comparisons = []
    for t in prices.columns:
        col = prices[t].dropna()
        ret = daily_ret[t].dropna()
        total_return = (col.iloc[-1] / col.iloc[0]) - 1
        ann_return = float(ret.mean() * 252)
        ann_vol = float(ret.std() * np.sqrt(252))
        sharpe = ann_return / ann_vol if ann_vol > 0 else 0
        cummax = col.cummax()
        max_dd = float(((col - cummax) / cummax).min())

        comparisons.append({
            "ticker": t,
            "total_return": _fmt_pct(total_return),
            "annualized_return": _fmt_pct(ann_return),
            "annualized_volatility": _fmt_pct(ann_vol),
            "sharpe_ratio": _fmt_num(sharpe),
            "max_drawdown": _fmt_pct(max_dd),
            "current_price": round(float(col.iloc[-1]), 2),
        })

    return {
        "period": period,
        "stocks": comparisons,
        "correlation_matrix": daily_ret.corr().round(3).to_dict(),
    }


def technical_analysis(ticker: str, period: str = "6mo") -> dict:
    """RSI, MACD, Bollinger Bands, moving averages, composite signal."""
    if not ticker or not ticker.strip():
        return {"error": "Ticker symbol cannot be empty"}
    hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if hist.empty:
        return {"error": f"No data found for {ticker}"}
    if len(hist) < 60:
        return {"error": f"Insufficient data for technical analysis ({len(hist)} days, need 60+)"}

    close = hist["Close"]
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    ema_12 = close.ewm(span=12).mean()
    ema_26 = close.ewm(span=26).mean()

    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9).mean()
    macd_hist = macd_line - signal_line

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    bb_mid = sma_20
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std

    current = float(close.iloc[-1])
    rsi_val = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else None

    signals: list[str] = []
    score = 0

    sma_50_val = float(sma_50.iloc[-1])
    sma_20_val = float(sma_20.iloc[-1])
    macd_hist_val = float(macd_hist.iloc[-1])

    if _is_finite(sma_50_val):
        if current > sma_50_val:
            signals.append("Price above SMA50 (bullish)")
            score += 1
        else:
            signals.append("Price below SMA50 (bearish)")
            score -= 1

    if _is_finite(sma_20_val) and _is_finite(sma_50_val):
        if sma_20_val > sma_50_val:
            signals.append("SMA20 > SMA50 golden cross (bullish)")
            score += 1
        else:
            signals.append("SMA20 < SMA50 death cross (bearish)")
            score -= 1

    if _is_finite(macd_hist_val):
        if macd_hist_val > 0:
            signals.append("MACD histogram positive (bullish)")
            score += 1
        else:
            signals.append("MACD histogram negative (bearish)")
            score -= 1

    if rsi_val is not None:
        if rsi_val > 70:
            signals.append(f"RSI {rsi_val:.1f} — overbought (bearish)")
            score -= 1
        elif rsi_val < 30:
            signals.append(f"RSI {rsi_val:.1f} — oversold (bullish)")
            score += 1
        else:
            signals.append(f"RSI {rsi_val:.1f} — neutral")

    bb_upper_val = float(bb_upper.iloc[-1])
    bb_lower_val = float(bb_lower.iloc[-1])
    if _is_finite(bb_upper_val) and _is_finite(bb_lower_val):
        bb_range = bb_upper_val - bb_lower_val
    else:
        bb_range = 0
    bb_pct = (current - bb_lower_val) / bb_range if bb_range > 0 else 0.5
    if bb_pct > 0.95:
        signals.append("Near upper Bollinger Band (overbought)")
        score -= 1
    elif bb_pct < 0.05:
        signals.append("Near lower Bollinger Band (oversold)")
        score += 1

    if score >= 2:
        overall = "BULLISH"
    elif score <= -2:
        overall = "BEARISH"
    else:
        overall = "NEUTRAL"

    return {
        "ticker": ticker,
        "current_price": round(current, 2),
        "indicators": {
            "sma_20": round(float(sma_20.iloc[-1]), 2),
            "sma_50": round(float(sma_50.iloc[-1]), 2),
            "rsi_14": round(rsi_val, 2) if rsi_val else None,
            "macd": round(float(macd_line.iloc[-1]), 4),
            "macd_signal": round(float(signal_line.iloc[-1]), 4),
            "macd_histogram": round(float(macd_hist.iloc[-1]), 4),
            "bollinger_upper": round(float(bb_upper.iloc[-1]), 2),
            "bollinger_mid": round(float(bb_mid.iloc[-1]), 2),
            "bollinger_lower": round(float(bb_lower.iloc[-1]), 2),
            "bollinger_pct": round(bb_pct, 3),
        },
        "signal_details": signals,
        "composite_score": score,
        "overall_signal": overall,
    }


def portfolio_risk_report(
    tickers: list[str],
    weights: list[float] | None = None,
    period: str = "1y",
) -> dict:
    """VaR, CVaR, Sharpe, Sortino, max drawdown, beta, risk contribution."""
    n = len(tickers)
    if weights is None:
        weights = [1.0 / n] * n
    if len(weights) != n:
        return {"error": "Number of weights must match number of tickers"}
    if abs(sum(weights) - 1.0) > 0.01:
        return {"error": "Weights must sum to 1.0"}

    w = np.array(weights)
    try:
        prices = _fetch_prices(tickers, period=period)
    except Exception as e:
        return {"error": f"Failed to fetch price data: {e}"}
    daily_ret = prices.pct_change().dropna()
    port_ret = daily_ret.values @ w

    ann_return = float(np.mean(port_ret) * 252)
    ann_vol = float(np.std(port_ret, ddof=1) * np.sqrt(252))
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0

    downside = port_ret[port_ret < 0]
    downside_std = float(np.std(downside, ddof=1) * np.sqrt(252)) if len(downside) > 0 else 0
    sortino = ann_return / downside_std if downside_std > 0 else 0

    var_95 = float(np.percentile(port_ret, 5))
    cvar_95 = float(np.mean(port_ret[port_ret <= var_95]))

    cumulative = (1 + pd.Series(port_ret)).cumprod()
    max_dd = float(((cumulative - cumulative.cummax()) / cumulative.cummax()).min())

    try:
        spy = _fetch_prices(["SPY"], period=period)
        spy_ret = spy.pct_change().dropna().values.flatten()
        min_len = min(len(port_ret), len(spy_ret))
        cov_market = np.cov(port_ret[-min_len:], spy_ret[-min_len:])
        beta = float(cov_market[0, 1] / cov_market[1, 1]) if cov_market[1, 1] > 0 else None
    except Exception:
        beta = None

    cov_mat = daily_ret.cov().values * 252
    port_vol = np.sqrt(w @ cov_mat @ w)
    if _is_finite(port_vol) and port_vol > 0:
        marginal = cov_mat @ w / port_vol
        risk_contrib_pct = (w * marginal) / port_vol
    else:
        risk_contrib_pct = np.zeros(n)

    return {
        "portfolio": dict(zip(tickers, [round(x, 4) for x in weights])),
        "period": period,
        "annualized_return": _fmt_pct(ann_return),
        "annualized_volatility": _fmt_pct(ann_vol),
        "sharpe_ratio": _fmt_num(sharpe),
        "sortino_ratio": _fmt_num(sortino),
        "var_95_daily": _fmt_pct(var_95),
        "cvar_95_daily": _fmt_pct(cvar_95),
        "max_drawdown": _fmt_pct(max_dd),
        "beta_vs_spy": _fmt_num(beta) if beta else "N/A",
        "risk_contribution": {
            t: _fmt_pct(float(rc)) for t, rc in zip(tickers, risk_contrib_pct)
        },
        "correlation_matrix": daily_ret.corr().round(3).to_dict(),
    }


def optimize_portfolio(
    tickers: list[str],
    objective: str = "max_sharpe",
    period: str = "2y",
    risk_free_rate: float = 0.04,
) -> dict:
    """Mean-variance optimization: max Sharpe, min variance, risk parity."""
    if len(tickers) < 2:
        return {"error": "Need at least 2 tickers"}
    if len(tickers) > 15:
        return {"error": "Maximum 15 tickers"}
    if objective not in ("max_sharpe", "min_variance", "risk_parity", "max_return"):
        return {"error": f"Unknown objective: {objective}"}

    try:
        prices = _fetch_prices(tickers, period=period)
    except Exception as e:
        return {"error": f"Failed to fetch price data: {e}"}
    mu, cov = _annual_returns_cov(prices)
    n = len(tickers)
    rf = risk_free_rate

    bounds = [(0.0, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    x0 = np.array([1.0 / n] * n)

    if objective == "max_sharpe":
        def obj(w):
            vol = np.sqrt(w @ cov.values @ w)
            return -(w @ mu.values - rf) / vol if (_is_finite(vol) and vol > 1e-10) else 1e10
    elif objective == "min_variance":
        def obj(w):
            return w @ cov.values @ w
    elif objective == "risk_parity":
        def obj(w):
            vol = np.sqrt(w @ cov.values @ w)
            if vol == 0:
                return 0
            rc = w * (cov.values @ w / vol)
            return np.sum((rc - vol / n) ** 2)
    elif objective == "max_return":
        def obj(w):
            return -(w @ mu.values)

    result = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        return {"error": f"Optimization failed: {result.message}"}

    opt_w = result.x
    opt_ret = float(opt_w @ mu.values)
    opt_vol = float(np.sqrt(opt_w @ cov.values @ opt_w))
    opt_sharpe = (opt_ret - rf) / opt_vol if opt_vol > 0 else 0

    ew_ret = float(x0 @ mu.values)
    ew_vol = float(np.sqrt(x0 @ cov.values @ x0))
    ew_sharpe = (ew_ret - rf) / ew_vol if ew_vol > 0 else 0

    return {
        "objective": objective,
        "period": period,
        "risk_free_rate": _fmt_pct(rf),
        "optimal_weights": {
            t: round(float(w), 4) for t, w in zip(tickers, opt_w) if w > 0.001
        },
        "expected_return": _fmt_pct(opt_ret),
        "expected_volatility": _fmt_pct(opt_vol),
        "sharpe_ratio": _fmt_num(opt_sharpe),
        "equal_weight_comparison": {
            "expected_return": _fmt_pct(ew_ret),
            "expected_volatility": _fmt_pct(ew_vol),
            "sharpe_ratio": _fmt_num(ew_sharpe),
        },
        "improvement_vs_equal_weight": {
            "sharpe_delta": _fmt_num(opt_sharpe - ew_sharpe),
            "return_delta": _fmt_pct(opt_ret - ew_ret),
            "vol_delta": _fmt_pct(opt_vol - ew_vol),
        },
    }


def screen_stocks(
    tickers: list[str],
    min_market_cap: float | None = None,
    max_pe_ratio: float | None = None,
    min_dividend_yield: float | None = None,
    min_return_1y: float | None = None,
    max_volatility_1y: float | None = None,
    sector: str | None = None,
) -> dict:
    """Screen stocks by fundamental and performance criteria."""
    if len(tickers) > 30:
        return {"error": "Maximum 30 tickers for screening"}

    results = []
    for t in tickers:
        try:
            stock = yf.Ticker(t)
            info = stock.info
            hist = stock.history(period="1y", auto_adjust=True)
            if hist.empty or not info:
                continue

            close = hist["Close"]
            daily_ret = close.pct_change().dropna()
            return_1y = float((close.iloc[-1] / close.iloc[0]) - 1)
            vol_1y = float(daily_ret.std() * np.sqrt(252))
            mcap = info.get("marketCap")
            pe = info.get("trailingPE")
            div_yield = info.get("dividendYield")
            sect = info.get("sector")

            if min_market_cap is not None and (not mcap or mcap < min_market_cap * 1e9):
                continue
            if max_pe_ratio is not None and (not pe or pe > max_pe_ratio):
                continue
            if min_dividend_yield is not None and (not div_yield or div_yield < min_dividend_yield):
                continue
            if min_return_1y is not None and return_1y < min_return_1y:
                continue
            if max_volatility_1y is not None and vol_1y > max_volatility_1y:
                continue
            if sector is not None and (not sect or sector.lower() not in sect.lower()):
                continue

            results.append({
                "ticker": t,
                "name": info.get("shortName", t),
                "sector": sect,
                "market_cap_B": round(mcap / 1e9, 1) if mcap else None,
                "pe_ratio": round(pe, 1) if pe else None,
                "dividend_yield": _fmt_pct(div_yield) if div_yield else None,
                "return_1y": _fmt_pct(return_1y),
                "volatility_1y": _fmt_pct(vol_1y),
                "current_price": round(float(close.iloc[-1]), 2),
            })
        except Exception:
            continue

    return {
        "filters_applied": {
            k: v for k, v in {
                "min_market_cap_B": min_market_cap,
                "max_pe_ratio": max_pe_ratio,
                "min_dividend_yield": min_dividend_yield,
                "min_return_1y": min_return_1y,
                "max_volatility_1y": max_volatility_1y,
                "sector": sector,
            }.items() if v is not None
        },
        "total_screened": len(tickers),
        "passed": len(results),
        "stocks": results,
    }


def backtest_strategy(
    tickers: list[str],
    weights: list[float] | None = None,
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    rebalance_frequency: str = "monthly",
    initial_capital: float = 100000,
    transaction_cost_bps: float = 10,
) -> dict:
    """Backtest a portfolio strategy with rebalancing and transaction costs."""
    if not tickers:
        return {"error": "Tickers list cannot be empty"}
    n = len(tickers)
    if weights is None:
        weights = [1.0 / n] * n
    if len(weights) != n:
        return {"error": "Weights must match tickers count"}
    if initial_capital <= 0:
        return {"error": "initial_capital must be positive"}
    if transaction_cost_bps < 0:
        return {"error": "transaction_cost_bps cannot be negative"}

    end = end_date or datetime.now().strftime("%Y-%m-%d")
    try:
        prices = _fetch_prices(tickers, start=start_date, end=end)
    except Exception as e:
        return {"error": f"Failed to fetch price data: {e}"}
    daily_ret = prices.pct_change().dropna()
    w = np.array(weights)

    freq_map = {"daily": "D", "weekly": "W", "monthly": "ME", "quarterly": "QE"}
    if rebalance_frequency not in freq_map:
        return {"error": f"Unknown frequency: {rebalance_frequency}"}

    rebalance_dates = set(
        daily_ret.resample(freq_map[rebalance_frequency]).last().index
    )

    tc = transaction_cost_bps / 10000
    portfolio_value = [initial_capital]
    current_w = w.copy()

    for date, row in daily_ret.iterrows():
        current_w = current_w * (1 + row.values)
        total = current_w.sum()
        if total > 0:
            current_w = current_w / total

        new_value = portfolio_value[-1] * total
        if date in rebalance_dates:
            turnover = np.sum(np.abs(current_w - w)) / 2
            new_value *= (1 - tc * turnover)
            current_w = w.copy()

        portfolio_value.append(new_value)

    portfolio_value = portfolio_value[1:]
    pv = pd.Series(portfolio_value, index=daily_ret.index)

    total_return = (pv.iloc[-1] / pv.iloc[0]) - 1
    years = len(pv) / 252
    cagr = (pv.iloc[-1] / pv.iloc[0]) ** (1 / years) - 1 if years > 0 else 0
    daily_pnl = pv.pct_change().dropna()
    ann_vol = float(daily_pnl.std() * np.sqrt(252))
    sharpe = float(cagr / ann_vol) if ann_vol > 0 else 0
    max_dd = float(((pv - pv.cummax()) / pv.cummax()).min())

    yearly = {}
    for year in sorted(pv.index.year.unique()):
        yr = pv[pv.index.year == year]
        if len(yr) > 1:
            yearly[str(year)] = _fmt_pct((yr.iloc[-1] / yr.iloc[0]) - 1)

    return {
        "portfolio": dict(zip(tickers, [round(x, 4) for x in weights])),
        "period": f"{start_date} to {end}",
        "rebalance_frequency": rebalance_frequency,
        "transaction_cost_bps": transaction_cost_bps,
        "initial_capital": initial_capital,
        "final_value": round(float(pv.iloc[-1]), 2),
        "total_return": _fmt_pct(total_return),
        "cagr": _fmt_pct(cagr),
        "annualized_volatility": _fmt_pct(ann_vol),
        "sharpe_ratio": _fmt_num(sharpe),
        "max_drawdown": _fmt_pct(max_dd),
        "yearly_returns": yearly,
    }


def efficient_frontier(
    tickers: list[str],
    num_points: int = 20,
    period: str = "2y",
    risk_free_rate: float = 0.04,
) -> dict:
    """Compute the efficient frontier for a set of assets."""
    if len(tickers) < 2:
        return {"error": "Need at least 2 tickers"}

    num_points = max(5, min(50, num_points))
    try:
        prices = _fetch_prices(tickers, period=period)
    except Exception as e:
        return {"error": f"Failed to fetch price data: {e}"}
    mu, cov = _annual_returns_cov(prices)
    n = len(tickers)
    rf = risk_free_rate

    bounds = [(0.0, 1.0)] * n
    x0 = np.array([1.0 / n] * n)

    min_ret = float(mu.min())
    max_ret = float(mu.max())
    target_returns = np.linspace(min_ret, max_ret, num_points)

    raw_frontier: list[tuple[float, float, float, dict]] = []
    for target in target_returns:
        cons = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=target: w @ mu.values - t},
        ]
        result = minimize(
            lambda w: w @ cov.values @ w, x0, method="SLSQP",
            bounds=bounds, constraints=cons,
        )
        if result.success:
            vol = float(np.sqrt(result.x @ cov.values @ result.x))
            ret = float(result.x @ mu.values)
            s = (ret - rf) / vol if vol > 0 else 0
            weights_dict = {
                t: round(float(w), 4)
                for t, w in zip(tickers, result.x)
                if w > 0.001
            }
            raw_frontier.append((ret, vol, s, weights_dict))

    def _to_point(item: tuple) -> dict:
        ret, vol, s, wts = item
        return {
            "expected_return": _fmt_pct(ret),
            "volatility": _fmt_pct(vol),
            "sharpe_ratio": _fmt_num(s),
            "weights": wts,
        }

    frontier = [_to_point(item) for item in raw_frontier]
    max_sharpe = _to_point(max(raw_frontier, key=lambda x: x[2])) if raw_frontier else None
    min_var = _to_point(min(raw_frontier, key=lambda x: x[1])) if raw_frontier else None

    return {
        "tickers": tickers,
        "period": period,
        "num_points": len(frontier),
        "frontier": frontier,
        "max_sharpe_portfolio": max_sharpe,
        "min_variance_portfolio": min_var,
    }
