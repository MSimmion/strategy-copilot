from __future__ import annotations

from datetime import date
import time
from typing import Any

try:
    import yfinance as yf
except ImportError:
    yf = None

from strategy_parser import parse_strategy


RETRY_DELAY_SECONDS = 1


def get_price_data(ticker: str, start_date: str) -> Any:
    """Download price data, retrying once when Yahoo returns no rows."""
    if yf is None:
        raise ImportError("get_price_data requires the 'yfinance' package.")

    data = yf.download(ticker, start=start_date, progress=False)
    if not data.empty:
        return data

    time.sleep(RETRY_DELAY_SECONDS)
    data = yf.download(ticker, start=start_date, progress=False)
    if not data.empty:
        return data

    requested_date = date.fromisoformat(start_date)
    today = date.today()
    if requested_date > today:
        raise ValueError(
            f"No price data for {ticker}: requested data {start_date} is in the future relative to today."
        )
    if requested_date == today:
        raise ValueError(
            f"No price data for {ticker}: this appears to be a temporary data-fetch issue."
        )
    raise ValueError(
        f"No price data for {ticker}: the ticker likely doesn't exist."
    )


def add_moving_averages(df, fast_window: int, slow_window: int):
    df = df.copy()
    df["fast_ma"] = df["Close"].rolling(window=fast_window).mean()
    df["slow_ma"] = df["Close"].rolling(window=slow_window).mean()
    return df


def generate_signals(df):
    df = df.copy()
    df["signal"] = 0
    df.loc[df["fast_ma"] > df["slow_ma"], "signal"] = 1
    df["position"] = df["signal"].shift(1)
    return df


def compute_rsi(df, period: int):
    """Add a standard 0-100 RSI column based on rolling average gains/losses."""
    df = df.copy()
    delta = df["Close"].diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.rolling(window=period, min_periods=period).mean()
    average_loss = losses.rolling(window=period, min_periods=period).mean()
    relative_strength = average_gain / average_loss
    df["rsi"] = 100 - (100 / (1 + relative_strength))
    return df


def generate_rsi_signals(df, oversold_threshold: int, overbought_threshold: int):
    """Enter below oversold and exit above overbought, retaining prior state."""
    df = df.copy()
    previous_rsi = df["rsi"].shift(1)
    enters_long = (previous_rsi >= oversold_threshold) & (
        df["rsi"] < oversold_threshold
    )
    exits_long = (previous_rsi <= overbought_threshold) & (
        df["rsi"] > overbought_threshold
    )

    df["position"] = float("nan")
    df.loc[enters_long, "position"] = 1
    df.loc[exits_long, "position"] = 0
    df["position"] = df["position"].ffill().fillna(0).astype(int)
    return df


def simulate_portfolio(df, initial_capital: float = 10000.0):
    df = df.copy()
    df["daily_return"] = df["Close"].pct_change()
    df["strategy_return"] = df["daily_return"] * df["position"]
    df["equity_curve"] = initial_capital * (
        1 + df["strategy_return"].fillna(0)
    ).cumprod()
    return df


def compute_buy_and_hold(df, initial_capital: float = 10000.0):
    """Return the equity curve from buying on the first day and holding."""
    close = df["Close"]
    if hasattr(close, "squeeze"):
        close = close.squeeze()
    return initial_capital * (close / close.iloc[0])


def compute_stats(df):
    total_return = df["equity_curve"].iloc[-1] / df["equity_curve"].iloc[0] - 1
    running_max = df["equity_curve"].cummax()
    drawdown = (df["equity_curve"] - running_max) / running_max
    max_drawdown = drawdown.min()
    return {
        "total_return_pct": round(total_return * 100, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "final_equity": round(df["equity_curve"].iloc[-1], 2),
    }


def run_backtest(
    config: dict,
    price_data: Any | None = None,
    buy_and_hold_curve: Any | None = None,
) -> dict:
    """Run one strategy, optionally reusing already-fetched benchmark data."""
    df = (
        price_data.copy()
        if price_data is not None
        else get_price_data(config["ticker"], config["start_date"])
    )

    strategy_type = config.get("strategy_type", "ma_crossover")
    if strategy_type == "ma_crossover":
        if config["fast_window"] == config["slow_window"]:
            raise ValueError(
                "Fast and slow windows must be different for a crossover strategy"
            )
        df = add_moving_averages(df, config["fast_window"], config["slow_window"])
        df = generate_signals(df)
    elif strategy_type == "rsi":
        df = compute_rsi(df, config["rsi_period"])
        df = generate_rsi_signals(
            df,
            config["oversold_threshold"],
            config["overbought_threshold"],
        )
    else:
        raise ValueError(f"Unsupported strategy type: {strategy_type}")

    initial_capital = config.get("initial_capital", 10000.0)
    df = simulate_portfolio(df, initial_capital)
    stats = compute_stats(df)

    if buy_and_hold_curve is None:
        buy_and_hold_curve = compute_buy_and_hold(df, initial_capital)

    return {
        "stats": stats,
        "equity_curve": df["equity_curve"].tolist(),
        "buy_and_hold_curve": buy_and_hold_curve.tolist(),
        "dates": df.index.strftime("%Y-%m-%d").tolist(),
    }


def run_comparison(
    ticker: str,
    start_date: str,
    initial_capital: float,
    ma_config: dict,
    rsi_config: dict,
) -> dict:
    """Run MA and RSI strategies against a shared buy-and-hold benchmark."""
    price_data = get_price_data(ticker, start_date)
    buy_and_hold_curve = compute_buy_and_hold(price_data, initial_capital)

    ma_backtest_config = {
        **ma_config,
        "ticker": ticker,
        "start_date": start_date,
        "initial_capital": initial_capital,
        "strategy_type": "ma_crossover",
    }
    rsi_backtest_config = {
        **rsi_config,
        "ticker": ticker,
        "start_date": start_date,
        "initial_capital": initial_capital,
        "strategy_type": "rsi",
    }

    ma_result = run_backtest(
        ma_backtest_config,
        price_data=price_data,
        buy_and_hold_curve=buy_and_hold_curve,
    )
    rsi_result = run_backtest(
        rsi_backtest_config,
        price_data=price_data,
        buy_and_hold_curve=buy_and_hold_curve,
    )

    return {
        "ma_result": ma_result,
        "rsi_result": rsi_result,
        "buy_and_hold_curve": buy_and_hold_curve.squeeze().tolist(),
    }


def sweep_ma_windows(
    ticker: str,
    start_date: str,
    initial_capital: float,
    fast_windows: list[int],
    slow_windows: list[int],
) -> list[dict]:
    """Rank all valid MA-window pairs using one shared price-data download."""
    price_data = get_price_data(ticker, start_date)
    buy_and_hold_curve = compute_buy_and_hold(price_data, initial_capital)
    results = []

    for fast_window in fast_windows:
        for slow_window in slow_windows:
            if fast_window == slow_window:
                continue

            backtest_result = run_backtest(
                {
                    "ticker": ticker,
                    "start_date": start_date,
                    "initial_capital": initial_capital,
                    "strategy_type": "ma_crossover",
                    "fast_window": fast_window,
                    "slow_window": slow_window,
                },
                price_data=price_data,
                buy_and_hold_curve=buy_and_hold_curve,
            )
            stats = backtest_result["stats"]
            results.append(
                {
                    "fast_window": fast_window,
                    "slow_window": slow_window,
                    "total_return_pct": stats["total_return_pct"],
                    "max_drawdown_pct": stats["max_drawdown_pct"],
                }
            )

    return sorted(results, key=lambda result: result["total_return_pct"], reverse=True)


if __name__ == "__main__":
    config = {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "fast_window": 10,
        "slow_window": 50,
    }
    text = "crossover strategy on GOOG"
    config = parse_strategy(text)
    print("Parsed config:", config)
    result = run_backtest(config)
    print(result["stats"])
