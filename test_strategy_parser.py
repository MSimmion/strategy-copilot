import pytest

from strategy_parser import _normalize_keywords, parse_strategy


def test_parses_slash_window_and_year():
    assert parse_strategy("10/50 day moving average crossover on AAPL since 2022") == {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "fast_window": 10,
        "slow_window": 50,
        "initial_capital": 10000.0,
    }


def test_parses_and_window_iso_date_and_capital():
    assert parse_strategy(
        "20 and 100 day MA crossover on TSLA from 2020-01-01 with initial capital $25,000"
    ) == {
        "ticker": "TSLA",
        "start_date": "2020-01-01",
        "fast_window": 20,
        "slow_window": 100,
        "initial_capital": 25000.0,
    }


def test_parses_fields_in_any_sentence_order():
    assert parse_strategy(
        "Initial capital: $5,000; since 2021, AAPL uses a 50/10 day moving average crossover."
    ) == {
        "ticker": "AAPL",
        "start_date": "2021-01-01",
        "fast_window": 10,
        "slow_window": 50,
        "initial_capital": 5000.0,
    }


def test_parses_labeled_windows_in_any_order():
    assert parse_strategy(
        "From 2020-01-01, use slow 100 day and fast 20 day averages for ticker TSLA."
    ) == {
        "ticker": "TSLA",
        "start_date": "2020-01-01",
        "fast_window": 20,
        "slow_window": 100,
        "initial_capital": 10000.0,
    }


@pytest.mark.parametrize("window_phrase", ["10 and 50 day windows", "10 day and 50 day window"])
def test_parses_day_window_phrases(window_phrase):
    assert parse_strategy(f"AAPL uses {window_phrase} since 2022") == {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "fast_window": 10,
        "slow_window": 50,
        "initial_capital": 10000.0,
    }


def test_parses_plural_days_and_moving_averages():
    assert parse_strategy("AAPL uses 10 and 50 days moving averages since 2022") == {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "fast_window": 10,
        "slow_window": 50,
        "initial_capital": 10000.0,
    }


def test_parses_day_and_day_moving_average_pattern():
    assert parse_strategy("10 day and 50 day moving average crossover on AAPL since 2022") == {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "fast_window": 10,
        "slow_window": 50,
        "initial_capital": 10000.0,
    }


def test_parses_number_first_fast_and_slow_windows():
    assert parse_strategy("AAPL: 10 day fast window and 50 day slow window since 2022") == {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "fast_window": 10,
        "slow_window": 50,
        "initial_capital": 10000.0,
    }


def test_corrects_close_strategy_keyword_typos_without_changing_ticker():
    assert _normalize_keywords("averge crossver sicne AAPL 2022-01-01") == (
        "average crossover since AAPL 2022-01-01"
    )
    assert parse_strategy("10 and 50 day moving averge crossver on AAPL sicne 2022") == {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "fast_window": 10,
        "slow_window": 50,
        "initial_capital": 10000.0,
    }


@pytest.mark.parametrize(
    ("description", "ticker"),
    [
        ("10/50 day moving average crossover on 0700.HK since 2022", "0700.HK"),
        ("7203.T uses 10 and 50 day windows since 2022", "7203.T"),
    ],
)
def test_parses_digit_prefixed_exchange_tickers(description, ticker):
    assert parse_strategy(description)["ticker"] == ticker


def test_parses_rsi_strategy_with_default_period():
    assert parse_strategy(
        "RSI strategy on AAPL since 2022 with oversold 30 and overbought 70"
    ) == {
        "strategy_type": "rsi",
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "rsi_period": 14,
        "oversold_threshold": 30,
        "overbought_threshold": 70,
        "initial_capital": 10000.0,
    }


def test_parses_rsi_period_and_buy_sell_thresholds():
    assert parse_strategy(
        "14-day RSI on TSLA from 2020-01-01, buy below 30 sell above 70"
    ) == {
        "strategy_type": "rsi",
        "ticker": "TSLA",
        "start_date": "2020-01-01",
        "rsi_period": 14,
        "oversold_threshold": 30,
        "overbought_threshold": 70,
        "initial_capital": 10000.0,
    }


@pytest.mark.parametrize(
    ("description", "message"),
    [
        ("moving average crossover on AAPL since 2022", "window sizes"),
        ("10/50 day moving average crossover since 2022", "ticker"),
    ],
)
def test_reports_missing_required_fields(description, message):
    with pytest.raises(ValueError, match=message):
        parse_strategy(description)