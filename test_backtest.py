from datetime import date, timedelta
from unittest.mock import Mock

import pandas as pd
import pytest

import backtester as backtest


class FakeDataFrame:
    def __init__(self, empty: bool):
        self.empty = empty


class FakeYahooFinance:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def download(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return next(self.responses)


def test_retries_once_then_returns_data(monkeypatch):
    fake_yf = FakeYahooFinance([FakeDataFrame(True), FakeDataFrame(False)])
    sleeps = []
    monkeypatch.setattr(backtest, "yf", fake_yf)
    monkeypatch.setattr(backtest.time, "sleep", sleeps.append)

    data = backtest.get_price_data("AAPL", "2020-01-01")

    assert data.empty is False
    assert len(fake_yf.calls) == 2
    assert sleeps == [backtest.RETRY_DELAY_SECONDS]


@pytest.mark.parametrize(
    ("requested_date", "message"),
    [
        (date.today() + timedelta(days=1), "in the future"),
        (date.today(), "temporary data-fetch issue"),
        (date.today() - timedelta(days=1), "ticker likely doesn't exist"),
    ],
)
def test_empty_retries_have_date_aware_errors(monkeypatch, requested_date, message):
    fake_yf = FakeYahooFinance([FakeDataFrame(True), FakeDataFrame(True)])
    monkeypatch.setattr(backtest, "yf", fake_yf)
    monkeypatch.setattr(backtest.time, "sleep", lambda _: None)

    with pytest.raises(ValueError, match=message):
        backtest.get_price_data("NOPE", requested_date.isoformat())

    assert len(fake_yf.calls) == 2


def test_compute_rsi_uses_rolling_average_gains_and_losses():
    prices = pd.DataFrame({"Close": [100, 102, 101, 103, 102]})

    result = backtest.compute_rsi(prices, period=2)

    assert result["rsi"].iloc[:2].isna().all()
    assert result["rsi"].iloc[2:].tolist() == pytest.approx([66.6667] * 3)
    assert "rsi" not in prices


def test_generate_rsi_signals_holds_position_between_threshold_crossings():
    data = pd.DataFrame({"rsi": [50, 29, 25, 31, 71, 69, 28]})

    result = backtest.generate_rsi_signals(
        data, oversold_threshold=30, overbought_threshold=70
    )

    assert result["position"].tolist() == [0, 1, 1, 1, 0, 0, 1]
    assert "position" not in data


def test_compute_buy_and_hold_tracks_the_close_price_from_the_first_day():
    prices = pd.DataFrame({"Close": [100, 110, 90, 120]})

    result = backtest.compute_buy_and_hold(prices, initial_capital=1000)

    assert result.tolist() == [1000, 1100, 900, 1200]


def test_run_comparison_reuses_one_buy_and_hold_curve(monkeypatch):
    price_data = pd.DataFrame({"Close": [100, 110]})
    shared_buy_and_hold = pd.Series([1000, 1100])
    ma_result = {"equity_curve": [1000, 1050]}
    rsi_result = {"equity_curve": [1000, 1075]}

    mocked_get_price_data = Mock(return_value=price_data)
    mocked_compute_buy_and_hold = Mock(return_value=shared_buy_and_hold)
    mocked_run_backtest = Mock(side_effect=[ma_result, rsi_result])

    monkeypatch.setattr(backtest, "get_price_data", mocked_get_price_data)
    monkeypatch.setattr(
        backtest, "compute_buy_and_hold", mocked_compute_buy_and_hold
    )
    monkeypatch.setattr(backtest, "run_backtest", mocked_run_backtest)

    result = backtest.run_comparison(
        ticker="AAPL",
        start_date="2022-01-01",
        initial_capital=1000,
        ma_config={"fast_window": 10, "slow_window": 50},
        rsi_config={
            "rsi_period": 14,
            "oversold_threshold": 30,
            "overbought_threshold": 70,
        },
    )

    expected_ma_config = {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "initial_capital": 1000,
        "strategy_type": "ma_crossover",
        "fast_window": 10,
        "slow_window": 50,
    }
    expected_rsi_config = {
        "ticker": "AAPL",
        "start_date": "2022-01-01",
        "initial_capital": 1000,
        "strategy_type": "rsi",
        "rsi_period": 14,
        "oversold_threshold": 30,
        "overbought_threshold": 70,
    }

    mocked_get_price_data.assert_called_once_with("AAPL", "2022-01-01")
    mocked_compute_buy_and_hold.assert_called_once_with(price_data, 1000)

    assert mocked_run_backtest.call_count == 2
    assert mocked_run_backtest.call_args_list[0].args[0] == expected_ma_config
    assert mocked_run_backtest.call_args_list[1].args[0] == expected_rsi_config

    for call_args in mocked_run_backtest.call_args_list:
        assert call_args.kwargs["price_data"] is price_data
        assert call_args.kwargs["buy_and_hold_curve"] is shared_buy_and_hold

    assert result == {
        "ma_result": ma_result,
        "rsi_result": rsi_result,
        "buy_and_hold_curve": [1000, 1100],
    }


def test_sweep_ma_windows_reuses_data_and_tests_all_valid_pairs(monkeypatch):
    price_data = pd.DataFrame({"Close": [100, 110]})
    mocked_get_price_data = Mock(return_value=price_data)
    returns = {(5, 10): 2.0, (5, 20): 7.0, (10, 20): 4.0}

    def fake_run_backtest(config, **_kwargs):
        pair = (config["fast_window"], config["slow_window"])
        return {
            "stats": {
                "total_return_pct": returns[pair],
                "max_drawdown_pct": -1.5,
            }
        }

    mocked_run_backtest = Mock(side_effect=fake_run_backtest)
    monkeypatch.setattr(backtest, "get_price_data", mocked_get_price_data)
    monkeypatch.setattr(backtest, "run_backtest", mocked_run_backtest)

    results = backtest.sweep_ma_windows(
        ticker="AAPL",
        start_date="2022-01-01",
        initial_capital=1000,
        fast_windows=[5, 10],
        slow_windows=[10, 20],
    )

    mocked_get_price_data.assert_called_once_with("AAPL", "2022-01-01")
    tested_pairs = {
        (call.args[0]["fast_window"], call.args[0]["slow_window"])
        for call in mocked_run_backtest.call_args_list
    }
    assert tested_pairs == {(5, 10), (5, 20), (10, 20)}
    assert mocked_run_backtest.call_count == 3
    for call in mocked_run_backtest.call_args_list:
        assert call.args[0]["strategy_type"] == "ma_crossover"
        assert call.kwargs["price_data"] is price_data

    assert results == [
        {
            "fast_window": 5,
            "slow_window": 20,
            "total_return_pct": 7.0,
            "max_drawdown_pct": -1.5,
        },
        {
            "fast_window": 10,
            "slow_window": 20,
            "total_return_pct": 4.0,
            "max_drawdown_pct": -1.5,
        },
        {
            "fast_window": 5,
            "slow_window": 10,
            "total_return_pct": 2.0,
            "max_drawdown_pct": -1.5,
        },
    ]
