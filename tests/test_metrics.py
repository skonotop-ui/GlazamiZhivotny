import math

import numpy as np
import pandas as pd
import pytest

from glazami.config import StrategyParams
from glazami.data import synthetic_market_data
from glazami.backtest import run_backtest
from glazami.metrics import (
    annualized_return,
    annualized_vol,
    deflated_sharpe_ratio,
    dollar_beta,
    information_ratio,
    drawdown_series,
    expected_max_sharpe,
    max_drawdown_info,
    performance_summary,
    probabilistic_sharpe_ratio,
    sharpe,
    sortino,
    t_stat,
    trade_stats,
    ulcer_index,
)


def series(values):
    return pd.Series(values, dtype=float)


def test_drawdown_series_and_max_drawdown():
    equity = series([100, 120, 90, 110, 130])
    dd = drawdown_series(equity)
    assert dd.tolist() == [0.0, 0.0, -0.25, pytest.approx(-0.0833333333), 0.0]
    info = max_drawdown_info(equity)
    assert info["depth"] == pytest.approx(-0.25)
    assert info["peak"] == 1
    assert info["trough"] == 2
    assert info["recovery"] == 4


def test_max_drawdown_without_recovery():
    info = max_drawdown_info(series([100, 80, 70]))
    assert info["depth"] == pytest.approx(-0.30)
    assert info["recovery"] is None


def test_annualized_return_and_vol():
    equity = series([100, 200])
    assert annualized_return(equity, periods=1) == pytest.approx(1.0)  # удвоение за период
    yearly = series(np.linspace(100, 200, 253))
    assert annualized_return(yearly, periods=252) == pytest.approx(1.0)  # удвоение за 252 бара
    rets = series([0.01, -0.01, 0.02, 0.0])
    assert annualized_vol(rets) == pytest.approx(rets.std(ddof=1) * math.sqrt(252))


def test_sharpe_and_sortino():
    rets = series([0.01, -0.01, 0.02, 0.0])
    expected = rets.mean() / rets.std(ddof=1) * math.sqrt(252)
    assert sharpe(rets) == pytest.approx(expected)
    downside = np.minimum(rets.to_numpy(), 0.0)
    expected_sortino = rets.mean() / math.sqrt(np.mean(downside**2)) * math.sqrt(252)
    assert sortino(rets) == pytest.approx(expected_sortino)
    assert math.isnan(sharpe(series([0.01, 0.01, 0.01])))  # нулевая дисперсия


def test_ulcer_index():
    assert ulcer_index(series([100, 100, 100])) == 0.0
    assert ulcer_index(series([100, 90])) == pytest.approx(math.sqrt(0.005))


def test_t_stat():
    x = series([1.0, 2.0, 3.0, 4.0])
    assert t_stat(x) == pytest.approx(2.5 / (1.2909944487358056 / 2))


def test_probabilistic_sharpe_ratio_bounds():
    assert probabilistic_sharpe_ratio(0.0, 100, 0.0, 3.0) == pytest.approx(0.5)
    assert probabilistic_sharpe_ratio(0.2, 500, 0.0, 3.0) > 0.99
    assert probabilistic_sharpe_ratio(-0.2, 500, 0.0, 3.0) < 0.01


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1.0, 1) == 0.0
    one = expected_max_sharpe(1.0, 10)
    many = expected_max_sharpe(1.0, 1000)
    assert 0 < one < many


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0.0005, 0.01, 2000))
    few = deflated_sharpe_ratio(rets, n_trials=1, sr_variance=0.0001)
    many = deflated_sharpe_ratio(rets, n_trials=500, sr_variance=0.0001)
    assert 0 <= many <= few <= 1


def test_trade_stats_on_known_trades():
    trades = pd.DataFrame({"r_multiple": [2.0, -1.0, 1.0, -1.0], "bars_held": [10, 5, 8, 3], "side": [1, -1, 1, -1], "costs": [1.0, 1.0, 1.0, 1.0]})
    stats = trade_stats(trades)
    assert stats["trades"] == 4
    assert stats["win_rate"] == 0.5
    assert stats["avg_win_r"] == 1.5
    assert stats["avg_loss_r"] == -1.0
    assert stats["payoff_ratio"] == 1.5
    assert stats["profit_factor"] == 1.5
    assert stats["expectancy_r"] == 0.25
    assert stats["long_share"] == 0.5
    assert stats["total_costs"] == 4.0


def test_trade_stats_empty():
    stats = trade_stats(pd.DataFrame({"r_multiple": [], "bars_held": [], "side": [], "costs": []}))
    assert stats["trades"] == 0
    assert math.isnan(stats["win_rate"])


def test_performance_summary_on_backtest():
    data = synthetic_market_data(n_days=800, n_instruments=4, seed=12)
    result = run_backtest(data, StrategyParams())
    summary = performance_summary(result)
    assert summary["bars"] == len(result.equity)
    assert summary["max_drawdown"] <= 0
    assert summary["final_equity"] > 0
    assert summary["trades"] == len(result.trades)
    assert 0.0 <= summary["time_in_market"] <= 1.0
    assert summary["max_positions"] <= result.risk.max_positions
    assert summary["tail_kurtosis"] >= 0
    assert summary["ruin_date"] is None


def test_sharpe_honours_risk_free_rate():
    """Sharpe с безрисковой ставкой должен быть ниже «сырого» ровно на её вклад."""
    idx = pd.bdate_range("2020-01-01", periods=252)
    returns = pd.Series(np.full(252, 0.0004), index=idx)  # 10% годовых без волатильности
    returns.iloc[::2] += 0.0002
    returns.iloc[1::2] -= 0.0002
    raw = sharpe(returns)
    net = sharpe(returns, rf=0.03)
    assert net < raw
    # при ставке 3% годовых дневная надбавка 0.03/252
    expected = (returns.mean() - 0.03 / 252) / returns.std(ddof=1) * np.sqrt(252)
    assert net == pytest.approx(expected, rel=1e-9)


def test_information_ratio_is_zero_for_identical_series():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(0)
    series = pd.Series(rng.normal(0, 0.01, 200), index=idx)
    assert information_ratio(series, series) == pytest.approx(0.0, abs=1e-9)


def test_dollar_beta_of_doubled_series_is_two():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(1)
    dollar = pd.Series(rng.normal(0, 0.01, 200), index=idx)
    assert dollar_beta(2.0 * dollar, dollar) == pytest.approx(2.0, rel=1e-9)
