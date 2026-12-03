import numpy as np
import pandas as pd
import pytest

from glazami.config import BacktestParams, RiskParams, StrategyParams
from glazami.data import synthetic_market_data
from glazami.validation import default_grid, monte_carlo, run_grid, walk_forward


def test_default_grid_size_and_uniqueness():
    grid = default_grid()
    assert len(grid) == 2 * 3 * 3  # сигнала x набора горизонтов x ширины стопа
    assert len(set((p.signal, p.lookbacks, p.stop_atr) for p in grid)) == len(grid)
    assert {p.signal for p in grid} == {"tsmom", "breakout"}


def test_run_grid_returns_one_row_per_variant():
    data = synthetic_market_data(n_days=700, n_instruments=3, seed=21)
    grid = default_grid(lookbacks=[(20,), (60,)], stop_atrs=(2.0,), signals=("breakout",))
    frame = run_grid(data, grid)
    assert len(frame) == 2
    assert {"signal", "lookbacks", "stop_atr", "sharpe", "cagr", "max_drawdown"} <= set(frame.columns)
    assert frame["sharpe"].is_monotonic_decreasing


def test_monte_carlo_is_reproducible_and_bounded():
    trades = pd.DataFrame(
        {
            "r_multiple": np.array([2.0, -1.0, 1.5, -1.0, 3.0, -1.0, -1.0, 0.5]),
            "risk_dollars": np.full(8, 500.0),
            "entry_equity": np.full(8, 100_000.0),
        }
    )
    a = monte_carlo(trades, n_sims=500, seed=1)
    b = monte_carlo(trades, n_sims=500, seed=1)
    assert a == b
    assert a["risk_fraction"] == pytest.approx(0.005)
    assert 0.0 <= a["ruin_probability"] <= 1.0
    assert 0.0 <= a["loss_probability"] <= 1.0
    assert a["max_drawdown_median"] <= 0.0
    assert a["final_equity_p05"] <= a["final_equity_median"] <= a["final_equity_p95"]


def test_monte_carlo_requires_trades():
    with pytest.raises(ValueError, match="no trades"):
        monte_carlo(pd.DataFrame({"r_multiple": [], "risk_dollars": [], "entry_equity": []}))


def test_walk_forward_selects_best_in_sample_and_keeps_oos_disjoint():
    data = synthetic_market_data(n_days=1500, n_instruments=3, seed=31)
    grid = default_grid(lookbacks=[(20,), (60,)], stop_atrs=(2.0,))
    warmup = 122
    is_days, oos_days = 400, 200
    result = walk_forward(data, grid, RiskParams(), BacktestParams(warmup=warmup), is_days=is_days, oos_days=oos_days)

    expected_folds = (len(data) - warmup - is_days) // oos_days
    assert len(result.selections) == expected_folds
    assert len(result.is_scores) == expected_folds * len(grid)

    for fold, group in result.is_scores.groupby("fold"):
        best = group.loc[group["is_sharpe"].idxmax()]
        chosen = result.selections[result.selections["fold"] == fold].iloc[0]
        assert chosen["lookbacks"] == best["lookbacks"]
        assert chosen["stop_atr"] == best["stop_atr"]

    oos = result.oos_returns
    assert oos.index.is_monotonic_increasing
    assert not oos.index.duplicated().any()
    assert oos.index[0] == data.close.index[warmup + is_days]
    assert result.oos_equity.iloc[-1] > 0
    summary = result.summary()
    assert summary["folds"] == expected_folds


def test_walk_forward_needs_enough_data():
    data = synthetic_market_data(n_days=300, n_instruments=2, seed=1)
    with pytest.raises(ValueError, match="not enough data"):
        walk_forward(data, default_grid(), is_days=1260, oos_days=252)
