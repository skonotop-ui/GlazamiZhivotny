import numpy as np
import pandas as pd
import pytest

from glazami.config import BacktestParams, RiskParams, StrategyParams
from glazami.data import synthetic_market_data
from glazami.validation import (
    block_length_auto,
    bootstrap_consistency,
    default_grid,
    monte_carlo,
    run_grid,
    walk_forward,
)


def test_default_grid_size_and_uniqueness():
    grid = default_grid()
    assert len(grid) == 2 * 3 * 4  # сигнала x набора горизонтов x ширины стопа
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
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.normal(0.0003, 0.004, 1200))
    a = monte_carlo(returns, n_sims=500, seed=1)
    b = monte_carlo(returns, n_sims=500, seed=1)
    assert a == b
    assert a["n_days"] == 1200
    assert 0.0 <= a["ruin_probability"] <= 1.0
    assert 0.0 <= a["loss_probability"] <= 1.0
    assert a["max_drawdown_median"] <= 0.0
    assert a["final_equity_p05"] <= a["final_equity_median"] <= a["final_equity_p95"]


def test_monte_carlo_samples_the_whole_calendar_not_only_closed_trades():
    """Сэмплируются все дни портфеля, включая те, когда сделки не закрывались.

    Раньше процедура видела 807 дней из 7277 — только даты выходов — и потому
    систематически занижала риск: 89% истории в неё не попадало.
    """
    rng = np.random.default_rng(7)
    # убыточная стратегия: минус чаще и больше, чем плюс
    returns = pd.Series(np.where(rng.random(2000) < 0.55, -0.004, 0.003))
    mc = monte_carlo(returns, n_sims=800, seed=2)
    assert mc["n_days"] == 2000
    assert mc["final_equity_median"] < 1.0
    assert mc["loss_probability"] > 0.5


def test_monte_carlo_requires_returns():
    with pytest.raises(ValueError, match="no daily returns"):
        monte_carlo(pd.Series([np.nan]))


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


def test_mc_sensitivity_script_runs_on_synthetic_returns():
    """Скрипт чувствительности должен работать через публичный API пакета.

    Проверяем не цифры, а то, что отчёт строится и что разброс по блокам
    действительно измеряется: иначе скрипт молча перестанет ловить артефакты.
    """
    import importlib.util
    import os
    from pathlib import Path

    # в одиночном файле __file__ указывает на него самого: ищем корень по маркерам
    here = Path(__file__).resolve().parent
    root = here.parent if (here.parent / "scripts" / "mc_sensitivity.py").exists() else Path(os.getcwd())
    script = root / "scripts" / "mc_sensitivity.py"
    if not script.exists():
        pytest.skip("скрипт доступен только из репозитория, не из одиночного файла")
    spec = importlib.util.spec_from_file_location("mc_sensitivity", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rng = np.random.default_rng(11)
    returns = pd.Series(rng.normal(-0.0002, 0.005, 900))
    frame = module.sensitivity(returns, [5, 21, 63], n_sims=300, seed=3)
    assert set(frame["блок, дн."]) == {5, 21, 63}
    assert set(frame["схема"]) == {"stationary", "circular", "moving"}
    assert len(frame) == 9
    assert frame["вероятность убытка, %"].between(0, 100).all()
    text = module.verdict(frame, auto_block=21, errors={"moving": -0.3, "circular": 0.0, "stationary": 0.0})
    assert "разброс вероятности убытка" in text
    assert "moving" in text


def test_bootstrap_preserves_sample_mean_for_unbiased_schemes():
    """Ожидание суммы пути = n × среднее ряда — обязательное свойство схемы.

    наивный moving-block этому не удовлетворяет: дни в начале и конце ряда
    попадают в выборку блоков в block раз реже, поэтому при концентрации
    дохода на краю истории он систематически занижает результат.
    Circular и stationary такого смещения не имеют.
    """
    rng = np.random.default_rng(5)
    # доход сконцентрирован в начале: худший случай для краевого смещения
    values = rng.normal(0.0, 0.002, 3000)
    values[:200] += 0.0008
    series = pd.Series(values)
    # смещение растёт с длиной блока: берём заведомо большой блок
    result = bootstrap_consistency(series, block_days=200, n_sims=1500, seed=1)
    errors = {m: v["relative_error"] for m, v in result["methods"].items()}
    assert abs(errors["circular"]) < 0.05, errors
    assert abs(errors["stationary"]) < 0.05, errors
    # смещение вниз и заметное: при блоке 200 дней оно около -19%
    assert errors["moving"] < -0.1, errors
    assert abs(errors["moving"]) > 10 * max(abs(errors["circular"]), abs(errors["stationary"]))


def test_block_length_auto_grows_with_serial_dependence():
    """Politis–White: белый шум даёт короткий блок, кластеризация — длинный."""
    rng = np.random.default_rng(0)
    white = rng.normal(0, 0.005, 4000)
    clustered = np.empty(4000)
    clustered[0] = 0.005
    for t in range(1, 4000):
        clustered[t] = abs(0.9 * clustered[t - 1] + rng.normal(0, 0.002))
    short = block_length_auto(white)["block_auto"]
    long = block_length_auto(clustered)["block_auto"]
    assert short is not None and long is not None
    assert short <= 5
    assert long >= short


def test_stationary_bootstrap_is_default_and_rejects_unknown_method():
    rng = np.random.default_rng(2)
    returns = pd.Series(rng.normal(0.0002, 0.004, 600))
    default = monte_carlo(returns, n_sims=200, seed=0)
    stationary = monte_carlo(returns, n_sims=200, seed=0, method="stationary")
    assert default["method"] == "stationary"
    assert default == stationary
    with pytest.raises(ValueError, match="unknown bootstrap method"):
        monte_carlo(returns, n_sims=100, method="какой-то")
