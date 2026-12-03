"""Проверка устойчивости стратегии: перебор параметров, walk-forward, Монте-Карло.

Зачем это нужно. Любую стратегию можно «подогнать» под историю, перебрав
десятки вариантов. Поэтому результат считается честным только если:
  * параметры выбираются на одном отрезке, а проверяются на другом (walk-forward);
  * видно, что доходность не держится на одной удачной комбинации (перебор);
  * оценены не только средние, но и хвосты распределения (Монте-Карло).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .backtest import _auto_warmup, run_backtest
from .config import BacktestParams, RiskParams, StrategyParams
from .data import MarketData
from .metrics import annualized_return, annualized_vol, max_drawdown_info, sharpe, t_stat


def default_grid(
    lookbacks: list[tuple[int, ...]] | None = None,
    stop_atrs: tuple[float | None, ...] = (6.0, 8.0, 10.0, None),
    signals: tuple[str, ...] = ("tsmom", "breakout"),
    risk_atr: float | None = None,
) -> list[StrategyParams]:
    """Стандартная сетка: тип сигнала x горизонты тренда x ширина стопа.

    1R по умолчанию равен стопу, поэтому «риск 1% на сделку» — это и есть
    максимальная потеря при стопе, а не 2.7% от неё.
    """
    if lookbacks is None:
        lookbacks = [(20, 60, 120, 250), (60, 120, 250), (50, 100, 200)]
    grid: list[StrategyParams] = []
    for signal in signals:
        for lb in lookbacks:
            for k in stop_atrs:
                grid.append(
                    StrategyParams(
                        signal=signal,  # type: ignore[arg-type]
                        lookbacks=tuple(lb),
                        risk_atr=risk_atr,
                        stop_atr=None if k is None else float(k),
                    )
                )
    return grid


def _stop_label(value: float | None) -> str:
    return "нет" if value is None else f"{value:g}"


def _run_task(args: tuple) -> object:
    data, strategy, risk, bt = args
    return run_backtest(data, strategy, risk, bt)


def _run_many(tasks: list[tuple], n_jobs: int) -> list:
    if n_jobs <= 1 or len(tasks) <= 1:
        return [_run_task(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        return list(pool.map(_run_task, tasks))


def run_grid(
    data: MarketData,
    grid: list[StrategyParams],
    risk: RiskParams | None = None,
    bt: BacktestParams | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Прогнать все комбинации параметров на одном наборе данных."""
    risk = risk or RiskParams()
    bt = bt or BacktestParams()
    results = _run_many([(data, p, risk, bt) for p in grid], n_jobs)
    rows = []
    for params, res in zip(grid, results):
        mdd = max_drawdown_info(res.equity)
        rows.append(
            {
                "signal": params.signal,
                "lookbacks": ",".join(str(x) for x in params.lookbacks),
                "stop_atr": _stop_label(params.stop_atr),
                "sharpe": sharpe(res.returns),
                "cagr": annualized_return(res.equity),
                "vol": annualized_vol(res.returns),
                "max_drawdown": float(mdd["depth"]),
                "trades": int(len(res.trades)),
                "final_equity": float(res.equity.iloc[-1]),
            }
        )
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False, ignore_index=True)


@dataclass
class WalkForwardResult:
    oos_returns: pd.Series
    oos_equity: pd.Series
    selections: pd.DataFrame
    is_scores: pd.DataFrame

    def summary(self, periods: float = 252.0) -> dict:
        mdd = max_drawdown_info(self.oos_equity)
        return {
            "cagr": annualized_return(self.oos_equity, periods),
            "vol": annualized_vol(self.oos_returns, periods),
            "sharpe": sharpe(self.oos_returns, periods),
            "t_stat": t_stat(self.oos_returns),
            "max_drawdown": float(mdd["depth"]),
            "years": (self.oos_equity.index[-1] - self.oos_equity.index[0]).days / 365.25,
            "folds": int(len(self.selections)),
        }


def walk_forward(
    data: MarketData,
    grid: list[StrategyParams],
    risk: RiskParams | None = None,
    bt: BacktestParams | None = None,
    is_days: int = 1260,
    oos_days: int = 252,
    step: int = 252,
    n_jobs: int = 1,
) -> WalkForwardResult:
    """Скользящая проверка: выбор параметров на in-sample, проверка на out-of-sample.

    На каждом шаге лучший по Sharpe вариант выбирается только по прошлому
    (is_days), затем применяется к следующему, невиданному отрезку (oos_days).
    Итоговая кривая собирается только из out-of-sample доходностей.
    """
    risk = risk or RiskParams()
    bt = bt or BacktestParams()
    if not grid:
        raise ValueError("grid is empty")
    warmup = bt.warmup if bt.warmup is not None else max(_auto_warmup(p, bt) for p in grid)

    index = data.close.index
    n = len(index)
    folds: list[tuple[int, int, int]] = []
    a = warmup
    while a + is_days + oos_days <= n:
        folds.append((a, a + is_days, a + is_days + oos_days))
        a += step
    if not folds:
        raise ValueError("not enough data for a single walk-forward fold")

    bt_w = replace(bt, warmup=warmup)
    tasks = [(data.iloc(a - warmup, c), p, risk, bt_w) for (a, _, c) in folds for p in grid]
    results = _run_many(tasks, n_jobs)

    selections = []
    score_rows = []
    oos_parts = []
    n_grid = len(grid)
    for k, (a, b, c) in enumerate(folds):
        is_start, is_end = index[a], index[b - 1]
        oos_start, oos_end = index[b], index[c - 1]
        best_j = 0
        best_score = -np.inf
        for j, params in enumerate(grid):
            res = results[k * n_grid + j]
            is_ret = res.returns.loc[is_start:is_end]
            score = sharpe(is_ret)
            score_rows.append(
                {
                    "fold": k,
                    "signal": params.signal,
                    "lookbacks": ",".join(str(x) for x in params.lookbacks),
                    "stop_atr": _stop_label(params.stop_atr),
                    "is_sharpe": score,
                }
            )
            if np.isfinite(score) and score > best_score:
                best_score = float(score)
                best_j = j
        best_params = grid[best_j]
        best_res = results[k * n_grid + best_j]
        oos_ret = best_res.returns.loc[oos_start:oos_end]
        oos_parts.append(oos_ret)
        selections.append(
            {
                "fold": k,
                "is_start": is_start,
                "is_end": is_end,
                "oos_start": oos_start,
                "oos_end": oos_end,
                "signal": best_params.signal,
                "lookbacks": ",".join(str(x) for x in best_params.lookbacks),
                "stop_atr": _stop_label(best_params.stop_atr),
                "is_sharpe": best_score,
                "oos_sharpe": sharpe(oos_ret),
                "oos_return": float((1.0 + oos_ret).prod() - 1.0),
            }
        )

    oos_returns = pd.concat(oos_parts).sort_index()
    oos_returns = oos_returns[~oos_returns.index.duplicated(keep="first")]
    oos_equity = float(risk.initial_equity) * (1.0 + oos_returns).cumprod()
    oos_equity.name = "oos_equity"
    return WalkForwardResult(
        oos_returns=oos_returns,
        oos_equity=oos_equity,
        selections=pd.DataFrame(selections),
        is_scores=pd.DataFrame(score_rows),
    )


def monte_carlo(
    trades: pd.DataFrame,
    risk_fraction: float | None = None,
    n_sims: int = 2000,
    seed: int = 0,
    ruin_level: float = 0.5,
) -> dict:
    """Блочный бутстрап: пересэмплируем *дни*, а не отдельные сделки.

    Почему не по сделкам. Сделки кластеризуются по датам и коррелированы
    (общий долларовый фактор, гэпы): тасовка отдельных R-кратных делает
    убытки независимыми и систематически занижает риск серии. Поэтому
    сначала сворачиваем сделки по дате выхода в дневной P&L портфеля,
    затем тянем блоки дней (block_days) с возвращением.

    Внутри блока порядок и совместность сделок сохраняются, значит
    сохраняются и «плохие дни», в которые закрылось много позиций сразу.
    """
    frame = trades.copy()
    if "exit_date" in frame.columns:
        frame["exit_date"] = pd.to_datetime(frame["exit_date"])
    else:
        # синтетическая последовательность: каждая сделка — отдельный «день»
        frame["exit_date"] = pd.date_range("2000-01-01", periods=len(frame), freq="D")
    if risk_fraction is None:
        rf = frame["risk_dollars"] / frame["entry_equity"].replace(0, np.nan)
        risk_fraction = float(rf.dropna().median())

    # дневной вклад сделок в капитал, в долях (риск-доля × R)
    frame["frac"] = (frame["risk_dollars"] / frame["entry_equity"].replace(0, np.nan)).fillna(risk_fraction) * frame["r_multiple"]
    daily = frame.groupby("exit_date")["frac"].sum().sort_index()
    daily = daily[np.isfinite(daily)]
    if len(daily) == 0:
        raise ValueError("no trades to simulate")

    rng = np.random.default_rng(seed)
    values = daily.to_numpy(dtype=float)
    n = len(values)
    # блок 21 день (месяц) или меньше, если истории мало
    block = int(min(21, max(1, n // 5)))
    starts = np.arange(0, max(n - block + 1, 1))
    n_blocks = int(np.ceil(n / block))

    finals = np.empty(n_sims)
    max_dds = np.empty(n_sims)
    for k in range(n_sims):
        picks = rng.choice(starts, size=n_blocks, replace=True)
        path = np.concatenate([values[p : p + block] for p in picks])[:n]
        growth = np.maximum(1.0 + path, 0.0)
        equity = np.cumprod(growth)
        finals[k] = equity[-1]
        peaks = np.maximum.accumulate(equity)
        max_dds[k] = float((equity / peaks - 1.0).min())

    return {
        "n_sims": int(n_sims),
        "n_trades": int(len(frame)),
        "n_days": int(len(daily)),
        "block_days": int(block),
        "risk_fraction": float(risk_fraction),
        "final_equity_median": float(np.median(finals)),
        "final_equity_p05": float(np.percentile(finals, 5)),
        "final_equity_p95": float(np.percentile(finals, 95)),
        "final_equity_min": float(finals.min()),
        "max_drawdown_median": float(np.median(max_dds)),
        "max_drawdown_p05": float(np.percentile(max_dds, 5)),
        "loss_probability": float(np.mean(finals < 1.0)),
        "ruin_probability": float(np.mean(finals < ruin_level)),
        "ruin_level": float(ruin_level),
    }
