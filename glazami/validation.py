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
    stop_atrs: tuple[float | None, ...] = (5.0, 8.0, None),
    signals: tuple[str, ...] = ("tsmom", "breakout"),
    risk_atr: float = 3.0,
) -> list[StrategyParams]:
    """Стандартная сетка: тип сигнала x горизонты тренда x ширина стопа."""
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
    """Бутстрап последовательности сделок (R-кратных) при фиксированном риске.

    Сделки перемешиваются с возвращением n_sims раз; капитал компаундируется
    по правилу «риск risk_fraction на сделку». Это приближение: в реальном
    портфеле позиции перекрываются, а размер зависит от волатильности.
    """
    r = trades["r_multiple"].dropna().to_numpy(dtype=float)
    if len(r) == 0:
        raise ValueError("no trades to simulate")
    if risk_fraction is None:
        risk_fraction = float((trades["risk_dollars"] / trades["entry_equity"]).median())
    rng = np.random.default_rng(seed)
    paths = rng.choice(r, size=(n_sims, len(r)), replace=True)
    growth = np.maximum(1.0 + risk_fraction * paths, 0.0)
    equity = np.cumprod(growth, axis=1)
    final = equity[:, -1]
    peaks = np.maximum.accumulate(equity, axis=1)
    dd = (equity / peaks - 1.0).min(axis=1)
    return {
        "n_sims": int(n_sims),
        "n_trades": int(len(r)),
        "risk_fraction": float(risk_fraction),
        "final_equity_median": float(np.median(final)),
        "final_equity_p05": float(np.percentile(final, 5)),
        "final_equity_p95": float(np.percentile(final, 95)),
        "final_equity_min": float(final.min()),
        "max_drawdown_median": float(np.median(dd)),
        "max_drawdown_p05": float(np.percentile(dd, 5)),
        "loss_probability": float(np.mean(final < 1.0)),
        "ruin_probability": float(np.mean(final < ruin_level)),
        "ruin_level": float(ruin_level),
    }
