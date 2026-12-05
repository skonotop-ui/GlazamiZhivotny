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

from .backtest import auto_warmup, run_backtest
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
    warmup = bt.warmup if bt.warmup is not None else max(auto_warmup(p, bt) for p in grid)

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


def _bootstrap_paths(
    values: np.ndarray, n_sims: int, seed: int, method: str, block: int
) -> np.ndarray:
    """Пути длиной n из одного и того же ряда, собранные разными способами.

    moving-block  — блоки фиксированной длины, склеенные подряд. ВНИМАНИЕ: у этой
                    схемы есть краевое смещение. Позиция t попадает в выборку
                    блоков w(t) = min(t+1, block, n-t) раз, поэтому дни в начале
                    и в конце ряда весят в block раз меньше, чем в середине.
                    Если доход сконцентрирован в начале истории, средняя сумма
                    пути выходит заметно ниже фактической;
    circular      — блоки берутся по кругу, все дни весят одинаково (у этой схемы
                    w(t) ≡ block), поэтому выборочное среднее сохраняется;
    stationary    — длина блока геометрическая со средним block (Politis–Romano):
                    не зависит от выбора ровной длины и сохраняет стационарность.

    Проверка на согласованность: математическое ожидание суммы пути должно быть
    равно n × среднее ряда. Это проверяет ``bootstrap_consistency`` и тест
    ``test_bootstrap_preserves_sample_mean``.
    """
    n = len(values)
    if method == "stationary":
        p_new = 1.0 / max(float(block), 1.0)

    rng = np.random.default_rng(seed)
    out = np.empty((n_sims, n))
    for k in range(n_sims):
        if method == "circular":
            pieces, filled = [], 0
            while filled < n:
                start = int(rng.integers(0, n))
                idx = (start + np.arange(block)) % n
                pieces.append(values[idx])
                filled += block
            out[k] = np.concatenate(pieces)[:n]
        elif method == "stationary":
            idx = np.empty(n, dtype=int)
            j = int(rng.integers(0, n))
            for t in range(n):
                if t > 0 and rng.random() < p_new:
                    j = int(rng.integers(0, n))
                else:
                    j = (j + 1) % n if t > 0 else j
                idx[t] = j
            out[k] = values[idx]
        else:  # moving
            starts = np.arange(0, max(n - block + 1, 1))
            picks = rng.choice(starts, size=int(np.ceil(n / block)), replace=True)
            out[k] = np.concatenate([values[p : p + block] for p in picks])[:n]
    return out


def _summarize(paths: np.ndarray, ruin_level: float, meta: dict) -> dict:
    """Свести пути к метрикам, которые попадают в отчёт."""
    growth = np.maximum(1.0 + paths, 0.0)
    equity = np.cumprod(growth, axis=1)
    finals = equity[:, -1]
    peaks = np.maximum.accumulate(equity, axis=1)
    max_dds = (equity / peaks - 1.0).min(axis=1)
    result = {
        "final_equity_median": float(np.median(finals)),
        "final_equity_p05": float(np.percentile(finals, 5)),
        "final_equity_p95": float(np.percentile(finals, 95)),
        "final_equity_min": float(finals.min()),
        "max_drawdown_median": float(np.median(max_dds)),
        "max_drawdown_p05": float(np.percentile(max_dds, 5)),
        "loss_probability": float(np.mean(finals < 1.0)),
        "ruin_probability": float(np.mean(finals <= 1.0 - ruin_level)),
        "ruin_level": float(ruin_level),
    }
    result.update(meta)
    return result


def block_length_auto(values: np.ndarray, max_block: int = 63) -> dict:
    """Оптимальная длина блока по Politis–White (2004) для |доходностей|.

    Зачем: длина блока — единственный свободный параметр бутстрапа, и от неё
    зависит «вероятность убытка». Метод даёт воспроизводимый выбор вместо
    «на глаз», но он не устраняет нестационарность и не гарантирует корректность
    при нарушении предпосылок — это оценка, а не истина.

    Формула в нормированном виде (γ — автоковариации, ρ = γ/γ(0)):

        G = Σ λ(k/M)·|k|·ρ(k),   D = 4/3 · Σ λ(k/M)·ρ(k),
        b_opt = (2G²/D)^(1/3) · n^(1/3),

    λ — плосковершинное окно Политиса–Романо, M = 2·m_cut. Нормировка обязательна:
    без неё выражение (2G²/D) теряет смысл и результат начинает зависеть от
    единиц измерения ряда (проверено тестом на масштаб).
    """
    x = np.abs(np.asarray(values, dtype=float))
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 50:
        return {"block_auto": None, "cutoff_lag": None, "n": n}
    centred = x - x.mean()
    var0 = float((centred * centred).mean())
    if var0 <= 0:
        return {"block_auto": None, "cutoff_lag": None, "n": n}

    max_lag = int(min(max(np.ceil(np.sqrt(n)), 10), max_block * 2))
    rho = [1.0] + [
        float((centred[:-k] * centred[k:]).mean()) / var0 for k in range(1, max_lag + 1)
    ]

    threshold = 2.0 * np.sqrt(np.log10(n) / n)
    cutoff = max_lag
    for lag in range(1, max_lag + 1):
        # двух подряд промахов достаточно: одиночный выброс ACF не должен обрезать окно
        window = rho[lag : lag + 2]
        if len(window) and all(abs(a) < threshold for a in window):
            cutoff = lag
            break

    m = max(2 * cutoff, 1)

    def taper(k: int) -> float:
        ratio = abs(k) / m
        if ratio <= 0.5:
            return 1.0
        if ratio <= 1.0:
            return 2.0 * (1.0 - ratio)
        return 0.0

    lags = range(1, min(m, max_lag) + 1)
    g_hat = 2.0 * sum(taper(k) * k * rho[k] for k in lags)
    d_hat = (4.0 / 3.0) * (1.0 + 2.0 * sum(taper(k) * rho[k] for k in lags))
    if g_hat <= 0 or d_hat <= 0:
        raw = float(cutoff)
    else:
        raw = ((2.0 * g_hat * g_hat) / d_hat) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    # если оптимум выше потолка, честнее сказать «не определено на этом диапазоне»,
    # чем вернуть границу и выдать её за оценку
    saturated = bool(raw > max_block)
    return {
        "block_auto": int(np.clip(round(raw), 1, max_block)),
        "block_raw": float(raw),
        "saturated": saturated,
        "cutoff_lag": int(cutoff),
        "acf1_abs": float(rho[1]) if len(rho) > 1 else float("nan"),
        "n": n,
    }


def bootstrap_consistency(returns: pd.Series, block_days: int = 21, n_sims: int = 2000,
                          seed: int = 0) -> dict:
    """Согласованность схемы бутстрапа: среднее пути против фактического ряда.

    Ожидание суммы пути обязано равняться n × среднее ряда — иначе схема
    систематически смещает результат, и «вероятность убытка» говорит о схеме,
    а не о стратегии. Именно так ведёт себя наивный moving-block, когда доход
    сконцентрирован в начале или конце истории.
    """
    series = pd.Series(returns).dropna()
    series = series[np.isfinite(series)]
    values = series.to_numpy(dtype=float)
    n = len(values)
    block = int(min(max(block_days, 1), n))
    target = float(values.sum())
    rows = {}
    for method in ("moving", "circular", "stationary"):
        paths = _bootstrap_paths(values, n_sims, seed, method, block)
        sums = paths.sum(axis=1)
        simulated = float(sums.mean())
        # MC standard error: без него «смещение 0.4%» может быть шумом симуляции
        mc_se = float(sums.std(ddof=1) / np.sqrt(len(sums)))
        bias = simulated - target
        rows[method] = {
            "mean_path_sum": simulated,
            "actual_sum": target,
            "bias": bias,
            "mc_se": mc_se,
            "bias_ci_low": bias - 1.96 * mc_se,
            "bias_ci_high": bias + 1.96 * mc_se,
            "bias_significant": bool(abs(bias) > 1.96 * mc_se),
            "relative_error": bias / abs(target) if target else float("nan"),
        }
    return {"n": n, "block_days": block, "methods": rows}


def monte_carlo(
    returns: pd.Series,
    n_sims: int = 2000,
    seed: int = 0,
    ruin_level: float = 0.5,
    block_days: int = 21,
    method: str = "stationary",
) -> dict:
    """Блочный бутстрап календарных дневных доходностей портфеля.

    Почему по дням портфеля, а не по сделкам. Раньше пересэмплировались только
    дни, в которые закрывались сделки: 807 из 7277 дней истории. Остальные 89%
    — открытые позиции, накопление прибыли и убытка — в процедуру не попадали,
    и «вероятность убытка» выходила 3% у стратегии, которая 2015–2026 теряет
    деньги. Здесь сэмплируется полный календарь, поэтому результат сравним с
    фактической просадкой и фактическим итогом.

    Блоки (по умолчанию месяц) сохраняют кластеризацию: дни плохой полосы и
    коррелированные сделки остаются рядом.

    ``method``: ``stationary`` (по умолчанию, Politis–Romano), ``circular``
    (стыкует конец с началом) или ``moving`` (обычный блочный). По умолчанию
    выбран ``stationary``, потому что у naive moving-block есть краевое
    смещение: при блоке 21 день он занижает средний путь на 37%, при 63 —
    на 67%, и «вероятность убытка» начинает говорить о схеме, а не о
    стратегии. Проверка — ``bootstrap_consistency``.
    """
    series = pd.Series(returns).dropna()
    series = series[np.isfinite(series)]
    if len(series) < 2:
        raise ValueError("no daily returns to simulate")
    if method not in ("moving", "circular", "stationary"):
        raise ValueError(f"unknown bootstrap method: {method!r}")

    values = series.to_numpy(dtype=float)
    n = len(values)
    block = int(min(max(block_days, 1), n))
    paths = _bootstrap_paths(values, n_sims, seed, method, block)
    return _summarize(
        paths,
        ruin_level,
        {"n_sims": int(n_sims), "n_days": int(n), "block_days": int(block), "method": method},
    )
