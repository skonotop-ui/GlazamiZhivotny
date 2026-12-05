"""Метрики доходности, риска и статистики сделок."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .backtest import BacktestResult

_EULER = 0.5772156649015329


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Просадка от последнего максимума (отрицательные значения, доля)."""
    return equity / equity.cummax() - 1.0


def max_drawdown_info(equity: pd.Series) -> dict:
    """Глубина максимальной просадки, даты пика, дна и восстановления."""
    dd = drawdown_series(equity)
    if dd.empty:
        return {"depth": float("nan"), "peak": None, "trough": None, "recovery": None}
    trough = dd.idxmin()
    depth = float(dd.loc[trough])
    peak = equity.loc[:trough].idxmax()
    after = equity.loc[trough:]
    recovered = after[after >= equity.loc[peak]]
    recovery = recovered.index[0] if len(recovered) else None
    return {"depth": depth, "peak": peak, "trough": trough, "recovery": recovery}


def annualized_return(equity: pd.Series, periods: float = 252.0) -> float:
    n = len(equity) - 1
    if n <= 0 or equity.iloc[0] <= 0 or equity.iloc[-1] <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (periods / n) - 1.0)


def annualized_vol(returns: pd.Series, periods: float = 252.0) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * math.sqrt(periods))


def sharpe(returns: pd.Series, periods: float = 252.0, rf: float = 0.0) -> float:
    r = returns.dropna() - rf / periods
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods)) if sd > 0 else float("nan")


def sortino(returns: pd.Series, periods: float = 252.0, rf: float = 0.0) -> float:
    r = returns.dropna() - rf / periods
    if len(r) < 2:
        return float("nan")
    downside = np.minimum(r.to_numpy(), 0.0)
    dd = float(np.sqrt(np.mean(downside**2)))
    return float(r.mean() / dd * math.sqrt(periods)) if dd > 0 else float("nan")


def ulcer_index(equity: pd.Series) -> float:
    dd = drawdown_series(equity)
    return float(np.sqrt(np.mean(dd.to_numpy() ** 2)))


def tail_metrics(returns: pd.Series) -> dict:
    r = returns.dropna()
    if len(r) < 2:
        return {}
    var95 = float(np.percentile(r, 5))
    tail = r[r <= var95]
    return {
        "var95_daily": var95,
        "cvar95_daily": float(tail.mean()) if len(tail) else float("nan"),
        "worst_day": float(r.min()),
        "best_day": float(r.max()),
        "skew": float(r.skew()),
        "kurtosis": float(r.kurt() + 3.0),  # «сырой» эксцесс (нормальное = 3)
    }


def t_stat(values: pd.Series) -> float:
    x = values.dropna()
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else float("nan")


def probabilistic_sharpe_ratio(
    sr: float,
    n: int,
    skew: float,
    kurtosis: float,
    sr_benchmark: float = 0.0,
) -> float:
    """Вероятность того, что истинный Sharpe выше эталона.

    sr и sr_benchmark — в единицах на одно наблюдение (не annualized).
    Формула Бейли и Лопеса де Прадо (2012).
    """
    if n < 2 or not np.isfinite(sr):
        return float("nan")
    denom = math.sqrt(max(1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2, 1e-12))
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / denom
    return float(NormalDist().cdf(z))


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """Ожидаемый максимальный Sharpe среди n_trials неудачных попыток."""
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    nd = NormalDist()
    z1 = nd.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = nd.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(sr_variance) * ((1.0 - _EULER) * z1 + _EULER * z2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    sr_variance: float | None = None,
) -> float:
    """Deflated Sharpe Ratio: Sharpe с поправкой на число перебранных вариантов.

    sr_variance — дисперсия Sharpe (на одно наблюдение) между испробованными
    вариантами. Если не задана, берётся консервативная оценка 1/n.
    """
    r = returns.dropna()
    if len(r) < 3:
        return float("nan")
    sd = r.std(ddof=1)
    if sd <= 0:
        return float("nan")
    sr = float(r.mean() / sd)
    if sr_variance is None:
        sr_variance = 1.0 / len(r)
    sr0 = expected_max_sharpe(sr_variance, n_trials)
    return probabilistic_sharpe_ratio(sr, len(r), float(r.skew()), float(r.kurt() + 3.0), sr0)


def _risk_and_carry_stats(trades: pd.DataFrame) -> dict:
    """Фактический риск на входе и своп. Работает и на усечённой таблице сделок."""
    out = {
        "avg_risk_pct": float("nan"),
        "max_risk_pct": float("nan"),
        "worst_loss_pct": float("nan"),
        "total_carry": float("nan"),
    }
    if {"risk_dollars", "entry_equity"} <= set(trades.columns) and len(trades):
        frac = trades["risk_dollars"] / trades["entry_equity"].replace(0, np.nan)
        out["avg_risk_pct"] = float(frac.mean())
        out["max_risk_pct"] = float(frac.max())
        loss = trades["r_multiple"] * frac if "r_multiple" in trades else None
        if loss is not None:
            out["worst_loss_pct"] = float(loss.min())
    if "carry" in trades.columns and len(trades):
        out["total_carry"] = float(trades["carry"].sum())
    return out


def trade_stats(trades: pd.DataFrame) -> dict:
    """Статистика сделок в R-кратных (R = прибыль / риск до стопа)."""
    if trades.empty:
        return {
            "trades": 0,
            "win_rate": float("nan"),
            "avg_win_r": float("nan"),
            "avg_loss_r": float("nan"),
            "payoff_ratio": float("nan"),
            "profit_factor": float("nan"),
            "expectancy_r": float("nan"),
            "median_r": float("nan"),
            "best_r": float("nan"),
            "worst_r": float("nan"),
            "avg_bars": float("nan"),
            "t_stat_r": float("nan"),
            "long_share": float("nan"),
            "total_costs": 0.0,
        }
    r = trades["r_multiple"].astype(float)
    wins = r[r > 0]
    losses = r[r <= 0]
    avg_win = float(wins.mean()) if len(wins) else float("nan")
    avg_loss = float(losses.mean()) if len(losses) else float("nan")
    loss_sum = float(-losses.sum())
    return {
        "trades": int(len(r)),
        "win_rate": float(len(wins) / len(r)),
        "avg_win_r": avg_win,
        "avg_loss_r": avg_loss,
        "payoff_ratio": float(avg_win / abs(avg_loss)) if len(losses) and avg_loss != 0 else float("nan"),
        "profit_factor": float(wins.sum() / loss_sum) if loss_sum > 0 else float("nan"),
        "expectancy_r": float(r.mean()),
        "median_r": float(r.median()),
        "best_r": float(r.max()),
        "worst_r": float(r.min()),
        "avg_bars": float(trades["bars_held"].mean()),
        "t_stat_r": t_stat(r),
        "long_share": float((trades["side"] > 0).mean()),
        "total_costs": float(trades["costs"].sum()),
        **_risk_and_carry_stats(trades),
    }


def information_ratio(returns: pd.Series, benchmark: pd.Series, periods: float = 252.0) -> float:
    """Информационный коэффициент: доходность сверх бенчмарка на единицу отклонения.

    Нужен, чтобы отделить «стратегия что-то умеет» от «стратегия просто была
    в рынке». Если IR около нуля — вся доходность объясняется бенчмарком.
    """
    r = returns.dropna().align(benchmark.dropna(), join="inner")[0]
    b = returns.dropna().align(benchmark.dropna(), join="inner")[1]
    active = r - b
    sd = active.std(ddof=1)
    if not np.isfinite(sd):
        return float("nan")
    if sd == 0:
        return 0.0 if abs(float(active.mean())) < 1e-15 else float("inf")
    return float(active.mean() / sd * math.sqrt(periods))


def dollar_beta(returns: pd.Series, dollar_returns: pd.Series) -> float:
    """Бета к долларовому фактору: сколько из результата — просто ставка на доллар."""
    r, d = returns.dropna().align(dollar_returns.dropna(), join="inner")
    var = float(d.var(ddof=1))
    if var <= 0:
        return float("nan")
    return float(r.cov(d) / var)


def performance_summary(result: BacktestResult, periods: float = 252.0, rf: float = 0.0) -> dict:
    """Сводка по результату бэктеста."""
    equity = result.equity
    returns = result.returns
    mdd = max_drawdown_info(equity)
    cagr = annualized_return(equity, periods)
    depth = -mdd["depth"] if np.isfinite(mdd["depth"]) else float("nan")

    underwater_days = 0
    if mdd["peak"] is not None and mdd["trough"] is not None:
        end = mdd["recovery"] if mdd["recovery"] is not None else equity.index[-1]
        underwater_days = int((end - mdd["peak"]).days)

    summary = {
        "start": equity.index[0],
        "end": equity.index[-1],
        "years": (equity.index[-1] - equity.index[0]).days / 365.25,
        "bars": int(len(equity)),
        "initial_equity": float(equity.iloc[0]),
        "final_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1.0) if equity.iloc[0] > 0 else float("nan"),
        "cagr": cagr,
        "vol": annualized_vol(returns, periods),
        "sharpe": sharpe(returns, periods, rf=rf),
        "sharpe_net": sharpe(returns, periods),
        "sortino": sortino(returns, periods, rf=rf),
        "risk_free": float(rf),
        "max_drawdown": float(mdd["depth"]),
        "max_drawdown_peak": mdd["peak"],
        "max_drawdown_trough": mdd["trough"],
        "max_drawdown_recovery": mdd["recovery"],
        "max_drawdown_days": underwater_days,
        "calmar": float(cagr / depth) if depth > 0 else float("nan"),
        "ulcer_index": ulcer_index(equity),
        "time_in_market": float((result.n_positions > 0).mean()),
        "avg_gross_leverage": float(result.gross_leverage.mean()),
        "max_gross_leverage": float(result.gross_leverage.max()),
        "avg_positions": float(result.n_positions.mean()),
        "max_positions": int(result.n_positions.max()),
        "avg_heat": float(result.heat.mean()),
        "max_heat": float(result.heat.max()),
        # риск позиций без жёсткого стопа: не соблюдается, а оценивается
        "avg_estimated_heat": float(result.estimated_heat.mean()),
        "max_estimated_heat": float(result.estimated_heat.max()),
        "avg_heat_correlated": float(result.heat_correlated.mean()),
        "max_heat_correlated": float(result.heat_correlated.max()),
        "risk_events": int(len(result.events)),
        "ruin_date": result.ruin_date,
        "stopped_date": result.stopped_date,
    }
    summary.update({f"tail_{k}": v for k, v in tail_metrics(returns).items()})
    summary.update(trade_stats(result.trades))
    return summary
