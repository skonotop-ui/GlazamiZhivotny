"""Текстовый отчёт и графики."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .metrics import drawdown_series


def _num(x: float, digits: int = 0) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:,.{digits}f}".replace(",", " ")


def _pct(x: float, digits: int = 1, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:+.{digits}%}" if sign else f"{x:.{digits}%}"


def _ratio(x: float, digits: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.{digits}f}"


def format_report(summary: dict, title: str = "") -> str:
    """Сводка результатов бэктеста в текстовом виде."""
    lines: list[str] = []
    if title:
        lines.append(title)
        lines.append("=" * max(len(title), 40))

    start, end = summary["start"], summary["end"]
    lines.append(f"Период:            {start:%Y-%m-%d} — {end:%Y-%m-%d} ({summary['years']:.1f} лет, {summary['bars']} баров)")
    lines.append(
        f"Капитал:           {_num(summary['initial_equity'])} → {_num(summary['final_equity'])} "
        f"({_pct(summary['total_return'], 1, sign=True)})"
    )
    lines.append(
        f"Доходность:        CAGR {_pct(summary['cagr'])}   волатильность {_pct(summary['vol'])}   "
        f"Sharpe {_ratio(summary['sharpe'])}   Sortino {_ratio(summary['sortino'])}"
    )
    dd_days = summary["max_drawdown_days"]
    lines.append(
        f"Просадка:          максимум {_pct(summary['max_drawdown'], 1, sign=True)} "
        f"(пик {summary['max_drawdown_peak']:%Y-%m-%d}, дно {summary['max_drawdown_trough']:%Y-%m-%d}, "
        f"под водой {dd_days} дн.)"
    )
    lines.append(f"                   Calmar {_ratio(summary['calmar'])}   Ulcer Index {_ratio(summary['ulcer_index'])}")
    lines.append(
        f"Хвосты (день):     VaR95 {_pct(summary.get('tail_var95_daily'), 2, sign=True)}   "
        f"CVaR95 {_pct(summary.get('tail_cvar95_daily'), 2, sign=True)}   "
        f"худший {_pct(summary.get('tail_worst_day'), 2, sign=True)}   "
        f"асимметрия {_ratio(summary.get('tail_skew'))}"
    )
    lines.append(
        f"Сделки:            {summary['trades']}   винрейт {_pct(summary['win_rate'])}   "
        f"средний выигрыш {_ratio(summary['avg_win_r'])}R   средний проигрыш {_ratio(summary['avg_loss_r'])}R"
    )
    lines.append(
        f"                   проф-фактор {_ratio(summary['profit_factor'])}   матожидание {_ratio(summary['expectancy_r'], 3)}R   "
        f"t-стат {_ratio(summary['t_stat_r'])}   в среднем {_ratio(summary['avg_bars'], 1)} дн."
    )
    lines.append(
        f"Издержки:          всего {summary['total_costs']:,.0f}, из них своп {summary['total_carry']:,.0f}"
    )
    lines.append(
        f"Экспозиция:        в рынке {_pct(summary['time_in_market'])} дней   плечо в среднем "
        f"{_ratio(summary['avg_gross_leverage'])}× (макс. {_ratio(summary['max_gross_leverage'])}×)   "
        f"позиций {_ratio(summary['avg_positions'], 1)} (макс. {summary['max_positions']})"
    )
    lines.append(
        f"Риск:              риск на входе {_pct(summary['avg_risk_pct'], 2)} "
        f"(макс. {_pct(summary['max_risk_pct'], 2)}), худший убыток сделки {_pct(summary['worst_loss_pct'], 2)}"
    )
    lines.append(
        f"                   heat до стопа {_pct(summary['avg_heat'], 1)}/{_pct(summary['max_heat'], 1)}, "
        f"с корреляцией {_pct(summary['avg_heat_correlated'], 1)}/{_pct(summary['max_heat_correlated'], 1)}   "
        f"событий риск-контроля {summary['risk_events']}"
    )
    if summary.get("max_estimated_heat", 0.0) > 0:
        lines.append(
            f"                   без стопа (оценка) {_pct(summary['avg_estimated_heat'], 1)}/"
            f"{_pct(summary['max_estimated_heat'], 1)} — риск, который лимиты не удерживают"
        )
    if summary.get("stopped_date") is not None:
        lines.append(f"ОСТАНОВЛЕНА:        {summary['stopped_date']:%Y-%m-%d} (достигнут лимит просадки)")
    if summary["ruin_date"] is not None:
        lines.append(f"СЧЁТ УНИЧТОЖЕН:     {summary['ruin_date']:%Y-%m-%d}")
    return "\n".join(lines)


def format_monte_carlo(mc: dict) -> str:
    lines = [
        "Монте-Карло по дневным доходностям портфеля (блочный бутстрап)",
        "-" * 66,
        f"Симуляций: {mc['n_sims']}   дней портфеля: {mc['n_days']}   "
        f"схема {mc.get('method', 'moving')}   блок {mc['block_days']} дн.",
        f"Итоговый капитал:  медиана ×{_ratio(mc['final_equity_median'])}   5% ×{_ratio(mc['final_equity_p05'])}   "
        f"95% ×{_ratio(mc['final_equity_p95'])}   минимум ×{_ratio(mc['final_equity_min'])}",
        f"Макс. просадка:    медиана {_pct(mc['max_drawdown_median'], 1, sign=True)}   5-й перцентиль {_pct(mc['max_drawdown_p05'], 1, sign=True)}",
        f"Вероятность убытка: {_pct(mc['loss_probability'])}   вероятность потери >{_pct(mc['ruin_level'], 0)} капитала: {_pct(mc['ruin_probability'])}",
    ]
    if mc.get("consistency_error") is not None:
        lines.append(
            f"Смещение схемы:    {_pct(mc['consistency_error'], 1, sign=True)} — "
            "насколько средний путь отличается от фактического итога (0 — схема не смещает)"
        )
    return "\n".join(lines)


def plot_report(result: BacktestResult, path: str | Path, title: str | None = None) -> Path:
    """График: кривая капитала (лог. шкала), просадка, распределение R-кратных."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    eq = result.equity
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [3, 1.4, 1.6]})

    axes[0].plot(eq.index, eq.to_numpy(), color="tab:blue", linewidth=1.3)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Капитал, USD (лог.)")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(title or "Кривая капитала")

    dd = drawdown_series(eq) * 100.0
    axes[1].fill_between(dd.index, dd.to_numpy(), 0.0, color="tab:red", alpha=0.45)
    axes[1].set_ylabel("Просадка, %")
    axes[1].grid(True, alpha=0.3)

    r = result.trades["r_multiple"].dropna().to_numpy(dtype=float)
    if len(r):
        axes[2].hist(r, bins=min(60, max(10, len(r) // 10)), color="tab:green", alpha=0.7)
        axes[2].axvline(0.0, color="black", linewidth=0.8)
        axes[2].axvline(float(np.mean(r)), color="tab:orange", linestyle="--", linewidth=1.2, label=f"среднее {np.mean(r):.2f}R")
        axes[2].legend()
    axes[2].set_xlabel("R-кратное (прибыль / риск до стопа)")
    axes[2].set_ylabel("Сделок")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_comparison(results: dict[str, BacktestResult], path: str | Path, title: str = "Сравнение") -> Path:
    """Наложение кривых капитала и просадок нескольких прогонов."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2]})
    for name, res in results.items():
        eq = res.equity
        axes[0].plot(eq.index, eq.to_numpy(), linewidth=1.3, label=name)
        dd = drawdown_series(eq) * 100.0
        axes[1].plot(dd.index, dd.to_numpy(), linewidth=1.0, label=name)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Капитал, USD (лог.)")
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_ylabel("Просадка, %")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
