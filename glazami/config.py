"""Параметры стратегии, риска и бэктеста.

Все доли (risk_per_trade, target_vol и т.д.) задаются в долях единицы:
0.005 = 0,5%. Спреды и проскальзывание — в базисных пунктах (bps) от цены:
1 bp = 0,01% = 1e-4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SignalType = Literal["tsmom", "breakout"]


@dataclass(frozen=True)
class Instrument:
    """Описание торгуемого инструмента.

    Цена всегда трактуется как «USD за одну единицу базового актива»
    (EURUSD, JPYUSD, XAUUSD). Тогда P&L в USD = units * dPrice * point_value,
    и пересчёт валют не нужен.
    """

    symbol: str
    point_value: float = 1.0  # USD за движение цены на 1.0 на одну единицу
    contract_size: float = 100_000.0  # единиц в одном лоте (только для отображения)
    lot_step: float = 1_000.0  # минимальный шаг размера в единицах
    spread_bps: float = 2.0  # полный спред, bps от цены
    slippage_bps: float = 1.0  # дополнительное проскальзывание на сторону, bps
    commission_bps: float = 0.0  # комиссия на сторону, bps от номинала
    carry_long: float = 0.0  # годовой керри для длинной позиции (доля номинала)
    carry_short: float = 0.0  # годовой керри для короткой позиции


@dataclass(frozen=True)
class StrategyParams:
    """Сигнал входа и правила выхода.

    signal:
      tsmom    — знак доходности за lookbacks дней (time-series momentum);
      breakout — пробой максимума/минимума за lookbacks дней; состояние
                 сохраняется до противоположного пробоя.
    Итоговый сигнал — среднее по горизонтам (ансамбль), размер позиции
    пропорционален степени согласия (conviction).

    risk_atr — риск-единица: движение цены на risk_atr * ATR против позиции
               считается убытком в 1R и определяет размер позиции.
    stop_atr — ширина скользящего стопа в ATR (None — стопа нет, выход только
               по смене сигнала). Стоп шире риск-единицы: тренд должен иметь
               право на «дыхание», а частые выбивания съедают доходность.
    """

    signal: SignalType = "tsmom"
    lookbacks: tuple[int, ...] = (20, 60, 120, 250)
    atr_period: int = 20
    risk_atr: float = 3.0
    stop_atr: float | None = 8.0


@dataclass(frozen=True)
class RiskParams:
    """Управление риском — то, что отличает систему от мартингейла."""

    initial_equity: float = 100_000.0
    risk_per_trade: float = 0.01  # риск-единица (1R) на сделку при полном согласии сигналов
    max_portfolio_heat: float | None = 0.06  # суммарный риск открытых позиций
    max_gross_leverage: float | None = 5.0  # валовой рычаг (номинал / капитал)
    target_vol: float | None = 0.10  # целевая годовая волатильность; heat и плечо ограничены явно
    max_positions: int = 20
    daily_loss_limit: float | None = 0.05  # дневной лимит потерь -> пауза
    max_drawdown_stop: float | None = None  # просадка -> остановка до конца периода
    pause_days: int = 5
    min_risk_fraction: float = 0.2  # сделка меньше 20% планового риска не открывается


@dataclass(frozen=True)
class BacktestParams:
    warmup: int | None = None  # None -> считается автоматически
    execution_delay: int = 1  # через сколько баров после сигнала исполняется приказ
    cov_lookback: int = 60  # окно оценки ковариации, дней
    cov_shrinkage: float = 0.5  # сжатие ковариации к модели постоянной корреляции
    annualization: float = 252.0
