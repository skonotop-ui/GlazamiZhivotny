"""Генерация торговых сигналов.

Signals.target[t] — желаемое направление на закрытии бара t:
  +1 / -1 — войти (или развернуться) в этом направлении на следующем баре;
   0      — нейтрально (до первого сигнала либо при отсутствии данных).

Signals.conviction[t] — степень согласия горизонтов в [0, 1]; масштабирует риск.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import StrategyParams
from .data import MarketData
from .indicators import atr, prior_high, prior_low


@dataclass(frozen=True)
class Signals:
    target: pd.DataFrame  # -1 / 0 / +1
    conviction: pd.DataFrame  # сила сигнала в [0, 1]
    atr: pd.DataFrame  # ATR на закрытии бара


def _tsmom_state(close: pd.DataFrame, n: int) -> pd.DataFrame:
    """Знак доходности за n баров: +1 или -1."""
    return np.sign(close / close.shift(n) - 1.0)


def _breakout_state(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, n: int) -> pd.DataFrame:
    """Состояние пробоя: +1 после пробоя максимума, -1 после пробоя минимума.

    Состояние сохраняется до противоположного пробоя (ffill), то есть
    «тренд продолжается, пока не пробит обратный уровень».
    """
    up = prior_high(high, n)
    dn = prior_low(low, n)
    state = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    state = state.mask(close > up, 1.0).mask(close < dn, -1.0)
    return state.ffill().fillna(0.0)


def compute_signals(data: MarketData, params: StrategyParams) -> Signals:
    if not params.lookbacks or min(params.lookbacks) < 1:
        raise ValueError("lookbacks must contain positive integers")
    if params.risk_unit_atr() <= 0:
        raise ValueError("risk unit (stop_atr or risk_atr) must be positive")
    close = data.close
    atr_df = atr(data.high, data.low, data.close, params.atr_period)

    if params.signal == "tsmom":
        states = [_tsmom_state(close, n) for n in params.lookbacks]
    elif params.signal == "breakout":
        # для данных «только закрытия» high/low синтетические: подмешивать их в
        # сигнал нельзя, иначе пробой считается против несуществующего размаха.
        # Сигнал — по наблюдаемым закрытиям, поправка ATR остаётся только в размере.
        highs = close if getattr(data, "close_only", False) else data.high
        lows = close if getattr(data, "close_only", False) else data.low
        states = [_breakout_state(close, highs, lows, n) for n in params.lookbacks]
    else:
        raise ValueError(f"unknown signal type: {params.signal!r}")

    score = sum(states) / float(len(states))
    raw = np.sign(score)
    # при нулевом счёте сохраняем предыдущее направление (гистерезис)
    target = raw.replace(0.0, np.nan).ffill().fillna(0.0)
    conviction = score.abs()

    tradable = close.notna()
    target = target.where(tradable, 0.0)
    conviction = conviction.where(tradable, 0.0)
    return Signals(target=target, conviction=conviction, atr=atr_df)
