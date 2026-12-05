"""Индикаторы. Все функции каузальны: значение в момент t зависит только от данных <= t."""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    prev_close = close.shift(1)
    a = (high - low).to_numpy(dtype=float)
    b = (high - prev_close).abs().to_numpy(dtype=float)
    c = (low - prev_close).abs().to_numpy(dtype=float)
    # fmax игнорирует NaN: на первом баре prev_close не определён, и TR = high - low
    tr = np.fmax.reduce([a, b, c])
    return pd.DataFrame(tr, index=close.index, columns=close.columns)


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Average True Range по Уайлдеру.

    Первые period значений усредняются простым средним, далее
    ATR[i] = (ATR[i-1] * (period - 1) + TR[i]) / period.
    Пропуски (NaN) не сбрасывают состояние: оно продолжается со следующего
    доступного значения.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    tr = true_range(high, low, close)
    values = tr.to_numpy(dtype=float)
    n_rows, n_cols = values.shape
    out = np.full((n_rows, n_cols), np.nan)
    state = np.full(n_cols, np.nan)
    seen = np.zeros(n_cols, dtype=int)
    acc = np.zeros(n_cols)
    for i in range(n_rows):
        row = values[i]
        valid = np.isfinite(row)
        if not valid.any():
            continue
        starting = valid & (seen < period)
        acc = np.where(starting, acc + np.where(valid, row, 0.0), acc)
        seen = seen + starting
        seeded = starting & (seen >= period)
        state = np.where(seeded, acc / period, state)
        running = valid & (seen >= period) & ~seeded
        state = np.where(running, (state * (period - 1) + row) / period, state)
        out[i] = np.where(valid, state, np.nan)
    return pd.DataFrame(out, index=tr.index, columns=tr.columns)


def prior_high(high: pd.DataFrame, n: int) -> pd.DataFrame:
    """Максимум за n предыдущих баров (текущий бар не включается)."""
    return high.rolling(n, min_periods=n).max().shift(1)


def prior_low(low: pd.DataFrame, n: int) -> pd.DataFrame:
    """Минимум за n предыдущих баров (текущий бар не включается)."""
    return low.rolling(n, min_periods=n).min().shift(1)
