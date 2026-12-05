#!/usr/bin/env python3
"""GlazamiZhivotny — один файл: тренд-фолловинг с фиксированным риском вместо мартингейла.

Собран из пакета glazami/ и тестов tests/ скриптом scripts/build_single.py.
Логика не переписана: модули и тесты перенесены как есть, изменены только
импорты и добавлен мини-раннер тестов (pytest не нужен).

    python glazami_single.py selftest                 # все тесты из tests/
    python glazami_single.py selftest -v              # с именами тестов
    python glazami_single.py download
    python glazami_single.py data
    python glazami_single.py backtest --stop-atr 10 --plot reports/backtest.png
    python glazami_single.py validate --jobs 2
    python glazami_single.py analyze                  # стратегия или долларовый фактор
    python glazami_single.py compare --plot reports/compare.png
    python glazami_single.py size --equity 10000 --risk 0.5 --stop-pips 25 --pair EURUSD

Зависимости: numpy, pandas; matplotlib — только для --plot.

Что важно про цифры этого советника: подтверждённого преимущества у стратегии нет
(2015–2026 убыточен), а его единственное устойчивое свойство — контролируемая
просадка вместо катастрофы мартингейла. Подробности — в README.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import math
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import NormalDist
from typing import Literal, Protocol

import numpy as np
import pandas as pd


# =============================================================================
# glazami/config.py
# =============================================================================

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
    # Размах внутри дня относительно |дневного изменения закрытия|. Нужен только
    # для данных «только закрытия»: там high=low=close, и без поправки ATR
    # занижается примерно вдвое, а значит размер позиции завышается вдвое.
    intraday_range_ratio: float = 0.0


@dataclass(frozen=True)
class StrategyParams:
    """Сигнал входа и правила выхода.

    signal:
      tsmom    — знак доходности за lookbacks дней (time-series momentum);
      breakout — пробой максимума/минимума за lookbacks дней; состояние
                 сохраняется до противоположного пробоя.
    Итоговый сигнал — среднее по горизонтам (ансамбль), размер позиции
    пропорционален степени согласия (conviction).

    stop_atr — ширина скользящего стопа в ATR (None — стопа нет, выход только
               по смене сигнала). Стоп шире 1 ATR: тренд должен иметь право на
               «дыхание», а частые выбивания съедают доходность.
    risk_atr — вручную заданная риск-единица в ATR. По умолчанию None, и тогда
               1R = stop_atr * ATR: потеря при полном стопе равна заявленному
               риску на сделку. Число здесь означает «1R = N * ATR» и почти
               всегда даёт фактический риск больше номинального — это только
               для сравнений и старых отчётов.
    """

    signal: SignalType = "tsmom"
    lookbacks: tuple[int, ...] = (20, 60, 120, 250)
    atr_period: int = 20
    risk_atr: float | None = None
    stop_atr: float | None = 8.0

    def risk_unit_atr(self) -> float:
        """Сколько ATR составляет 1R (и, значит, полный стоп)."""
        if self.risk_atr is not None:
            return float(self.risk_atr)
        return float(self.stop_atr) if self.stop_atr is not None else 3.0


@dataclass(frozen=True)
class RiskParams:
    """Управление риском — то, что отличает систему от мартингейла."""

    initial_equity: float = 100_000.0
    risk_per_trade: float = 0.01  # риск-единица (1R) на сделку при полном согласии сигналов
    max_portfolio_heat: float | None = 0.06  # суммарный риск до стопов, доля капитала
    max_correlated_heat: float | None = 0.10  # риск с учётом корреляции (sqrt(w'Cw)); None — выключить
    max_gross_leverage: float | None = 5.0  # валовой рычаг (номинал / капитал)
    target_vol: float | None = 0.10  # целевая годовая волатильность; heat и плечо ограничены явно
    max_positions: int = 20
    # Максимум нетто-позиций в одну сторону по валютным парам, где доллар — вторая
    # нога. Иначе «16 независимых инструментов» превращаются в одну ставку на доллар.
    max_dollar_net: int | None = None
    daily_loss_limit: float | None = 0.15  # дневной лимит потерь -> пауза (5% не срабатывало никогда)
    max_drawdown_stop: float | None = None  # просадка -> остановка до конца периода
    pause_days: int = 5
    swap_penalty: float = 0.005  # надбавка брокера к свопу, годовых долей номинала
    min_risk_fraction: float = 0.2  # сделка меньше 20% планового риска не открывается


@dataclass(frozen=True)
class BacktestParams:
    warmup: int | None = None  # None -> считается автоматически
    execution_delay: int = 1  # через сколько баров после сигнала исполняется приказ
    cov_lookback: int = 60  # окно оценки ковариации, дней
    cov_shrinkage: float = 0.5  # сжатие ковариации к модели постоянной корреляции
    annualization: float = 252.0


# =============================================================================
# glazami/indicators.py
# =============================================================================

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


# =============================================================================
# glazami/sizing.py
# =============================================================================

def round_down(value: float, step: float) -> float:
    """Округлить вниз до шага (например, до 0,01 лота)."""
    if step <= 0:
        return float(value)
    return float(np.floor(value / step + 1e-9) * step)


def position_size(
    equity: float,
    risk_fraction: float,
    stop_distance: float,
    point_value: float = 1.0,
    lot_step: float = 1.0,
) -> float:
    """Размер позиции при фиксированном риске до стопа.

    Риск в деньгах = equity * risk_fraction. Размер в единицах:
        units = risk_dollars / (stop_distance * point_value)
    то есть при срабатывании стопа теряется ровно risk_fraction капитала.
    """
    if equity <= 0 or risk_fraction <= 0 or stop_distance <= 0 or point_value <= 0:
        return 0.0
    return round_down(equity * risk_fraction / (stop_distance * point_value), lot_step)


def shrunk_covariance(window: np.ndarray, shrinkage: float = 0.5) -> np.ndarray:
    """Ковариация дневных доходностей со сжатием к модели постоянной корреляции.

    window: матрица (L, n) доходностей; NaN — инструмент не торговался в окне.
    Нужна для устойчивой оценки риска портфеля на коротких окнах.
    """
    n = window.shape[1]
    valid = np.isfinite(window).all(axis=0)
    n_valid = int(valid.sum())
    if n_valid < 2 or window.shape[0] < 5:
        var = 0.005**2
        cov = np.full((n, n), 0.2 * var)
        np.fill_diagonal(cov, var)
        return cov

    x = window[:, valid]
    sample = np.cov(x, rowvar=False, ddof=1)
    sd = np.sqrt(np.clip(np.diag(sample), 1e-16, None))
    corr = sample / np.outer(sd, sd)
    rho = float(np.clip((corr.sum() - n_valid) / (n_valid * (n_valid - 1)), 0.0, 0.95))
    target = rho * np.outer(sd, sd)
    np.fill_diagonal(target, np.diag(sample))
    shrunk = (1.0 - shrinkage) * sample + shrinkage * target

    var_med = float(np.median(np.diag(sample)))
    full = np.full((n, n), rho * var_med)
    np.fill_diagonal(full, var_med)
    idx = np.flatnonzero(valid)
    full[np.ix_(idx, idx)] = shrunk
    return full


def ex_ante_vol(weights: np.ndarray, cov: np.ndarray, annualization: float = 252.0) -> float:
    """Ожидаемая годовая волатильность портфеля.

    weights — подписанные доли номинала в капитале (units * price * point_value / equity).
    """
    variance = float(weights @ cov @ weights)
    return float(np.sqrt(max(variance, 0.0)) * np.sqrt(annualization))


# =============================================================================
# glazami/data.py
# =============================================================================

# ---------------------------------------------------------------------------
# Данные Федерального резервного банка Нью-Йорка (H.10, noon buying rates),
# публичный набор datasets/exchange-rates (PDDL). Длинный формат: Date, Country, rate.
# ---------------------------------------------------------------------------
RAW_BASE = "https://raw.githubusercontent.com/{repo}/main/{path}"

# Публичный набор (ODC-PDDL): курсы ФРС H.10. Единственный источник по умолчанию:
# это рыночные дневные курсы с 1971 года, лицензия чистая, история длинная.
SAMPLE_FILES = {
    "fed_daily.csv": ("datasets/exchange-rates", "data/daily.csv"),
}

FED_URL = RAW_BASE.format(repo=SAMPLE_FILES["fed_daily.csv"][0], path=SAMPLE_FILES["fed_daily.csv"][1])

FED_COUNTRY_TO_SYMBOL = {
    "Australia": "AUDUSD",
    "Brazil": "BRLUSD",
    "Canada": "CADUSD",
    "China": "CNYUSD",
    "Denmark": "DKKUSD",
    "Euro": "EURUSD",
    "Hong Kong": "HKDUSD",
    "India": "INRUSD",
    "Japan": "JPYUSD",
    "Malaysia": "MYRUSD",
    "Mexico": "MXNUSD",
    "New Zealand": "NZDUSD",
    "Norway": "NOKUSD",
    "Singapore": "SGDUSD",
    "South Africa": "ZARUSD",
    "South Korea": "KRWUSD",
    "Sweden": "SEKUSD",
    "Switzerland": "CHFUSD",
    "Taiwan": "TWDUSD",
    "Thailand": "THBUSD",
    "United Kingdom": "GBPUSD",
    "Venezuela": "VESUSD",
}

# Эти валюты ФРС котирует как «USD за единицу валюты», остальные — как «валюта за USD».
FED_USD_PER_UNIT = {"Australia", "Euro", "New Zealand", "United Kingdom"}


# Годовые ставки ЦБ, % (долгосрочные средние приближения). Нужны для свопа:
# на Форексе позиция платит/получает разницу ставок, и волатильная валюта
# с высокой ставкой в шорте приносит carry, а не только движение цены.
# Это приближение: реальный своп зависит от брокера, плеча и дня недели.
POLICY_RATES: dict[str, float] = {
    "USD": 3.0, "EUR": 1.5, "GBP": 2.5, "JPY": 0.1, "CHF": 0.0,
    "AUD": 3.0, "CAD": 2.0, "NZD": 2.5, "NOK": 2.5, "SEK": 1.0, "SGD": 1.5,
    "BRL": 9.0, "INR": 4.5, "KRW": 2.0, "MXN": 5.0, "THB": 1.5, "ZAR": 5.5,
}
# Надбавка брокера к свопу задаётся в RiskParams.swap_penalty (по умолчанию 0.5%
# годовых), чтобы можно было проверить чувствительность результата к ней.
# Типичный внутридневной размах в долях от |изменения закрытия| (по 6 парам на
# реальных OHLC 2007–2026 медиана 2.1). Нужен, чтобы ATR по закрытиям не был
# занижен вдвое.
INTRADAY_RANGE_RATIO = 2.1


def _carry_for(symbol: str) -> tuple[float, float]:
    """(carry_long, carry_short) как годовая доля номинала.

    Цена — USD за единицу базовой валюты. Длинная позиция = купить базовую
    валюту, профинансировать в USD: получаем ставку базовой, платим ставку USD.
    Сверх этого всегда платим спред брокера.
    """
    base = symbol[:3] if symbol[:3] in POLICY_RATES else None
    quote = symbol[3:] if symbol[3:] in POLICY_RATES else None
    if base is None or quote is None:
        return 0.0, 0.0
    diff = (POLICY_RATES[base] - POLICY_RATES[quote]) / 100.0
    # чистая разница ставок; надбавку брокера движок вычитает отдельно
    return diff, -diff


def _fx(symbol: str, spread_bps: float, slippage_bps: float = 1.0) -> Instrument:
    carry_long, carry_short = _carry_for(symbol)
    return Instrument(
        symbol=symbol,
        point_value=1.0,
        contract_size=100_000.0,
        lot_step=1_000.0,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        carry_long=carry_long,
        carry_short=carry_short,
        intraday_range_ratio=INTRADAY_RANGE_RATIO,
    )


# Спреды — консервативные допущения в bps от цены (не фактические котировки).
FED_INSTRUMENTS: dict[str, Instrument] = {
    "AUDUSD": _fx("AUDUSD", 2.5),
    "CADUSD": _fx("CADUSD", 2.5),
    "CHFUSD": _fx("CHFUSD", 2.5),
    "EURUSD": _fx("EURUSD", 2.0),
    "GBPUSD": _fx("GBPUSD", 2.0),
    "JPYUSD": _fx("JPYUSD", 2.0),
    "NOKUSD": _fx("NOKUSD", 4.0),
    "NZDUSD": _fx("NZDUSD", 3.0),
    "SEKUSD": _fx("SEKUSD", 4.0),
    "SGDUSD": _fx("SGDUSD", 4.0),
    # развивающиеся рынки: шире спред, данные имеют особенности (пеги, девальвации)
    "BRLUSD": _fx("BRLUSD", 12.0, 3.0),
    "INRUSD": _fx("INRUSD", 10.0, 3.0),
    "KRWUSD": _fx("KRWUSD", 8.0, 2.0),
    "MXNUSD": _fx("MXNUSD", 8.0, 2.0),
    "THBUSD": _fx("THBUSD", 8.0, 2.0),
    "TWDUSD": _fx("TWDUSD", 8.0, 2.0),
    "ZARUSD": _fx("ZARUSD", 10.0, 3.0),
}

# Сырьевые спотовые ряды (Brent/WTI/Henry Hub) из проекта убраны: они не торгуемые
# фьючерсы, содержат выбросы (+319% за день у газа) и не улучшали ни Sharpe, ни
# просадку. Свои фьючерсные данные можно подать через --source ohlc.

MAJOR_SYMBOLS = [
    "AUDUSD",
    "CADUSD",
    "CHFUSD",
    "EURUSD",
    "GBPUSD",
    "JPYUSD",
    "NOKUSD",
    "NZDUSD",
    "SEKUSD",
    "SGDUSD",
]
# Развивающиеся рынки. TWD исключён: курс управляемый, движения в пределах полосы.
# HKD, CNY, DKK, MYR (пеги) и VES (неtradable) в наборы не входят.
EXTENDED_SYMBOLS = ["BRLUSD", "INRUSD", "KRWUSD", "MXNUSD", "THBUSD", "ZARUSD"]


# ---------------------------------------------------------------------------
# Контейнер рыночных данных
# ---------------------------------------------------------------------------
@dataclass
class MarketData:
    """Выровненные матрицы OHLC: индекс — даты, столбцы — инструменты.

    Вне периода, где инструмент торговался, значения NaN. Внутри периода
    пропуски (праздники) заполняются последним известным значением.
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    instruments: dict[str, Instrument]
    name: str = "market"
    # True, если high/low синтезированы из закрытий: тогда стоп внутри бара
    # невозможен, и об этом должен знать отчёт.
    close_only: bool = False

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    def __len__(self) -> int:
        return len(self.close)

    @classmethod
    def from_close(
        cls,
        close: pd.DataFrame,
        instruments: dict[str, Instrument],
        name: str = "market",
    ) -> "MarketData":
        """Данные только с ценами закрытия.

        high/low синтезируются из закрытий, но с поправкой на типичный
        внутридневной размах (``Instrument.intraday_range_ratio``): без неё
        ATR занижается примерно вдвое, а размер позиции завышается.
        Стопы при этом всё равно исполняются не внутри бара, а по цене
        закрытия следующего — это отмечено флагом ``close_only``.
        """
        close = _fill_active(close.astype(float).sort_index())
        open_ = close.copy()
        high = close.copy()
        low = close.copy()
        step = close.diff().abs()
        for column in close.columns:
            symbol = column
            inst = instruments.get(symbol)
            ratio = float(getattr(inst, "intraday_range_ratio", 0.0) or 0.0)
            if ratio <= 0:
                continue
            # полдиапазона вверх и вниз от закрытия: TR ≈ |dClose| * ratio
            half = 0.5 * ratio * step[column].fillna(0.0)
            high[column] = close[column] + half
            low[column] = close[column] - half
        return cls(open=open_, high=high, low=low, close=close, instruments=instruments, name=name, close_only=True)

    @classmethod
    def from_frames(
        cls,
        frames: dict[str, pd.DataFrame],
        instruments: dict[str, Instrument],
        name: str = "market",
    ) -> "MarketData":
        """frames: symbol -> DataFrame со столбцами open, high, low, close."""
        if not frames:
            raise ValueError("no instrument frames supplied")
        index = None
        for frame in frames.values():
            idx = pd.DatetimeIndex(frame.index)
            index = idx if index is None else index.union(idx)
        index = index.sort_values()
        fields = {}
        for field in ("open", "high", "low", "close"):
            cols = {}
            for symbol, frame in frames.items():
                if field not in frame:
                    raise ValueError(f"{symbol}: missing column {field!r}")
                s = frame[field].astype(float)
                s = s[~s.index.duplicated(keep="last")]
                cols[symbol] = s.reindex(index)
            fields[field] = _fill_active(pd.DataFrame(cols, index=index))
        return cls(
            open=fields["open"],
            high=fields["high"],
            low=fields["low"],
            close=fields["close"],
            instruments=instruments,
            name=name,
            close_only=False,
        )

    def iloc(self, start: int, end: int) -> "MarketData":
        """Срез по позициям [start, end)."""
        return MarketData(
            open=self.open.iloc[start:end],
            high=self.high.iloc[start:end],
            low=self.low.iloc[start:end],
            close=self.close.iloc[start:end],
            instruments=self.instruments,
            name=self.name,
            close_only=self.close_only,
        )

    def quality_report(self) -> pd.DataFrame:
        """Сводка качества данных по каждому инструменту."""
        rows = []
        for symbol in self.symbols:
            s = self.close[symbol]
            valid = s.dropna()
            rets = valid.pct_change().dropna()
            n = len(s)
            active = len(valid)
            rows.append(
                {
                    "symbol": symbol,
                    "start": valid.index.min() if active else pd.NaT,
                    "end": valid.index.max() if active else pd.NaT,
                    "bars": active,
                    "missing_pct": 0.0 if n == 0 else 100.0 * (1 - active / n),
                    "max_abs_return": float(rets.abs().max()) if len(rets) else float("nan"),
                    "worst_return": float(rets.min()) if len(rets) else float("nan"),
                }
            )
        return pd.DataFrame(rows).set_index("symbol")


def _fill_active(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill внутри периода активности; вне него оставить NaN."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        first = s.first_valid_index()
        if first is None:
            continue
        last = s.last_valid_index()
        filled = s.ffill()
        filled.loc[filled.index < first] = np.nan
        filled.loc[filled.index > last] = np.nan
        out[col] = filled
    return out


# ---------------------------------------------------------------------------
# Загрузчики
# ---------------------------------------------------------------------------
def download_fed_rates(dest: str | Path, url: str = FED_URL, timeout: int = 120) -> Path:
    """Скачать дневные курсы ФРС (H.10) в CSV."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as response, open(dest, "wb") as handle:
        shutil.copyfileobj(response, handle)
    return dest


def _fed_close_frame(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col, country_col, rate_col = raw.columns[:3]
    raw[date_col] = pd.to_datetime(raw[date_col])
    wide = raw.pivot(index=date_col, columns=country_col, values=rate_col).sort_index()

    close: dict[str, pd.Series] = {}
    for country, symbol in FED_COUNTRY_TO_SYMBOL.items():
        if country not in wide.columns:
            continue
        s = pd.to_numeric(wide[country], errors="coerce")
        s = s.where(s > 0)
        close[symbol] = s if country in FED_USD_PER_UNIT else 1.0 / s
    return pd.DataFrame(close).sort_index()


def load_fed_rates(path: str | Path, symbols: list[str] | None = None) -> MarketData:
    """Загрузить дневные курсы ФРС и привести к виду «USD за единицу валюты»."""
    frame = _fed_close_frame(path)
    if symbols is not None:
        missing = [s for s in symbols if s not in frame.columns]
        if missing:
            raise ValueError(f"symbols not found in Fed data: {missing}")
        frame = frame[symbols]
    instruments = {symbol: FED_INSTRUMENTS.get(symbol, _fx(symbol, 5.0, 2.0)) for symbol in frame.columns}
    return MarketData.from_close(frame, instruments, name="fed-h10")


def download_sample_data(dest_dir: str | Path, timeout: int = 120) -> list[Path]:
    """Скачать курсы ФРС H.10 (единственный источник по умолчанию)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for filename, (repo, path) in SAMPLE_FILES.items():
        dest = dest_dir / filename
        with urllib.request.urlopen(RAW_BASE.format(repo=repo, path=path), timeout=timeout) as response:
            with open(dest, "wb") as handle:
                shutil.copyfileobj(response, handle)
        saved.append(dest)
    return saved


def load_sample_universe(directory: str | Path, symbols: list[str] | None = None) -> MarketData:
    """Собрать вселенную из публичных наборов: валюты ФРС + энергоносители.

    Ожидаются файлы из ``download_sample_data`` в одной директории. Если часть
    файлов отсутствует, соответствующие инструменты просто не включаются.
    """
    directory = Path(directory)
    frames: dict[str, pd.Series] = {}
    fed_path = directory / "fed_daily.csv"
    if fed_path.exists():
        fed = _fed_close_frame(fed_path)
        for symbol in fed.columns:
            frames[symbol] = fed[symbol]
    if not frames:
        raise ValueError(f"no sample data files found in {directory}")
    if symbols is not None:
        missing = [s for s in symbols if s not in frames]
        if missing:
            raise ValueError(f"symbols not available in sample data: {missing}")
        frames = {s: frames[s] for s in symbols}

    instruments: dict[str, Instrument] = {
        symbol: FED_INSTRUMENTS.get(symbol, _fx(symbol, 5.0, 2.0)) for symbol in frames
    }
    close = pd.DataFrame(frames).sort_index()
    return MarketData.from_close(close, instruments, name="sample")


_DOT_DATE = re.compile(r"^\s*\d{1,2}\.\d{1,2}\.\d{2,4}")


def _parse_dates(values: pd.Series) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(values):
        # эпоха в секундах
        return pd.to_datetime(values, unit="s")
    text = values.astype(str)
    dayfirst = bool(text.str.match(_DOT_DATE).mean() > 0.9)
    return pd.to_datetime(text, dayfirst=dayfirst, format="mixed")


def stale_runs(close: pd.DataFrame, min_days: int = 5) -> pd.DataFrame:
    """Найти серии одинаковых цен длиннее min_days — признак залипших котировок.

    Для валют ФРС это нормально на коротких отрезках (выходные, пеги), но длинная
    серия означает, что в данные попал административный курс, а не рынок: ATR
    около нуля, размер позиции взрывается, а «пробои» становятся фиктивными.
    """
    rows = []
    for symbol in close.columns:
        s = close[symbol].dropna()
        if len(s) < 2:
            continue
        changed = s.diff().abs() > 0
        # длины серий без изменений
        run = 0
        longest = 0
        for flag in changed.to_numpy()[1:]:
            if flag:
                longest = max(longest, run)
                run = 0
            else:
                run += 1
        longest = max(longest, run)
        rows.append({"symbol": symbol, "longest_flat_days": int(longest), "bars": int(len(s))})
    frame = pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame()
    if not frame.empty:
        frame["stale"] = frame["longest_flat_days"] >= min_days
    return frame


def normalize_fx_symbol(symbol: str) -> tuple[str, bool]:
    """Привести символ к виду BASEUSD. Возвращает (символ, нужно ли инвертировать).

    USDJPY -> ("JPYUSD", True); EURUSD -> ("EURUSD", False); XAUUSD -> ("XAUUSD", False).
    """
    sym = symbol.upper().replace("/", "").replace("-", "").replace("_", "")
    if len(sym) == 6 and sym.startswith("USD") and not sym.endswith("USD"):
        return sym[3:] + "USD", True
    return sym, False


def load_ohlc_csv(
    path: str | Path,
    symbol: str | None = None,
    invert: bool | None = None,
) -> tuple[str, pd.DataFrame]:
    """Загрузить OHLC из CSV (выгрузки MT4/MT5, cTrader и т.п.).

    Распознаются столбцы time/date/datetime и open/high/low/close в любом регистре.
    Если символ имеет вид USDxxx, цены инвертируются (если invert не задан явно).
    """
    path = Path(path)
    symbol = symbol or path.stem
    sym, auto_invert = normalize_fx_symbol(symbol)
    invert = auto_invert if invert is None else invert

    raw = pd.read_csv(path)
    lower = {str(c).strip().lower(): c for c in raw.columns}
    date_col = next(
        (lower[k] for k in ("time", "date", "datetime", "gmt time", "timestamp") if k in lower),
        raw.columns[0],
    )
    for field in ("open", "high", "low", "close"):
        if field not in lower:
            raise ValueError(f"{path.name}: column {field!r} not found")
    dates = _parse_dates(raw[date_col])
    frame = pd.DataFrame(
        {field: pd.to_numeric(raw[lower[field]], errors="coerce").to_numpy() for field in ("open", "high", "low", "close")},
        index=pd.DatetimeIndex(dates),
    )
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.where(frame > 0)
    if invert:
        frame = pd.DataFrame(
            {
                "open": 1.0 / frame["open"],
                "high": 1.0 / frame["low"],
                "low": 1.0 / frame["high"],
                "close": 1.0 / frame["close"],
            },
            index=frame.index,
        )
    return sym, frame


def load_ohlc_dir(
    directory: str | Path,
    pattern: str = "*.csv",
    spread_bps: float = 2.5,
    slippage_bps: float = 1.0,
) -> MarketData:
    """Загрузить все CSV из директории как отдельные инструменты."""
    frames: dict[str, pd.DataFrame] = {}
    instruments: dict[str, Instrument] = {}
    for path in sorted(Path(directory).glob(pattern)):
        symbol, frame = load_ohlc_csv(path)
        if symbol in frames:
            raise ValueError(f"duplicate symbol after normalization: {symbol} ({path.name})")
        frames[symbol] = frame
        instruments[symbol] = _fx(symbol, spread_bps, slippage_bps)
    if not frames:
        raise ValueError(f"no CSV files matching {pattern!r} in {directory}")
    return MarketData.from_frames(frames, instruments, name=Path(directory).name)


# ---------------------------------------------------------------------------
# Синтетические данные для тестов и демонстрации
# ---------------------------------------------------------------------------
def synthetic_market_data(
    n_days: int = 1200,
    n_instruments: int = 5,
    seed: int = 7,
    daily_vol: float = 0.006,
    trend: float = 0.0008,
) -> MarketData:
    """Случайные данные с режимами тренда (для тестов, не для оценки доходности)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n_days)
    frames: dict[str, pd.DataFrame] = {}
    for k in range(n_instruments):
        drift = np.zeros(n_days)
        pos = 0
        while pos < n_days:
            length = int(rng.integers(40, 160))
            direction = -1.0 if rng.random() < 0.5 else 1.0
            drift[pos : pos + length] = direction * trend * float(rng.uniform(0.5, 1.5))
            pos += length
        r = drift + daily_vol * rng.standard_normal(n_days)
        close = 100.0 * np.exp(np.cumsum(r))
        wiggle = daily_vol * 0.5 * np.abs(rng.standard_normal(n_days))
        open_ = close * np.exp(0.3 * r)
        high = np.maximum(open_, close) * (1.0 + wiggle)
        low = np.minimum(open_, close) * (1.0 - wiggle)
        frames[f"SYN{k}"] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close}, index=dates
        )
    instruments = {
        symbol: Instrument(symbol=symbol, point_value=1.0, contract_size=1.0, lot_step=1.0, spread_bps=2.0, slippage_bps=0.5)
        for symbol in frames
    }
    return MarketData.from_frames(frames, instruments, name="synthetic")


# =============================================================================
# glazami/strategy.py
# =============================================================================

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


# =============================================================================
# glazami/backtest.py
# =============================================================================

TRADE_COLUMNS = [
    "symbol",
    "side",
    "units",
    "entry_date",
    "exit_date",
    "bars_held",
    "entry_price",
    "exit_price",
    "gross_pnl",
    "carry",
    "costs",
    "net_pnl",
    "risk_dollars",
    "r_multiple",
    "entry_equity",
    "reason",
]


class RiskSchedule(Protocol):
    """Правило, задающее долю капитала под риском на следующую сделку."""

    def next_fraction(self) -> float: ...

    def record(self, pnl: float, r_multiple: float) -> None: ...


@dataclass
class FixedRisk:
    """Фиксированный процент риска — базовый режим системы."""

    fraction: float

    def next_fraction(self) -> float:
        return float(self.fraction)

    def record(self, pnl: float, r_multiple: float) -> None:
        return None


@dataclass
class MartingaleRisk:
    """Мартингейл: удвоение риска после каждого убытка, сброс после прибыли.

    Используется только для сравнения — в системе не применяется.
    """

    base_fraction: float
    multiplier: float = 2.0
    max_fraction: float = 1.0
    losses: int = 0

    def next_fraction(self) -> float:
        return float(min(self.base_fraction * self.multiplier**self.losses, self.max_fraction))

    def record(self, pnl: float, r_multiple: float) -> None:
        self.losses = 0 if pnl > 0 else self.losses + 1


@dataclass
class BacktestResult:
    equity: pd.Series
    cash: pd.Series
    returns: pd.Series
    gross_leverage: pd.Series
    heat: pd.Series
    estimated_heat: pd.Series
    heat_correlated: pd.Series
    dollar_net: pd.Series
    n_positions: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    events: pd.DataFrame
    ruin_date: pd.Timestamp | None
    stopped_date: pd.Timestamp | None
    strategy: StrategyParams
    risk: RiskParams
    backtest: BacktestParams
    symbols: list[str]


def auto_warmup(strategy: StrategyParams, bt: BacktestParams) -> int:
    """Сколько баров нужно, чтобы сигналы и ковариация были определены."""
    return max(max(strategy.lookbacks), strategy.atr_period, bt.cov_lookback) + 2


def run_backtest(
    data: MarketData,
    strategy: StrategyParams | None = None,
    risk: RiskParams | None = None,
    bt: BacktestParams | None = None,
    schedule: RiskSchedule | None = None,
) -> BacktestResult:
    strategy = strategy or StrategyParams()
    risk = risk or RiskParams()
    bt = bt or BacktestParams()
    if schedule is None:
        schedule = FixedRisk(risk.risk_per_trade)

    signals = compute_signals(data, strategy)
    index = data.close.index
    symbols = list(data.close.columns)
    n_bars, n_inst = len(index), len(symbols)
    if n_bars < 3:
        raise ValueError("not enough bars to run a backtest")

    o = data.open.to_numpy(dtype=float)
    h = data.high.to_numpy(dtype=float)
    l = data.low.to_numpy(dtype=float)
    c = data.close.to_numpy(dtype=float)
    target = signals.target.to_numpy(dtype=float)
    conviction = signals.conviction.to_numpy(dtype=float)
    atr_arr = signals.atr.to_numpy(dtype=float)
    use_stop = strategy.stop_atr is not None

    specs = [data.instruments[s] for s in symbols]
    pv = np.array([s.point_value for s in specs], dtype=float)
    lot_step = np.array([s.lot_step for s in specs], dtype=float)
    half_cost = np.array([(s.spread_bps / 2.0 + s.slippage_bps) * 1e-4 for s in specs])
    comm_rate = np.array([s.commission_bps * 1e-4 for s in specs])
    carry_long = np.array([s.carry_long for s in specs]) / bt.annualization
    carry_short = np.array([s.carry_short for s in specs]) / bt.annualization

    warmup = bt.warmup if bt.warmup is not None else auto_warmup(strategy, bt)
    start = max(min(warmup, n_bars - 1), 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        rets = c[1:] / c[:-1] - 1.0

    # --- состояние портфеля -------------------------------------------------
    units = np.zeros(n_inst)
    entry_mid = np.zeros(n_inst)
    entry_fill = np.zeros(n_inst)
    stop = np.zeros(n_inst)
    has_stop = np.zeros(n_inst, dtype=bool)
    risk_dist = np.zeros(n_inst)
    extreme = np.zeros(n_inst)
    entry_idx = np.zeros(n_inst, dtype=int)
    entry_equity = np.zeros(n_inst)
    risk_dollars = np.zeros(n_inst)
    entry_comm = np.zeros(n_inst)
    carry_paid = np.zeros(n_inst)  # накопленный своп по открытой позиции (+ доход)
    last_close = np.full(n_inst, np.nan)

    # приказы: индекс бара исполнения -> список (direction, exit, risk, stop, conviction)
    orders: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    def place_order(
        exec_bar: int,
        direction: np.ndarray,
        force_exit: np.ndarray,
        unit_risk: np.ndarray,
        stop_distance: np.ndarray,
        conv: np.ndarray,
    ) -> None:
        orders.setdefault(exec_bar, []).append(
            (direction.copy(), force_exit.copy(), unit_risk.copy(), stop_distance.copy(), conv.copy())
        )

    cash = float(risk.initial_equity)
    equity_prev = cash
    peak = cash
    pause_until = 0
    ruined = False
    stopped = False
    ruin_date: pd.Timestamp | None = None
    stopped_date: pd.Timestamp | None = None

    equity = np.full(n_bars, np.nan)
    cash_series = np.full(n_bars, np.nan)
    gross = np.zeros(n_bars)
    heat = np.zeros(n_bars)
    estimated_heat = np.zeros(n_bars)
    heat_corr = np.zeros(n_bars)
    dollar_net = np.zeros(n_bars)
    npos = np.zeros(n_bars, dtype=int)
    pos_hist = np.zeros((n_bars, n_inst))
    trades: list[dict] = []
    events: list[dict] = []

    cov_cache_t = -1
    cov_cache: np.ndarray | None = None

    def get_cov(t: int) -> np.ndarray:
        nonlocal cov_cache_t, cov_cache
        if cov_cache_t != t:
            lo = max(0, t - 1 - bt.cov_lookback)
            hi = max(0, t - 1)
            cov_cache = shrunk_covariance(rets[lo:hi], bt.cov_shrinkage)
            cov_cache_t = t
        assert cov_cache is not None
        return cov_cache

    def position_risk(j: int, px: float) -> float:
        """Текущий риск позиции j в деньгах — расстояние до жёсткого стопа.

        На входе 1R = расстояние до стопа, поэтому heat равен risk_dollars.
        Дальше расстояние до стопа меняется вместе с ценой, и heat может быть
        и меньше, и больше входного риска: при уходе в прибыль стоп уезжает за
        ценой, и до него становится дальше.

        Для позиции без стопа возвращается NaN: без стопа «риска до стопа» не
        существует, и подмешивать к нему входной 1R — значит выдавать оценку за
        факт. Такие позиции отдельно считает estimated_position_risk.
        """
        if not has_stop[j]:
            return float("nan")
        if units[j] > 0:
            return units[j] * max(0.0, px - stop[j]) * pv[j]
        return -units[j] * max(0.0, stop[j] - px) * pv[j]

    def estimated_position_risk(j: int) -> float:
        """Риск позиции без жёсткого стопа, оценённый по входному расстоянию.

        Это не соблюдаемый риск, а допущение: стоп ставится только мысленно.
        """
        return abs(units[j]) * risk_dist[j] * pv[j]

    def heat_for_cap(j: int, px: float) -> float:
        """Сколько риска резервировать под позицию в лимитах портфеля.

        В отчёте heat и estimated_heat разделены, но лимиту нужен числовой
        ответ для каждой позиции. Без стопа берём входную оценку: иначе лимит
        молча перестал бы видеть такие позиции и пропускал бы их бесконечно.
        """
        hard = position_risk(j, px)
        return hard if np.isfinite(hard) else estimated_position_risk(j)

    def correlated_risk(total_risk: float, t: int) -> float:
        """Риск портфеля с учётом корреляций: sqrt(w' C w).

        Сумма рисков до стопов (heat) считает позиции независимыми. На Форексе
        они двигаются вместе: «семь независимых сделок» часто одна ставка на
        доллар. Здесь риски взвешиваются корреляционной матрицей доходностей.
        """
        open_idx = np.flatnonzero(units != 0)
        if len(open_idx) == 0 or total_risk <= 0:
            return 0.0
        risks = np.array([abs(position_risk(j, last_close[j])) for j in open_idx])
        # позиции без стопа в корреляционный риск не входят: их риск не соблюдается
        risks = np.where(np.isfinite(risks), risks, 0.0)
        cov = get_cov(t)
        sub = cov[np.ix_(open_idx, open_idx)]
        vol = np.sqrt(np.clip(np.diag(sub), 0.0, None))
        vol[vol <= 0] = 1e-12
        corr = sub / np.outer(vol, vol)
        np.fill_diagonal(corr, 1.0)
        signs = np.sign(units[open_idx])
        # риски одного знака складываются, противоположные — частично гасятся
        var = 0.0
        for a in range(len(open_idx)):
            for b in range(len(open_idx)):
                var += signs[a] * signs[b] * risks[a] * risks[b] * corr[a, b]
        return float(np.sqrt(max(var, 0.0)))

    # инструменты, где цена = USD за единицу ВАЛЮТЫ: лонг = короткий доллар.
    # Для пар вида USDXXX (не используются) знак был бы обратным.
    usd_leg = np.array([1.0 if s.endswith("USD") else (-1.0 if s.startswith("USD") else 0.0) for s in symbols])

    def dollar_net_after(i: int, direction: float) -> float:
        """Нетто-позиции в сторону доллара с учётом новой сделки по i (знак).

        +N значит N длинных валют против доллара (короткий доллар),
        -N — наоборот. Инструменты без долларовой ноги не учитываются.
        """
        net_now = float(np.sum(np.sign(units) * usd_leg))
        return net_now + direction * usd_leg[i]

    def close_position(i: int, t: int, price: float, reason: str) -> None:
        nonlocal cash
        side = 1.0 if units[i] > 0 else -1.0
        qty = abs(units[i])
        fill = price - side * price * half_cost[i]
        exit_comm = qty * price * pv[i] * comm_rate[i]
        # gross — по средним ценам без спреда и комиссий, net — то, что реально
        # осталось на счёте. costs = всё, что съели издержки, включая обе
        # комиссии; раньше комиссия выхода в это поле не попадала.
        gross_pnl = units[i] * (price - entry_mid[i]) * pv[i]
        # керри тоже издержка (или доход) сделки: без него costs показывал только
        # спред и комиссию, а своп — самая большая статья на Форексе
        net = units[i] * (fill - entry_fill[i]) * pv[i] - entry_comm[i] - exit_comm + carry_paid[i]
        cash += net
        r_mult = net / risk_dollars[i] if risk_dollars[i] > 0 else float("nan")
        trades.append(
            {
                "symbol": symbols[i],
                "side": int(side),
                "units": qty,
                "entry_date": index[entry_idx[i]],
                "exit_date": index[t],
                "bars_held": t - int(entry_idx[i]),
                "entry_price": entry_mid[i],
                "exit_price": price,
                "gross_pnl": gross_pnl,
                "carry": carry_paid[i],
                "costs": gross_pnl - net,
                "net_pnl": net,
                "risk_dollars": risk_dollars[i],
                "r_multiple": r_mult,
                "entry_equity": entry_equity[i],
                "reason": reason,
            }
        )
        schedule.record(net, r_mult)
        units[i] = 0.0
        entry_mid[i] = entry_fill[i] = stop[i] = extreme[i] = 0.0
        entry_equity[i] = risk_dollars[i] = entry_comm[i] = risk_dist[i] = carry_paid[i] = 0.0
        has_stop[i] = False
        entry_idx[i] = 0

    def open_position(
        i: int,
        t: int,
        price: float,
        direction: float,
        unit_risk: float,
        stop_distance: float,
        conv: float,
    ) -> bool:
        nonlocal cash
        if not np.isfinite(unit_risk) or unit_risk <= 0 or equity_prev <= 0:
            return False
        frac = schedule.next_fraction() * (conv if np.isfinite(conv) else 0.0)
        risk_budget = equity_prev * frac
        if risk_budget <= 0:
            return False
        wanted = risk_budget / (unit_risk * pv[i])

        # нетто-экспозиция к доллару: не даём всем сделкам стать одной ставкой
        if risk.max_dollar_net is not None and usd_leg[i] != 0.0:
            net = dollar_net_after(i, direction)
            if abs(net) > float(risk.max_dollar_net):
                return False

        # heat — текущий риск до стопа; новая позиция резервирует столько же,
        # иначе каждая сделка пробивает лимит в stop_atr / risk_atr раз
        # (актуально только при ручном risk_atr, отличном от стопа)
        heat_unit_risk = stop_distance if np.isfinite(stop_distance) else unit_risk
        if risk.max_portfolio_heat is not None:
            current_heat = 0.0
            for j in np.flatnonzero(units != 0):
                current_heat += heat_for_cap(j, last_close[j])
            room = risk.max_portfolio_heat * equity_prev - current_heat
            wanted = min(wanted, max(0.0, room) / (heat_unit_risk * pv[i]))

        # корреляционный лимит: та же логика, но позиции не считаются независимыми.
        # Решаем бисекцией, потому что при отрицательных корреляциях риск растёт
        # нелинейно и «комнаты» в долларах не существует.
        if risk.max_correlated_heat is not None:
            limit = risk.max_correlated_heat * equity_prev

            def _corr_with(size: float) -> float:
                idx_open = np.flatnonzero(units != 0)
                risks = [abs(heat_for_cap(j, last_close[j])) for j in idx_open] + [size * heat_unit_risk * pv[i]]
                signs = list(np.sign(units[idx_open])) + [direction]
                cov = get_cov(t)
                ids = list(idx_open) + [i]
                sub = cov[np.ix_(ids, ids)]
                vol = np.sqrt(np.clip(np.diag(sub), 0.0, None))
                vol[vol <= 0] = 1e-12
                corr = sub / np.outer(vol, vol)
                np.fill_diagonal(corr, 1.0)
                r = np.asarray(risks)
                sgn = np.asarray(signs)
                var = float(sgn @ (np.outer(r, r) * corr) @ sgn)
                return float(np.sqrt(max(var, 0.0)))

            if _corr_with(wanted) > limit:
                lo, hi = 0.0, wanted
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if _corr_with(mid) > limit:
                        hi = mid
                    else:
                        lo = mid
                wanted = lo

        # лимит валового рычага
        if risk.max_gross_leverage is not None:
            current_gross = float(np.nansum(np.abs(units) * last_close * pv))
            room = risk.max_gross_leverage * equity_prev - current_gross
            wanted = min(wanted, max(0.0, room) / (price * pv[i]))

        # целевая волатильность портфеля
        if risk.target_vol is not None:
            cov = get_cov(t)
            base_w = np.nan_to_num(units * last_close * pv) / equity_prev
            unit_w = direction * price * pv[i] / equity_prev

            def vol_with(size: float) -> float:
                w = base_w.copy()
                w[i] = unit_w * size
                return ex_ante_vol(w, cov, bt.annualization)

            if vol_with(wanted) > risk.target_vol:
                lo, hi = 0.0, wanted
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    if vol_with(mid) > risk.target_vol:
                        hi = mid
                    else:
                        lo = mid
                wanted = lo

        if wanted * unit_risk * pv[i] < risk.min_risk_fraction * risk_budget:
            return False
        qty = round_down(wanted, lot_step[i])
        if qty <= 0:
            return False

        fill = price + direction * price * half_cost[i]
        comm = qty * price * pv[i] * comm_rate[i]
        cash -= comm
        units[i] = direction * qty
        entry_mid[i] = price
        entry_fill[i] = fill
        has_stop[i] = bool(np.isfinite(stop_distance))
        stop[i] = fill - direction * stop_distance
        risk_dist[i] = unit_risk
        extreme[i] = fill
        entry_idx[i] = t
        entry_equity[i] = equity_prev
        risk_dollars[i] = qty * unit_risk * pv[i]
        entry_comm[i] = comm
        return True

    # --- основной цикл ------------------------------------------------------
    for t in range(n_bars):
        # 1. исполнение приказов, поданных на предыдущих закрытиях
        if t > 0:
            blocked = t < pause_until or stopped
            for direction, force_exit, unit_risk, stop_distance, conv in orders.pop(t, []):
                for i in np.flatnonzero((direction != 0) | force_exit):
                    if not (np.isfinite(o[t, i]) and np.isfinite(c[t, i])):
                        continue
                    if units[i] != 0 and (force_exit[i] or np.sign(units[i]) != direction[i]):
                        close_position(i, t, o[t, i], "exit" if force_exit[i] else "reverse")
                    if direction[i] != 0 and not force_exit[i] and units[i] == 0 and not blocked:
                        open_position(i, t, o[t, i], direction[i], unit_risk[i], stop_distance[i], conv[i])

        # 2. стопы внутри бара
        for i in np.flatnonzero(units != 0):
            if not has_stop[i]:
                continue
            if not np.isfinite(o[t, i]):
                continue
            # high/low по данным закрытий синтетические: исполнять по ним стоп
            # значит закрывать позиции по цене, которой на рынке не было.
            if data.close_only:
                # в этих данных open == close, поэтому гэп от внутридневного
                # движения не отличить: исполняем по наблюдённому закрытию.
                if units[i] > 0:
                    if c[t, i] <= stop[i]:
                        close_position(i, t, c[t, i], "stop_close_only")
                else:
                    if c[t, i] >= stop[i]:
                        close_position(i, t, c[t, i], "stop_close_only")
                continue
            if not (np.isfinite(l[t, i]) and np.isfinite(h[t, i])):
                continue
            if units[i] > 0:
                if o[t, i] <= stop[i]:
                    close_position(i, t, o[t, i], "stop_gap")
                elif l[t, i] <= stop[i]:
                    close_position(i, t, stop[i], "stop")
            else:
                if o[t, i] >= stop[i]:
                    close_position(i, t, o[t, i], "stop_gap")
                elif h[t, i] >= stop[i]:
                    close_position(i, t, stop[i], "stop")

        # 3. данные инструмента закончились — закрываем по последней цене
        for i in np.flatnonzero(units != 0):
            if not np.isfinite(c[t, i]) and np.isfinite(last_close[i]):
                close_position(i, t, last_close[i], "data_end")

        # 4. керри и оценка по закрытию
        finite = np.isfinite(c[t])
        last_close[finite] = c[t][finite]
        if t > 0:
            for i in np.flatnonzero(units != 0):
                rate = carry_long[i] if units[i] > 0 else carry_short[i]
                # надбавку брокера платим только там, где вообще есть своп
                if carry_long[i] != 0.0 or carry_short[i] != 0.0:
                    # carry_* уже поделены на число дней в году — надбавку тоже
                    rate -= risk.swap_penalty / bt.annualization
                # abs(units): carry_long/carry_short уже несут знак денежного потока
                # (получаем или платим). units даёт сторону и размер, но не знак
                # платежа — иначе шорт с отрицательным carry начинал бы зарабатывать
                # на свопе вместо того, чтобы его платить.
                amount = abs(units[i]) * last_close[i] * pv[i] * rate
                cash += amount
                carry_paid[i] += amount

        # 4b. скользящие стопы (Chandelier) двигаются только в пользу позиции;
        #     обновляем их до оценки риска, чтобы heat отражал актуальный стоп
        if use_stop:
            for i in np.flatnonzero(units != 0):
                a = atr_arr[t, i]
                if not (has_stop[i] and np.isfinite(a)):
                    continue
                # в close-only режиме экстремум берём по закрытию, а не по
                # синтетическому high/low: иначе стоп подтягивается к цене,
                # которой не было, и срабатывает раньше рынка.
                hi = c[t, i] if data.close_only else h[t, i]
                lo = c[t, i] if data.close_only else l[t, i]
                if not (np.isfinite(hi) and np.isfinite(lo)):
                    continue
                if units[i] > 0:
                    extreme[i] = max(extreme[i], hi)
                    stop[i] = max(stop[i], extreme[i] - float(strategy.stop_atr) * a)
                else:
                    extreme[i] = min(extreme[i], lo)
                    stop[i] = min(stop[i], extreme[i] + float(strategy.stop_atr) * a)

        unrealized = 0.0
        gross_notional = 0.0
        open_heat = 0.0
        open_estimated = 0.0
        for i in np.flatnonzero(units != 0):
            px = last_close[i]
            unrealized += units[i] * (px - entry_fill[i]) * pv[i]
            gross_notional += abs(units[i]) * px * pv[i]
            hard = position_risk(i, px)
            if np.isfinite(hard):
                open_heat += hard
            else:
                open_estimated += estimated_position_risk(i)

        eq = cash + unrealized
        # скользящие стопы обновляются ниже, но heat считается по актуальным
        equity[t] = eq
        cash_series[t] = cash
        gross[t] = gross_notional / eq if eq > 0 else 0.0
        heat[t] = open_heat / eq if eq > 0 else 0.0
        estimated_heat[t] = open_estimated / eq if eq > 0 else 0.0
        heat_corr[t] = correlated_risk(open_heat, t) / eq if eq > 0 else 0.0
        dollar_net[t] = float(np.sum(np.sign(units) * usd_leg))
        npos[t] = int(np.count_nonzero(units))
        pos_hist[t] = units

        if eq > peak:
            peak = eq

        if eq <= 0:
            ruined = True
            ruin_date = index[t]
            events.append({"date": index[t], "type": "ruin", "equity": eq, "drawdown": 1.0})
            break


        # 6. контроль риска: дневной лимит (пауза) и остановка по просадке
        if t >= start:
            dd = 1.0 - eq / peak
            # лимит реагирует на потерю капитала за бар, а не на то, остались ли
            # открытые позиции: убыток, закрытый внутри дня, — такой же убыток.
            if (
                risk.daily_loss_limit is not None
                and t > 0
                and eq < equity_prev * (1.0 - risk.daily_loss_limit)
            ):
                pause_until = max(pause_until, t + 1 + risk.pause_days)
                place_order(t + 1, np.zeros(n_inst), units != 0, np.zeros(n_inst), np.zeros(n_inst), np.zeros(n_inst))
                events.append({"date": index[t], "type": "daily_loss_limit", "equity": eq, "drawdown": dd})
            if risk.max_drawdown_stop is not None and not stopped and dd > risk.max_drawdown_stop:
                stopped = True
                stopped_date = index[t]
                orders.clear()  # снимаем ещё не исполненные приказы
                place_order(t + 1, np.zeros(n_inst), units != 0, np.zeros(n_inst), np.zeros(n_inst), np.zeros(n_inst))
                events.append({"date": index[t], "type": "max_drawdown_stop", "equity": eq, "drawdown": dd})

        # 7. сигналы на закрытии t -> исполнение на открытии t + execution_delay
        delay = max(int(bt.execution_delay), 1)
        if t >= start - delay and t + delay < n_bars and not ruined and not stopped:
            paused = (t + 1) < pause_until
            open_count = int(np.count_nonzero(units))
            direction = np.zeros(n_inst)
            unit_risk = np.full(n_inst, np.nan)
            stop_distance = np.full(n_inst, np.nan)
            conv = np.zeros(n_inst)
            for i in range(n_inst):
                tg = target[t, i]
                if not (np.isfinite(tg) and tg != 0 and np.isfinite(c[t, i])):
                    continue
                current = units[i]
                a = atr_arr[t, i]
                if not (np.isfinite(a) and a > 0):
                    continue
                opposite = current != 0 and np.sign(tg) != np.sign(current)
                if current != 0 and not opposite:
                    continue  # позиция уже в нужную сторону
                if paused:
                    if opposite:
                        # во время паузы только закрываем, и сразу
                        place_order(t + 1, np.zeros(n_inst), np.arange(n_inst) == i, np.zeros(n_inst), np.zeros(n_inst), np.zeros(n_inst))
                    continue
                if current == 0 and open_count >= risk.max_positions:
                    continue
                direction[i] = tg
                # 1R — это полный стоп: тогда потеря при стопе равна заявленному риску
                unit_risk[i] = strategy.risk_unit_atr() * a
                stop_distance[i] = float(strategy.stop_atr) * a if use_stop else np.inf
                conv[i] = conviction[t, i]
                if current == 0:
                    open_count += 1
            if np.any(direction != 0):
                place_order(t + delay, direction, np.zeros(n_inst, dtype=bool), unit_risk, stop_distance, conv)

        equity_prev = eq

    # --- результат ----------------------------------------------------------
    first = start - 1
    mask = np.isfinite(equity[first:])
    out_index = index[first:][mask]
    eq_series = pd.Series(equity[first:][mask], index=out_index, name="equity")
    return BacktestResult(
        equity=eq_series,
        cash=pd.Series(cash_series[first:][mask], index=out_index, name="cash"),
        returns=eq_series.pct_change(),
        gross_leverage=pd.Series(gross[first:][mask], index=out_index, name="gross_leverage"),
        heat=pd.Series(heat[first:][mask], index=out_index, name="heat"),
        estimated_heat=pd.Series(estimated_heat[first:][mask], index=out_index, name="estimated_heat"),
        heat_correlated=pd.Series(heat_corr[first:][mask], index=out_index, name="heat_correlated"),
        dollar_net=pd.Series(dollar_net[first:][mask], index=out_index, name="dollar_net"),
        n_positions=pd.Series(npos[first:][mask], index=out_index, name="n_positions"),
        positions=pd.DataFrame(pos_hist[first:][mask], index=out_index, columns=symbols),
        trades=pd.DataFrame(trades, columns=TRADE_COLUMNS),
        events=pd.DataFrame(events, columns=["date", "type", "equity", "drawdown"]),
        ruin_date=ruin_date,
        stopped_date=stopped_date,
        strategy=strategy,
        risk=risk,
        backtest=bt,
        symbols=symbols,
    )


# =============================================================================
# glazami/metrics.py
# =============================================================================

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


# =============================================================================
# glazami/validation.py
# =============================================================================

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


# =============================================================================
# glazami/report.py
# =============================================================================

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


# =============================================================================
# glazami/cli.py
# =============================================================================

DEFAULT_DELAY = {"sample": 2, "ohlc": 1, "synthetic": 1}


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=("sample", "ohlc", "synthetic"), default="sample", help="источник данных")
    parser.add_argument("--data", default="data", help="директория с данными")
    parser.add_argument(
        "--universe",
        choices=("major", "extended", "all"),
        default="extended",
        help="major — 10 мажоров; extended — мажоры + развивающиеся; all — все доступные",
    )
    parser.add_argument("--symbols", default=None, help="список инструментов через запятую")
    parser.add_argument("--pattern", default="*.csv", help="шаблон файлов для --source ohlc")
    parser.add_argument("--start", default=None, help="дата начала, ГГГГ-ММ-ДД (по умолчанию 1999-01-01 для sample)")
    parser.add_argument("--end", default=None, help="дата окончания, ГГГГ-ММ-ДД")
    parser.add_argument("--signal", choices=("tsmom", "breakout"), default="breakout")
    parser.add_argument("--lookbacks", default="20,60,120,250", help="горизонты тренда, дней, через запятую")
    parser.add_argument("--atr-period", type=int, default=20)
    parser.add_argument(
        "--risk-atr",
        type=float,
        default=None,
        help="вручную задать 1R в ATR; по умолчанию 1R = стоп (0 — тоже «как стоп»)",
    )
    parser.add_argument("--stop-atr", type=float, default=8.0, help="скользящий стоп в ATR; 0 — без стопа")
    parser.add_argument("--delay", type=int, default=None, help="задержка исполнения, баров")
    parser.add_argument("--equity", type=float, default=100_000.0, help="начальный капитал")
    parser.add_argument(
        "--rf",
        type=float,
        default=3.0,
        help="безрисковая ставка для Sharpe, %% годовых; 0 — «сырой» Sharpe",
    )
    parser.add_argument("--risk", type=float, default=1.0, help="риск на сделку (1R), процент капитала")
    parser.add_argument("--max-heat", type=float, default=6.0, help="суммарный риск до стопов, процент капитала")
    parser.add_argument(
        "--swap-penalty",
        type=float,
        default=0.5,
        help="надбавка брокера к свопу, %% годовых; 0 — только разница ставок ЦБ",
    )
    parser.add_argument(
        "--max-dollar-net",
        type=int,
        default=6,
        help="максимум нетто-позиций в одну сторону по доллару (0 — выключить)",
    )
    parser.add_argument(
        "--max-corr-heat",
        type=float,
        default=10.0,
        help="риск с учётом корреляций (sqrt(w'Cw)), процент; 0 — выключить",
    )
    parser.add_argument("--max-leverage", type=float, default=5.0, help="лимит валового рычага")
    parser.add_argument("--target-vol", type=float, default=10.0, help="целевая волатильность портфеля, процент; 0 — выключить")
    parser.add_argument(
        "--daily-loss-limit",
        type=float,
        default=15.0,
        help="дневной лимит потерь, %%; 0 — выключить (5%% на дневных данных не срабатывает)",
    )
    parser.add_argument("--max-dd-stop", type=float, default=0.0, help="остановка при просадке, процент; 0 — выключить")


def _universe_symbols(args: argparse.Namespace) -> list[str] | None:
    if args.symbols:
        return [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.universe == "major":
        return list(MAJOR_SYMBOLS)
    if args.universe == "extended":
        return list(MAJOR_SYMBOLS) + list(EXTENDED_SYMBOLS)
    return None


def _load_data(args: argparse.Namespace) -> MarketData:
    if args.source == "synthetic":
        return synthetic_market_data()
    if args.source == "ohlc":
        return load_ohlc_dir(args.data, pattern=args.pattern)
    # До 1999 года курсы развивающихся стран в H.10 часто были официальными, а не рыночными,
    # поэтому по умолчанию расчёт начинается с 1999 года (евро, рыночные курсы).
    if args.start is None:
        args.start = "1999-01-01"
    return load_sample_universe(args.data, symbols=_universe_symbols(args))


def _strategy(args: argparse.Namespace) -> StrategyParams:
    lookbacks = tuple(int(x) for x in args.lookbacks.split(",") if x.strip())
    risk_atr = None if args.risk_atr is None or args.risk_atr <= 0 else args.risk_atr
    return StrategyParams(
        signal=args.signal,
        lookbacks=lookbacks,
        atr_period=args.atr_period,
        risk_atr=risk_atr,
        stop_atr=None if args.stop_atr <= 0 else args.stop_atr,
    )


def _risk(args: argparse.Namespace, **overrides) -> RiskParams:
    params = dict(
        initial_equity=args.equity,
        risk_per_trade=args.risk / 100.0,
        max_portfolio_heat=args.max_heat / 100.0 if args.max_heat > 0 else None,
        max_correlated_heat=args.max_corr_heat / 100.0 if args.max_corr_heat > 0 else None,
        max_dollar_net=args.max_dollar_net if args.max_dollar_net > 0 else None,
        max_gross_leverage=args.max_leverage if args.max_leverage > 0 else None,
        target_vol=args.target_vol / 100.0 if args.target_vol > 0 else None,
        daily_loss_limit=args.daily_loss_limit / 100.0 if args.daily_loss_limit > 0 else None,
        max_drawdown_stop=args.max_dd_stop / 100.0 if args.max_dd_stop > 0 else None,
        swap_penalty=args.swap_penalty / 100.0,
    )
    params.update(overrides)
    return RiskParams(**params)


def _window(data: MarketData, args: argparse.Namespace, warmup: int) -> tuple[MarketData, BacktestParams]:
    """Вырезать период [start, end], оставив перед ним warmup баров для индикаторов."""
    index = data.close.index
    lo = 0 if args.start is None else int(index.searchsorted(pd.Timestamp(args.start)))
    hi = len(index) if args.end is None else int(index.searchsorted(pd.Timestamp(args.end), side="right"))
    lo = max(0, min(lo, len(index)))
    hi = max(lo + 1, min(hi, len(index)))
    w = min(warmup, lo)
    delay = args.delay if args.delay is not None else DEFAULT_DELAY[args.source]
    return data.iloc(lo - w, hi), BacktestParams(warmup=w, execution_delay=max(int(delay), 1))


def cli_warmup(strategy: StrategyParams) -> int:
    """Баров истории до начала торговли.

    Нужен полный горизонт пробоя/моментума, устойчивый ATR и разогрев
    скользящего состояния сигнала, иначе первые месяцы считаются по неполной
    истории. Лишние бары бесплатны: они только отрезаются слева.
    """
    return max(max(strategy.lookbacks), 60) + 2 * strategy.atr_period + 2


def _title(args: argparse.Namespace, data: MarketData) -> str:
    stop = "без стопа" if args.stop_atr <= 0 else f"стоп {args.stop_atr:g}×ATR"
    risk_unit = "1R = стоп" if args.risk_atr is None or args.risk_atr <= 0 else f"1R = {args.risk_atr:g}×ATR"
    data_note = "закрытия (OHLC синтезирован)" if data.close_only else "OHLC"
    return (
        f"Бэктест: {args.signal} ({args.lookbacks}), {stop}, {risk_unit}, риск {args.risk:g}%/сделку, "
        f"цель вол. {args.target_vol:g}%  [{data.name}, {len(data.symbols)} инстр., {data_note}]"
    )


# ---------------------------------------------------------------------------
# Команды
# ---------------------------------------------------------------------------
def cmd_size(args: argparse.Namespace) -> int:
    pair = args.pair.upper().replace("/", "").replace("-", "")
    if len(pair) != 6:
        print(f"Некорректная пара: {args.pair}", file=sys.stderr)
        return 2
    base, quote = pair[:3], pair[3:]
    pip = 0.01 if quote == "JPY" else 0.0001
    lot_units = 100_000.0
    if quote == "USD":
        pip_value = lot_units * pip
    elif base == "USD":
        if args.price is None or args.price <= 0:
            print("Для пар с базой USD нужна цена (--price).", file=sys.stderr)
            return 2
        pip_value = lot_units * pip / args.price
    else:
        if args.quote_usd is None or args.quote_usd <= 0:
            print(f"Для кросса {pair} укажите --quote-usd (USD за 1 {quote}).", file=sys.stderr)
            return 2
        pip_value = lot_units * pip * args.quote_usd

    risk_dollars = args.equity * args.risk / 100.0
    lots_raw = risk_dollars / (args.stop_pips * pip_value)
    lots = math.floor(lots_raw * 100.0) / 100.0
    print(f"Пара:               {pair}")
    print(f"Капитал:            {args.equity:,.2f}   риск {args.risk:g}% = {risk_dollars:,.2f} USD")
    print(f"Стоп:               {args.stop_pips:g} п.   стоимость пункта на лот {pip_value:,.2f} USD")
    print(f"Размер:             {lots:.2f} лота ({lots * lot_units:,.0f} единиц)")
    print(f"Фактический риск:   {lots * args.stop_pips * pip_value:,.2f} USD")
    print(f"Серия из 10 убытков подряд: −{10 * args.risk:g}% капитала (при мартингейле счёт обнуляется)")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    try:
        saved = download_sample_data(args.data)
    except OSError as exc:
        print(f"Не удалось скачать: {exc}", file=sys.stderr)
        return 1
    for path in saved:
        print(f"Сохранено: {path}")
    return 0


def cmd_data(args: argparse.Namespace) -> int:
    data = _load_data(args)
    report = data.quality_report()
    print(f"Источник: {data.name}   инструментов: {len(data.symbols)}   баров: {len(data)}")
    print(report.to_string(float_format=lambda x: f"{x:.4f}"))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    data = _load_data(args)
    strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(strategy))
    result = run_backtest(window, strategy, _risk(args), bt)
    summary = performance_summary(result, rf=args.rf / 100.0)
    if data.close_only:
        print(
            "ВНИМАНИЕ: данные только с ценами закрытия. ATR скорректирован на типичный\n"
            "внутридневной размах, но стопы исполняются по закрытию, а не внутри бара."
        )
    print(format_report(summary, _title(args, data)))
    if args.plot:
        path = plot_report(result, args.plot, _title(args, data))
        print(f"\nГрафик: {path}")
    if args.json:
        import json

        payload = {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in summary.items()}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Разложить результат: сколько в нём стратегии, а сколько — просто доллара."""
    data = _load_data(args)
    strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(strategy))
    result = run_backtest(window, strategy, _risk(args), bt)
    rf = args.rf / 100.0
    summary = performance_summary(result, rf=rf)

    # долларовый фактор: равновзвешенная корзина всех инструментов
    dollar = window.close.pct_change().mean(axis=1).reindex(result.returns.index).fillna(0.0)
    beta = dollar_beta(result.returns, dollar)
    ir = information_ratio(result.returns, dollar)
    r_pair = result.returns.dropna().align(dollar.dropna(), join="inner")
    corr = float(np.corrcoef(r_pair[0], r_pair[1])[0, 1]) if len(r_pair[0]) > 2 else float("nan")

    print(format_report(summary, _title(args, data) + f"  [Sharpe с rf {args.rf:g}%]"))
    print()
    print("Разложение результата")
    print("-" * 78)
    print(f"Безрисковая ставка:        {args.rf:g}% годовых")
    print(f"Sharpe с rf:               {summary['sharpe']:+.2f}   (без rf: {summary['sharpe_net']:+.2f})")
    print(f"Бета к корзине валют:      {beta:+.2f}")
    print(f"Доля дисперсии от корзины: {corr ** 2:.0%}")
    print(f"Информационный коэффициент: {ir:+.2f}   (доходность сверх корзины на единицу отклонения)")
    if not np.isfinite(ir) or abs(ir) < 0.15:
        print("Вывод: результат почти неотличим от простого удержания корзины валют.")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    data = _load_data(args)
    base_strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(base_strategy))
    risk = _risk(args)

    lookbacks = [
        tuple(int(x) for x in part.split(",") if x.strip())
        for part in args.grid_lookbacks.split(";")
        if part.strip()
    ]
    stop_atrs: list[float | None] = []
    for token in args.grid_stops.split(","):
        token = token.strip().lower()
        if not token:
            continue
        stop_atrs.append(None if token in ("none", "нет", "0") else float(token))
    signals = tuple(s.strip() for s in args.grid_signals.split(",") if s.strip())
    grid = default_grid(lookbacks=lookbacks, stop_atrs=tuple(stop_atrs), signals=signals, risk_atr=args.risk_atr)

    started = time.time()
    grid_df = run_grid(window, grid, risk, bt, n_jobs=args.jobs)
    print(f"Перебор параметров на всей выборке ({len(grid)} вариантов, {time.time() - started:.1f} с)")
    print("-" * 78)
    print(grid_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    sharpes = grid_df["sharpe"].dropna()
    print(
        f"\nSharpe по вариантам: медиана {sharpes.median():.2f}, минимум {sharpes.min():.2f}, "
        f"доля прибыльных {float((grid_df['final_equity'] > risk.initial_equity).mean()):.0%}"
    )

    started = time.time()
    wf = walk_forward(
        window,
        grid,
        risk,
        bt,
        is_days=args.is_days,
        oos_days=args.oos_days,
        step=args.oos_days,
        n_jobs=args.jobs,
    )
    print(f"\nWalk-forward: in-sample {args.is_days} дн., out-of-sample {args.oos_days} дн. ({time.time() - started:.1f} с)")
    print("-" * 78)
    sel = wf.selections[
        ["fold", "oos_start", "oos_end", "signal", "lookbacks", "stop_atr", "is_sharpe", "oos_sharpe", "oos_return"]
    ]
    print(sel.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    ws = wf.summary()
    print(
        f"\nТолько out-of-sample: CAGR {ws['cagr']:.2%}   вол. {ws['vol']:.2%}   Sharpe {ws['sharpe']:.2f}   "
        f"t-стат {ws['t_stat']:.2f}   макс. просадка {ws['max_drawdown']:.1%}   лет {ws['years']:.1f}"
    )

    # поправка на перебор: Sharpe против числа испробованных вариантов
    sr_variance = float(sharpes.var(ddof=1)) / 252.0 if len(sharpes) > 1 else None
    dsr = deflated_sharpe_ratio(wf.oos_returns, n_trials=len(grid), sr_variance=sr_variance)
    print(f"Deflated Sharpe Ratio (out-of-sample, {len(grid)} испытаний): {dsr:.2f}")

    result = run_backtest(window, base_strategy, risk, bt)
    mc = monte_carlo(result.returns, n_sims=args.mc_sims, seed=args.seed)
    consistency = bootstrap_consistency(result.returns, mc["block_days"], n_sims=min(args.mc_sims, 1000), seed=args.seed)
    mc["consistency_error"] = consistency["methods"][mc["method"]]["relative_error"]
    print()
    print(format_monte_carlo(mc))
    if args.plot:
        path = plot_report(result, args.plot, _title(args, data))
        print(f"\nГрафик: {path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    data = _load_data(args)
    strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(strategy))

    fixed = run_backtest(window, strategy, _risk(args), bt)

    # мартингейл: тот же сигнал, но риск удваивается после каждого убытка;
    # портфельные ограничители (heat, целевая волатильность) отключены.
    guarded = bool(args.martingale_guards)
    martingale_risk = _risk(
        args,
        risk_per_trade=args.martingale_base / 100.0,
        max_portfolio_heat=None if not guarded else _risk(args).max_portfolio_heat,
        target_vol=None if not guarded else _risk(args).target_vol,
        max_gross_leverage=args.martingale_leverage,
        daily_loss_limit=None,
        max_drawdown_stop=None,
    )
    schedule = MartingaleRisk(
        base_fraction=args.martingale_base / 100.0,
        multiplier=2.0,
        max_fraction=args.martingale_cap / 100.0,
    )
    martingale = run_backtest(window, strategy, martingale_risk, bt, schedule=schedule)

    # rf обязателен: иначе compare показывает «сырой» Sharpe, а backtest рядом —
    # честный с безрисковой ставкой, и две команды расходятся в оценке.
    fixed_summary = performance_summary(fixed, rf=args.rf / 100.0)
    martingale_summary = performance_summary(martingale, rf=args.rf / 100.0)
    print(format_report(fixed_summary, "Фиксированный риск + контроль портфеля"))
    print()
    guards = " с портфельными лимитами" if guarded else " без портфельных лимитов"
    print(
        format_report(
            martingale_summary,
            f"Мартингейл: база {args.martingale_base:g}%, удвоение, потолок {args.martingale_cap:g}%{guards}",
        )
    )
    print()
    print("Итог сравнения")
    print("-" * 78)
    print(
        f"Капитал:      фиксированный риск {fixed_summary['final_equity']:,.0f}   "
        f"мартингейл {martingale_summary['final_equity']:,.0f}"
    )
    print(
        f"Просадка:     фиксированный риск {fixed_summary['max_drawdown']:.1%}   "
        f"мартингейл {martingale_summary['max_drawdown']:.1%}"
    )
    print(
        f"Худший день:  фиксированный риск {fixed_summary['tail_worst_day']:.1%}   "
        f"мартингейл {martingale_summary['tail_worst_day']:.1%}"
    )
    if martingale_summary["ruin_date"] is not None:
        print(f"Мартингейл обнулил счёт: {martingale_summary['ruin_date']}, через {martingale_summary['years']:.1f} года")
    elif martingale_summary["max_drawdown"] <= -0.9:
        print("Мартингейл не обнулился, но терял более 90% капитала от пика")
    else:
        print("На этом отрезке мартингейл выжил — это вопрос траектории, а не отсутствия риска")
    if args.plot:
        path = plot_comparison(
            {"Фиксированный риск": fixed, "Мартингейл": martingale},
            args.plot,
            "Один и тот же сигнал: фиксированный риск против мартингейла",
        )
        print(f"\nГрафик: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glazami", description="Диверсифицированный тренд-фолловинг с контролем риска")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("size", help="калькулятор размера позиции по риску")
    p.add_argument("--equity", type=float, required=True, help="капитал счёта")
    p.add_argument("--risk", type=float, default=0.5, help="риск на сделку, процент")
    p.add_argument("--stop-pips", type=float, required=True, help="расстояние до стопа, пунктов")
    p.add_argument("--pair", default="EURUSD")
    p.add_argument("--price", type=float, default=None, help="текущая цена (для пар с базой USD)")
    p.add_argument("--quote-usd", type=float, default=None, help="USD за единицу валюты котировки (для кроссов)")
    p.set_defaults(func=cmd_size)

    p = sub.add_parser("download", help="скачать публичные данные (курсы ФРС H.10)")
    p.add_argument("--data", default="data")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("data", help="показать качество данных")
    _add_common(p)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("backtest", help="прогон стратегии на истории")
    _add_common(p)
    p.add_argument("--plot", default=None, help="путь для PNG-графика")
    p.add_argument("--json", default=None, help="путь для JSON-сводки")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("validate", help="перебор параметров, walk-forward, Монте-Карло")
    _add_common(p)
    p.add_argument("--grid-lookbacks", default="20,60,120,250;60,120,250;50,100,200", help="варианты горизонтов через ';'")
    p.add_argument("--grid-stops", default="6,8,10,none", help="варианты стопа в ATR через запятую (none — без стопа)")
    p.add_argument("--grid-signals", default="tsmom,breakout")
    p.add_argument("--is-days", type=int, default=1260)
    p.add_argument("--oos-days", type=int, default=252)
    p.add_argument("--mc-sims", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--plot", default=None)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("analyze", help="разложение результата: стратегия или долларовый фактор")
    _add_common(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("compare", help="фиксированный риск против мартингейла")
    _add_common(p)
    p.add_argument("--martingale-base", type=float, default=0.5, help="базовый риск мартингейла, процент")
    p.add_argument("--martingale-cap", type=float, default=4.0, help="потолок риска после серии убытков, процент")
    p.add_argument("--martingale-leverage", type=float, default=100.0, help="допустимый рычаг (маржа)")
    p.add_argument(
        "--martingale-guards",
        action="store_true",
        help="оставить мартингейлу портфельные лимиты (heat, целевая волатильность)",
    )
    p.add_argument("--plot", default=None)
    p.set_defaults(func=cmd_compare)

    return parser


def _cli_main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))






# =============================================================================
# тесты (tests/) — запускаются командой selftest
# =============================================================================


# -----------------------------------------------------------------------------
# tests/test_indicators.py
# -----------------------------------------------------------------------------

def frame(values, name="x"):
    return pd.DataFrame({name: np.asarray(values, dtype=float)})


def test_prior_high_excludes_current_bar():
    high = frame([1, 5, 3, 2, 9, 4])
    out = prior_high(high, 3)
    assert np.isnan(out.iloc[0, 0]) and np.isnan(out.iloc[2, 0])
    assert out.iloc[3, 0] == 5  # max(1, 5, 3), текущий бар (2) не входит
    assert out.iloc[4, 0] == 5  # max(5, 3, 2), текущий бар (9) не входит
    assert out.iloc[5, 0] == 9


def test_prior_low_excludes_current_bar():
    low = frame([4, 1, 3, 8, 0, 5])
    out = prior_low(low, 3)
    assert out.iloc[3, 0] == 1
    assert out.iloc[4, 0] == 1  # текущий 0 не входит
    assert out.iloc[5, 0] == 0


def test_true_range_uses_previous_close():
    high = frame([10, 12, 11])
    low = frame([9, 9, 9.5])
    close = frame([9.5, 11, 10])
    tr = true_range(high, low, close)
    assert tr.iloc[0, 0] == 1.0  # первый бар: high - low
    assert tr.iloc[1, 0] == 3.0  # max(3, |12-9.5|, |9-9.5|)
    assert tr.iloc[2, 0] == 1.5  # max(1.5, |11-11|, |9.5-11|)


def test_atr_matches_manual_wilder_smoothing():
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.normal(0, 1, 60))
    high = close + rng.uniform(0.1, 1.0, 60)
    low = close - rng.uniform(0.1, 1.0, 60)
    tr = true_range(frame(high), frame(low), frame(close)).iloc[:, 0].to_numpy()
    period = 5
    manual = np.full(len(tr), np.nan)
    value = tr[:period].mean()
    manual[period - 1] = value
    for i in range(period, len(tr)):
        value = (value * (period - 1) + tr[i]) / period
        manual[i] = value
    out = atr(frame(high), frame(low), frame(close), period).iloc[:, 0].to_numpy()
    assert np.all(np.isnan(out[: period - 1]))
    np.testing.assert_allclose(out[period - 1 :], manual[period - 1 :], rtol=1e-9)


def test_atr_rejects_bad_period():
    with pytest.raises(ValueError):
        atr(frame([1, 2]), frame([1, 2]), frame([1, 2]), 0)


# -----------------------------------------------------------------------------
# tests/test_sizing.py
# -----------------------------------------------------------------------------

def test_position_size_risks_exact_fraction():
    # капитал 10 000, риск 0,5% = 50 USD, стоп 25 пунктов по EURUSD (0,0025) -> 20 000 единиц
    units = position_size(10_000, 0.005, 0.0025, point_value=1.0, lot_step=1_000)
    assert units == 20_000
    assert units * 0.0025 == pytest.approx(50.0)


def test_position_size_rounds_down_to_lot_step():
    units = position_size(10_000, 0.005, 0.0031, lot_step=1_000)
    assert units == 16_000  # 16 129 -> 16 000


def test_position_size_edge_cases():
    assert position_size(0, 0.01, 0.01) == 0.0
    assert position_size(10_000, 0.0, 0.01) == 0.0
    assert position_size(10_000, 0.01, 0.0) == 0.0
    assert position_size(10_000, 0.01, -1.0) == 0.0
    assert position_size(-5, 0.01, 0.01) == 0.0


def test_round_down():
    assert round_down(15.7, 1.0) == 15.0
    assert round_down(0.29, 0.1) == pytest.approx(0.2)
    assert round_down(7.3, 0.0) == 7.3


def test_ex_ante_vol_single_asset():
    cov = np.array([[0.0001]])
    weights = np.array([2.0])
    # 2x плечо, дневная дисперсия 1e-4 -> годовая вол. = 2 * 0.01 * sqrt(252)
    assert ex_ante_vol(weights, cov, 252.0) == pytest.approx(2 * 0.01 * np.sqrt(252))


def test_shrunk_covariance_is_symmetric_and_positive():
    rng = np.random.default_rng(0)
    window = rng.normal(0, 0.005, size=(120, 4))
    cov = shrunk_covariance(window, 0.5)
    assert cov.shape == (4, 4)
    np.testing.assert_allclose(cov, cov.T, atol=1e-18)
    assert (np.diag(cov) > 0).all()
    eigenvalues = np.linalg.eigvalsh(cov)
    assert eigenvalues.min() > 0


def test_shrunk_covariance_handles_missing_instruments():
    rng = np.random.default_rng(1)
    window = rng.normal(0, 0.005, size=(90, 5))
    window[:, 2] = np.nan  # инструмент не торговался в окне
    cov = shrunk_covariance(window, 0.5)
    assert np.isfinite(cov).all()
    assert (np.diag(cov) > 0).all()


def test_shrunk_covariance_fallback_for_short_window():
    cov = shrunk_covariance(np.full((3, 4), np.nan), 0.5)
    assert cov.shape == (4, 4)
    assert (np.diag(cov) > 0).all()


# -----------------------------------------------------------------------------
# tests/test_data.py
# -----------------------------------------------------------------------------

def test_normalize_fx_symbol():
    assert normalize_fx_symbol("EURUSD") == ("EURUSD", False)
    assert normalize_fx_symbol("usdjpy") == ("JPYUSD", True)
    assert normalize_fx_symbol("USD/CHF") == ("CHFUSD", True)
    assert normalize_fx_symbol("XAUUSD") == ("XAUUSD", False)
    assert normalize_fx_symbol("US500") == ("US500", False)


def test_load_ohlc_csv_mt4_format(tmp_path):
    path = tmp_path / "EURUSD.csv"
    path.write_text(
        "Gmt time,Open,High,Low,Close,Volume\n"
        "10.09.2014 00:00:00.000,1.29409,1.29629,1.28838,1.29167,199871\n"
        "11.09.2014 00:00:00.000,1.29166,1.29517,1.28970,1.29224,200440\n",
        encoding="utf-8",
    )
    symbol, frame = load_ohlc_csv(path)
    assert symbol == "EURUSD"
    assert list(frame.columns) == ["open", "high", "low", "close"]
    assert frame.index[0] == pd.Timestamp("2014-09-10")
    assert frame.index[1] == pd.Timestamp("2014-09-11")
    assert frame["close"].iloc[0] == pytest.approx(1.29167)


def test_load_ohlc_csv_inverts_usd_base_pair(tmp_path):
    path = tmp_path / "USDJPY.csv"
    path.write_text(
        "Date,Open,High,Low,Close\n"
        "2020-01-02,108.0,109.0,107.0,108.5\n"
        "2020-01-03,108.5,110.0,108.0,109.5\n",
        encoding="utf-8",
    )
    symbol, frame = load_ohlc_csv(path)
    assert symbol == "JPYUSD"
    # при инверсии бывший максимум становится минимумом
    assert frame["low"].iloc[0] == pytest.approx(1 / 109.0)
    assert frame["high"].iloc[0] == pytest.approx(1 / 107.0)
    assert frame["close"].iloc[1] == pytest.approx(1 / 109.5)


def test_load_ohlc_csv_epoch_seconds(tmp_path):
    path = tmp_path / "eurusd.csv"
    path.write_text("timestamp,open,high,low,close\n1262304000,1.44,1.45,1.43,1.442\n", encoding="utf-8")
    symbol, frame = load_ohlc_csv(path)
    assert symbol == "EURUSD"
    assert frame.index[0] == pd.Timestamp("2010-01-01")


def test_load_ohlc_csv_missing_column(tmp_path):
    path = tmp_path / "EURUSD.csv"
    path.write_text("Date,Open,High,Close\n2020-01-02,1.1,1.2,1.15\n", encoding="utf-8")
    with pytest.raises(ValueError, match="low"):
        load_ohlc_csv(path)


def test_from_close_fills_only_inside_active_range():
    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    close = pd.DataFrame({"A": [np.nan, 1.0, np.nan, 3.0, np.nan, np.nan], "B": [1.0] * 6}, index=idx)
    data = MarketData.from_close(close, {"A": Instrument("A"), "B": Instrument("B")})
    a = data.close["A"]
    assert np.isnan(a.iloc[0])  # до начала торгов
    assert a.iloc[2] == 1.0  # пропуск внутри периода заполнен
    assert a.iloc[3] == 3.0
    assert np.isnan(a.iloc[4]) and np.isnan(a.iloc[5])  # после окончания
    pd.testing.assert_frame_equal(data.open, data.close)
    pd.testing.assert_frame_equal(data.high, data.close)


def test_load_fed_rates_inverts_and_keeps_conventions(tmp_path):
    path = tmp_path / "fed.csv"
    path.write_text(
        "Date,Country,Exchange rate\n"
        "2020-01-02,Euro,1.12\n"
        "2020-01-02,Japan,108.0\n"
        "2020-01-03,Euro,1.13\n"
        "2020-01-03,Japan,109.0\n",
        encoding="utf-8",
    )
    data = load_fed_rates(path, symbols=["EURUSD", "JPYUSD"])
    assert data.symbols == ["EURUSD", "JPYUSD"]
    assert data.close["EURUSD"].iloc[0] == pytest.approx(1.12)
    assert data.close["JPYUSD"].iloc[1] == pytest.approx(1 / 109.0)
    assert data.instruments["JPYUSD"].point_value == 1.0


def test_load_fed_rates_unknown_symbol(tmp_path):
    path = tmp_path / "fed.csv"
    path.write_text("Date,Country,Exchange rate\n2020-01-02,Euro,1.12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not found"):
        load_fed_rates(path, symbols=["XXXUSD"])


def test_synthetic_market_data_is_well_formed():
    data = synthetic_market_data(n_days=300, n_instruments=3, seed=1)
    assert len(data) == 300
    assert len(data.symbols) == 3
    assert not data.close.isna().any().any()
    assert (data.high >= data.close).all().all()
    assert (data.low <= data.close).all().all()
    assert (data.low <= data.open).all().all()
    assert (data.high >= data.open).all().all()
    window = data.iloc(50, 120)
    assert len(window) == 70
    assert window.close.index[0] == data.close.index[50]


def test_quality_report_columns():
    data = synthetic_market_data(n_days=200, n_instruments=2, seed=3)
    report = data.quality_report()
    assert list(report.index) == data.symbols
    assert {"start", "end", "bars", "missing_pct", "max_abs_return"} <= set(report.columns)
    assert (report["missing_pct"] == 0).all()


def test_from_close_widens_range_to_avoid_undersized_atr():
    """Без поправки на внутридневной размах ATR по закрытиям занижен примерно вдвое.

    Это была реальная ошибка: позиция выходила вдвое крупнее, чем позволял
    стоп. Проверяем, что from_close расширяет high/low пропорционально
    |Δclose| и помечает данные как close_only.
    """
    idx = pd.bdate_range("2021-01-04", periods=60)
    close = pd.DataFrame({"A": 100 * np.exp(0.002 * np.arange(60))}, index=idx)
    wide = Instrument("A", point_value=1.0, lot_step=1.0, intraday_range_ratio=2.0)
    narrow = Instrument("A", point_value=1.0, lot_step=1.0, intraday_range_ratio=0.0)

    data_wide = MarketData.from_close(close, {"A": wide})
    data_narrow = MarketData.from_close(close, {"A": narrow})

    assert data_wide.close_only is True
    # диапазон дня = |Δclose| * ratio, то есть ровно удвоенное дневное изменение
    step = close["A"].diff().abs().iloc[1:]
    assert np.allclose((data_wide.high["A"] - data_wide.low["A"]).iloc[1:], 2.0 * step)
    # без коэффициента остаётся вырожденный бар high = low = close
    assert np.allclose(data_narrow.high["A"], data_narrow.close["A"])
    # значит ATR по таким данным вдвое меньше — это и была ошибка
    atr_wide = float(atr(data_wide.high, data_wide.low, data_wide.close, 20)["A"].iloc[-1])
    atr_narrow = float(atr(data_narrow.high, data_narrow.low, data_narrow.close, 20)["A"].iloc[-1])
    assert atr_wide == pytest.approx(2.0 * atr_narrow, rel=0.05)


def test_stale_runs_flags_long_flat_series():
    """Залипшая котировка (административный курс) должна быть видна до бэктеста."""
    idx = pd.bdate_range("2020-01-01", periods=40)
    moving = 100 + np.arange(40, dtype=float)
    stuck = np.concatenate([np.full(15, 50.0), 50 + np.arange(25, dtype=float)])
    close = pd.DataFrame({"MOVING": moving, "STUCK": stuck}, index=idx)
    report = stale_runs(close, min_days=10)

    assert report.loc["MOVING", "stale"] is np.False_ or not bool(report.loc["MOVING", "stale"])
    assert bool(report.loc["STUCK", "stale"]) is True
    assert int(report.loc["STUCK", "longest_flat_days"]) >= 14


def test_sample_universe_has_no_commodities():
    """Спотовые ряды сырья убраны: они не торгуемые фьючерсы и давали выбросы."""
    import glazami.data as data_module

    assert not hasattr(data_module, "COMMODITY_INSTRUMENTS")
    assert not hasattr(data_module, "MULTI_SYMBOLS")


# -----------------------------------------------------------------------------
# tests/test_strategy.py
# -----------------------------------------------------------------------------

def _from_close(values):
    idx = pd.bdate_range("2020-01-01", periods=len(values))
    close = pd.DataFrame({"A": np.asarray(values, dtype=float)}, index=idx)
    return MarketData.from_close(close, {"A": Instrument("A")})


def test_tsmom_is_long_in_uptrend():
    data = _from_close(100 * np.exp(0.001 * np.arange(200)))
    sig = compute_signals(data, StrategyParams(signal="tsmom", lookbacks=(20,)))
    assert (sig.target["A"].iloc[25:] == 1.0).all()
    assert (sig.conviction["A"].iloc[25:] == 1.0).all()
    assert (sig.target["A"].iloc[:20] == 0.0).all()  # до первого сигнала — нейтрально


def test_tsmom_ensemble_conviction_is_partial():
    # падение 170 баров, затем рост 20 баров: 20-дневная доходность > 0, 60- и 120-дневная < 0
    down = 100 - (20 / 170) * np.arange(170)
    up = down[-1] + 0.1 * np.arange(1, 21)
    data = _from_close(np.concatenate([down, up]))
    sig = compute_signals(data, StrategyParams(signal="tsmom", lookbacks=(20, 60, 120)))
    assert sig.target["A"].iloc[-1] == -1.0  # гистерезис сохраняет прежнее направление
    assert sig.conviction["A"].iloc[-1] == 1 / 3


def test_breakout_state_persists_until_opposite_breakout():
    values = np.concatenate([np.full(30, 100.0), [105.0, 105.0, 104.0, 95.0, 94.0]])
    data = _from_close(values)
    sig = compute_signals(data, StrategyParams(signal="breakout", lookbacks=(20,)))
    targets = sig.target["A"].to_numpy()
    assert (targets[:30] == 0.0).all()  # до пробоя — нейтрально
    assert (targets[30:33] == 1.0).all()  # пробой вверх сохраняется, пока не пробит минимум
    assert (targets[33:] == -1.0).all()  # пробой вниз
    assert (sig.conviction["A"].iloc[30:] == 1.0).all()


def test_signals_are_causal():
    data = synthetic_market_data(n_days=400, n_instruments=3, seed=2)
    params = StrategyParams()
    base = compute_signals(data, params)

    shocked = data.iloc(0, 400)
    for frame in (shocked.open, shocked.high, shocked.low, shocked.close):
        frame.iloc[300:] = frame.iloc[300:] * 3.0
    changed = compute_signals(shocked, params)

    pd.testing.assert_frame_equal(base.target.iloc[:300], changed.target.iloc[:300])
    pd.testing.assert_frame_equal(base.atr.iloc[:300], changed.atr.iloc[:300])


def test_missing_data_neutralises_target():
    idx = pd.bdate_range("2020-01-01", periods=120)
    values = 100 * np.exp(0.001 * np.arange(120))
    values[100:] = np.nan
    close = pd.DataFrame({"A": values}, index=idx)
    data = MarketData.from_close(close, {"A": Instrument("A")})
    sig = compute_signals(data, StrategyParams(signal="tsmom", lookbacks=(20,)))
    assert (sig.target["A"].iloc[100:] == 0.0).all()
    assert (sig.conviction["A"].iloc[100:] == 0.0).all()


def test_unknown_signal_type_raises():
    data = _from_close(np.linspace(100, 110, 100))
    try:
        compute_signals(data, StrategyParams(signal="magic"))  # type: ignore[arg-type]
    except ValueError as exc:
        assert "unknown signal" in str(exc)
    else:
        raise AssertionError("expected ValueError")


# -----------------------------------------------------------------------------
# tests/test_backtest.py
# -----------------------------------------------------------------------------

def scenario(n_instruments: int = 1, spread_bps: float = 0.0, slippage_bps: float = 0.0) -> MarketData:
    """Детерминированный сценарий: синусоида, пробой на баре 60, стоп на баре 62.

    Данные заканчиваются на баре 62, поэтому повторного входа после стопа нет.
    """
    n = 63
    idx = pd.bdate_range("2021-01-04", periods=n)
    i = np.arange(n)
    close = 100 + np.sin(i / 3.0)
    open_ = close.copy()
    high = close + 0.5
    low = close - 0.5
    close[60], open_[60], high[60], low[60] = 103.0, 102.0, 103.5, 101.5
    open_[61], high[61], low[61], close[61] = 103.0, 104.0, 102.5, 103.5
    open_[62], high[62], low[62], close[62] = 103.5, 103.6, 99.0, 100.0
    frames = {}
    instruments = {}
    for k in range(n_instruments):
        symbol = f"SYN{k}"
        frames[symbol] = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)
        instruments[symbol] = Instrument(
            symbol=symbol, point_value=1.0, contract_size=1.0, lot_step=1.0,
            spread_bps=spread_bps, slippage_bps=slippage_bps,
        )
    return MarketData.from_frames(frames, instruments, name="scenario")


BREAKOUT = StrategyParams(signal="breakout", lookbacks=(20,), risk_atr=2.0, stop_atr=2.0)
BT = BacktestParams(warmup=40)  # торговля начинается с бара 40, сигнал на 60-м успевает сработать


def test_single_trade_hits_stop_within_one_r():
    data = scenario()
    result = run_backtest(data, BREAKOUT, RiskParams(), BT)
    trades = result.trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["side"] == 1
    assert trade["reason"] == "stop"
    assert trade["entry_date"] == data.close.index[61]  # открытие бара после пробоя
    assert trade["exit_date"] == data.close.index[62]  # стоп внутри следующего бара
    assert -1.0001 <= trade["r_multiple"] < 0.0
    assert result.equity.iloc[-1] == pytest.approx(100_000 + trade["net_pnl"], rel=1e-12)


def test_risk_per_trade_is_respected():
    result = run_backtest(scenario(), BREAKOUT, RiskParams(), BT, schedule=FixedRisk(0.01))
    trade = result.trades.iloc[0]
    assert trade["risk_dollars"] == pytest.approx(1_000.0, rel=1e-3)  # размер округлён вниз до целых единиц
    # стоп сработал внутри бара без гэпа и издержек — убыток не превышает риск
    assert trade["net_pnl"] >= -trade["risk_dollars"] - 1e-6


def test_costs_reduce_pnl():
    free = run_backtest(scenario(), BREAKOUT, RiskParams(), BT)
    costly = run_backtest(scenario(spread_bps=10.0, slippage_bps=5.0), BREAKOUT, RiskParams(), BT)
    assert free.trades["costs"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert costly.trades["costs"].iloc[0] > 0
    assert costly.trades["net_pnl"].iloc[0] < free.trades["net_pnl"].iloc[0]
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]


def test_heat_cap_limits_simultaneous_entries():
    params = dict(risk_per_trade=0.005, target_vol=None)
    capped = run_backtest(
        scenario(n_instruments=5),
        BREAKOUT,
        RiskParams(max_portfolio_heat=0.01, **params),
        BT,
    )
    uncapped = run_backtest(
        scenario(n_instruments=5),
        BREAKOUT,
        RiskParams(max_portfolio_heat=None, **params),
        BT,
    )
    # без ограничения открываются все пять; с ограничением 1% — меньше
    assert uncapped.n_positions.max() == 5
    assert 0 < capped.n_positions.max() < 5
    # на входе риск ни одной сделки не превышает лимит суммарного риска
    assert (capped.trades["risk_dollars"] <= 0.01 * capped.trades["entry_equity"] + 1e-6).all()


def test_heat_measures_risk_to_stop_and_caps_position_size():
    """heat — риск до стопа, а не входной 1R, поэтому лимит heat режет размер.

    Стоп 8 ATR при риск-единице 2 ATR: до стопа вчетверо дальше, чем 1R,
    значит одна позиция с риском 1% на входе занимает ~4% heat.
    """
    wide = replace(BREAKOUT, stop_atr=8.0)
    uncapped = run_backtest(
        scenario(n_instruments=3),
        wide,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=None, target_vol=None),
        BT,
    )
    capped = run_backtest(
        scenario(n_instruments=3),
        wide,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=0.04, target_vol=None),
        BT,
    )
    assert uncapped.n_positions.max() == 3
    assert uncapped.heat.max() > 0.09  # три позиции по ~4% — больше любого входного 1R
    assert capped.n_positions.max() == 1
    assert capped.heat.max() <= 0.04 + 1e-9  # лимит соблюдается в каждый момент


def test_max_positions_limit():
    result = run_backtest(
        scenario(n_instruments=5),
        BREAKOUT,
        RiskParams(max_positions=1, max_portfolio_heat=None, target_vol=None),
        BT,
    )
    assert len(result.trades) == 1
    assert result.n_positions.max() == 1


def test_leverage_cap_limits_notional():
    capped = run_backtest(
        scenario(),
        BREAKOUT,
        RiskParams(risk_per_trade=0.02, max_gross_leverage=0.5, target_vol=None),
        BT,
    )
    trade = capped.trades.iloc[0]
    notional = trade["units"] * trade["entry_price"]
    assert notional <= 0.5 * 100_000 * (1 + 1e-9)
    assert trade["risk_dollars"] < 0.02 * 100_000  # риск урезан лимитом плеча


def test_vol_target_reduces_exposure():
    data = synthetic_market_data(n_days=700, n_instruments=5, seed=5)
    uncapped = run_backtest(data, StrategyParams(), RiskParams(target_vol=None))
    capped = run_backtest(data, StrategyParams(), RiskParams(target_vol=0.02))
    assert capped.gross_leverage.max() < uncapped.gross_leverage.max()
    assert capped.gross_leverage.max() < 1.0


def test_flat_market_produces_no_trades():
    idx = pd.bdate_range("2020-01-01", periods=400)
    close = pd.DataFrame({"A": np.full(400, 100.0), "B": np.full(400, 50.0)}, index=idx)
    data = MarketData.from_close(close, {"A": Instrument("A"), "B": Instrument("B")})
    result = run_backtest(data)
    assert result.trades.empty
    assert result.equity.iloc[-1] == pytest.approx(100_000.0)
    assert (result.n_positions == 0).all()


def test_no_lookahead_truncation_invariance():
    data = synthetic_market_data(n_days=900, n_instruments=4, seed=9)
    full = run_backtest(data)
    cut = 600
    part = run_backtest(data.iloc(0, cut))

    pd.testing.assert_series_equal(full.equity.iloc[: len(part.equity)], part.equity, check_names=False)
    pd.testing.assert_frame_equal(
        full.positions.iloc[: len(part.positions)], part.positions, check_names=False
    )
    closed = full.trades[full.trades["exit_date"] < data.close.index[cut]]
    pd.testing.assert_frame_equal(closed.reset_index(drop=True), part.trades.reset_index(drop=True))


def test_cash_accounting_identity():
    data = synthetic_market_data(n_days=900, n_instruments=4, seed=4)
    result = run_backtest(data)
    assert result.cash.iloc[-1] == pytest.approx(100_000 + result.trades["net_pnl"].sum(), rel=1e-9)
    identity = result.trades["gross_pnl"] - result.trades["costs"] - result.trades["net_pnl"]
    assert identity.abs().max() < 1e-6
    assert (result.trades["costs"] >= 0).all()
    assert (result.trades["r_multiple"].dropna() != 0).all()


def test_drawdown_stop_flattens_and_halts_trading():
    data = synthetic_market_data(n_days=1200, n_instruments=4, seed=6)
    result = run_backtest(
        data,
        StrategyParams(signal="tsmom", stop_atr=4.0),
        RiskParams(max_drawdown_stop=0.02, daily_loss_limit=None, target_vol=None),
    )
    events = result.events[result.events["type"] == "max_drawdown_stop"]
    assert len(events) == 1
    assert result.stopped_date == events["date"].iloc[0]
    after = result.n_positions.loc[result.stopped_date :]
    assert after.iloc[1:].eq(0).all()  # после остановки позиций нет
    assert result.equity.iloc[-1] > 0


def test_daily_loss_limit_pauses_entries():
    data = synthetic_market_data(n_days=1200, n_instruments=4, seed=6)
    result = run_backtest(
        data,
        StrategyParams(),
        RiskParams(daily_loss_limit=0.001, pause_days=5, target_vol=None),
    )
    events = result.events[result.events["type"] == "daily_loss_limit"]
    assert not events.empty
    for date in events["date"]:
        window = result.n_positions.loc[date : date + pd.Timedelta(days=15)]
        assert window.iloc[1:6].eq(0).all()  # следующие 5 баров — без позиций


def test_martingale_schedule_doubles_after_losses():
    schedule = MartingaleRisk(base_fraction=0.01, multiplier=2.0, max_fraction=0.08)
    assert schedule.next_fraction() == 0.01
    schedule.record(-100.0, -1.0)
    assert schedule.next_fraction() == 0.02
    schedule.record(-200.0, -1.0)
    assert schedule.next_fraction() == 0.04
    schedule.record(-400.0, -1.0)
    assert schedule.next_fraction() == 0.08
    schedule.record(-800.0, -1.0)
    assert schedule.next_fraction() == 0.08  # потолок
    schedule.record(500.0, 0.6)
    assert schedule.next_fraction() == 0.01


def test_martingale_takes_more_risk_than_fixed():
    data = synthetic_market_data(n_days=1500, n_instruments=5, seed=11)
    fixed = run_backtest(data, StrategyParams(), RiskParams())
    aggressive = RiskParams(
        risk_per_trade=0.01,
        max_portfolio_heat=None,
        target_vol=None,
        max_gross_leverage=50.0,
        daily_loss_limit=None,
        max_drawdown_stop=None,
    )
    martingale = run_backtest(data, StrategyParams(), aggressive, schedule=MartingaleRisk(0.01, 2.0, 0.5))
    assert martingale.gross_leverage.max() > fixed.gross_leverage.max()
    fixed_dd = max_drawdown_info(fixed.equity)["depth"]
    martingale_dd = max_drawdown_info(martingale.equity)["depth"]
    assert martingale_dd <= fixed_dd  # просадка глубже (значения отрицательные)


def test_too_few_bars_raises():
    data = synthetic_market_data(n_days=2, n_instruments=1, seed=1)
    with pytest.raises(ValueError, match="not enough bars"):
        run_backtest(data)


def test_risk_unit_defaults_to_stop_distance():
    """1R должен совпадать со стопом: тогда при стопе теряется ровно риск на сделку."""
    narrow = replace(BREAKOUT, stop_atr=2.0, risk_atr=None)
    assert narrow.risk_unit_atr() == 2.0
    # явное значение остаётся для сравнений и старых отчётов
    assert replace(BREAKOUT, risk_atr=3.0, stop_atr=8.0).risk_unit_atr() == 3.0
    # без стопа риск-единица — отдельное число ATR, иначе размер не определить
    assert replace(BREAKOUT, stop_atr=None, risk_atr=None).risk_unit_atr() == 3.0


def test_full_stop_loses_about_one_risk_unit():
    """1R = стоп: капитал на входе под риском ровно risk_per_trade, а стоп даёт −1R."""
    result = run_backtest(scenario(), BREAKOUT, RiskParams(target_vol=None), BT)
    trade = result.trades.iloc[0]
    # размер округляется вниз до шага лота, поэтому чуть меньше 1%
    assert trade["risk_dollars"] == pytest.approx(0.01 * trade["entry_equity"], rel=2e-3)
    assert trade["r_multiple"] >= -1.0 - 1e-9

    # при стопе 8 ATR и той же риск-доле размер позиции вчетверо меньше,
    # но потеря при стопе по-прежнему около 1% капитала, а не 2.7%
    wide = replace(BREAKOUT, stop_atr=8.0, risk_atr=None)
    wide_result = run_backtest(scenario(), wide, RiskParams(target_vol=None), BT)
    assert len(wide_result.trades) == 0  # стоп не тронут: сценарий кончается раньше
    # деньги под риском до стопа остаются ~1% капитала, хотя стоп вчетверо шире
    open_risk = wide_result.heat.iloc[-1] * wide_result.equity.iloc[-1]
    assert open_risk < 0.011 * wide_result.equity.iloc[-1]


def test_swap_is_charged_per_year_not_per_day():
    """Надбавка брокера списывается как годовая ставка, а не дневная."""
    instrument = Instrument(
        symbol="SYN0", point_value=1.0, contract_size=1.0, lot_step=1.0,
        spread_bps=0.0, slippage_bps=0.0, carry_long=0.0, carry_short=0.0,
    )
    data = scenario()
    # одна и та же сцена, но инструмент платит 10% годовых за удержание
    paying = {**data.instruments, "SYN0": replace(instrument, carry_long=-0.10, carry_short=-0.10)}
    data_pay = MarketData.from_frames(
        {"SYN0": pd.DataFrame({"open": data.open["SYN0"], "high": data.high["SYN0"],
                               "low": data.low["SYN0"], "close": data.close["SYN0"]})},
        paying,
    )
    risk = RiskParams(target_vol=None, daily_loss_limit=None)
    charged = run_backtest(data_pay, replace(BREAKOUT, stop_atr=2.0), risk, BT)
    carry = charged.trades["carry"].sum()
    # сделка держится 1 бар: |carry| не больше номинала * 10% / 252
    notional = charged.trades.iloc[0]["units"] * charged.trades.iloc[0]["entry_price"]
    assert abs(carry) <= notional * 0.10 / 252 * 3


def test_costs_include_both_commissions_and_carry():
    """costs — это вся разница между движением цены и деньгами на счёте."""
    costly = scenario(spread_bps=0.0, slippage_bps=0.0)
    result = run_backtest(costly, BREAKOUT, RiskParams(target_vol=None), BT)
    trade = result.trades.iloc[0]
    assert trade["costs"] == pytest.approx(trade["gross_pnl"] - trade["net_pnl"], rel=1e-12)


def test_correlated_heat_counts_common_factor():
    """Коррелированные позиции дают больший риск, чем сумма тех же рисков порознь."""
    idx = pd.bdate_range("2021-01-04", periods=120)
    common = np.sin(np.arange(120) / 3.0) * 0.01          # общий фактор
    frames, instruments = {}, {}
    for k in range(4):
        noise = np.random.default_rng(k).normal(0, 0.001, 120)
        path = 100 * np.exp(np.cumsum(common + noise))
        frames[f"SYN{k}"] = pd.DataFrame(
            {"open": path, "high": path * 1.002, "low": path * 0.998, "close": path}, index=idx
        )
        instruments[f"SYN{k}"] = Instrument(
            symbol=f"SYN{k}", point_value=1.0, contract_size=1.0, lot_step=1.0,
            spread_bps=0.0, slippage_bps=0.0,
        )
    data = MarketData.from_frames(frames, instruments)
    result = run_backtest(
        data,
        StrategyParams(signal="tsmom", lookbacks=(20,), stop_atr=4.0),
        RiskParams(target_vol=None, max_portfolio_heat=None, max_correlated_heat=None, daily_loss_limit=None),
    )
    assert result.n_positions.max() >= 2
    # позиции почти всегда одного знака: корреляционный риск близок к сумме
    mask = result.n_positions >= 2
    assert result.heat_correlated[mask].max() > 0.9 * result.heat[mask].max()


def test_dollar_net_cap_limits_one_way_bets():
    """Лимит нетто-экспозиции не даёт всем сделкам стать одной ставкой на доллар."""
    idx = pd.bdate_range("2021-01-04", periods=160)
    frames, instruments = {}, {}
    trend = 100 * np.exp(0.003 * np.arange(160))  # все валюты растут к доллару одинаково
    for k in range(6):
        path = trend * (1 + 0.002 * k)
        frames[f"FX{k}USD"] = pd.DataFrame(
            {"open": path, "high": path * 1.001, "low": path * 0.999, "close": path}, index=idx
        )
        instruments[f"FX{k}USD"] = Instrument(
            symbol=f"FX{k}USD", point_value=1.0, contract_size=1.0, lot_step=1.0,
            spread_bps=0.0, slippage_bps=0.0,
        )
    data = MarketData.from_frames(frames, instruments)
    strategy = StrategyParams(signal="tsmom", lookbacks=(20,), stop_atr=6.0)
    free = run_backtest(
        data, strategy, RiskParams(target_vol=None, max_dollar_net=None, daily_loss_limit=None)
    )
    capped = run_backtest(
        data, strategy, RiskParams(target_vol=None, max_dollar_net=2, daily_loss_limit=None)
    )
    assert free.dollar_net.max() > 2
    assert capped.dollar_net.max() <= 2


def _one_instrument(carry_long=0.0, carry_short=0.0, close_only=False, drop_at=62):
    """Сцена как в scenario(), но с заданным свопом и режимом данных."""
    data = scenario()
    inst = replace(data.instruments["SYN0"], carry_long=carry_long, carry_short=carry_short)
    frame = pd.DataFrame(
        {"open": data.open["SYN0"], "high": data.high["SYN0"],
         "low": data.low["SYN0"], "close": data.close["SYN0"]}
    )
    if close_only:
        return MarketData.from_close(frame[["close"]].rename(columns={"close": "SYN0"}), {"SYN0": inst})
    return MarketData.from_frames({"SYN0": frame}, {"SYN0": inst})


def test_short_position_pays_negative_swap_instead_of_earning_it():
    """Шорт с отрицательным carry_short должен терять на свопе, а не получать его.

    Раньше размер позиции умножался на знак стороны, а carry уже несёт знак
    платежа: минус на минус давал доход там, где должен быть расход.
    """
    # carry_short = -6% годовых: за шорт платим
    paying = _one_instrument(carry_long=0.06, carry_short=-0.06)
    free = _one_instrument(carry_long=0.0, carry_short=0.0)
    short_bias = replace(BREAKOUT, lookbacks=(20,))

    paid = run_backtest(paying, short_bias, RiskParams(target_vol=None, swap_penalty=0.0), BacktestParams(warmup=40, execution_delay=1))
    zero = run_backtest(free, short_bias, RiskParams(target_vol=None, swap_penalty=0.0), BacktestParams(warmup=40, execution_delay=1))
    assert len(paid.trades) == len(zero.trades) == 1

    # в этом сценарии открывается лонг — он получает ставку
    assert paid.trades["carry"].iloc[0] > 0

    # а теперь принудительно шортовый сценарий: цена падает
    data = scenario()
    close = data.close["SYN0"].copy()
    open_ = data.open["SYN0"].copy()
    high = data.high["SYN0"].copy()
    low = data.low["SYN0"].copy()
    close.iloc[60], open_.iloc[60], high.iloc[60], low.iloc[60] = 97.0, 98.0, 98.5, 96.5
    open_.iloc[61], high.iloc[61], low.iloc[61], close.iloc[61] = 97.0, 97.5, 96.0, 96.5
    open_.iloc[62], high.iloc[62], low.iloc[62], close.iloc[62] = 96.5, 101.0, 96.4, 100.0
    down = MarketData.from_frames(
        {"SYN0": pd.DataFrame({"open": open_, "high": high, "low": low, "close": close})},
        {"SYN0": replace(data.instruments["SYN0"], carry_long=0.06, carry_short=-0.06)},
    )
    result = run_backtest(down, short_bias, RiskParams(target_vol=None, swap_penalty=0.0), BacktestParams(warmup=40, execution_delay=1))
    assert len(result.trades) == 1 and result.trades["side"].iloc[0] == -1
    assert result.trades["carry"].iloc[0] < 0  # шорт платит своп


def _rising_market(real_low: bool = False) -> tuple[pd.DataFrame, dict]:
    """Монотонный рост с резким скачком вверх на баре 80.

    Скачок делает синтетическую свечу широкой: у данных закрытий low окажется
    заметно ниже цены, хотя никакого падения не было. real_low=True задаёт
    такой же провал в настоящем low — на нём стоп обязан сработать.
    """
    n = 90
    idx = pd.bdate_range("2021-01-04", periods=n)
    close = pd.Series(np.linspace(100.0, 118.0, n), index=idx)
    close.iloc[80] += 2.0
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    instruments = {"SYN0": Instrument(
        symbol="SYN0", point_value=1.0, contract_size=1.0, lot_step=1.0,
        spread_bps=0.0, slippage_bps=0.0, intraday_range_ratio=3.0,
    )}
    if real_low:
        frame.iloc[80, frame.columns.get_loc("low")] = close.iloc[80] - 3.0
    return frame, instruments


def test_close_only_ignores_synthetic_high_low_for_stops():
    """В close-only режиме стоп не срабатывает на синтетическом low.

    У данных ФРС high/low синтезированы из размаха закрытий, поэтому «стоп
    внутри бара» — цена, которой на рынке не было. На настоящем OHLC тот же
    провал обязан выбить стоп: иначе тест ничего не доказывает.
    """
    strategy = StrategyParams(signal="breakout", lookbacks=(20,), risk_atr=2.0, stop_atr=3.0)
    params = BacktestParams(warmup=40, execution_delay=1)

    frame, instruments = _rising_market()
    close_only = MarketData.from_close(frame[["close"]].rename(columns={"close": "SYN0"}), instruments)
    stop_level = float(close_only.close["SYN0"].iloc[80]) - 1.0  # заведомо ниже трейлинг-стопа
    assert float(close_only.low["SYN0"].iloc[80]) < stop_level  # синтетический провал есть
    safe = run_backtest(close_only, strategy, RiskParams(target_vol=None), params)
    assert len(safe.trades) == 0            # синтетический low стоп не тронул
    assert safe.n_positions.iloc[-1] == 1   # позиция жива

    # тот же бар с реальным OHLC: low действительно провалился — стоп срабатывает
    ohlc_frame, _ = _rising_market(real_low=True)
    ohlc = MarketData.from_frames({"SYN0": ohlc_frame}, instruments)
    hit = run_backtest(ohlc, strategy, RiskParams(target_vol=None), params)
    assert len(hit.trades) == 1
    assert hit.trades["reason"].iloc[0] == "stop"

    # стоп по цене закрытия тоже работает: закрытие ниже стопа
    drop = close_only.close.copy()
    drop.iloc[80] = 100.0
    falling = MarketData.from_close(drop, instruments)
    closed = run_backtest(falling, strategy, RiskParams(target_vol=None), params)
    first = closed.trades.iloc[0]
    assert first["reason"] == "stop_close_only"
    # исполнение по наблюдённому закрытию (100.0), а не по несуществующей цене внутри бара
    assert float(first["exit_price"]) == pytest.approx(100.0, rel=1e-6)


def test_daily_loss_limit_counts_losses_already_closed():
    """Дневной лимит срабатывает, даже если к закрытию бара позиций не осталось."""
    tight = RiskParams(risk_per_trade=0.01, target_vol=None, daily_loss_limit=0.001, pause_days=2)
    result = run_backtest(scenario(), BREAKOUT, tight, BT)
    kinds = list(result.events["type"])
    assert "daily_loss_limit" in kinds, kinds
    # позиция закрыта на том же баре стопом — и всё равно лимит сработал
    assert result.n_positions.iloc[-1] == 0


def test_heat_excludes_positions_without_stop_but_estimates_them():
    """heat — только риск до жёсткого стопа; позиции без стопа идут в estimated_heat."""
    without_stop = replace(BREAKOUT, stop_atr=None)
    result = run_backtest(scenario(), without_stop, RiskParams(target_vol=None), BT)
    assert result.heat.max() == pytest.approx(0.0)
    assert result.estimated_heat.max() > 0.0

    with_stop = run_backtest(scenario(), BREAKOUT, RiskParams(target_vol=None), BT)
    assert with_stop.heat.max() > 0.0
    assert with_stop.estimated_heat.max() == pytest.approx(0.0)


def test_heat_cap_still_counts_positions_without_stop():
    """Позиции без стопа не видны в heat, но лимит heat обязан их учитывать.

    Иначе при stop_atr=None лимит молча перестал бы работать: «риск до стопа»
    для таких позиций не существует, и в лимит попал бы ноль.
    """
    without_stop = replace(BREAKOUT, stop_atr=None)
    uncapped = run_backtest(
        scenario(n_instruments=4), without_stop,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=None, target_vol=None), BT,
    )
    capped = run_backtest(
        scenario(n_instruments=4), without_stop,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=0.012, target_vol=None), BT,
    )
    assert uncapped.n_positions.max() == 4
    assert uncapped.heat.max() == pytest.approx(0.0)          # риск до стопа не считается
    assert uncapped.estimated_heat.max() > 0.03               # но он оценён
    assert capped.n_positions.max() < uncapped.n_positions.max()


# -----------------------------------------------------------------------------
# tests/test_metrics.py
# -----------------------------------------------------------------------------

def series(values):
    return pd.Series(values, dtype=float)


def test_drawdown_series_and_max_drawdown():
    equity = series([100, 120, 90, 110, 130])
    dd = drawdown_series(equity)
    assert dd.tolist() == [0.0, 0.0, -0.25, pytest.approx(-0.0833333333), 0.0]
    info = max_drawdown_info(equity)
    assert info["depth"] == pytest.approx(-0.25)
    assert info["peak"] == 1
    assert info["trough"] == 2
    assert info["recovery"] == 4


def test_max_drawdown_without_recovery():
    info = max_drawdown_info(series([100, 80, 70]))
    assert info["depth"] == pytest.approx(-0.30)
    assert info["recovery"] is None


def test_annualized_return_and_vol():
    equity = series([100, 200])
    assert annualized_return(equity, periods=1) == pytest.approx(1.0)  # удвоение за период
    yearly = series(np.linspace(100, 200, 253))
    assert annualized_return(yearly, periods=252) == pytest.approx(1.0)  # удвоение за 252 бара
    rets = series([0.01, -0.01, 0.02, 0.0])
    assert annualized_vol(rets) == pytest.approx(rets.std(ddof=1) * math.sqrt(252))


def test_sharpe_and_sortino():
    rets = series([0.01, -0.01, 0.02, 0.0])
    expected = rets.mean() / rets.std(ddof=1) * math.sqrt(252)
    assert sharpe(rets) == pytest.approx(expected)
    downside = np.minimum(rets.to_numpy(), 0.0)
    expected_sortino = rets.mean() / math.sqrt(np.mean(downside**2)) * math.sqrt(252)
    assert sortino(rets) == pytest.approx(expected_sortino)
    assert math.isnan(sharpe(series([0.01, 0.01, 0.01])))  # нулевая дисперсия


def test_ulcer_index():
    assert ulcer_index(series([100, 100, 100])) == 0.0
    assert ulcer_index(series([100, 90])) == pytest.approx(math.sqrt(0.005))


def test_t_stat():
    x = series([1.0, 2.0, 3.0, 4.0])
    assert t_stat(x) == pytest.approx(2.5 / (1.2909944487358056 / 2))


def test_probabilistic_sharpe_ratio_bounds():
    assert probabilistic_sharpe_ratio(0.0, 100, 0.0, 3.0) == pytest.approx(0.5)
    assert probabilistic_sharpe_ratio(0.2, 500, 0.0, 3.0) > 0.99
    assert probabilistic_sharpe_ratio(-0.2, 500, 0.0, 3.0) < 0.01


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1.0, 1) == 0.0
    one = expected_max_sharpe(1.0, 10)
    many = expected_max_sharpe(1.0, 1000)
    assert 0 < one < many


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0.0005, 0.01, 2000))
    few = deflated_sharpe_ratio(rets, n_trials=1, sr_variance=0.0001)
    many = deflated_sharpe_ratio(rets, n_trials=500, sr_variance=0.0001)
    assert 0 <= many <= few <= 1


def test_trade_stats_on_known_trades():
    trades = pd.DataFrame({"r_multiple": [2.0, -1.0, 1.0, -1.0], "bars_held": [10, 5, 8, 3], "side": [1, -1, 1, -1], "costs": [1.0, 1.0, 1.0, 1.0]})
    stats = trade_stats(trades)
    assert stats["trades"] == 4
    assert stats["win_rate"] == 0.5
    assert stats["avg_win_r"] == 1.5
    assert stats["avg_loss_r"] == -1.0
    assert stats["payoff_ratio"] == 1.5
    assert stats["profit_factor"] == 1.5
    assert stats["expectancy_r"] == 0.25
    assert stats["long_share"] == 0.5
    assert stats["total_costs"] == 4.0


def test_trade_stats_empty():
    stats = trade_stats(pd.DataFrame({"r_multiple": [], "bars_held": [], "side": [], "costs": []}))
    assert stats["trades"] == 0
    assert math.isnan(stats["win_rate"])


def test_performance_summary_on_backtest():
    data = synthetic_market_data(n_days=800, n_instruments=4, seed=12)
    result = run_backtest(data, StrategyParams())
    summary = performance_summary(result)
    assert summary["bars"] == len(result.equity)
    assert summary["max_drawdown"] <= 0
    assert summary["final_equity"] > 0
    assert summary["trades"] == len(result.trades)
    assert 0.0 <= summary["time_in_market"] <= 1.0
    assert summary["max_positions"] <= result.risk.max_positions
    assert summary["tail_kurtosis"] >= 0
    assert summary["ruin_date"] is None


def test_sharpe_honours_risk_free_rate():
    """Sharpe с безрисковой ставкой должен быть ниже «сырого» ровно на её вклад."""
    idx = pd.bdate_range("2020-01-01", periods=252)
    returns = pd.Series(np.full(252, 0.0004), index=idx)  # 10% годовых без волатильности
    returns.iloc[::2] += 0.0002
    returns.iloc[1::2] -= 0.0002
    raw = sharpe(returns)
    net = sharpe(returns, rf=0.03)
    assert net < raw
    # при ставке 3% годовых дневная надбавка 0.03/252
    expected = (returns.mean() - 0.03 / 252) / returns.std(ddof=1) * np.sqrt(252)
    assert net == pytest.approx(expected, rel=1e-9)


def test_information_ratio_is_zero_for_identical_series():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(0)
    series = pd.Series(rng.normal(0, 0.01, 200), index=idx)
    assert information_ratio(series, series) == pytest.approx(0.0, abs=1e-9)


def test_dollar_beta_of_doubled_series_is_two():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(1)
    dollar = pd.Series(rng.normal(0, 0.01, 200), index=idx)
    assert dollar_beta(2.0 * dollar, dollar) == pytest.approx(2.0, rel=1e-9)


# -----------------------------------------------------------------------------
# tests/test_validation.py
# -----------------------------------------------------------------------------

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


def _ar1(n: int, phi: float, seed: int = 0, sd: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, sd, n)
    x = np.empty(n)
    x[0] = eps[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def test_block_length_auto_is_scale_invariant():
    """Длина блока не может зависеть от единиц измерения ряда.

    Наивная реализация формулы Политиса–Уайта смешивает автоковариации γ с
    нормированной статистикой: тогда один и тот же ряд в процентах и в долях
    даёт разные ответы (проверено — 13, 1 и 63 дня). Ответ обязан совпадать.
    """
    series = _ar1(4000, 0.5, seed=1)
    base = block_length_auto(series)["block_auto"]
    for scale in (1e-4, 0.01, 100.0):
        assert block_length_auto(series * scale)["block_auto"] == base


def test_block_length_auto_orders_reference_series():
    """Эталонные ряды: белый шум < зависимость в уровне < кластеризация волатильности."""
    rng = np.random.default_rng(3)
    white = block_length_auto(rng.normal(0, 1, 4000))["block_auto"]
    level = block_length_auto(_ar1(4000, 0.5, seed=1))["block_auto"]

    # GARCH-подобная волатильность: |x| сильно автокоррелированы
    n = 4000
    h = np.empty(n)
    x = np.empty(n)
    h[0] = 1.0
    for t in range(n):
        if t:
            h[t] = 0.05 + 0.9 * h[t - 1] + 0.05 * x[t - 1] ** 2
        x[t] = np.sqrt(h[t]) * rng.normal()
    clustered = block_length_auto(x)["block_auto"]

    assert white <= 3
    assert level > white
    assert clustered > white
    assert clustered >= 10


def test_block_length_auto_reports_saturation_instead_of_hiding_it():
    """Если оптимум выше потолка, это должно быть видно, а не молча обрезано."""
    strong = _ar1(4000, 0.95, seed=5)
    result = block_length_auto(strong, max_block=20)
    assert result["block_auto"] == 20
    assert result["block_raw"] > 20
    assert result["saturated"] is True


def test_bootstrap_bias_is_judged_against_mc_standard_error():
    """Смещение сравнивается с MC standard error, а не с нулём.

    Без этого «смещение 0.4%» нельзя отличить от шума симуляции. При 3000
    симуляциях SE около 0.3% от суммы, поэтому у несмещённых схем ДИ может
    задеть ноль случайно; при 20000 SE падает втрое, и картина устойчива.
    """
    rng = np.random.default_rng(42)
    values = rng.normal(0.0004, 0.003, 3000)
    result = bootstrap_consistency(pd.Series(values), block_days=21, n_sims=8000, seed=0)

    for method in ("circular", "stationary"):
        stats = result["methods"][method]
        assert stats["mc_se"] > 0
        assert stats["bias_ci_low"] <= 0.0 <= stats["bias_ci_high"], (method, stats)
        assert abs(stats["relative_error"]) < 0.01, (method, stats)

    moving = result["methods"]["moving"]
    assert moving["bias"] < 0.0
    assert moving["bias_significant"] is True
    assert abs(moving["relative_error"]) > 0.005


def test_bias_estimate_shrinks_with_more_simulations():
    """MC standard error должна падать как 1/sqrt(n_sims) — признак корректной оценки."""
    rng = np.random.default_rng(7)
    series = pd.Series(rng.normal(0.0004, 0.003, 2000))
    small = bootstrap_consistency(series, block_days=21, n_sims=500, seed=0)
    large = bootstrap_consistency(series, block_days=21, n_sims=4000, seed=0)
    for method in ("moving", "circular", "stationary"):
        assert large["methods"][method]["mc_se"] < small["methods"][method]["mc_se"]


# -----------------------------------------------------------------------------
# tests/test_cli.py
# -----------------------------------------------------------------------------

def test_auto_warmup_covers_full_lookback_and_atr():
    strategy = StrategyParams(lookbacks=(20, 60, 120, 250), atr_period=20)
    warmup = cli_warmup(strategy)
    assert warmup >= max(strategy.lookbacks)
    assert warmup >= 2 * strategy.atr_period


def test_window_keeps_history_before_start_for_indicators():
    data = synthetic_market_data(n_days=600, n_instruments=2, seed=3)
    start = data.close.index[400]
    args = build_parser().parse_args(["backtest", "--source", "synthetic", "--start", str(start.date())])
    window, bt = _window(data, args, warmup=120)
    assert window.close.index[0] == data.close.index[280]  # 120 баров истории до старта
    assert window.close.index[-1] == data.close.index[-1]
    assert len(window) == 320
    assert bt.warmup == 120
    assert bt.execution_delay == 1  # синтетика: задержка по умолчанию 1 бар


def test_source_defaults_are_conservative():
    args = build_parser().parse_args(["backtest"])
    assert args.source == "sample"
    assert args.universe == "extended"  # валюты + развивающиеся, без сырья
    assert args.target_vol == 10.0
    assert args.start is None  # выставляется в 1999-01-01 при загрузке sample


def test_compare_defaults_keep_martingale_bounded():
    args = build_parser().parse_args(["compare"])
    assert args.martingale_base < args.martingale_cap <= 10.0
    assert args.martingale_guards is False
    assert np.isclose(args.stop_atr, 8.0)


def test_every_subcommand_help_renders():
    """Аргументы с процентами в help ломали argparse (ValueError: incomplete format).

    Проверяем справку по всем командам: так регрессия не вернётся.
    """
    parser = build_parser()
    for command in ("size", "download", "data", "backtest", "analyze", "validate", "compare"):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            try:
                parser.parse_args([command, "--help"])
            except SystemExit:
                pass
        assert "--" in buffer.getvalue() or command == "size"


def test_compare_honours_risk_free_rate():
    """compare --rf 3 обязан показывать Sharpe с безрисковой ставкой.

    Иначе backtest и compare дают разные оценки одной и той же системы.
    """
    from glazami import cli

    args = cli.build_parser().parse_args(
        ["compare", "--source", "synthetic", "--start", "2010-01-01", "--end", "2014-01-01", "--rf", "3"]
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert cli.cmd_compare(args) == 0
    assert "Sharpe" in buffer.getvalue()



# =============================================================================
# мини-раннер тестов (замена pytest для selftest)
# =============================================================================
def _norm(text: str) -> str:
    """Убрать переносы строк, чтобы match из pytest работал на многострочных сообщениях."""
    return " ".join(str(text).split())


class _Approx:
    """Аналог pytest.approx: rel/abs-допуск, поддержка списков и numpy-массивов."""

    def __init__(self, expected, rel: float = 1e-6, abs: float = 1e-12):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _close(self, a: float, b: float) -> bool:
        return abs(a - b) <= max(self.abs, self.rel * max(abs(a), abs(b)))

    def __eq__(self, other) -> bool:
        exp = self.expected
        if isinstance(exp, (list, tuple, np.ndarray)):
            other = list(np.asarray(other, dtype=float).ravel())
            if len(other) != len(exp):
                return False
            return all(self._close(float(a), float(b)) for a, b in zip(other, exp))
        try:
            return self._close(float(other), float(exp))
        except (TypeError, ValueError):
            return other == exp

    def __repr__(self) -> str:  # pragma: no cover - только для сообщений
        return f"approx({self.expected!r}, rel={self.rel}, abs={self.abs})"


class _Raises:
    """Аналог pytest.raises: проверка типа исключения и (опционально) текста."""

    def __init__(self, expected, match: str | None = None):
        self.expected = expected
        self.match = match
        self.value: BaseException | None = None

    def __enter__(self) -> "_Raises":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            raise AssertionError(f"ожидалось исключение {self.expected.__name__}, но его не было")
        if not issubclass(exc_type, self.expected):
            return False
        self.value = exc
        if self.match is not None and self.match not in _norm(exc):
            raise AssertionError(f"текст исключения не содержит {self.match!r}: {exc}")
        return True


class _PytestShim:
    """То, что тесты берут из pytest."""

    approx = _Approx
    raises = _Raises


pytest = _PytestShim()


@dataclass
class _Result:
    name: str
    ok: bool
    message: str = ""
    seconds: float = 0.0


def _run_one(name: str, fn, tmp_dir: Path) -> _Result:
    started = time.perf_counter()
    # tmp_path — как в pytest: отдельная пустая директория на каждый тест
    args = []
    params = inspect.signature(fn).parameters
    if "tmp_path" in params:
        case_dir = tmp_dir / name
        case_dir.mkdir(parents=True, exist_ok=True)
        args.append(case_dir)
    try:
        fn(*args)
        return _Result(name, True, seconds=time.perf_counter() - started)
    except AssertionError as exc:
        return _Result(name, False, str(exc) or "assert", time.perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - тест не должен ронять раннер
        return _Result(name, False, f"{type(exc).__name__}: {exc}", time.perf_counter() - started)


def selftest(verbose: bool = False, pattern: str | None = None) -> int:
    """Прогнать встроенные тесты. Возвращает код выхода, как pytest."""
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    if pattern:
        tests = [(n, f) for n, f in tests if pattern.lower() in n.lower()]
    if not tests:
        print("тесты не найдены", file=sys.stderr)
        return 2
    started = time.perf_counter()
    results: list[_Result] = []
    with tempfile.TemporaryDirectory(prefix="glazami-selftest-") as tmp:
        for name, fn in tests:
            results.append(_run_one(name, fn, Path(tmp)))
    elapsed = time.perf_counter() - started
    failed = [r for r in results if not r.ok]
    if verbose:
        for r in results:
            mark = "PASS" if r.ok else "FAIL"
            print(f"{mark} {r.name} ({r.seconds * 1000:.0f} мс)")
            if not r.ok:
                print(f"     {r.message}")
    print("-" * 78)
    if failed:
        print(f"ПРОВАЛЕНО {len(failed)} из {len(results)} тестов за {elapsed:.2f} с")
        for r in failed:
            print(f"  ✗ {r.name}: {r.message}")
        return 1
    print(f"Все {len(results)} тестов прошли за {elapsed:.2f} с")
    return 0



# =============================================================================
# точка входа
# =============================================================================
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # selftest обрабатывается до argparse: у него свои -v/--filter
    if argv and argv[0] == "selftest":
        verbose = "-v" in argv or "--verbose" in argv
        pattern = None
        if "--filter" in argv:
            pattern = argv[argv.index("--filter") + 1]
        return selftest(verbose=verbose, pattern=pattern)
    return int(_cli_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
