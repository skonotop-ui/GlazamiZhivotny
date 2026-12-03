"""Загрузка и выравнивание рыночных данных.

Соглашение о котировках: цена инструмента — это USD за одну единицу базового
актива (EURUSD, JPYUSD, XAUUSD). Инструменты вида USDJPY приводятся к этому
виду инверсией цены.
"""

from __future__ import annotations

import re
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Instrument

# ---------------------------------------------------------------------------
# Данные Федерального резервного банка Нью-Йорка (H.10, noon buying rates),
# публичный набор datasets/exchange-rates (PDDL). Длинный формат: Date, Country, rate.
# ---------------------------------------------------------------------------
RAW_BASE = "https://raw.githubusercontent.com/{repo}/main/{path}"

# Публичные наборы (ODC-PDDL): курсы ФРС и спотовые цены энергоносителей (EIA).
SAMPLE_FILES = {
    "fed_daily.csv": ("datasets/exchange-rates", "data/daily.csv"),
    "brent-daily.csv": ("datasets/oil-prices", "data/brent-daily.csv"),
    "wti-daily.csv": ("datasets/oil-prices", "data/wti-daily.csv"),
    "natural-gas-daily.csv": ("datasets/natural-gas", "data/daily.csv"),
}

COMMODITY_FILES = {
    "BRENT": "brent-daily.csv",
    "WTI": "wti-daily.csv",
    "NATGAS": "natural-gas-daily.csv",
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

# Сырьё: цена — USD за единицу (баррель нефти, MMBtu газа). Спреды — оценка.
COMMODITY_INSTRUMENTS: dict[str, Instrument] = {
    "BRENT": Instrument("BRENT", contract_size=1_000.0, lot_step=1.0, spread_bps=5.0, slippage_bps=2.0),
    "WTI": Instrument("WTI", contract_size=1_000.0, lot_step=1.0, spread_bps=5.0, slippage_bps=2.0),
    "NATGAS": Instrument("NATGAS", contract_size=10_000.0, lot_step=1.0, spread_bps=20.0, slippage_bps=5.0),
}
MULTI_SYMBOLS = ["BRENT", "WTI", "NATGAS"]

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
    """Скачать публичные наборы (курсы ФРС, нефть Brent/WTI, природный газ)."""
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
    for symbol, filename in COMMODITY_FILES.items():
        path = directory / filename
        if not path.exists():
            continue
        raw = pd.read_csv(path)
        dates = pd.to_datetime(raw.iloc[:, 0])
        prices = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
        series = pd.Series(prices.to_numpy(), index=pd.DatetimeIndex(dates))
        series = series[~series.index.duplicated(keep="last")].sort_index()
        frames[symbol] = series.where(series > 0)

    if not frames:
        raise ValueError(f"no sample data files found in {directory}")
    if symbols is not None:
        missing = [s for s in symbols if s not in frames]
        if missing:
            raise ValueError(f"symbols not available in sample data: {missing}")
        frames = {s: frames[s] for s in symbols}

    instruments: dict[str, Instrument] = {}
    for symbol in frames:
        if symbol in COMMODITY_INSTRUMENTS:
            instruments[symbol] = COMMODITY_INSTRUMENTS[symbol]
        else:
            instruments[symbol] = FED_INSTRUMENTS.get(symbol, _fx(symbol, 5.0, 2.0))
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
