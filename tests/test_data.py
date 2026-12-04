import numpy as np
import pandas as pd
import pytest

from glazami.config import Instrument
from glazami.indicators import atr
from glazami.data import (
    MarketData,
    load_fed_rates,
    load_ohlc_csv,
    normalize_fx_symbol,
    stale_runs,
    synthetic_market_data,
)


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
