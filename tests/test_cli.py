import numpy as np
import pandas as pd

from glazami.cli import _auto_warmup, _window, build_parser
from glazami.config import StrategyParams
from glazami.data import synthetic_market_data


def test_auto_warmup_covers_full_lookback_and_atr():
    strategy = StrategyParams(lookbacks=(20, 60, 120, 250), atr_period=20)
    warmup = _auto_warmup(strategy)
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
