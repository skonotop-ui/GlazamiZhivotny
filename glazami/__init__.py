"""glazami — диверсифицированный тренд-фолловинг со строгим контролем риска.

Базовый сценарий:

    from glazami import RiskParams, StrategyParams, load_fed_rates, run_backtest
    from glazami.metrics import performance_summary

    data = load_fed_rates("data/fed_daily.csv")
    result = run_backtest(data, StrategyParams(), RiskParams())
    print(performance_summary(result)["sharpe"])
"""

from .backtest import BacktestResult, FixedRisk, MartingaleRisk, run_backtest
from .config import BacktestParams, Instrument, RiskParams, StrategyParams
from .data import (
    EXTENDED_SYMBOLS,
    MAJOR_SYMBOLS,
    MarketData,
    download_fed_rates,
    download_sample_data,
    load_fed_rates,
    load_ohlc_csv,
    load_ohlc_dir,
    load_sample_universe,
    stale_runs,
    normalize_fx_symbol,
    synthetic_market_data,
)
from .metrics import dollar_beta, information_ratio, performance_summary
from .strategy import Signals, compute_signals
from .validation import default_grid, monte_carlo, run_grid, walk_forward

__version__ = "0.1.0"

__all__ = [
    "BacktestParams",
    "BacktestResult",
    "EXTENDED_SYMBOLS",
    "FixedRisk",
    "Instrument",
    "MAJOR_SYMBOLS",
    "MarketData",
    "MartingaleRisk",
    "RiskParams",
    "Signals",
    "StrategyParams",
    "compute_signals",
    "default_grid",
    "download_fed_rates",
    "download_sample_data",
    "load_fed_rates",
    "load_ohlc_csv",
    "load_ohlc_dir",
    "load_sample_universe",
    "stale_runs",
    "monte_carlo",
    "normalize_fx_symbol",
    "performance_summary",
    "dollar_beta",
    "information_ratio",
    "run_backtest",
    "run_grid",
    "synthetic_market_data",
    "walk_forward",
]
