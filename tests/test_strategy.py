import numpy as np
import pandas as pd

from glazami.config import Instrument, StrategyParams
from glazami.data import MarketData, synthetic_market_data
from glazami.strategy import compute_signals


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
