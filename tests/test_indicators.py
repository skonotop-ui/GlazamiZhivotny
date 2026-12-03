import numpy as np
import pandas as pd
import pytest

from glazami.indicators import atr, prior_high, prior_low, true_range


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
