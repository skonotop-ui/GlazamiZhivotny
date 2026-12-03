import numpy as np
import pytest

from glazami.sizing import ex_ante_vol, position_size, round_down, shrunk_covariance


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
