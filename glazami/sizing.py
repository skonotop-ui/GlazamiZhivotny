"""Расчёт размера позиции и оценка риска портфеля."""

from __future__ import annotations

import numpy as np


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
