"""Окна по 5 лет: фиксированный риск против мартингейла на одном и том же сигнале.

Зачем. Один длинный прогон показывает, что случилось на одной траектории.
Мартингейл опасен не тем, что «всегда проигрывает», а тем, что результат
зависит от порядка сделок: в большинстве окон он либо сильно лучше, либо
катастрофически хуже фиксированного риска. Поэтому считаем распределение
исходов по перекрывающимся пятилетним окнам.

Запуск:  .venv/bin/python scripts/window_study.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from glazami.backtest import MartingaleRisk, run_backtest  # noqa: E402
from glazami.config import BacktestParams, RiskParams, StrategyParams  # noqa: E402
from glazami.data import EXTENDED_SYMBOLS, MAJOR_SYMBOLS, load_sample_universe  # noqa: E402
from glazami.metrics import performance_summary  # noqa: E402

WARMUP = 282
STRATEGY = StrategyParams(signal="breakout", lookbacks=(20, 60, 120, 250), stop_atr=10.0)

VARIANTS = {
    "фикс. 1%": (RiskParams(daily_loss_limit=None), None),
    "март. 0.5→4%": (
        RiskParams(risk_per_trade=0.005, max_portfolio_heat=None, target_vol=None,
                   max_gross_leverage=100.0, daily_loss_limit=None),
        MartingaleRisk(0.005, 2.0, 0.04),
    ),
    "март. 0.5→16%": (
        RiskParams(risk_per_trade=0.005, max_portfolio_heat=None, target_vol=None,
                   max_gross_leverage=100.0, daily_loss_limit=None),
        MartingaleRisk(0.005, 2.0, 0.16),
    ),
}


def main() -> int:
    data = load_sample_universe("data", symbols=MAJOR_SYMBOLS + EXTENDED_SYMBOLS)
    index = data.close.index
    rows = []
    for start in pd.date_range("1999-01-01", "2021-01-01", freq="YS"):
        lo = int(index.searchsorted(start))
        hi = int(index.searchsorted(start + pd.DateOffset(years=5)))
        if hi - lo < 900:
            continue
        window = data.iloc(max(lo - WARMUP, 0), hi)
        bt = BacktestParams(warmup=min(WARMUP, max(lo - WARMUP, 0)), execution_delay=2)
        row = {"start": start.date()}
        for name, (risk, schedule) in VARIANTS.items():
            result = run_backtest(window, STRATEGY, risk, bt, schedule=schedule)
            summary = performance_summary(result)
            row[f"{name} доход"] = summary["total_return"]
            row[f"{name} просадка"] = summary["max_drawdown"]
            row[f"{name} обнуление"] = summary["ruin_date"] is not None
        rows.append(row)

    frame = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    for name in VARIANTS:
        returns = frame[f"{name} доход"].to_numpy()
        drawdowns = frame[f"{name} просадка"].to_numpy()
        ruins = int(frame[f"{name} обнуление"].sum())
        print(
            f"{name:16s} медиана дохода {np.median(returns):+7.1%}   "
            f"доля убыточных окон {np.mean(returns < 0):4.0%}   "
            f"медиана просадки {np.median(drawdowns):6.0%}   худшая {drawdowns.min():6.0%}   "
            f"обнулений {ruins} из {len(frame)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
