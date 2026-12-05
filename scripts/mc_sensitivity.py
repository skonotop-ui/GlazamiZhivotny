#!/usr/bin/env python3
"""Чувствительность Монте-Карло к длине блока: проверка, что вывод не артефакт.

Блочный бутстрап зависит от длины блока. Если при переходе с 21 дня на 42–63
вероятность убытка прыгает в разы, значит доходности сильно автокоррелированы
(или ряд нестационарен), и одна цифра «вероятность убытка 24%» ничего не значит.

    python scripts/mc_sensitivity.py                 # данные из data/
    python scripts/mc_sensitivity.py --data data --block 5,21,63

Работает через публичный API пакета и не требует pytest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from glazami import (  # noqa: E402
    EXTENDED_SYMBOLS,
    MAJOR_SYMBOLS,
    BacktestParams,
    RiskParams,
    StrategyParams,
    load_sample_universe,
    monte_carlo,
    run_backtest,
)


def run_returns(data_dir: Path, stop_atr: float, start: str, delay: int) -> pd.Series:
    """Дневные доходности портфеля на заданном отрезке."""
    symbols = list(MAJOR_SYMBOLS) + list(EXTENDED_SYMBOLS)
    market = load_sample_universe(data_dir, symbols=symbols)
    index = market.close.index
    lo = int(index.searchsorted(start))
    warmup = min(300, lo)
    window = market.iloc(max(0, lo - warmup), len(index))
    strategy = StrategyParams(signal="breakout", stop_atr=stop_atr)
    bt = BacktestParams(warmup=warmup, execution_delay=delay)
    result = run_backtest(window, strategy, RiskParams(), bt)
    return result.returns


def sensitivity(returns: pd.Series, blocks: list[int], n_sims: int, seed: int) -> pd.DataFrame:
    rows = []
    for block in blocks:
        mc = monte_carlo(returns, n_sims=n_sims, seed=seed, block_days=block)
        rows.append(
            {
                "блок, дн.": block,
                "вероятность убытка, %": 100 * mc["loss_probability"],
                "медиана, ×": mc["final_equity_median"],
                "5-й перцентиль, ×": mc["final_equity_p05"],
                "медиана просадки, %": 100 * mc["max_drawdown_median"],
                "просадка 5%, %": 100 * mc["max_drawdown_p05"],
            }
        )
    return pd.DataFrame(rows)


def verdict(frame: pd.DataFrame) -> str:
    """Разброс вероятности убытка и медианы между блоками."""
    p = frame["вероятность убытка, %"]
    med = frame["медиана, ×"]
    spread = float(p.max() - p.min())
    ratio = float(med.max() / med.min()) if med.min() > 0 else float("inf")
    lines = [
        f"разброс вероятности убытка: {spread:.1f} п.п. "
        f"({p.min():.1f}% … {p.max():.1f}%)",
        f"отношение медиан: ×{ratio:.2f}",
    ]
    if spread <= 10 and ratio <= 1.5:
        lines.append("вывод: метрики устойчивы к длине блока")
    else:
        lines.append(
            "вывод: метрики зависят от длины блока — одна цифра в отчёте недостаточна"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Чувствительность Монте-Карло к длине блока")
    parser.add_argument("--data", default="data", help="директория с данными ФРС")
    parser.add_argument("--block", default="5,10,21,42,63", help="длины блоков через запятую")
    parser.add_argument("--stop-atr", type=float, default=10.0)
    parser.add_argument("--start", default="1999-01-01")
    parser.add_argument("--delay", type=int, default=2, help="задержка исполнения, баров")
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    blocks = [int(x) for x in args.block.split(",") if x.strip()]
    returns = run_returns(Path(args.data), args.stop_atr, args.start, args.delay)
    print(f"Дневных доходностей: {len(returns)}   стоп {args.stop_atr:g} ATR   задержка {args.delay}")
    frame = sensitivity(returns, blocks, args.sims, args.seed)
    printable = frame.copy()
    for col in ("медиана, ×", "5-й перцентиль, ×"):
        printable[col] = printable[col].map(lambda v: f"{v:.3f}")
    for col in ("вероятность убытка, %", "медиана просадки, %", "просадка 5%, %"):
        printable[col] = printable[col].map(lambda v: f"{v:.1f}")
    print()
    print(printable.to_string(index=False))
    print()
    print(verdict(frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
