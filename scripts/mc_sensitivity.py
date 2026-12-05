#!/usr/bin/env python3
"""Чувствительность Монте-Карло к длине блока: проверка, что вывод не артефакт.

Блочный бутстрап зависит от длины блока. Если при переходе с 21 дня на 42–63
вероятность убытка прыгает в разы, значит доходности сильно автокоррелированы
(или ряд нестационарен), и одна цифра «вероятность убытка 24%» ничего не значит.

    python scripts/mc_sensitivity.py                 # данные из data/
    python scripts/mc_sensitivity.py --data data --block 5,21,63

Отвечает на три вопроса, без которых одна цифра «вероятность убытка» бесполезна:
  1. насколько результат зависит от длины блока;
  2. насколько — от схемы бутстрапа (stationary / circular / moving);
  3. смещает ли схема средний путь относительно фактического итога.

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
from glazami.validation import block_length_auto, bootstrap_consistency  # noqa: E402

METHODS = ("stationary", "circular", "moving")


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


def sensitivity(returns: pd.Series, blocks: list[int], n_sims: int, seed: int,
                methods: tuple[str, ...] = METHODS) -> pd.DataFrame:
    """Вероятность убытка и медиана капитала для каждой пары «схема × блок»."""
    rows = []
    for method in methods:
        for block in blocks:
            mc = monte_carlo(returns, n_sims=n_sims, seed=seed, block_days=block, method=method)
            rows.append(
                {
                    "схема": method,
                    "блок, дн.": block,
                    "вероятность убытка, %": 100 * mc["loss_probability"],
                    "медиана, ×": mc["final_equity_median"],
                    "5-й перцентиль, ×": mc["final_equity_p05"],
                    "медиана просадки, %": 100 * mc["max_drawdown_median"],
                }
            )
    return pd.DataFrame(rows)


def verdict(frame: pd.DataFrame, auto_block: int | None, errors: dict[str, float],
            biased: set[str] | frozenset[str] = frozenset(), auto_note: str | None = None) -> str:
    """Разброс по схемам и блокам, смещение каждой схемы и итоговый вывод.

    ``biased`` — схемы, у которых смещение статистически значимо хотя бы на одной
    длине блока. Это свойство пары (схема, блок), а не схемы целиком, поэтому
    набор передаётся явно, а не выводится из одного числа.
    """
    p = frame["вероятность убытка, %"]
    spread = float(p.max() - p.min())
    lines = [f"разброс вероятности убытка: {spread:.1f} п.п. ({p.min():.1f}% … {p.max():.1f}%)"]
    for method, group in frame.groupby("схема", sort=False):
        extra = f", авто-длина {auto_note or auto_block}" if (auto_note or auto_block) else ""
        lines.append(
            f"  {method:<11} {group['вероятность убытка, %'].min():.1f}% … "
            f"{group['вероятность убытка, %'].max():.1f}%{extra}"
        )
    if errors:
        lines.append("смещение среднего пути против фактического итога:")
        for method, err in errors.items():
            lines.append(f"  {method:<11} {err:+.1%}")
    # устойчивость считаем по схемам без заметного смещения: у смещённой схемы
    # разброс отражает её собственную несостоятельность, а не свойство данных
    unbiased = [m for m in frame["схема"].unique() if m not in biased] or list(frame["схема"].unique())
    stable = frame[frame["схема"].isin(unbiased)]["вероятность убытка, %"]
    stable_spread = float(stable.max() - stable.min())

    if spread > 10 and stable_spread > 10:
        lines.append(
            f"вывод: даже у схем без смещения ({', '.join(unbiased)}) разброс "
            f"{stable_spread:.1f} п.п. — одна цифра недостаточна, нужен диапазон"
        )
    elif spread > 10:
        lines.append(
            f"вывод: весь разброс {spread:.1f} п.п. создаёт схема с краевым смещением; "
            f"у схем без смещения ({', '.join(unbiased)}) диапазон узкий — "
            f"{stable.min():.1f}% … {stable.max():.1f}% ({stable_spread:.1f} п.п.)"
        )
    else:
        lines.append("вывод: метрики устойчивы к длине блока и схеме")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Чувствительность Монте-Карло к длине блока")
    parser.add_argument("--data", default="data", help="директория с данными ФРС")
    parser.add_argument("--block", default="5,10,21,42,63", help="длины блоков через запятую")
    parser.add_argument("--stop-atr", type=float, default=10.0)
    parser.add_argument("--start", default="1999-01-01")
    parser.add_argument("--delay", type=int, default=2, help="задержка исполнения, баров")
    parser.add_argument("--max-block", type=int, default=126, help="потолок авто-длины блока")
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    blocks = [int(x) for x in args.block.split(",") if x.strip()]
    returns = run_returns(Path(args.data), args.stop_atr, args.start, args.delay)
    print(f"Дневных доходностей: {len(returns)}   стоп {args.stop_atr:g} ATR   задержка {args.delay}")

    auto = block_length_auto(returns.to_numpy(), max_block=args.max_block)
    auto_note = f"{auto['block_auto']} дн."
    if auto.get("saturated"):
        auto_note = f"> {args.max_block} дн. (оценка {auto['block_raw']:.0f} упирается в потолок — не определено)"
    print(
        f"Авто-длина блока (Politis–White по |доходностям|): {auto_note} "
        f"(обрезка ACF на лаге {auto['cutoff_lag']}, ACF(1)= {auto['acf1_abs']:.3f})"
    )

    frame = sensitivity(returns, blocks, args.sims, args.seed)
    printable = frame.copy()
    printable["медиана, ×"] = printable["медиана, ×"].map(lambda v: f"{v:.3f}")
    printable["5-й перцентиль, ×"] = printable["5-й перцентиль, ×"].map(lambda v: f"{v:.3f}")
    for col in ("вероятность убытка, %", "медиана просадки, %"):
        printable[col] = printable[col].map(lambda v: f"{v:.1f}")
    print()
    print(printable.to_string(index=False))

    consistency = bootstrap_consistency(returns, block_days=min(blocks), n_sims=1000, seed=args.seed)
    errors = {m: v["relative_error"] for m, v in consistency["methods"].items()}
    print()
    print("ошибки по блокам (насколько средний путь схемы отличается от факта):")
    for block in blocks:
        c = bootstrap_consistency(returns, block_days=block, n_sims=1000, seed=args.seed)
        parts = []
        for m, v in c["methods"].items():
            flag = "*" if v["bias_significant"] else " "
            parts.append(f"{m} {v['relative_error']:+.1%}{flag}")
        print(f"  блок {block:>3}: " + ", ".join(parts))
    print("  (* смещение значимо: |смещение| > 1.96 · MC standard error)")
    print()
    print(verdict(frame, auto["block_auto"], errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
