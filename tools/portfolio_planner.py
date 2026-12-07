#!/usr/bin/env python3
"""
Планировщик портфельного пула центовых счетов.

Делит общий пул на N равных счетов, считает цель каждого, прибыль
к выводу и сценарий «выжившие перекрывают слитые».

Примеры:
  python3 tools/portfolio_planner.py --pool 8000 --accounts 4 --target 3.0
  python3 tools/portfolio_planner.py --pool 8000 --accounts 4 --target 3.0 --survivors 2 --csv plan.csv
"""

import argparse
import csv
import sys


ACCOUNTS = [
    ("Счёт 1 — Пирамида (тренд)", "CentAccelerator_Pyramid", "XAUUSD / GBPJPY", "77701"),
    ("Счёт 2 — Сетка (флэт)", "CentGrid_MeanReversion", "AUDCAD / AUDNZD / NZDCAD", "77702"),
    ("Счёт 3 — Ночной скальпер", "CentNightScalper", "EURCHF / USDCAD", "77703"),
    ("Счёт 4 — Импульсный пробой", "CentPulse_Breakout", "GBPJPY / XAUUSD", "77704"),
]


def main() -> int:
    p = argparse.ArgumentParser(description="Планировщик центового портфеля")
    p.add_argument("--pool", type=float, required=True,
                   help="Общий пул в центах")
    p.add_argument("--accounts", type=int, default=4,
                   help="Число счетов в пуле (1-4)")
    p.add_argument("--target", type=float, default=3.0,
                   help="Множитель цели разгона")
    p.add_argument("--lot-per-1000", type=float, default=0.10,
                   help="Лот на каждые 1000 центов")
    p.add_argument("--survivors", type=int, default=None,
                   help="Сколько счетов дойдут до цели (для сценария)")
    p.add_argument("--csv", type=str, default=None,
                   help="Записать план в CSV")
    args = p.parse_args()

    if not (1 <= args.accounts <= 4):
        print("Число счетов должно быть 1-4 (по числу советников пула)",
              file=sys.stderr)
        return 1

    per_account = args.pool / args.accounts
    lot = round(per_account / 1000.0 * args.lot_per_1000, 2)
    target_eq = per_account * args.target
    profit = per_account * (args.target - 1.0)

    print(f"Пул: {args.pool:,.0f} центов | Счетов: {args.accounts} | "
          f"Цель x{args.target}")
    print(f"На один счёт: {per_account:,.0f} центов | Лот: {lot:.2f}")
    print()
    print(f"{'Счёт':<32}{'Советник':<28}{'Инструменты':<26}{'Magic'}")
    print("-" * 100)
    for name, ea, inst, magic in ACCOUNTS[:args.accounts]:
        print(f"{name:<32}{ea:<28}{inst:<26}{magic}")
    print()
    print(f"Цель одного счёта: {target_eq:,.0f} центов "
          f"(прибыль к выводу: {profit:,.0f})")
    print(f"Если цель дойдут ВСЕ {args.accounts} счёта: "
          f"вывод {profit * args.accounts:,.0f} центов, "
          f"пул вырастет до {args.pool + profit * args.accounts:,.0f}")

    if args.survivors is not None:
        s = args.survivors
        # Слитые счета считаем в 0 (худший случай), выжившие — до цели
        net = s * profit - (args.accounts - s) * per_account
        print()
        print(f"Сценарий «выжило {s} из {args.accounts}, остальные в 0»:")
        print(f"  Вывод с выживших: {s * profit:,.0f} центов")
        print(f"  Потери на слитых: {(args.accounts - s) * per_account:,.0f} центов")
        print(f"  Чистый результат пула: {net:+,.0f} центов")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["account", "ea", "instruments", "magic",
                        "deposit_cents", "lot", "target_equity_cents",
                        "profit_to_withdraw_cents"])
            for name, ea, inst, magic in ACCOUNTS[:args.accounts]:
                w.writerow([name, ea, inst, magic, round(per_account, 2),
                            lot, round(target_eq, 2), round(profit, 2)])
        print(f"\nПлан записан в {args.csv}")

    print()
    print("Цикл: после цели — вывод прибыли, закрытие счёта,")
    print("новый старт с той же доли пула. См. README.md, раздел «Цикл».")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
