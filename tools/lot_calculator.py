#!/usr/bin/env python3
"""
Калькулятор лота и цели разгона для центовых счетов.

Примеры:
  python3 tools/lot_calculator.py --deposit 1000 --lot-per-1000 0.10
  python3 tools/lot_calculator.py --deposit 2000 --target 3.0 --leverage 1000
  python3 tools/lot_calculator.py --deposit 1000 --risk-percent 2 --sl-points 150 --point-value 1.0

Депозит указывается в центах (как показывает терминал на центовом счёте).
"""

import argparse
import math
import sys


def normalize_lot(lot: float, min_lot: float = 0.01, max_lot: float = 50.0,
                  step: float = 0.01) -> float:
    lot = math.floor(lot / step) * step
    lot = round(lot, 2)
    return max(min_lot, min(max_lot, lot))


def lot_for_deposit(deposit: float, lot_per_1000: float = 0.10,
                    min_lot: float = 0.01, max_lot: float = 50.0,
                    step: float = 0.01) -> float:
    """Лот по правилу «X лота на каждые 1000 центов»."""
    return normalize_lot(deposit / 1000.0 * lot_per_1000, min_lot, max_lot, step)


def lot_for_risk(deposit: float, risk_percent: float, sl_points: float,
                 point_value_per_lot: float, min_lot: float = 0.01,
                 max_lot: float = 50.0, step: float = 0.01) -> float:
    """Лот по риску: риск в деньгах / (SL в пунктах * стоимость пункта на 1 лот)."""
    risk_money = deposit * risk_percent / 100.0
    denom = sl_points * point_value_per_lot
    if denom <= 0:
        raise ValueError("point_value_per_lot и sl_points должны быть > 0")
    return normalize_lot(risk_money / denom, min_lot, max_lot, step)


def target_equity(deposit: float, multiplier: float) -> float:
    return deposit * multiplier


def withdrawable_profit(deposit: float, multiplier: float) -> float:
    return deposit * (multiplier - 1.0)


def main() -> int:
    p = argparse.ArgumentParser(description="Калькулятор центового разгона")
    p.add_argument("--deposit", type=float, required=True,
                   help="Стартовый депозит в центах")
    p.add_argument("--lot-per-1000", type=float, default=0.10,
                   help="Лот на каждые 1000 центов (по умолчанию 0.10)")
    p.add_argument("--target", type=float, default=3.0,
                   help="Множитель цели разгона (по умолчанию 3.0)")
    p.add_argument("--leverage", type=float, default=1000,
                   help="Кредитное плечо (для справки по марже)")
    p.add_argument("--risk-percent", type=float, default=None,
                   help="Риск на сделку, %% (если задан — посчитает лот по риску)")
    p.add_argument("--sl-points", type=float, default=150,
                   help="Стоп-лосс в пунктах (для расчёта по риску)")
    p.add_argument("--point-value", type=float, default=1.0,
                   help="Стоимость 1 пункта на 1 лот в центах (уточняйте у брокера)")
    p.add_argument("--min-lot", type=float, default=0.01)
    p.add_argument("--max-lot", type=float, default=50.0)
    p.add_argument("--step", type=float, default=0.01)
    args = p.parse_args()

    lot = lot_for_deposit(args.deposit, args.lot_per_1000,
                          args.min_lot, args.max_lot, args.step)
    tgt = target_equity(args.deposit, args.target)
    profit = withdrawable_profit(args.deposit, args.target)

    print(f"Депозит:            {args.deposit:,.0f} центов")
    print(f"Лот (правило):      {lot:.2f}  ({args.lot_per_1000} на 1000 центов)")
    if args.risk_percent is not None:
        try:
            rl = lot_for_risk(args.deposit, args.risk_percent,
                              args.sl_points, args.point_value,
                              args.min_lot, args.max_lot, args.step)
            print(f"Лот (риск {args.risk_percent}%): {rl:.2f}  "
                  f"(SL={args.sl_points} п., пункт={args.point_value} ц/лот)")
        except ValueError as e:
            print(f"Ошибка расчёта по риску: {e}", file=sys.stderr)
    print(f"Цель x{args.target}:          {tgt:,.0f} центов")
    print(f"Прибыль к выводу:    {profit:,.0f} центов")
    print(f"Плечо (справка):   1:{args.leverage:.0f}")
    print()
    print("Проверьте у брокера: MODE_MINLOT / MODE_MAXLOT / MODE_LOTSTEP,")
    print("макс. число ордеров и Stop Out — советник подставит лот автоматически.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
