#!/usr/bin/env python3
"""Единая синтетическая модель денежной логики CentAccelerator_Pyramid v1.10.

НЕ БЭКТЕСТ. Случайные блуждания (GBM), без реальных котировок, свопов,
комиссий, реквотов, проскальзывания и гэпов. Модель воспроизводит ТОЛЬКО
правила управления капиталом советника: вход по пробою канала, пирамидинг,
трейлинг, цель по эквити, аварийный выход.

Допущения (НЕ серверные факты; подлежат проверке в Stage 1):
  * XAUUSD cent-счёт: 1 лот = 1 oz, Point = 0.01
    => 1 пункт на 1 лот = 1 цент
  * стартовый баланс 1000 центов, спред 30 пунктов
  * волатильность 1.2% в день, бар M15 (96 баров в день)

Запуск:  python3 audit/pyramid_model.py
Вывод детерминирован: все пути используют фиксированные seed.
"""

from __future__ import annotations

import random
import statistics
from collections import Counter

PX0 = 2400.0
POINT = 0.01
SIGMA_BAR = PX0 * 0.012 / (96 ** 0.5)
BAL0 = 1000.0
SPREAD_PTS = 30
LOOKBACK = 20

BASE = dict(trail=120, step=150, mult=1.30, maxpos=8,
            initial_sl=None, bars=2000)


def simulate(seed: int, *, trail: int = 120, step: int = 150,
             mult: float = 1.30, maxpos: int = 8,
             initial_sl: int | None = None, bars: int = 2000) -> dict:
    """Один путь. Возвращает исход, длину, минимум эквити, макс. число позиций."""
    rnd = random.Random(seed)
    price = PX0
    highs: list[float] = []
    pos: list[tuple[float, float, float]] = []   # (entry, lot, sl)
    balance = BAL0
    max_pos = 0
    min_equity = BAL0

    for bar in range(bars):
        open_ = price
        close = open_ + rnd.gauss(0, SIGMA_BAR)
        wick = abs(rnd.gauss(0, SIGMA_BAR * 0.8))
        high, low = max(open_, close) + wick, min(open_, close) - wick
        price = close

        # 1) трейлинг по high ПРЕДЫДУЩЕГО бара (без заглядывания вперёд)
        if pos and highs:
            for i, (entry, lot, sl) in enumerate(pos):
                if highs[-1] - entry > trail * POINT:
                    cand = highs[-1] - trail * POINT
                    if cand > sl:
                        pos[i] = (entry, lot, cand)

        # 2) исполнение стопов по low текущего бара
        if pos:
            alive = []
            for entry, lot, sl in pos:
                if sl > 0 and low <= sl:
                    balance += lot * (sl - entry) / POINT   # центы
                else:
                    alive.append((entry, lot, sl))
            pos = alive

        # 3) пирамидинг по high текущего бара
        while pos and len(pos) < maxpos and high >= pos[-1][0] + step * POINT:
            entry = pos[-1][0] + step * POINT
            pos.append((entry, round(pos[-1][1] * mult, 2), 0.0))
        max_pos = max(max_pos, len(pos))

        # 4) вход по пробою канала закрытием бара (с учётом спреда)
        if not pos and len(highs) >= LOOKBACK and close > max(highs[-LOOKBACK:]):
            entry = close + SPREAD_PTS * POINT
            sl = entry - initial_sl * POINT if initial_sl else 0.0
            pos.append((entry, 0.10, sl))

        equity = balance + sum(lot * (close - e) / POINT for e, lot, _ in pos)
        min_equity = min(min_equity, equity)

        # 5) цель / аварийный выход по эквити на закрытии бара
        if equity >= BAL0 * 3.0:
            return dict(out="TARGET", bars=bar + 1, equity=equity,
                        max_pos=max_pos, min_equity=min_equity)
        if equity <= BAL0 * 0.6:
            return dict(out="DRAWDOWN", bars=bar + 1, equity=equity,
                        max_pos=max_pos, min_equity=min_equity)

        highs.append(high)

    final = balance + sum(lot * (price - e) / POINT for e, lot, _ in pos)
    return dict(out="HORIZON", bars=bars, equity=final,
                max_pos=max_pos, min_equity=min_equity)


def batch(name: str, n: int, **kw) -> dict:
    res = [simulate(s, **kw) for s in range(n)]
    c = Counter(r["out"] for r in res)
    dd = [r["bars"] for r in res if r["out"] == "DRAWDOWN"]
    row = dict(name=name, n=n,
               target=c["TARGET"] / n * 100,
               drawdown=c["DRAWDOWN"] / n * 100,
               horizon=c["HORIZON"] / n * 100,
               median_dd=statistics.median(dd) if dd else float("nan"),
               max_pos=max(r["max_pos"] for r in res),
               worst_min_eq=min(r["min_equity"] for r in res))
    print(f"{name:36s} n={n:5d}  цель {row['target']:5.1f}%  "
          f"DD-40% {row['drawdown']:5.1f}%  горизонт {row['horizon']:4.1f}%  "
          f"медиана до DD {row['median_dd']:5.0f} бар  "
          f"макс.поз {row['max_pos']}  худшая эквити {row['worst_min_eq']:.0f}")
    return row


def tail_no_sl(n: int = 5000, bars: int = 500) -> list[float]:
    """Движение против входа до включения трейлинга (пункты)."""
    adv = []
    for s in range(n):
        rnd = random.Random(10_000 + s)
        price = PX0
        worst = 0.0
        for _ in range(bars):
            price += rnd.gauss(0, SIGMA_BAR)
            worst = max(worst, (PX0 - price) / POINT)
            if price >= PX0 + BASE["trail"] * POINT:
                break
        adv.append(worst)
    return sorted(adv)


def exposure_table() -> None:
    lots = [0.10]
    while len(lots) < BASE["maxpos"]:
        lots.append(round(lots[-1] * BASE["mult"], 2))
    total = sum(lots)
    print(f"\nЛоты по шагам: {lots}")
    print(f"Суммарный лот пирамиды: {total:.2f}")
    for lev in (1000, 500, 200, 100):
        margin_cents = total * PX0 / lev * 100
        print(f"  плечо 1:{lev:4d} -> маржа {margin_cents:7.0f} центов "
              f"({margin_cents / BAL0 * 100:5.0f}% эквити {BAL0:.0f})")
    stop_cost = total * BASE["trail"] * POINT * 100
    print(f"Один общий трейлинг-стоп {BASE['trail']} п. на всю пирамиду: "
          f"{stop_cost:.0f} центов ({stop_cost / BAL0 * 100:.0f}% баланса)")


if __name__ == "__main__":
    print("=== Базовые и альтернативные конфигурации (одинаковая логика) ===")
    batch("v1.10 как есть", 3000, **BASE)
    batch("+ начальный SL 150 п.", 1500, **{**BASE, "initial_sl": 150})
    batch("+ начальный SL 300 п.", 1500, **{**BASE, "initial_sl": 300})
    batch("без пирамидинга (mult 1.0)", 1500, **{**BASE, "mult": 1.0})
    batch("трейлинг/шаг 300 п.", 1500, **{**BASE, "trail": 300, "step": 300})
    batch("трейлинг/шаг 300 + SL 150", 1500,
          **{**BASE, "trail": 300, "step": 300, "initial_sl": 150})

    print("\n=== Хвост без начального SL (пункты против входа) ===")
    adv = tail_no_sl()
    for q in (0.50, 0.75, 0.90, 0.95, 0.99):
        v = adv[int(q * len(adv)) - 1]
        print(f"  p{q * 100:.0f} = {v:6.0f} п.  -> {v:6.0f} центов на 1.00 лот, "
              f"{v * 2.42:7.0f} центов на пирамиде 2.42 лота")

    exposure_table()

    print("\n=== Единые параметры модели ===")
    print(f"  PX0={PX0}, POINT={POINT}, SIGMA_BAR={SIGMA_BAR:.4f}, BAL0={BAL0}, "
          f"SPREAD_PTS={SPREAD_PTS}, LOOKBACK={LOOKBACK}")
    print(f"  BASE={BASE}")
