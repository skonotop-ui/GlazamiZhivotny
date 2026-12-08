#!/usr/bin/env python3
"""Модель v2 денежной логики CentAccelerator_Pyramid v1.10 (синтетика).

НЕ БЭКТЕСТ: случайные блуждания, без реальных котировок, свопов, комиссий,
реквотов, проскальзывания, гэпов. Моделируются только правила управления
капиталом советника.

Изменения относительно v1 (по DEF-MODEL-01/03/06):
  * DEF-MODEL-01: начальный SL применяется к КАЖДОЙ позиции, включая доливки;
  * DEF-MODEL-03: моделируются обе ветки — BUY и SELL (канал с двух сторон);
  * DEF-MODEL-06: одинаковые n и одинаковые seed для всех сценариев
    (общие случайные числа), доверительные интервалы Уилсона.
Остающиеся упрощения (DEF-MODEL-02/04/05) перечислены в выводе и в отчёте.

Допущения (НЕ серверные факты; проверяются в Stage 1):
  XAUUSD cent: 1 лот = 1 oz, Point = 0.01 => 1 пункт на 1 лот = 1 цент
  баланс 1000 центов, половинный спред 15 п. на сторону, волатильность 1.2%/день.

Запуск: python3 audit/pyramid_model_v2.py
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter

PX0, POINT = 2400.0, 0.01
SIGMA_BAR = PX0 * 0.012 / (96 ** 0.5)
BAL0 = 1000.0
HALF_SPREAD = 15          # пунктов на сторону
LOOKBACK = 20
TARGET_MULT = 3.0
DD_FRAC = 0.40
N_PATHS = 3000

BASE = dict(trail=120, step=150, mult=1.30, maxpos=8,
            initial_sl=None, bars=2000)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half) * 100, min(1.0, centre + half) * 100)


def simulate(seed: int, *, trail: int = 120, step: int = 150,
             mult: float = 1.30, maxpos: int = 8,
             initial_sl: int | None = None, bars: int = 2000) -> dict:
    """Один путь. Позиции: (side, entry, lot, sl), side = +1 BUY / -1 SELL."""
    rnd = random.Random(seed)
    price = PX0
    highs: list[float] = []
    lows: list[float] = []
    pos: list[tuple[int, float, float, float]] = []
    balance = BAL0
    max_pos = 0
    min_equity = BAL0

    for bar in range(bars):
        close = price + rnd.gauss(0, SIGMA_BAR)
        wick = abs(rnd.gauss(0, SIGMA_BAR * 0.8))
        high, low = max(price, close) + wick, min(price, close) - wick
        price = close

        # 1) трейлинг по предыдущему бару (без заглядывания вперёд)
        if pos and highs:
            for i, (side, entry, lot, sl) in enumerate(pos):
                if side > 0 and highs[-1] - entry > trail * POINT:
                    cand = highs[-1] - trail * POINT
                    if cand > sl:
                        pos[i] = (side, entry, lot, cand)
                elif side < 0 and entry - lows[-1] > trail * POINT:
                    cand = lows[-1] + trail * POINT
                    if sl == 0.0 or cand < sl:
                        pos[i] = (side, entry, lot, cand)

        # 2) исполнение стопов по экстремумам текущего бара
        if pos:
            alive = []
            for side, entry, lot, sl in pos:
                hit = (sl > 0 and ((side > 0 and low <= sl) or
                                   (side < 0 and high >= sl)))
                if hit:
                    balance += lot * (sl - entry) / POINT * side
                else:
                    alive.append((side, entry, lot, sl))
            pos = alive

        # 3) пирамидинг в сторону прибыли; DEF-MODEL-01: SL на каждой позиции
        while pos and len(pos) < maxpos:
            side, last_entry, last_lot, _ = pos[-1]
            level = last_entry + side * step * POINT
            triggered = high >= level if side > 0 else low <= level
            if not triggered:
                break
            new_lot = round(last_lot * mult, 2)
            sl = 0.0
            if initial_sl:
                sl = level - side * initial_sl * POINT
            pos.append((side, level, new_lot, sl))
        max_pos = max(max_pos, len(pos))

        # 4) вход по пробою канала закрытием бара (половинный спред на сторону)
        if not pos and len(highs) >= LOOKBACK:
            if close > max(highs[-LOOKBACK:]):
                entry = close + HALF_SPREAD * POINT
                sl = entry - initial_sl * POINT if initial_sl else 0.0
                pos.append((1, entry, 0.10, sl))
            elif close < min(lows[-LOOKBACK:]):
                entry = close - HALF_SPREAD * POINT
                sl = entry + initial_sl * POINT if initial_sl else 0.0
                pos.append((-1, entry, 0.10, sl))

        equity = balance + sum(side * lot * (close - e) / POINT
                               for side, e, lot, _ in pos)
        min_equity = min(min_equity, equity)

        if equity >= BAL0 * TARGET_MULT:
            return dict(out="TARGET", bars=bar + 1, max_pos=max_pos,
                        min_equity=min_equity)
        if equity <= BAL0 * (1 - DD_FRAC):
            return dict(out="DRAWDOWN", bars=bar + 1, max_pos=max_pos,
                        min_equity=min_equity)

        highs.append(high)
        lows.append(low)

    final = balance + sum(side * lot * (price - e) / POINT
                          for side, e, lot, _ in pos)
    return dict(out="HORIZON", bars=bars, max_pos=max_pos, min_equity=final)


def batch(name: str, n: int = N_PATHS, **kw) -> dict:
    res = [simulate(s, **kw) for s in range(n)]
    c = Counter(r["out"] for r in res)
    dd_bars = [r["bars"] for r in res if r["out"] == "DRAWDOWN"]
    t_lo, t_hi = wilson(c["TARGET"], n)
    d_lo, d_hi = wilson(c["DRAWDOWN"], n)
    print(f"{name:34s} n={n}  цель {c['TARGET'] / n * 100:5.1f}% "
          f"[{t_lo:4.1f}–{t_hi:4.1f}]  DD {c['DRAWDOWN'] / n * 100:5.1f}% "
          f"[{d_lo:4.1f}–{d_hi:4.1f}]  горизонт {c['HORIZON'] / n * 100:4.1f}%  "
          f"медиана до DD {statistics.median(dd_bars) if dd_bars else float('nan'):5.0f}")
    return dict(name=name, n=n, target=c["TARGET"] / n * 100,
                target_ci=(t_lo, t_hi), drawdown=c["DRAWDOWN"] / n * 100,
                drawdown_ci=(d_lo, d_hi))


def tail_no_sl(n: int = 5000, bars: int = 500) -> list[float]:
    """Движение против входа до включения трейлинга (пункты), BUY-ветка."""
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
        margin = total * PX0 / lev * 100
        print(f"  плечо 1:{lev:4d} -> маржа {margin:7.0f} центов "
              f"({margin / BAL0 * 100:5.0f}% эквити {BAL0:.0f})")
    stop_cost = total * BASE["trail"] * POINT * 100
    print(f"Один общий стоп {BASE['trail']} п. на всю пирамиду: "
          f"{stop_cost:.0f} центов ({stop_cost / BAL0 * 100:.0f}% баланса)")


if __name__ == "__main__":
    print("=== Модель v2: одинаковые n и seed для всех сценариев ===")
    batch("v1.10 как есть", **BASE)
    batch("+ начальный SL 150 п. (каждая поз.)", **{**BASE, "initial_sl": 150})
    batch("+ начальный SL 300 п. (каждая поз.)", **{**BASE, "initial_sl": 300})
    batch("без пирамидинга (mult 1.0)", **{**BASE, "mult": 1.0})
    batch("трейлинг/шаг 300 п.", **{**BASE, "trail": 300, "step": 300})
    batch("трейлинг/шаг 300 + SL 150", **{**BASE, "trail": 300, "step": 300,
                                          "initial_sl": 150})

    print("\n=== Хвост без начального SL (пункты против входа, BUY) ===")
    adv = tail_no_sl()
    for q in (0.50, 0.75, 0.90, 0.95, 0.99):
        v = adv[int(q * len(adv)) - 1]
        print(f"  p{q * 100:.0f} = {v:6.0f} п. -> {v:6.0f} центов на 1.00 лот, "
              f"{v * 2.42:7.0f} центов на 2.42 лота")

    exposure_table()

    print("\n=== Упрощения, которые остаются (DEF-MODEL-02/04/05) ===")
    print("  * несколько доливок могут открыться в одном баре (реалистично")
    print("    при прохождении уровней ценой, но порядок high/low детерминирован);")
    print("  * нет стакана/Bid-Ask-исполнения, реквотов и проскальзывания;")
    print("  * трейлинг моделируется по барам, а EA работает по тикам.")
