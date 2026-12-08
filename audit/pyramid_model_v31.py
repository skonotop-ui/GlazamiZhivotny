#!/usr/bin/env python3
"""Модель v3.1.3 — v3.1.2 + исправление DEF-MODEL-34 (правило лотов).

DEF-MODEL-34. Объёмы ног формируются как в EA, функцией NormalizeLot:
умножение объёма ПОСЛЕДНЕЙ (уже нормализованной) ноги на множитель, затем
MathFloor по шагу лота, затем NormalizeDouble(lot,2), затем ограничения
MINLOT/MAXLOT. Раньше модель округляла (round) вместо отбрасывания (floor),
из-за чего пик пирамиды был 2.42 лота вместо 2.14 при шаге 0.01.

DEF-MODEL-34b. Денежные свойства счёта в MQL4 читаются AccountInfoDouble
(ACCOUNT_MARGIN, ACCOUNT_FREEMARGIN, ACCOUNT_MARGIN_LEVEL); OrderCalcProfit и
ACCOUNT_MARGIN_MODE — MQL5, в MQL4 их нет.

Модель v3.1.2 — v3.1.1 + исправления DEF-MODEL-30/31.

DEF-MODEL-30 (хронология). Позиции, существующие на момент открытия бара
(n_pre штук после обработки стопов), оцениваются по экстремумам этого бара.
Доливки и вход, открытые ВНУТРИ бара, оцениваются по своей цене входа, то есть
с нулевым PnL: бар не приписывает им ни прибыли, ни убытка, которые могли
возникнуть до их появления. Полноценно они участвуют с следующего бара.

DEF-MODEL-31 (зеркальный валидатор). mirror.csv содержит ВСЕ поля _rec,
валидатор сверяет каждое поле, а не семь.


DEF-MODEL-24 (денежная размерность). Параметр `point_value_cents` — это
размер контракта в унциях на 1.00 лот: pv = L_oz. Тогда
    PnL_cents = Δprice / point * lots * pv,
и 1.00 лота при Δprice = 1.00 USD/oz даёт 100 * L_oz центов. Значение 1.0
означает 1 лот = 1 oz — самый благоприятный для счёта вариант; у брокера
обычно 100 oz. Обе крайности вынесены в сценарии.

DEF-MODEL-25/29 (доливка через гэп). Если открытие бара уже за уровнем
доливки, исполнение идёт по open, а не по level.


Что изменено относительно v3:

  DEF-MODEL-17  гэп — это гэп ОТКРЫТИЯ: open[t] = close[t-1] + gap, а не
                добавка к close. Стоп, пробитый открытием, исполняется по
                open (плюс проскальзывание) — модель исполнения при гэпе
                реально проверяется.
  DEF-MODEL-19  единая модель Bid/Ask: mid ± half_spread. BUY входит по Ask и
                выходит по Bid; SELL входит по Bid и выходит по Ask. Стопы
                срабатывают по своей стороне (BUY — по Bid, SELL — по Ask).
                Пирамидальные входы тоже по Ask/Bid, а не по mid.
  DEF-MODEL-20  внутрибаровой DD: эквити считается и по Close, и по
                неблагоприятному экстремуму бара; порог −40 % проверяется по
                экстремуму (и цель — по благоприятному). Если в одном баре
                задеты и цель, и стоп — исход AMBIG, а не выдуманный порядок.
  DEF-MODEL-18  зеркальность выгружается в CSV (mirror.csv): проверяющий
                сверяет симметрию по данным, не импортируя модель.

Политики трейлинга (порядок внутри бара):
  prev       — трейлинг по предыдущему бару (после проверки стопов)
  adv_first  — сначала стоп по старому уровню, затем подтяжка по текущему бару
  fav_first  — сначала подтяжка по текущему бару, затем стоп (оптимистично)

Запуск:  python3 audit/pyramid_model_v31.py
Выход:   audit/results_v31/{paths.csv.gz,summary.json,loss_bound.csv,
                           mirror.csv,MANIFEST.md}
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import random
import statistics
import sys
from collections import Counter

CONFIG = dict(
    px0=2400.0,
    point=0.01,
    point_value_cents=1.0,   # = размер контракта в oz на 1.00 лот (DEF-MODEL-24)
    sigma_day=0.012,
    bars_per_day=96,
    half_spread_pts=15,
    commission_cents_lot=0.0,
    slip_pts=0.0,
    gap_prob=0.0,
    gap_sigma_pts=0.0,      # СКО гэпа открытия в пунктах (DEF-MODEL-17)
    reject_prob=0.0,
    policy="prev",
    intrabar=True,          # проверка DD/цели по экстремумам бара
    bal0=1000.0,
    lookback=20,
    target_mult=3.0,
    dd_frac=0.40,
    n_paths=3000,
    bars=2000,
    lot_step=0.01,          # MODE_LOTSTEP (DEF-MODEL-34)
    min_lot=0.10,           # MODE_MINLOT
    max_lot=100.0,          # MODE_MAXLOT
    boot_reps=4000,
    boot_seed=20261207,
)

SIGMA_BAR = CONFIG["px0"] * CONFIG["sigma_day"] / math.sqrt(CONFIG["bars_per_day"])
POLICIES = ("prev", "adv_first", "fav_first")


# ------------------------------------------------------------------ пути
def _unit_norm(rnd: random.Random, cache: list[float]) -> float:
    if cache:
        return cache.pop()
    u1 = rnd.random()
    u2 = rnd.random()
    if u1 <= 0.0:
        u1 = 1e-12
    r = math.sqrt(-2.0 * math.log(u1))
    th = 2.0 * math.pi * u2
    cache.append(r * math.sin(th))
    return r * math.cos(th)


def gen_path(seed: int, cfg=CONFIG):
    """OHLC с гэпом открытия (DEF-MODEL-17)."""
    rnd = random.Random(seed)
    cache: list[float] = []
    prev_close = cfg["px0"]
    path = []
    for _ in range(cfg["bars"]):
        gap = 0.0
        if cfg["gap_prob"] > 0.0 and rnd.random() < cfg["gap_prob"]:
            gap = _unit_norm(rnd, cache) * cfg["gap_sigma_pts"] * cfg["point"]
        o = prev_close + gap           # <-- гэп в OPEN, а не в CLOSE
        c = o + _unit_norm(rnd, cache) * SIGMA_BAR
        wick = abs(_unit_norm(rnd, cache)) * SIGMA_BAR * 0.8
        path.append((o, max(o, c) + wick, min(o, c) - wick, c))
        prev_close = c
    return path


def mirror_path(path, pivot=None):
    p0 = CONFIG["px0"] if pivot is None else pivot
    return [(2 * p0 - o, 2 * p0 - lo, 2 * p0 - hi, 2 * p0 - c)
            for (o, hi, lo, c) in path]


# ------------------------------------------------------------------ прогон
def simulate(path, cfg=CONFIG, *, trail=120, step=150, mult=1.30, maxpos=8,
             initial_sl=None, force_side=0, seed_for_noise=0,
             lot0=0.10) -> dict:
    # lot0 — размер первой ноги. Нужен для факторного эксперимента
    # DEF-MODEL-33: сравнение при сопоставимом размере позиции.
    pt, pv = cfg["point"], cfg["point_value_cents"]
    s = cfg["half_spread_pts"] * pt            # половина спреда, цена
    comm, slip = cfg["commission_cents_lot"], cfg["slip_pts"] * pt
    pol, ib = cfg["policy"], cfg["intrabar"]

    balance = cfg["bal0"]
    target = cfg["bal0"] * cfg["target_mult"]
    dd_level = cfg["bal0"] * (1.0 - cfg["dd_frac"])
    noise = random.Random(seed_for_noise + 10_000_000)

    pos = []            # [side, entry, lot, sl, opened_bar]
    prev_ext = None     # (bid_hi, ask_lo) предыдущего бара
    hist_hi, hist_lo = [], []
    max_pos, min_eq, min_eq_ib = 0, cfg["bal0"], cfg["bal0"]
    rejected, total_comm, spread_paid = 0, 0.0, 0.0
    max_same_bar = 0

    for bar, (o, hi, lo, c) in enumerate(path):
        a_o, a_hi, a_lo = o + s, hi + s, lo + s     # Ask
        b_o, b_hi, b_lo = o - s, hi - s, lo - s     # Bid
        b_c, a_c = c - s, c + s

        # --- уровни на момент открытия бара (до любых подтяжек)
        n_pre = 0
        levels_at_open = [p[3] for p in pos]

        # --- трейлинг (порядок зависит от политики)
        if pos and pol == "fav_first":
            _trail(pos, b_hi, a_lo, trail, pt)

        # --- исполнение стопов по своей стороне
        # Уровень, существовавший ДО этого бара, может быть пробит открытием
        # (гэп) — тогда исполнение по open. Уровень, подтянутый внутри бара
        # (fav_first), открытием пробит быть не может: open был раньше.
        if pos:
            alive, closed_now = [], 0
            for idx, (side, entry, lot, sl, opened) in enumerate(pos):
                sl_open = levels_at_open[idx]
                fill = None
                if sl != 0.0:
                    if side > 0:                     # BUY стоп — по Bid
                        if b_o <= sl_open:
                            fill = b_o               # гэп через уровень
                        elif b_lo <= sl:
                            fill = sl
                    else:                            # SELL стоп — по Ask
                        if a_o >= sl_open:
                            fill = a_o
                        elif a_hi >= sl:
                            fill = sl
                if fill is None:
                    alive.append([side, entry, lot, sl, opened])
                else:
                    fill -= side * slip
                    cst = comm * lot
                    pnl = side * (fill - entry) / pt * lot * pv
                    balance += pnl - cst
                    total_comm += cst
                    spread_paid += 2 * s / pt * lot * pv
                    closed_now += 1
            max_same_bar = max(max_same_bar, closed_now)
            pos = alive

        # DEF-MODEL-30: столько позиций существовало до событий этого бара
        n_pre = len(pos)

        # --- трейлинг для политик с отложенным обновлением
        if pos and prev_ext is not None:
            if pol == "prev":
                _trail(pos, prev_ext[0], prev_ext[1], trail, pt)
            elif pol == "adv_first":
                _trail(pos, b_hi, a_lo, trail, pt)

        # --- пирамидинг: вход по Ask (BUY) / Bid (SELL), не по mid
        while pos and len(pos) < maxpos:
            side, last_entry, last_lot = pos[-1][0], pos[-1][1], pos[-1][2]
            level = last_entry + side * step * pt
            # DEF-MODEL-25/29: открытие уже за уровнем -> исполнение по open
            if side > 0:
                if a_o >= level:
                    fill = a_o
                elif a_hi >= level:
                    fill = level
                else:
                    break
            else:
                if b_o <= level:
                    fill = b_o
                elif b_lo <= level:
                    fill = level
                else:
                    break
            if cfg["reject_prob"] > 0.0 and noise.random() < cfg["reject_prob"]:
                rejected += 1
                break
            pos.append([side, fill, normalize_lot(last_lot * mult,
                                                  cfg["lot_step"],
                                                  cfg["min_lot"],
                                                  cfg["max_lot"]),
                        fill - side * initial_sl * pt if initial_sl else 0.0,
                        bar])
        max_pos = max(max_pos, len(pos))

        # --- вход по пробою канала, исполнение по Ask/Bid
        if not pos and len(hist_hi) >= cfg["lookback"]:
            side = 0
            if c > max(hist_hi[-cfg["lookback"]:]):
                side = 1
            elif c < min(hist_lo[-cfg["lookback"]:]):
                side = -1
            if force_side and side != force_side:
                side = 0
            if side:
                if cfg["reject_prob"] > 0.0 and noise.random() < cfg["reject_prob"]:
                    rejected += 1
                else:
                    entry = c + side * s             # BUY по Ask, SELL по Bid
                    pos.append([side, entry,
                                normalize_lot(lot0, cfg["lot_step"],
                                              cfg["min_lot"], cfg["max_lot"]),
                                entry - side * initial_sl * pt if initial_sl else 0.0,
                                bar])

        hist_hi.append(hi)
        hist_lo.append(lo)
        prev_ext = (b_hi, a_lo)

        # --- эквити: по Close и по неблагоприятному экстремуму
        eq = balance + sum(_pnl(sd, e, lot, b_c if sd > 0 else a_c, pt, pv)
                           for sd, e, lot, _, _ in pos)
        # Позиции, открытые внутри этого бара (доливки, вход по Close), по
        # экстремумам бара не оцениваются: экстремумы сформировались до них.
        eq_worst = balance + sum(
            _pnl(sd, e, lot, b_lo if sd > 0 else a_hi, pt, pv)
            for i, (sd, e, lot, _, _) in enumerate(pos) if i < n_pre)
        eq_best = balance + sum(
            _pnl(sd, e, lot, b_hi if sd > 0 else a_lo, pt, pv)
            for i, (sd, e, lot, _, _) in enumerate(pos) if i < n_pre)
        min_eq = min(min_eq, eq)
        min_eq_ib = min(min_eq_ib, eq_worst if ib else eq)

        hit_t = eq_best >= target if ib else eq >= target
        hit_d = eq_worst <= dd_level if ib else eq <= dd_level
        if hit_t and hit_d:
            return _rec("AMBIG", bar + 1, max_pos, min_eq_ib, eq_worst, balance,
                        pos, rejected, total_comm, spread_paid, max_same_bar,
                        cfg, ambiguous=True)
        if hit_t:
            return _rec("TARGET", bar + 1, max_pos, min_eq_ib, eq_best if ib else eq,
                        balance, pos, rejected, total_comm, spread_paid,
                        max_same_bar, cfg)
        if hit_d:
            return _rec("DRAWDOWN", bar + 1, max_pos, min_eq_ib, eq_worst if ib else eq,
                        balance, pos, rejected, total_comm, spread_paid,
                        max_same_bar, cfg)

    c = path[-1][3]
    eq = balance + sum(_pnl(sd, e, lot, c - s if sd > 0 else c + s, pt, pv)
                       for sd, e, lot, _, _ in pos)
    return _rec("HORIZON", len(path), max_pos, min_eq_ib, eq, balance, pos,
                rejected, total_comm, spread_paid, max_same_bar, cfg)


def normalize_lot(lot, step, minlot, maxlot):
    """Точное воспроизведение NormalizeLot() из EA (DEF-MODEL-34).

    Порядок операций как в MQL4-коде:
      lot = MathFloor(lot / step) * step;
      lot = NormalizeDouble(lot, 2);
      if (lot < minLot) lot = minLot;
      if (lot > maxLot) lot = maxLot;
    Округление вниз, а не к ближайшему. Плавающая точка воспроизводится
    так же, как в терминале: math.floor от того же double.
    """
    if step <= 0:
        step = 0.01
    lot = math.floor(lot / step) * step
    lot = round(lot, 2)
    if lot < minlot:
        lot = minlot
    if lot > maxlot:
        lot = maxlot
    return lot


def _pnl(side, entry, lot, price, pt, pv):
    return side * (price - entry) / pt * lot * pv


def _trail(pos, bid_hi, ask_lo, trail, pt):
    """Подтяжка по своей стороне: BUY по Bid-high, SELL по Ask-low."""
    for p in pos:
        side, entry, sl = p[0], p[1], p[3]
        if side > 0:
            if bid_hi - entry > trail * pt:
                cand = bid_hi - trail * pt
                if cand > sl:
                    p[3] = cand
        else:
            if entry - ask_lo > trail * pt:
                cand = ask_lo + trail * pt
                if sl == 0.0 or cand < sl:
                    p[3] = cand


def _rec(out, bars, max_pos, min_eq, final_eq, bal, pos, rejected, comm,
         spread_paid, max_same_bar, cfg, ambiguous=False):
    target = cfg["bal0"] * cfg["target_mult"]
    dd_level = cfg["bal0"] * (1.0 - cfg["dd_frac"])
    return dict(
        out=out, bars=bars, max_pos=max_pos, min_equity=min_eq,
        final_equity=final_eq, final_balance=bal,
        open_legs=len(pos), open_lots=round(sum(p[2] for p in pos), 2),
        floating_open=final_eq - bal, realized=bal - cfg["bal0"],
        commission=comm, spread_paid=spread_paid, rejected=rejected,
        max_legs_one_bar=max_same_bar, ambiguous=ambiguous,
        dist_to_target=target - final_eq, dist_to_dd=final_eq - dd_level,
    )


def run_one(path, cfg, **kw):
    return simulate(path, cfg, **kw)


# ------------------------------------------------------------- статистика
def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h) * 100, min(1.0, c + h) * 100)


def pctl(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_diff(a, b, reps, seed):
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / len(d)
    rnd = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n
                   for _ in range(reps))
    return m, pctl(means, 0.025), pctl(means, 0.975)


# ------------------------------------------------------------- сценарии
BASE = dict(trail=120, step=150, mult=1.30, maxpos=8, initial_sl=None)
STRESS = dict(slip_pts=20, gap_prob=0.002, gap_sigma_pts=120,
              commission_cents_lot=2.0, reject_prob=0.02)
HARD_GAP = dict(slip_pts=50, gap_prob=0.01, gap_sigma_pts=240,
                commission_cents_lot=2.0, reject_prob=0.02)

SCENARIOS = [
    ("v1.10 как есть", {}, {}),
    ("+ SL 150 на каждой ноге", dict(initial_sl=150), {}),
    ("+ SL 300 на каждой ноге", dict(initial_sl=300), {}),
    ("доли равного размера (mult 1.0)", dict(mult=1.0), {}),
    ("без пирамидинга (maxpos 1)", dict(maxpos=1), {}),
    ("без пирамидинга + SL 150", dict(maxpos=1, initial_sl=150), {}),
    ("трейлинг/шаг 300", dict(trail=300, step=300), {}),
    ("трейлинг/шаг 300 + SL 150", dict(trail=300, step=300, initial_sl=150), {}),
    ("SL 150 + издержки/гэпы", dict(initial_sl=150), dict(STRESS)),
    ("v1.10 + издержки/гэпы", {}, dict(STRESS)),
    ("SL 150 + жёсткий гэп", dict(initial_sl=150), dict(HARD_GAP)),
    ("SL 150, контракт 0.5 oz/лот", dict(initial_sl=150),
     dict(point_value_cents=0.5)),
    ("SL 150, контракт 2 oz/лот", dict(initial_sl=150),
     dict(point_value_cents=2.0)),
    ("SL 150, контракт 10 oz/лот", dict(initial_sl=150),
     dict(point_value_cents=10.0)),
    ("SL 150, контракт 100 oz/лот", dict(initial_sl=150),
     dict(point_value_cents=100.0)),
    ("шаг лота 0.1 (пирамида 0.8)", {}, dict(lot_step=0.1)),
    ("шаг лота 0.1 + SL 150", dict(initial_sl=150), dict(lot_step=0.1)),
]


def run_cell(name, sp, ov, policy, paths, n, intrabar=None):
    cfg = dict(CONFIG)
    cfg.update(ov)
    cfg["policy"] = policy
    if intrabar is not None:
        cfg["intrabar"] = intrabar
    return [run_one(paths[i], cfg, seed_for_noise=i, **{**BASE, **sp})
            for i in range(n)]


def summarise(recs, n):
    c = Counter(r["out"] for r in recs)
    dd_bars = [r["bars"] for r in recs if r["out"] == "DRAWDOWN"]
    hor = [r for r in recs if r["out"] == "HORIZON"]
    eq = [r["final_equity"] for r in hor]
    return dict(
        n=n, target=c["TARGET"], target_pct=c["TARGET"] / n * 100,
        target_ci=wilson(c["TARGET"], n),
        drawdown=c["DRAWDOWN"], drawdown_pct=c["DRAWDOWN"] / n * 100,
        drawdown_ci=wilson(c["DRAWDOWN"], n),
        horizon=c["HORIZON"], horizon_pct=c["HORIZON"] / n * 100,
        horizon_ci=wilson(c["HORIZON"], n),
        ambiguous=c["AMBIG"], ambiguous_pct=c["AMBIG"] / n * 100,
        dd_median_bars=statistics.median(dd_bars) if dd_bars else None,
        censoring=dict(
            n=len(hor),
            with_open=sum(1 for r in hor if r["open_legs"] > 0),
            with_open_pct=sum(1 for r in hor if r["open_legs"] > 0) / len(hor) * 100
            if hor else 0.0,
            equity_p10=pctl(eq, 0.10), equity_p50=pctl(eq, 0.50),
            equity_p90=pctl(eq, 0.90),
            in_profit_pct=sum(1 for r in hor if r["final_equity"] > CONFIG["bal0"])
            / len(hor) * 100 if hor else 0.0,
        ),
        costs=dict(commission=round(sum(r["commission"] for r in recs), 2),
                   spread=round(sum(r["spread_paid"] for r in recs), 2),
                   rejected=sum(r["rejected"] for r in recs)),
        exec_diag=dict(max_legs_one_bar=max(r["max_legs_one_bar"] for r in recs)),
    )


def peak_lots(mult=1.30, maxpos=8, cfg=CONFIG, lot0=0.10):
    """Пиковый объём пирамиды по правилу EA (DEF-MODEL-34)."""
    total, lot = 0.0, normalize_lot(lot0, cfg["lot_step"], cfg["min_lot"],
                                    cfg["max_lot"])
    for _ in range(maxpos):
        total += lot
        lot = normalize_lot(lot * mult, cfg["lot_step"], cfg["min_lot"],
                            cfg["max_lot"])
    return round(total, 4)


def dimension_table():
    """DEF-MODEL-24: сколько движения цены съедает 40 % счёта.

    PnL_центов = Δprice / point * lots * L_oz  (point = 0.01)
    порог: PnL = 0.40 * 1000 = 400 центов
    => Δprice = 400 * point / (lots * L_oz)
    """
    peak = peak_lots()
    rows = []
    for lots in (0.10, 1.00, peak):
        for l_oz in (0.5, 1.0, 2.0, 10.0, 100.0):
            d_px = 0.40 * CONFIG["bal0"] * CONFIG["point"] / (lots * l_oz)
            rows.append(dict(lots=lots, lot_oz=l_oz, d_price_usd=round(d_px, 6),
                             d_pct_of_2400=round(d_px / CONFIG["px0"] * 100, 6),
                             notional_usd=round(lots * l_oz * CONFIG["px0"], 2)))
    return rows


def loss_bound():
    lots, l = [], normalize_lot(0.10, CONFIG["lot_step"], CONFIG["min_lot"],
                                CONFIG["max_lot"])
    for _ in range(8):
        lots.append(l)
        l = normalize_lot(l * 1.30, CONFIG["lot_step"], CONFIG["min_lot"],
                          CONFIG["max_lot"])
    total = round(sum(lots), 2)
    rows = []
    for sl_pts in (150, 300):
        for slip in (0, 5, 20, 50, 100):
            for comm in (0.0, 2.0):
                loss = sum(lot * (sl_pts + slip) * CONFIG["point_value_cents"]
                           for lot in lots) + comm * total
                rows.append(dict(sl=sl_pts, slip=slip, commission_per_lot=comm,
                                 loss_cents=round(loss, 2),
                                 loss_pct_of_1000=round(loss / 10, 2)))
    return lots, total, rows


# DEF-MODEL-31: все поля результата, а не подмножество
MIRROR_FIELDS = ["out", "bars", "max_pos", "min_equity", "final_equity",
                 "final_balance", "open_legs", "open_lots", "floating_open",
                 "realized", "commission", "spread_paid", "rejected",
                 "max_legs_one_bar", "dist_to_target", "dist_to_dd"]

COLS = ["scenario", "policy", "intrabar", "seed", "out", "bars", "max_pos",
        "min_equity", "final_equity", "final_balance", "open_legs", "open_lots",
        "floating_open", "realized", "commission", "spread_paid", "rejected",
        "max_legs_one_bar", "dist_to_target", "dist_to_dd"]


def row_of(scen, pol, ib, seed, r):
    return [scen, pol, ib, seed, r["out"], r["bars"], r["max_pos"],
            round(r["min_equity"], 2), round(r["final_equity"], 2),
            round(r["final_balance"], 2), r["open_legs"], r["open_lots"],
            round(r["floating_open"], 2), round(r["realized"], 2),
            round(r["commission"], 2), round(r["spread_paid"], 2),
            r["rejected"], r["max_legs_one_bar"],
            round(r["dist_to_target"], 2), round(r["dist_to_dd"], 2)]


def write_all(rows, mirror_rows, summary, paired, sens, lots, total, lb,
              dim):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v31")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "paths.csv.gz"), "wb") as fh:
        gz = gzip.GzipFile(filename="paths.v31.csv", mode="wb", fileobj=fh, mtime=0)
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(COLS)
            w.writerows(rows)
    with open(os.path.join(out, "mirror.csv"), "wb") as fh:
        gz = gzip.GzipFile(filename="mirror.v31.csv", mode="wb", fileobj=fh,
                           mtime=0)
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["seed", "arm"] + MIRROR_FIELDS)
            w.writerows(mirror_rows)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(config=CONFIG, sigma_bar=SIGMA_BAR, scenarios=summary,
                       paired_vs_base=paired, policy_sensitivity=sens,
                       lot_ladder=lots, lot_total=total, loss_bound=lb,
                       dimensions=dim),
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "loss_bound.csv"), "w", encoding="utf-8") as f:
        f.write("sl_pts,slip_pts,commission_per_lot,loss_cents,loss_pct_of_1000\n")
        for r in lb:
            f.write(f"{r['sl']},{r['slip']},{r['commission_per_lot']},"
                    f"{r['loss_cents']},{r['loss_pct_of_1000']}\n")
    files = ["paths.csv.gz", "mirror.csv", "summary.json", "loss_bound.csv"]
    lines = ["# Манифест артефактов модели v3.1", "",
             f"* python: {sys.version.split()[0]} ({platform.platform()})",
             "* команда: `python3 audit/pyramid_model_v31.py`",
             f"* n={CONFIG['n_paths']} путей на ячейку, seeds 0.."
             f"{CONFIG['n_paths'] - 1}, bars={CONFIG['bars']}",
             f"* политика: `{CONFIG['policy']}`, внутрибаровой DD: "
             f"{CONFIG['intrabar']}", "",
             "| файл | байт | sha256 |", "|---|---|---|"]
    for fn in files:
        p = os.path.join(out, fn)
        lines.append(f"| `results_v31/{fn}` | {os.path.getsize(p)} | "
                     f"`{hashlib.sha256(open(p, 'rb').read()).hexdigest()}` |")
    open(os.path.join(out, "MANIFEST.md"), "w", encoding="utf-8").write(
        "\n".join(lines) + "\n")
    return out


def main():
    n = CONFIG["n_paths"]
    print("=== Модель v3.1 (bid/ask, гэпы открытия, внутрибаровой DD) ===")
    print(f"n={n} bars={CONFIG['bars']} sigma_bar={SIGMA_BAR:.4f} "
          f"policy={CONFIG['policy']} intrabar={CONFIG['intrabar']}\n")
    paths = [gen_path(s) for s in range(n)]

    results, summary, rows = {}, {}, []
    for name, sp, ov in SCENARIOS:
        recs = run_cell(name, sp, ov, CONFIG["policy"], paths, n)
        results[name] = recs
        summary[name] = summarise(recs, n)
        rows += [row_of(name, CONFIG["policy"], CONFIG["intrabar"], s, r)
                 for s, r in enumerate(recs)]

    print(f"{'сценарий':30s} {'цель %':>16s} {'DD %':>16s} {'гориз.':>7s} "
          f"{'AMBIG':>6s} {'мед.DD':>7s}")
    for name, v in summary.items():
        t0, t1 = v["target_ci"]
        d0, d1 = v["drawdown_ci"]
        print(f"{name:30s} {v['target_pct']:5.1f} [{t0:4.1f}–{t1:4.1f}] "
              f"{v['drawdown_pct']:5.1f} [{d0:4.1f}–{d1:4.1f}] "
              f"{v['horizon_pct']:6.1f}% {v['ambiguous_pct']:5.1f} "
              f"{(v['dd_median_bars'] or float('nan')):7.0f}")

    base = SCENARIOS[0][0]
    paired = {}
    for name, recs in results.items():
        if name == base:
            continue
        bt = [1.0 if r["out"] == "TARGET" else 0.0 for r in results[base]]
        at = [1.0 if r["out"] == "TARGET" else 0.0 for r in recs]
        bd = [1.0 if r["out"] == "DRAWDOWN" else 0.0 for r in results[base]]
        ad = [1.0 if r["out"] == "DRAWDOWN" else 0.0 for r in recs]
        mt, lt, ht = paired_diff(at, bt, CONFIG["boot_reps"], CONFIG["boot_seed"])
        md, ld, hd = paired_diff(ad, bd, CONFIG["boot_reps"], CONFIG["boot_seed"] + 1)
        bt2 = sum(1 for x, y in zip(at, bt) if x and not y)
        ct2 = sum(1 for x, y in zip(at, bt) if y and not x)
        bd2 = sum(1 for x, y in zip(ad, bd) if x and not y)
        cd2 = sum(1 for x, y in zip(ad, bd) if y and not x)
        paired[name] = dict(
            target_diff_pp=mt * 100, target_ci=(lt * 100, ht * 100),
            target_p=mcnemar_exact(bt2, ct2),
            dd_diff_pp=md * 100, dd_ci=(ld * 100, hd * 100),
            dd_p=mcnemar_exact(bd2, cd2))

    print("\n=== парная разница против базы, п.п. [95 % ДИ] ===")
    for name, p in paired.items():
        print(f"{name:30s} Δцель {p['target_diff_pp']:+5.1f} "
              f"[{p['target_ci'][0]:+5.1f};{p['target_ci'][1]:+5.1f}] "
              f"p={p['target_p']:.1e}  ΔDD {p['dd_diff_pp']:+5.1f} "
              f"[{p['dd_ci'][0]:+5.1f};{p['dd_ci'][1]:+5.1f}] p={p['dd_p']:.1e}")

    print("\n=== чувствительность: политика трейлинга и внутрибаровой DD ===")
    sens = {}
    for name, sp, ov in (SCENARIOS[0], SCENARIOS[1]):
        sens[name] = {}
        for pol in POLICIES:
            if pol == CONFIG["policy"]:
                continue          # ячейка уже в основной таблице
            recs = run_cell(name, sp, ov, pol, paths, n)
            v = summarise(recs, n)
            sens[name][pol] = dict(target_pct=v["target_pct"],
                                   drawdown_pct=v["drawdown_pct"],
                                   horizon_pct=v["horizon_pct"],
                                   ambiguous_pct=v["ambiguous_pct"])
            rows += [row_of(name, pol, CONFIG["intrabar"], s, r)
                     for s, r in enumerate(recs)]
            print(f"{name[:28]:28s} {pol:10s} цель {v['target_pct']:5.1f}% "
                  f"DD {v['drawdown_pct']:5.1f}% горизонт {v['horizon_pct']:5.1f}%")
        for ib in (False,):
            recs = run_cell(name, sp, ov, CONFIG["policy"], paths, n, intrabar=ib)
            v = summarise(recs, n)
            sens[name][f"intrabar={ib}"] = dict(
                target_pct=v["target_pct"], drawdown_pct=v["drawdown_pct"],
                horizon_pct=v["horizon_pct"], ambiguous_pct=v["ambiguous_pct"])
            rows += [row_of(name, CONFIG["policy"], ib, s, r)
                     for s, r in enumerate(recs)]
            print(f"{name[:28]:28s} {'DD по Close':10s} цель "
                  f"{v['target_pct']:5.1f}% DD {v['drawdown_pct']:5.1f}% "
                  f"горизонт {v['horizon_pct']:5.1f}%")

    # --- зеркальность выгружается в данные (DEF-MODEL-18)
    print("\n=== зеркальность: данные выгружены в mirror.csv ===")
    mirror_rows = []
    for s in range(1000):
        p = gen_path(s)
        a = run_one(p, dict(CONFIG), force_side=1, seed_for_noise=s, **BASE)
        b = run_one(mirror_path(p), dict(CONFIG), force_side=-1,
                    seed_for_noise=s, **BASE)
        for arm, r in (("buy", a), ("sell_mirror", b)):
            mirror_rows.append([s, arm] + [r[k] for k in MIRROR_FIELDS])
    bad = sum(1 for i in range(0, len(mirror_rows), 2)
              if mirror_rows[i][2:] != mirror_rows[i + 1][2:])
    print(f"  путей 1000, расхождений {bad}")

    lots, total, lb = loss_bound()
    dim = dimension_table()
    print("\n=== DEF-MODEL-24: движение цены, съедающее 40 % (400 центов) ===")
    for r in dim:
        if r["lots"] in (0.10, 2.42):
            print(f"  лоты {r['lots']:4.2f} × {r['lot_oz']:5.1f} oz = "
                  f"{r['notional_usd']:9.0f} USD ноционала: "
                  f"{r['d_price_usd']:8.4f} USD/oz = {r['d_pct_of_2400']:7.4f} %")
    out = write_all(rows, mirror_rows, summary, paired, sens, lots, total, lb, dim)
    print(f"\nАртефакты: {out}/  строк: {len(rows)}")


if __name__ == "__main__":
    main()
