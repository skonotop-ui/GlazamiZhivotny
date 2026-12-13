#!/usr/bin/env python3
"""Анализ выгрузки 0005: основная метрика «сумма pnl / сумма риска».

Замороженные параметры (менять нельзя после первого прогона):
  * серия: позиции сортируются по t_open_msc; новая серия начинается, когда
    позиция открывается позже максимального времени закрытия текущей корзины;
  * блок: календарная неделя (ISO) открытия серии;
  * статистика: отношение сумм, блочный бутстреп по блокам;
  * ресэмплов 20000, seed 20260101, интервал перцентильный 95%;
  * риск позиции: лот × SL × стоимость пункта, переведённая в EUR по курсу
    (EURUSD — цена входа сделки, GBPJPY — фиксированный EURJPY из аргумента);
  * MDE = (z0.975 + z0.80) × SE(бутстреп) = 2.8016 × SE.

Правило решения: «положительное ожидание доказано», если отношение > 0 и
блочный интервал не содержит ноль. Иначе — «не доказано».

Использование:
  python3 tools/analyse_runs.py FILE.csv --eurjpy 183.2 [--sl 150]
                            [--exclude-eot] [--resamples 20000] [--seed 20260101]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import random
import statistics
import sys

RESAMPLES = 20000
SEED = 20260101
Z_975, Z_80 = 1.959964, 0.841621
POINT = {"EURUSD": 0.00001, "GBPJPY": 0.001, "XAUUSD": 0.01}
CONTRACT = {"EURUSD": 100000, "GBPJPY": 100000, "XAUUSD": 100}
QUOTE = {"EURUSD": "USD", "GBPJPY": "JPY", "XAUUSD": "USD"}
EPOCH_WEEK = dt.date(2020, 1, 6)          # понедельник; ключ недели = (дата-эпоха)//7


def parse(path: str) -> tuple[dict, dict, list[dict]]:
    meta, check, rows, header = {}, {}, [], None
    with open(path, encoding="cp1251", newline="") as f:
        for r in csv.reader(f, delimiter=";"):
            if not r:
                continue
            if r[0] == "meta":
                meta[r[1]] = r[2]
            elif r[0] == "check":
                check = dict(zip(r[1::2], r[2::2]))
            elif r[0] == "pos_id":
                header = [h.strip() for h in r]
            elif header:
                rows.append(dict(zip(header, r)))
    if header is None:
        sys.exit("в файле нет строки pos_id — это не выгрузка 0005")
    return meta, check, rows


def series_of(rows: list[dict]) -> list[list[dict]]:
    """Серия = корзина: пока позиции перекрываются по времени, это одна серия."""
    ordered = sorted(rows, key=lambda r: int(r["t_open_msc"]))
    out: list[list[dict]] = []
    cur: list[dict] = []
    max_close = 0
    for r in ordered:
        open_msc = int(r["t_open_msc"])
        if cur and open_msc > max_close:
            out.append(cur)
            cur = []
        cur.append(r)
        max_close = max(max_close, int(r["t_close_msc"]))
    if cur:
        out.append(cur)
    return out


def risk_eur(row: dict, symbol: str, sl: float, eurjpy: float) -> float:
    lot = float(row["volume"])
    pts_value = lot * sl * POINT[symbol] * CONTRACT[symbol]
    if QUOTE[symbol] == "EUR":
        return pts_value
    if symbol == "EURUSD":                      # цена входа = курс EUR/USD
        return pts_value / float(row["p_open"])
    if QUOTE[symbol] == "JPY":
        return pts_value / eurjpy
    raise SystemExit(f"нет правила перевода в EUR для {symbol}: задайте вручную")


def week_key(ts_msc: int) -> int:
    d = dt.datetime.utcfromtimestamp(ts_msc / 1000).date()
    return (d - EPOCH_WEEK).days // 7


def analyse(path: str, sl: float, eurjpy: float, exclude_eot: bool,
            resamples: int, seed: int) -> dict:
    meta, check, rows = parse(path)
    symbol = meta.get("symbol", "?")
    if symbol not in POINT:
        sys.exit(f"символ {symbol} не поддержан таблицей пунктов")
    if QUOTE[symbol] == "JPY" and eurjpy <= 0:
        sys.exit("для символа с котировкой JPY нужен --eurjpy (замороженный курс)")
    money_ok = check.get("money_ok")
    if money_ok != "1":
        sys.exit(f"самопроверка 0005 не пройдена (money_ok={money_ok}) — прогон не принимается")

    eot = [r for r in rows if r["eot"] == "1"]
    if exclude_eot:
        rows = [r for r in rows if r["eot"] != "1"]

    pnl = {id(r): float(r["profit"]) + float(r["commission"]) +
           float(r["swap"]) + float(r.get("fee") or 0) for r in rows}
    risk = {id(r): risk_eur(r, symbol, sl, eurjpy) for r in rows}

    series = series_of(rows)
    blocks: dict[int, list] = {}
    for s in series:
        blocks.setdefault(week_key(int(s[0]["t_open_msc"])), []).append(s)

    tot_pnl = sum(pnl[id(r)] for r in rows)
    tot_risk = sum(risk[id(r)] for r in rows)
    ratio = tot_pnl / tot_risk if tot_risk else float("nan")

    keys = sorted(blocks)
    rng = random.Random(seed)
    vals = []
    for _ in range(resamples):
        pick = [rng.choice(keys) for _ in keys]
        p = sum(pnl[id(r)] for k in pick for s in blocks[k] for r in s)
        t = sum(risk[id(r)] for k in pick for s in blocks[k] for r in s)
        if t > 0:
            vals.append(p / t)
    vals.sort()
    lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
    se = statistics.pstdev(vals)
    mde = (Z_975 + Z_80) * se

    proven = (lo > 0 and ratio > 0)
    return dict(symbol=symbol, rows=len(rows), eot=len(eot), series=len(series),
                blocks=len(keys), pnl=tot_pnl, risk=tot_risk, ratio=ratio,
                lo=lo, hi=hi, se=se, mde=mde, proven=proven,
                top3=sum(sorted((sum(pnl[id(r)] for r in s) for s in series),
                                reverse=True)[:3]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--sl", type=float, default=150.0)
    ap.add_argument("--eurjpy", type=float, default=0.0)
    ap.add_argument("--exclude-eot", action="store_true")
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    res = analyse(a.csv, a.sl, a.eurjpy, a.exclude_eot, a.resamples, a.seed)
    print(f"символ            : {res['symbol']}")
    print(f"позиций           : {res['rows']}  (end of test: {res['eot']})")
    print(f"серий / блоков    : {res['series']} / {res['blocks']}")
    print(f"сумма pnl, EUR    : {res['pnl']:+.2f}")
    print(f"сумма риска, EUR  : {res['risk']:.2f}")
    print(f"ОСНОВНАЯ МЕТРИКА  : {res['ratio']:+.4f}")
    print(f"блочный ДИ 95 %   : [{res['lo']:+.4f}; {res['hi']:+.4f}]")
    print(f"SE / MDE (80 %)   : {res['se']:.4f} / {res['mde']:.4f}")
    print(f"топ-3 серий       : {res['top3']:+.2f} EUR")
    print("ВЕРДИКТ           : " + ("положительное ожидание доказано"
                                    if res["proven"] else "не доказано"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
