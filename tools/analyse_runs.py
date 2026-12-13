#!/usr/bin/env python3
"""Анализ выгрузки 0005: основная метрика «сумма pnl / сумма риска».

Замороженные параметры (менять нельзя после первого прогона):
  * серия: позиции сортируются по t_open_msc; новая серия начинается, когда
    позиция открывается не раньше максимального времени закрытия корзины;
  * блок: календарная неделя (ISO) открытия серии;
  * статистика: отношение сумм, блочный бутстреп по блокам;
  * ресэмплов 20000, seed 20260101, интервал перцентильный 95%;
  * размер пункта и контракт берутся из meta (symbol_point, contract_size),
    зашитая таблица — только резерв с предупреждением;
  * риск позиции: лот × SL × пункт × контракт, переведённый в EUR
    (EURUSD — цена входа сделки, JPY-котировка — курс из --eurjpy);
  * MDE = (z0.975 + z0.80) × SE(бутстреп) = 2.8016 × SE.

Три исхода (редакция 10):
  * верхняя граница < 0  -> отрицательное ожидание доказано, испытание закрывается;
  * интервал включает 0  -> не доказано, торговли нет;
  * нижняя граница > 0   -> положительно для этого года, только проверка вперёд.

Курс --eurjpy масштабирует только знаменатель риска: знак отношения, вопрос
«содержит ли интервал ноль» и отношение MDE к порогу издержек от него не зависят.

Использование:
  python3 tools/analyse_runs.py FILE.csv --eurjpy 183.2 --window-end 2026.12.10
      [--sl 150] [--exclude-eot] [--resamples 20000] [--seed 20260101]
      [--skip-acceptance]   # только проверка формата, вердикт не выносится
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import random
import statistics
import sys

RESAMPLES = 20000
SEED = 20260101
Z_975, Z_80 = 1.959964, 0.841621
EPOCH_WEEK = dt.date(2020, 1, 6)      # понедельник; ключ недели = (дата-эпоха)//7

# резерв, если в meta нет параметров символа
POINT_FALLBACK = {"EURUSD": 0.00001, "GBPJPY": 0.001, "XAUUSD": 0.01}
CONTRACT_FALLBACK = {"EURUSD": 100000, "GBPJPY": 100000, "XAUUSD": 100}
QUOTE = {"EURUSD": "USD", "GBPJPY": "JPY", "XAUUSD": "USD"}

# приёмка прогона: все замороженные параметры, а не только три флага.
# MaxOrders различается у 1a (8) и 1b (5), поэтому передаётся аргументом.
EXPECT = {
    "MaxDrawdownPercent": 0.0,
    "UseEquityTarget": 0,
    "LotMultiplier": 1.0,
    "StartLot": 0.10,
    "StepPoints": 150,
    "TrailingStop": 120,
    "TrailingStepPoints": 20,
    "InitialStopLossPoints": 150,
    "BreakoutPeriod": 20,
}


def parse(path: str) -> tuple[dict, dict, list[dict]]:
    meta, check, rows, header = {}, {}, [], None
    with open(path, encoding="cp1251", errors="replace", newline="") as f:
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


def kv(payload: str) -> dict:
    out = {}
    for part in payload.split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def acceptance(meta: dict, check: dict, a) -> list[str]:
    """Возвращает список нарушений приёмки. Пустой список — прогон принят."""
    bad = []
    if check.get("money_ok") != "1":
        bad.append(f"самопроверка 0005 не пройдена (money_ok={check.get('money_ok')})")
    flags = kv(meta.get("run_flags", ""))
    inputs = kv(meta.get("inputs", ""))
    for name, want in EXPECT.items():
        src = inputs if name in inputs else flags if name in flags else None
        if src is None:
            bad.append(f"в шапке нет {name} — приёмку не проверить")
            continue
        try:
            got = float(src[name])
        except ValueError:
            bad.append(f"{name} не число: {src[name]}")
            continue
        if abs(got - float(want)) > 1e-9:
            bad.append(f"{name}={got}, требуется {want}")
    # MaxOrders различается у 1a и 1b
    if "MaxOrders" not in inputs:
        bad.append("в шапке нет MaxOrders — приёмку не проверить")
    elif a.max_orders is not None and float(inputs["MaxOrders"]) != float(a.max_orders):
        bad.append(f"MaxOrders={inputs['MaxOrders']}, для этого прогона требуется {a.max_orders}")
    cur = meta.get("account_currency", "")
    if cur != "EUR":
        bad.append(f"валюта счёта {cur}, требуется EUR")
    dep = meta.get("stat_initial_deposit", "")
    try:
        if abs(float(dep) - a.deposit) > 0.01:
            bad.append(f"депозит {dep}, требуется {a.deposit:.2f}")
    except ValueError:
        bad.append("в шапке нет stat_initial_deposit")
    if not a.window_end:
        bad.append("не задан --window-end: критерий 'дошёл до конца окна' не проверить")
    else:
        # окно может кончаться в выходные, тогда последний тик на 1-3 дня раньше
        end_raw = meta.get("model_time_end", "")[:10].replace(".", "-")
        try:
            end = dt.date.fromisoformat(end_raw)
            limit = dt.date.fromisoformat(a.window_end) - dt.timedelta(days=3)
        except ValueError:
            bad.append(f"не разобрать даты: model_time_end={end_raw}, window_end={a.window_end}")
            end = limit = None
        if end and limit and end < limit:
            bad.append(f"прогон окончился {end}, окно до {a.window_end} "
                       f"(допуск 3 дня) — не дошёл до конца")
    return bad


def resolve_sl(meta: dict, a) -> tuple[float | None, str | None]:
    """SL берётся из шапки прогона: --sl не должен подменять его молча."""
    inputs = kv(meta.get("inputs", ""))
    if "InitialStopLossPoints" not in inputs:
        return None, "в шапке нет InitialStopLossPoints — риск в знаменателе не посчитать"
    try:
        v = float(inputs["InitialStopLossPoints"])
    except ValueError:
        return None, f"InitialStopLossPoints не число: {inputs['InitialStopLossPoints']}"
    if a.sl is not None and abs(a.sl - v) > 1e-9:
        return None, f"--sl={a.sl} не совпадает с InitialStopLossPoints={v} из прогона"
    return v, None


def series_of(rows: list[dict]) -> list[list[dict]]:
    """Серия = корзина: пока позиции перекрываются по времени, это одна серия.

    Граница — `>=`: вход ровно в миллисекунду закрытия последней позиции
    открывает новую серию. Доливка при непустой корзине склеивание сохраняет,
    потому что max_close у неё позже момента входа.
    """
    ordered = sorted(rows, key=lambda r: int(r["t_open_msc"]))
    out: list[list[dict]] = []
    cur: list[dict] = []
    max_close = -1
    for r in ordered:
        open_msc = int(r["t_open_msc"])
        if cur and open_msc >= max_close:
            out.append(cur)
            cur = []
            max_close = -1
        cur.append(r)
        max_close = max(max_close, int(r["t_close_msc"]))
    if cur:
        out.append(cur)
    return out


def risk_eur(row: dict, symbol: str, sl: float, point: float,
             contract: float, eurjpy: float) -> float:
    v = float(row["volume"]) * sl * point * contract
    quote = QUOTE.get(symbol, "")
    if quote == "EUR":
        return v
    if symbol == "EURUSD":
        return v / float(row["p_open"])       # цена входа = курс EUR/USD
    if quote == "JPY" or symbol.endswith("JPY"):
        return v / eurjpy
    raise SystemExit(f"нет правила перевода в EUR для {symbol}")


def week_key(ts_msc: int) -> int:
    d = dt.datetime.utcfromtimestamp(ts_msc / 1000).date()
    return (d - EPOCH_WEEK).days // 7


def analyse(path: str, sl: float, eurjpy: float, exclude_eot: bool,
            resamples: int, seed: int, a) -> dict:
    meta, check, rows = parse(path)
    symbol = meta.get("symbol", "?")
    if symbol not in QUOTE:
        sys.exit(f"символ {symbol} не поддержан таблицей перевода в EUR")

    if "symbol_point" in meta and "contract_size" in meta:
        point = float(meta["symbol_point"])
        contract = float(meta["contract_size"])
        src = "из meta"
    else:
        point = POINT_FALLBACK[symbol]
        contract = CONTRACT_FALLBACK[symbol]
        src = "РЕЗЕРВ из таблицы (в файле нет параметров символа)"
        print("ВНИМАНИЕ: параметры символа взяты из таблицы, а не из файла", file=sys.stderr)

    if (QUOTE[symbol] == "JPY") and eurjpy <= 0:
        sys.exit("для символа с котировкой JPY нужен --eurjpy (замороженный курс)")

    eot = [r for r in rows if r["eot"] == "1"]
    if exclude_eot:
        rows = [r for r in rows if r["eot"] != "1"]

    pnl = {id(r): float(r["profit"]) + float(r["commission"]) +
           float(r["swap"]) + float(r.get("fee") or 0) for r in rows}
    risk = {id(r): risk_eur(r, symbol, sl, point, contract, eurjpy) for r in rows}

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

    return dict(symbol=symbol, point_src=src, point=point, contract=contract,
                rows=len(rows), eot=len(eot), series=len(series), blocks=len(keys),
                pnl=tot_pnl, risk=tot_risk, ratio=ratio, lo=lo, hi=hi,
                se=se, mde=(Z_975 + Z_80) * se,
                top3=sum(sorted((sum(pnl[id(r)] for r in s) for s in series),
                                reverse=True)[:3]))


def verdict(lo: float, hi: float) -> str:
    if hi < 0:
        return "ОТРИЦАТЕЛЬНОЕ ОЖИДАНИЕ ДОКАЗАНО — испытание закрывается"
    if lo > 0:
        return "ПОЛОЖИТЕЛЬНОЕ ОЖИДАНИЕ ДОКАЗАНО — только проверка вперёд на демо"
    return "НЕ ДОКАЗАНО — торговли нет; менять параметры на этих же данных нельзя"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--sl", type=float, default=None,
                    help="если задан, должен совпасть с InitialStopLossPoints прогона")
    ap.add_argument("--eurjpy", type=float, default=0.0)
    ap.add_argument("--window-end", default="",
                    help="YYYY-MM-DD, конец окна прогона; обязателен без --skip-acceptance")
    ap.add_argument("--max-orders", type=int, default=None,
                    help="ожидаемое MaxOrders: 8 для 1a, 5 для 1b")
    ap.add_argument("--deposit", type=float, default=5000.0)
    ap.add_argument("--exclude-eot", action="store_true")
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--skip-acceptance", action="store_true",
                    help="только проверка формата; вердикт не выносится")
    a = ap.parse_args()

    meta, check, _ = parse(a.csv)
    bad = acceptance(meta, check, a)
    sl, sl_err = resolve_sl(meta, a)
    if sl_err:
        bad.append(sl_err)
    if bad:
        print("ПРИЁМКА ПРОГОНА НЕ ПРОЙДЕНА:", file=sys.stderr)
        for b in bad:
            print("  - " + b, file=sys.stderr)
        if not a.skip_acceptance:
            return 2
        print("  (запуск с --skip-acceptance: только проверка формата)", file=sys.stderr)

    if sl is None:
        sl = a.sl if a.sl is not None else 150.0   # только в режиме --skip-acceptance

    res = analyse(a.csv, sl, a.eurjpy, a.exclude_eot, a.resamples, a.seed, a)
    print(f"символ            : {res['symbol']}")
    print(f"пункт / контракт  : {res['point']} / {res['contract']}  ({res['point_src']})")
    print(f"позиций           : {res['rows']}  (end of test: {res['eot']})")
    print(f"серий / блоков    : {res['series']} / {res['blocks']}")
    print(f"сумма pnl, EUR    : {res['pnl']:+.2f}")
    print(f"сумма риска, EUR  : {res['risk']:.2f}")
    print(f"ОСНОВНАЯ МЕТРИКА  : {res['ratio']:+.4f}")
    print(f"блочный ДИ 95 %   : [{res['lo']:+.4f}; {res['hi']:+.4f}]")
    print(f"SE / MDE (80 %)   : {res['se']:.4f} / {res['mde']:.4f}")
    print(f"топ-3 серий       : {res['top3']:+.2f} EUR")
    if a.skip_acceptance:
        print("ВЕРДИКТ           : не выносится (тестовый режим)")
        return 0
    print("ВЕРДИКТ           : " + verdict(res["lo"], res["hi"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
