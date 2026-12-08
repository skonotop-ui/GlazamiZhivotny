#!/usr/bin/env python3
"""Модель v3 денежной логики CentAccelerator_Pyramid v1.10 (синтетика).

НЕ БЭКТЕСТ и не доказательство вероятности убытка. Случайные блуждания без
реальных котировок; моделируются только правила управления капиталом.

Что добавлено к v2 (по замечаниям аудитора DEF-MODEL-07..11):

  * DEF-MODEL-07: парный анализ на общих случайных числах (CRN) — разница
    долей с парным бутстрэп-ДИ 95% и точный тест МакНемара;
  * DEF-MODEL-08: цензурирование — распределение остаточного капитала и
    судьба открытых позиций для путей класса HORIZON;
  * DEF-MODEL-09: издержки исполнения (проскальзывание, гэпы, комиссия,
    отказы, стоимость пункта) + ЯВНАЯ ОСЬ ПОЛИТИКИ ИСПОЛНЕНИЯ СТОПА:
         lag        — v2: трейлинг по прошлому бару, исполнение по уровню;
         lag_market — уровень устарел, исполнение по open (пессимистично);
         adv_first  — внутри бара: сначала экстремум против нас, потом
                      подтяжка трейлинга (консервативно, без артефакта
                      устаревшего уровня);
         fav_first  — сначала подтяжка по экстремуму в нашу сторону,
                      потом проверка стопа (оптимистично);
  * DEF-MODEL-10: тест зеркальности BUY/SELL на отражённом пути;
  * DEF-MODEL-11: НЕ моделируется (свойство EA, нужен MT4) — только
    статическое свидетельство в отчёте;
  * машиночитаемый вывод: одна строка на каждый путь в CSV.GZ.

ГПСЧ: random.Random(seed) (MT19937, .random() = 53 бита) + Box–Muller на
двух uniform без кэша. Поток не зависит от версии CPython.

Запуск:  python3 audit/pyramid_model_v3.py
Выход:    audit/results/*.csv.gz|json|md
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

# --------------------------------------------------------------------------
# 1. КОНФИГУРАЦИЯ (полностью; внешних файлов нет)
# --------------------------------------------------------------------------
CONFIG = dict(
    # --- инструмент (ДОПУЩЕНИЕ, требует Stage 1 / спецификации брокера) ---
    px0=2400.0,
    point=0.01,
    point_value_cents=1.0,     # центов на пункт на 1.00 лот (1 лот = 1 oz)
    sigma_day=0.012,
    bars_per_day=96,
    half_spread_pts=15,
    commission_cents_lot=0.0,
    slip_pts=0.0,
    gap_prob=0.0,
    gap_sigma_frac=0.0,
    reject_prob=0.0,
    policy="lag",
    # --- правила советника v1.10 ----------------------------------------
    bal0=1000.0,
    lookback=20,
    target_mult=3.0,
    dd_frac=0.40,
    # --- статистика ------------------------------------------------------
    n_paths=3000,
    bars=2000,
    boot_reps=4000,
    boot_seed=20261207,
)

SIGMA_BAR = CONFIG["px0"] * CONFIG["sigma_day"] / math.sqrt(CONFIG["bars_per_day"])
POLICIES = ("lag", "lag_market", "adv_first", "fav_first")


# --------------------------------------------------------------------------
# 2. ГЕНЕРАЦИЯ ПУТЕЙ
# --------------------------------------------------------------------------
def _unit_norm(rnd: random.Random, cache: list[float]) -> float:
    """Box–Muller, ровно два uniform на вызов, без кэша (переносимо)."""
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


def gen_path(seed: int, cfg=CONFIG) -> list[tuple[float, float, float, float]]:
    """Путь M15: [(open, high, low, close)...].

    open[t] = close[t-1]; close = open + sigma_bar*Z + gap;
    high/low = max/min(open, close) ± |Z'|*0.8*sigma_bar.
    Один и тот же путь для всех сценариев с тем же seed (CRN).
    """
    rnd = random.Random(seed)
    cache: list[float] = []
    price = cfg["px0"]
    path = []
    for _ in range(cfg["bars"]):
        o = price
        gap = 0.0
        if cfg["gap_prob"] > 0.0 and rnd.random() < cfg["gap_prob"]:
            gap = _unit_norm(rnd, cache) * cfg["gap_sigma_frac"] * cfg["px0"]
        c = o + _unit_norm(rnd, cache) * SIGMA_BAR + gap
        wick = abs(_unit_norm(rnd, cache)) * SIGMA_BAR * 0.8
        path.append((o, max(o, c) + wick, min(o, c) - wick, c))
        price = c
    return path


def mirror_path(path, pivot=None):
    """Отражение вокруг px0 (цены остаются ~2400, уровни не вырождаются).

    open' = 2*px0-open; high' = 2*px0-low; low' = 2*px0-high; close' = 2*px0-close.
    """
    p0 = CONFIG["px0"] if pivot is None else pivot
    return [(2 * p0 - o, 2 * p0 - lo, 2 * p0 - hi, 2 * p0 - c)
            for (o, hi, lo, c) in path]


# --------------------------------------------------------------------------
# 3. ОДИН ПУТЬ
# --------------------------------------------------------------------------
def _apply_trail(pos, hi, lo, trail, pt):
    for p in pos:
        side, entry, sl = p[0], p[1], p[3]
        if side > 0 and hi - entry > trail * pt:
            cand = hi - trail * pt
            if cand > sl:
                p[3] = cand
        elif side < 0 and entry - lo > trail * pt:
            cand = lo + trail * pt
            if sl == 0.0 or cand < sl:
                p[3] = cand


def simulate(path, cfg=CONFIG, *, trail=120, step=150, mult=1.30, maxpos=8,
             initial_sl=None, force_side=0, seed_for_noise=0) -> dict:
    """Прогон одного пути. Позиция = [side, entry, lot, sl, opened_bar]."""
    pt, pv = cfg["point"], cfg["point_value_cents"]
    hs = cfg["half_spread_pts"] * pt
    comm, slip = cfg["commission_cents_lot"], cfg["slip_pts"] * pt
    pol = cfg["policy"]
    balance = cfg["bal0"]
    target = cfg["bal0"] * cfg["target_mult"]
    dd_level = cfg["bal0"] * (1.0 - cfg["dd_frac"])

    noise = random.Random(seed_for_noise + 10_000_000)
    pos: list[list] = []
    highs: list[float] = []
    lows: list[float] = []
    max_pos, min_equity = 0, cfg["bal0"]
    rejected, max_same_bar, total_comm = 0, 0, 0.0

    for bar, (o, hi, lo, c) in enumerate(path):
        # --- 3.0 подтяжка трейлинга в порядке, зависящем от политики
        if pos and pol == "fav_first":
            _apply_trail(pos, hi, lo, trail, pt)

        # --- 3.1 исполнение стопов
        closed_now = 0
        if pos:
            alive = []
            for side, entry, lot, sl, opened in pos:
                fill = None
                if sl != 0.0:
                    if side > 0:
                        if pol == "lag_market" and o <= sl:
                            fill = o
                        elif lo <= sl:
                            fill = sl
                    else:
                        if pol == "lag_market" and o >= sl:
                            fill = o
                        elif hi >= sl:
                            fill = sl
                if fill is None:
                    alive.append([side, entry, lot, sl, opened])
                else:
                    fill -= side * slip
                    cst = comm * lot
                    balance += side * (fill - entry) / pt * lot * pv - cst
                    total_comm += cst
                    closed_now += 1
            max_same_bar = max(max_same_bar, closed_now)
            pos = alive

        # --- 3.2 подтяжка трейлинга для политик с отложенным обновлением
        if pos:
            if pol in ("lag", "lag_market"):
                if highs:
                    _apply_trail(pos, highs[-1], lows[-1], trail, pt)
            elif pol in ("fav_first", "adv_first"):
                _apply_trail(pos, hi, lo, trail, pt)

        # --- 3.3 пирамидинг в сторону прибыли (SL на КАЖДОЙ ноге)
        while pos and len(pos) < maxpos:
            side, last_entry, last_lot = pos[-1][0], pos[-1][1], pos[-1][2]
            level = last_entry + side * step * pt
            if not (hi >= level if side > 0 else lo <= level):
                break
            if cfg["reject_prob"] > 0.0 and noise.random() < cfg["reject_prob"]:
                rejected += 1
                break
            new_lot = round(last_lot * mult, 2)
            sl = level - side * initial_sl * pt if initial_sl else 0.0
            pos.append([side, level, new_lot, sl, bar])
        max_pos = max(max_pos, len(pos))

        # --- 3.4 вход по пробою канала (спред на сторону)
        if not pos and len(highs) >= cfg["lookback"]:
            side = 0
            if c > max(highs[-cfg["lookback"]:]):
                side = 1
            elif c < min(lows[-cfg["lookback"]:]):
                side = -1
            if force_side and side != force_side:
                side = 0
            if side:
                if cfg["reject_prob"] > 0.0 and noise.random() < cfg["reject_prob"]:
                    rejected += 1
                else:
                    entry = c + side * hs
                    sl = entry - side * initial_sl * pt if initial_sl else 0.0
                    pos.append([side, entry, 0.10, sl, bar])

        # --- 3.5 капитал
        floating = sum(s * lot * (c - e) / pt * pv for s, e, lot, _, _ in pos)
        equity = balance + floating
        min_equity = min(min_equity, equity)

        if equity >= target:
            return _rec("TARGET", bar + 1, max_pos, min_equity, equity, balance,
                        pos, rejected, total_comm, max_same_bar, cfg)
        if equity <= dd_level:
            return _rec("DRAWDOWN", bar + 1, max_pos, min_equity, equity, balance,
                        pos, rejected, total_comm, max_same_bar, cfg)

        highs.append(hi)
        lows.append(lo)

    c = path[-1][3]
    floating = sum(s * lot * (c - e) / pt * pv for s, e, lot, _, _ in pos)
    return _rec("HORIZON", len(path), max_pos, min_equity, balance + floating,
                balance, pos, rejected, total_comm, max_same_bar, cfg)


def _rec(out, bars, max_pos, min_eq, final_eq, bal, pos, rejected, comm,
         max_same_bar, cfg):
    target = cfg["bal0"] * cfg["target_mult"]
    dd_level = cfg["bal0"] * (1.0 - cfg["dd_frac"])
    return dict(
        out=out, bars=bars, max_pos=max_pos, min_equity=min_eq,
        final_equity=final_eq, final_balance=bal,
        open_legs=len(pos), open_lots=round(sum(p[2] for p in pos), 2),
        floating_open=final_eq - bal, realized=bal - cfg["bal0"],
        commission=comm, rejected=rejected,
        max_legs_one_bar=max_same_bar,
        dist_to_target=target - final_eq, dist_to_dd=final_eq - dd_level,
    )


# --------------------------------------------------------------------------
# 4. СТАТИСТИКА
# --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, ctr - half) * 100, min(1.0, ctr + half) * 100)


def pctl(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_diff(a, b, reps, seed):
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / len(d)
    rnd = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n
                   for _ in range(reps))
    return m, pctl(means, 0.025), pctl(means, 0.975)


# --------------------------------------------------------------------------
# 5. СЦЕНАРИИ
# --------------------------------------------------------------------------
BASE = dict(trail=120, step=150, mult=1.30, maxpos=8, initial_sl=None)
STRESS = dict(slip_pts=20, gap_prob=0.002, gap_sigma_frac=0.005,
              commission_cents_lot=2.0, reject_prob=0.02)

SCENARIOS = [
    ("v1.10 как есть", {}, {}),
    ("+ SL 150 на каждой ноге", dict(initial_sl=150), {}),
    ("+ SL 300 на каждой ноге", dict(initial_sl=300), {}),
    ("без пирамидинга (mult 1.0)", dict(mult=1.0), {}),
    ("без пирамидинга + SL 150", dict(mult=1.0, initial_sl=150), {}),
    ("трейлинг/шаг 300", dict(trail=300, step=300), {}),
    ("трейлинг/шаг 300 + SL 150", dict(trail=300, step=300, initial_sl=150), {}),
    ("SL 150 + издержки/гэпы", dict(initial_sl=150), dict(STRESS)),
    ("v1.10 + издержки/гэпы", {}, dict(STRESS)),
    ("SL 150 + жёсткий гэп", dict(initial_sl=150),
     dict(slip_pts=50, gap_prob=0.01, gap_sigma_frac=0.01,
          commission_cents_lot=2.0, reject_prob=0.02)),
    ("SL 150, пункт = 0.5 цента", dict(initial_sl=150),
     dict(point_value_cents=0.5)),
    ("SL 150, пункт = 2 цента", dict(initial_sl=150),
     dict(point_value_cents=2.0)),
]


def run_scenario(name, sp, ov, policy, paths, n):
    cfg = dict(CONFIG)
    cfg.update(ov)
    cfg["policy"] = policy
    return [simulate(paths[s], cfg, force_side=0, seed_for_noise=s,
                     **{**BASE, **sp}) for s in range(n)]


def summarise(recs, n):
    cnt = Counter(r["out"] for r in recs)
    dd_bars = [r["bars"] for r in recs if r["out"] == "DRAWDOWN"]
    hor = [r for r in recs if r["out"] == "HORIZON"]
    eq = [r["final_equity"] for r in hor]
    open_hor = [r for r in hor if r["open_legs"] > 0]
    return dict(
        n=n, target=cnt["TARGET"], target_pct=cnt["TARGET"] / n * 100,
        target_ci=wilson(cnt["TARGET"], n),
        drawdown=cnt["DRAWDOWN"], drawdown_pct=cnt["DRAWDOWN"] / n * 100,
        drawdown_ci=wilson(cnt["DRAWDOWN"], n),
        horizon=cnt["HORIZON"], horizon_pct=cnt["HORIZON"] / n * 100,
        horizon_ci=wilson(cnt["HORIZON"], n),
        dd_median_bars=statistics.median(dd_bars) if dd_bars else None,
        censoring=dict(
            n=len(hor),
            with_open=len(open_hor),
            with_open_pct=len(open_hor) / len(hor) * 100 if hor else 0.0,
            median_open_lots=pctl([r["open_lots"] for r in open_hor], 0.5)
            if open_hor else None,
            median_floating=pctl([r["floating_open"] for r in open_hor], 0.5)
            if open_hor else None,
            equity_p10=pctl(eq, 0.10), equity_p25=pctl(eq, 0.25),
            equity_p50=pctl(eq, 0.50), equity_p75=pctl(eq, 0.75),
            equity_p90=pctl(eq, 0.90),
            worst_equity=pctl(eq, 0.0),
            in_profit_pct=sum(1 for r in hor if r["final_equity"] > CONFIG["bal0"])
            / len(hor) * 100 if hor else 0.0,
            lost_but_no_dd_pct=sum(
                1 for r in hor
                if CONFIG["bal0"] * (1 - CONFIG["dd_frac"]) < r["final_equity"]
                < CONFIG["bal0"]) / len(hor) * 100 if hor else 0.0,
        ),
        exec_diag=dict(rejected=sum(r["rejected"] for r in recs),
                       max_legs_one_bar=max(r["max_legs_one_bar"] for r in recs),
                       commission=round(sum(r["commission"] for r in recs), 2)),
    )


def paired_table(results, base_name, n, reps, seed):
    b = results[base_name]
    out = {}
    for name, recs in results.items():
        if name == base_name:
            continue
        at = [1.0 if r["out"] == "TARGET" else 0.0 for r in recs]
        bt = [1.0 if r["out"] == "TARGET" else 0.0 for r in b]
        ad = [1.0 if r["out"] == "DRAWDOWN" else 0.0 for r in recs]
        bd = [1.0 if r["out"] == "DRAWDOWN" else 0.0 for r in b]
        mt, lt, ht = paired_diff(at, bt, reps, seed)
        md, ld, hd = paired_diff(ad, bd, reps, seed + 1)
        nt, mt2 = (sum(1 for x, y in zip(at, bt) if x and not y),
                   sum(1 for x, y in zip(at, bt) if y and not x))
        nd, md2 = (sum(1 for x, y in zip(ad, bd) if x and not y),
                   sum(1 for x, y in zip(ad, bd) if y and not x))
        out[name] = dict(
            target_diff_pp=mt * 100, target_ci=(lt * 100, ht * 100),
            target_discordant=(nt, mt2), target_p=mcnemar_exact(nt, mt2),
            dd_diff_pp=md * 100, dd_ci=(ld * 100, hd * 100),
            dd_discordant=(nd, md2), dd_p=mcnemar_exact(nd, md2))
    return out


def loss_bound():
    """DEF-MODEL-09: аналитический разброс потерь полной пирамиды."""
    lots, l = [], 0.10
    for _ in range(8):
        lots.append(l)
        l = round(l * 1.30, 2)
    total = round(sum(lots), 2)
    rows = []
    for sl_pts in (150, 300):
        for slip in (0, 5, 20, 50, 100):
            for comm in (0.0, 2.0, 8.0):
                loss = sum(lot * (sl_pts + slip) * CONFIG["point_value_cents"]
                           for lot in lots) + comm * total
                rows.append(dict(sl=sl_pts, slip=slip, commission_per_lot=comm,
                                 loss_cents=round(loss, 2),
                                 loss_pct_of_1000=round(loss / 10, 2)))
    return lots, total, rows


def mirror_test(n=300):
    """DEF-MODEL-10: BUY на P против SELL на отражённом 2*p0-P."""
    bad = []
    for s in range(n):
        p = gen_path(s)
        q = mirror_path(p)
        a = simulate(p, CONFIG, force_side=1, seed_for_noise=s, **BASE)
        b = simulate(q, CONFIG, force_side=-1, seed_for_noise=s, **BASE)
        for k in ("out", "bars", "max_pos", "final_equity", "min_equity",
                  "open_legs", "open_lots", "realized"):
            x, y = a[k], b[k]
            if (isinstance(x, float) and abs(x - y) > 1e-6) or \
                    (not isinstance(x, float) and x != y):
                bad.append(dict(seed=s, key=k, buy=x, sell=y))
                break
    return dict(paths=n, mismatches=len(bad), first=bad[:5])


def write_artifacts(rows, summary, paired, mirror, lots, total, lb, sens):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out, exist_ok=True)
    cols = ("scenario,policy,seed,out,bars,max_pos,min_equity,final_equity,"
            "final_balance,open_legs,open_lots,floating_open,realized,"
            "commission,rejected,worst_bar,max_legs_one_bar,dist_to_target,"
            "dist_to_dd")
    # mtime=0 + фиксированное имя в заголовке -> побайтовая воспроизводимость
    csv_path = os.path.join(out, "paths.csv.gz")
    with open(csv_path, "wb") as fh:
        gz = gzip.GzipFile(filename="paths.v3.csv", mode="wb", fileobj=fh, mtime=0)
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(cols.split(","))
            for r in rows:
                w.writerow(r)          # кавычит поля с запятыми (имена сценариев)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(config=CONFIG, sigma_bar=SIGMA_BAR,
                       scenarios=summary, paired_vs_base=paired,
                       policy_sensitivity=sens, mirror=mirror,
                       lot_ladder=lots, lot_total=total, loss_bound=lb),
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "mirror.json"), "w", encoding="utf-8") as f:
        json.dump(mirror, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "loss_bound.csv"), "w", encoding="utf-8") as f:
        f.write("sl_pts,slip_pts,commission_per_lot,loss_cents,loss_pct_of_1000\n")
        for r in lb:
            f.write(f"{r['sl']},{r['slip']},{r['commission_per_lot']},"
                    f"{r['loss_cents']},{r['loss_pct_of_1000']}\n")
    files = ["paths.csv.gz", "summary.json", "mirror.json", "loss_bound.csv"]
    lines = ["# Манифест артефактов модели v3", "",
             f"* python: {sys.version.split()[0]} ({platform.platform()})",
             "* команда: `python3 audit/pyramid_model_v3.py`",
             f"* n={CONFIG['n_paths']} путей на сценарий, "
             f"bars={CONFIG['bars']}, seeds 0..{CONFIG['n_paths'] - 1}",
             f"* основная политика исполнения: `{CONFIG['policy']}`", "",
             "| файл | байт | sha256 |", "|---|---|---|"]
    for fn in files:
        p = os.path.join(out, fn)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        lines.append(f"| `results/{fn}` | {os.path.getsize(p)} | `{h}` |")
    open(os.path.join(out, "MANIFEST.md"), "w", encoding="utf-8").write(
        "\n".join(lines) + "\n")
    return out


def main():
    n = CONFIG["n_paths"]
    print("=== Модель v3 ===")
    print(f"n={n} bars={CONFIG['bars']} sigma_bar={SIGMA_BAR:.4f} "
          f"политика={CONFIG['policy']} seeds 0..{n - 1}\n")
    paths = [gen_path(s) for s in range(n)]

    results, summary, rows = {}, {}, []
    for name, sp, ov in SCENARIOS:
        recs = run_scenario(name, sp, ov, CONFIG["policy"], paths, n)
        results[name] = recs
        summary[name] = summarise(recs, n)
        for s, r in enumerate(recs):
            rows.append((name, CONFIG["policy"], s, r["out"], r["bars"],
                         r["max_pos"], round(r["min_equity"], 2),
                         round(r["final_equity"], 2), round(r["final_balance"], 2),
                         r["open_legs"], r["open_lots"],
                         round(r["floating_open"], 2), round(r["realized"], 2),
                         round(r["commission"], 2), r["rejected"],
                         round(r["min_equity"], 2), r["max_legs_one_bar"],
                         round(r["dist_to_target"], 2), round(r["dist_to_dd"], 2)))

    print(f"{'сценарий':30s} {'цель %':>16s} {'DD %':>16s} {'гориз.':>8s} {'мед.DD':>7s}")
    for name, s in summary.items():
        t0, t1 = s["target_ci"]
        d0, d1 = s["drawdown_ci"]
        print(f"{name:30s} {s['target_pct']:5.1f} [{t0:4.1f}–{t1:4.1f}] "
              f"{s['drawdown_pct']:5.1f} [{d0:4.1f}–{d1:4.1f}] "
              f"{s['horizon_pct']:7.1f}% {(s['dd_median_bars'] or float('nan')):7.0f}")

    base = "v1.10 как есть"
    paired = paired_table(results, base, n, CONFIG["boot_reps"], CONFIG["boot_seed"])
    print(f"\n=== DEF-MODEL-07: парная разница против «{base}», п.п. [95% ДИ] ===")
    for name, p in paired.items():
        print(f"{name:30s} Δцель {p['target_diff_pp']:+5.1f} "
              f"[{p['target_ci'][0]:+5.1f};{p['target_ci'][1]:+5.1f}] "
              f"p={p['target_p']:.1e}  ΔDD {p['dd_diff_pp']:+5.1f} "
              f"[{p['dd_ci'][0]:+5.1f};{p['dd_ci'][1]:+5.1f}] p={p['dd_p']:.1e}")

    print("\n=== DEF-MODEL-08: цензурирование (только пути HORIZON) ===")
    for name, s in summary.items():
        c = s["censoring"]
        if c["n"] == 0:
            print(f"{name:30s} горизонт 0 — цензурирования нет")
            continue
        print(f"{name:30s} n={c['n']:4d} эквити p10/p50/p90="
              f"{c['equity_p10']:6.0f}/{c['equity_p50']:6.0f}/{c['equity_p90']:6.0f} "
              f"открыто {c['with_open_pct']:4.1f}% "
              f"(плавающий {c['median_floating'] or 0:+6.0f}) "
              f"в плюсе {c['in_profit_pct']:4.1f}%")

    lots, total, lb = loss_bound()
    print(f"\n=== DEF-MODEL-09: полная пирамида {total:.2f} лота, лоты {lots} ===")
    for r in lb:
        if r["sl"] == 150 and r["commission_per_lot"] == 2.0:
            print(f"  SL150 slip {r['slip']:3d} п.: {r['loss_cents']:6.1f} цент. "
                  f"= {r['loss_pct_of_1000']:4.1f}% баланса")

    print("\n=== DEF-MODEL-09: чувствительность к политике исполнения стопа ===")
    sens = {}
    for name, sp, ov in (SCENARIOS[0], SCENARIOS[1], SCENARIOS[2]):
        sens[name] = {}
        for pol in POLICIES:
            recs = run_scenario(name, sp, ov, pol, paths, n)
            s = summarise(recs, n)
            if pol != CONFIG["policy"]:
                for sd, r in enumerate(recs):
                    rows.append((name, pol, sd, r["out"], r["bars"],
                                 r["max_pos"], round(r["min_equity"], 2),
                                 round(r["final_equity"], 2),
                                 round(r["final_balance"], 2), r["open_legs"],
                                 r["open_lots"], round(r["floating_open"], 2),
                                 round(r["realized"], 2),
                                 round(r["commission"], 2), r["rejected"],
                                 round(r["min_equity"], 2),
                                 r["max_legs_one_bar"],
                                 round(r["dist_to_target"], 2),
                                 round(r["dist_to_dd"], 2)))
            sens[name][pol] = dict(target_pct=s["target_pct"],
                                   drawdown_pct=s["drawdown_pct"],
                                   horizon_pct=s["horizon_pct"],
                                   target_ci=s["target_ci"],
                                   drawdown_ci=s["drawdown_ci"])
            print(f"{name[:28]:28s} {pol:11s} цель {s['target_pct']:5.1f}% "
                  f"DD {s['drawdown_pct']:5.1f}% горизонт {s['horizon_pct']:5.1f}%")

    mirror = mirror_test()
    print(f"\n=== DEF-MODEL-10: зеркальность BUY/SELL: путей {mirror['paths']}, "
          f"расхождений {mirror['mismatches']} ===")
    if mirror["first"]:
        print("   первые:", mirror["first"][:3])

    out = write_artifacts(rows, summary, paired, mirror, lots, total, lb, sens)
    print(f"\nАртефакты: {out}/")


if __name__ == "__main__":
    main()
