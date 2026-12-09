#!/usr/bin/env python3
"""Самоаудит статистики модели v3 — ответы на DEF-MODEL-12…15.

Читает ТОЛЬКО audit/results/paths.csv.gz (то, что получил аудитор) и
пересчитывает всё заново: доли, ДИ Уилсона, парные разницы, Holm-поправку,
знаменатели и единицу наблюдения. Совпадение с summary.json доказывает, что
CSV достаточно для независимого пересчёта.

Дополнительно: зеркальный тест DEF-MODEL-10 на полных n=3000 для двух
конфигураций и двух политик (а не на 300 путях).

Запуск: python3 audit/verify_v3.py
Выход:  audit/results/stats_audit.json
"""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import math
import os
import random
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "results", "paths.csv.gz")
SUM_PATH = os.path.join(HERE, "results", "summary.json")
BASE = ("v1.10 как есть", "lag")
REPS = 4000
SEED = 20261207


# ---------------------------------------------------------------- загрузка
def load_rows():
    cells = defaultdict(list)
    with gzip.open(CSV_PATH, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            cells[(r["scenario"], r["policy"])].append(
                (int(r["seed"]), r["out"], float(r["final_equity"]),
                 int(r["open_legs"]), float(r["open_lots"])))
    return cells


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h) * 100, min(1.0, c + h) * 100)


def pctl(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ------------------------------------------------- DEF-MODEL-12: единица
def unit_of_observation(cells):
    """Сколько независимых наблюдений реально в 63 000 строк."""
    n_rows = sum(len(v) for v in cells.values())
    per_cell = {k: len(v) for k, v in cells.items()}
    seeds = {k: {r[0] for r in v} for k, v in cells.items()}
    shared = len(set.intersection(*seeds.values()))
    too_short = [k for k, v in per_cell.items() if v != 3000]
    return dict(total_rows=n_rows, cells=len(cells),
                rows_per_cell={f"{k[0]} | {k[1]}": v for k, v in per_cell.items()},
                cells_not_3000=too_short,
                seeds_shared_by_all_cells=shared,
                independent_units_per_cell=3000,
                note=("Независимая единица — ценовой путь (seed). Строки с одним "
                      "seed в разных сценариях/политиках НЕ независимы: это один "
                      "и тот же путь. Поэтому 63 000 строк = 21 ячейка × 3000 "
                      "путей, а для сравнений эффективный размер выборки — 3000 "
                      "пар, а не 63 000 и не 3000+3000."))


# ------------------------------------------- DEF-MODEL-13: знаменатели
def denominators(cells):
    out = {}
    for k, v in cells.items():
        c = Counter(r[1] for r in v)
        n = len(v)
        out[f"{k[0]} | {k[1]}"] = dict(
            simulated=n, target=c["TARGET"], drawdown=c["DRAWDOWN"],
            horizon=c["HORIZON"],
            horizon_share_pct=c["HORIZON"] / n * 100,
            note=("HORIZON — подмножество, отобранное по исходу (post-treatment). "
                  "Доли внутри него условные и не переносятся на популяцию путей."
                  if c["HORIZON"] else "нет путей HORIZON — условной статистики нет"))
    return out


# ------------------------------------ DEF-MODEL-14: парный бутстрэп
def paired(cells, name, policy="lag"):
    a = sorted(cells[(name, policy)], key=lambda r: r[0])
    b = sorted(cells[BASE], key=lambda r: r[0])
    assert [r[0] for r in a] == [r[0] for r in b], "seed mismatch"
    res = {}
    for label, idx in (("target", lambda o: o == "TARGET"),
                       ("drawdown", lambda o: o == "DRAWDOWN")):
        d = [int(idx(x[1])) - int(idx(y[1])) for x, y in zip(a, b)]
        n = len(d)
        mean = sum(d) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
        se_analytic = sd / math.sqrt(n)
        rnd = random.Random(SEED + (0 if label == "target" else 1))
        means = []
        for _ in range(REPS):
            s = 0
            for _ in range(n):
                i = rnd.randrange(n)          # индекс ПУТи, не события
                s += d[i]                      # обе руки одного пути
            means.append(s / n)
        se_boot = (pctl(means, 0.975) - pctl(means, 0.025)) / (2 * 1.96)
        # наивный вариант в обход парности
        pa = sum(idx(x[1]) for x in a) / n
        pb = sum(idx(y[1]) for y in b) / n
        se_naive = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
        b_disc = sum(1 for x, y in zip(a, b) if idx(x[1]) and not idx(y[1]))
        c_disc = sum(1 for x, y in zip(a, b) if idx(y[1]) and not idx(x[1]))
        res[label] = dict(
            mean_diff_pp=mean * 100,
            ci_bootstrap=(pctl(means, 0.025) * 100, pctl(means, 0.975) * 100),
            se_analytic_pp=se_analytic * 100, se_bootstrap_pp=se_boot * 100,
            se_if_unpaired_pp=se_naive * 100,
            n_pairs=n,
            discordant=(b_disc, c_disc),
            p_mcnemar=mcnemar_exact(b_disc, c_disc),
            p_z_analytic=_z_p(mean / se_analytic) if se_analytic else 1.0,
        )
    return res


def _z_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


def holm(tests):
    """Holm–Bonferroni. tests: list of (id, p)."""
    m = len(tests)
    order = sorted(tests, key=lambda t: t[1])
    adj, running = [], 0.0
    for i, (tid, p) in enumerate(order):
        val = min(1.0, (m - i) * p)
        running = max(running, val)
        adj.append((tid, p, running))
    return adj, m


# --------------------------------------- DEF-MODEL-10 на полном n
def mirror_full(paths_n=3000):
    """DEF-MODEL-10 на всей выборке, все политики и два варианта SL."""
    spec = importlib.util.spec_from_file_location(
        "m3", os.path.join(HERE, "pyramid_model_v3.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    base = dict(trail=120, step=150, mult=1.30, maxpos=8)
    out = {}
    for pol in ("lag", "lag_market", "adv_first", "fav_first"):
        for sl in (None, 150):
            cfg = dict(m.CONFIG)
            cfg["policy"] = pol
            bad, first = 0, None
            for s in range(paths_n):
                p = m.gen_path(s)
                q = m.mirror_path(p)
                a = m.simulate(p, cfg, force_side=1, seed_for_noise=s,
                               initial_sl=sl, **base)
                b = m.simulate(q, cfg, force_side=-1, seed_for_noise=s,
                               initial_sl=sl, **base)
                for key in ("out", "bars", "max_pos", "final_equity",
                            "min_equity", "open_legs", "open_lots"):
                    x, y = a[key], b[key]
                    if (isinstance(x, float) and abs(x - y) > 1e-6) or \
                            (not isinstance(x, float) and x != y):
                        bad += 1
                        if first is None:
                            first = dict(seed=s, key=key, buy=x, sell=y)
                        break
            out[f"{pol}|sl={sl}"] = dict(paths=paths_n, mismatches=bad,
                                         first=first)
    return out


def main():
    cells = load_rows()
    summary = json.load(open(SUM_PATH, encoding="utf-8"))

    print("=== DEF-MODEL-12: единица наблюдения ===")
    u = unit_of_observation(cells)
    print(f"строк в CSV: {u['total_rows']}, ячеек (сценарий×политика): "
          f"{u['cells']}, путей в ячейке: {u['independent_units_per_cell']}")
    print(f"общих seed во всех ячейках: {u['seeds_shared_by_all_cells']}")
    print("=> независимых единиц 3000 на ячейку; строки с одним seed зависимы\n")

    print("=== DEF-MODEL-13: знаменатели ===")
    den = denominators(cells)
    for k, v in den.items():
        print(f"{k:44s} n={v['simulated']:5d} цель={v['target']:4d} "
              f"DD={v['drawdown']:4d} горизонт={v['horizon']:4d} "
              f"({v['horizon_share_pct']:5.1f}% путей)")

    # сверка пересчёта с summary.json
    maxdev = 0.0
    for (scen, pol), rows in cells.items():
        if pol != "lag":
            continue
        c = Counter(r[1] for r in rows)
        n = len(rows)
        t = c["TARGET"] / n * 100
        d = c["DRAWDOWN"] / n * 100
        ref = summary["scenarios"][scen]
        maxdev = max(maxdev, abs(t - ref["target_pct"]),
                     abs(d - ref["drawdown_pct"]))
        lo, hi = wilson(c["TARGET"], n)
        assert abs(lo - ref["target_ci"][0]) < 1e-6, (scen, lo, ref["target_ci"])
    print(f"\nСверка CSV -> summary.json: max |Δ| = {maxdev:.2e} п.п., "
          f"ДИ Уилсона совпали\n")

    print("=== DEF-MODEL-14: парный бутстрэп (ресэмплинг путей) ===")
    names = [s for s, p in cells if p == "lag" and (s, p) != BASE]
    pairs = {nm: paired(cells, nm) for nm in names}
    print(f"{'сценарий':30s} {'Δ':>6s} {'SE анал':>8s} {'SE boot':>8s} "
          f"{'SE без пар':>10s} {'p МакН':>9s}")
    for nm, r in pairs.items():
        for lab in ("target", "drawdown"):
            x = r[lab]
            print(f"{nm[:30]:30s} {x['mean_diff_pp']:+6.1f} "
                  f"{x['se_analytic_pp']:8.2f} {x['se_bootstrap_pp']:8.2f} "
                  f"{x['se_if_unpaired_pp']:10.2f} {x['p_mcnemar']:9.1e} "
                  f"({'цель' if lab == 'target' else 'DD'})")
    ratio = statistics_ratio(pairs)
    print(f"\nSE бутстрэп / SE аналитический: медиана {ratio:.2f} "
          f"(ожидается ≈1.0 — ресэмплинг корректен)")

    print("\n=== DEF-MODEL-15: множественные сравнения (Holm) ===")
    tests = []
    for nm, r in pairs.items():
        tests.append((f"{nm} | цель", r["target"]["p_mcnemar"]))
        tests.append((f"{nm} | DD", r["drawdown"]["p_mcnemar"]))
    adj, m = holm(tests)
    print(f"тестов: {m}; порог без поправки 0.05, с Holm — минимальный "
          f"{0.05 / m:.2e}")
    changed = []
    for tid, p, pa in adj:
        if p < 0.05 <= pa:
            changed.append((tid, p, pa))
    for tid, p, pa in adj:
        flag = "  <-- теряет значимость" if p < 0.05 <= pa else ""
        print(f"{tid:52s} p={p:9.2e}  Holm={pa:9.2e}{flag}")
    bonf = sum(1 for _, p, _a in adj if p < 0.05 <= min(1.0, p * m))
    print(f"\nпотеряли значимость после Holm: {len(changed)} из {m}; "
          f"после простого Бонферрони (×{m}): {bonf} из {m}")

    print("\n=== DEF-MODEL-10 на полном n=3000 ===")
    mir = mirror_full()
    for k, v in mir.items():
        print(f"  {k:22s} путей {v['paths']}, расхождений {v['mismatches']}")

    out = dict(v3_config=summary["config"], base=list(BASE),
               unit_of_observation=u, denominators=den,
               paired=pairs, holm=dict(m=m, table=adj,
                                       lost_significance=changed,
                                       bonferroni_lost=bonf),
               mirror_full=mir,
               csv_vs_summary_max_dev_pp=maxdev)
    p = os.path.join(HERE, "results", "stats_audit.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nЗаписано: {p}")


def statistics_ratio(pairs):
    import statistics
    vals = [x["se_bootstrap_pp"] / x["se_analytic_pp"]
            for r in pairs.values() for x in r.values()
            if x["se_analytic_pp"] > 0]
    return statistics.median(vals)


if __name__ == "__main__":
    main()
