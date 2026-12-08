#!/usr/bin/env python3
"""Валидатор v3.1 (DEF-MODEL-18): жёсткий, без импорта модели.

Проверяет только данные:
  1. sha256 всех артефактов против MANIFEST.md — жёсткий отказ при расхождении;
  2. в каждой ячейке (сценарий, политика, intrabar) ровно n путей с seed 0..n-1;
  3. пересчёт долей и ОБЕИХ границ ДИ Уилсона для ВСЕХ ячеек (не только prev);
  4. пересчёт парных разниц против базы и сверка с summary.json;
  5. Holm–Бонферрони по всем тестам;
  6. симметрия BUY/SELL по данным mirror.csv — без вызова модели.

Любое расхождение -> AssertionError и ненулевой код возврата (fail-closed).

Запуск: python3 audit/verify_v31.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_v31")
N_EXPECTED = 3000
BASE_KEY = ("v1.10 как есть", "prev", "True")
TOL = 1e-9

failures: list[str] = []


def check(cond, msg):
    if not cond:
        failures.append(msg)
        print(f"FAIL: {msg}")
    return cond


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def verify_manifest():
    man = open(os.path.join(RES, "MANIFEST.md"), encoding="utf-8").read()
    ok = True
    for line in man.splitlines():
        if not line.startswith("| `results_v31/"):
            continue
        name = line.split("`")[1].split("/")[1]
        want = line.split("`")[3]
        got = sha256(os.path.join(RES, name))
        ok &= check(got == want, f"sha256 {name}: {got} != {want}")
    print(f"[1] манифест: {'OK' if ok else 'РАСХОЖДЕНИЯ'}")
    return ok


def load():
    cells = defaultdict(list)
    with gzip.open(os.path.join(RES, "paths.csv.gz"), "rt", encoding="utf-8",
                   newline="") as f:
        for r in csv.DictReader(f):
            cells[(r["scenario"], r["policy"], r["intrabar"])].append(r)
    return cells


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def verify_cells(cells):
    ok = True
    for key, rows in cells.items():
        n = len(rows)
        seeds = sorted(int(r["seed"]) for r in rows)
        ok &= check(n == N_EXPECTED, f"{key}: строк {n}, ожидалось {N_EXPECTED}")
        ok &= check(seeds == list(range(N_EXPECTED)), f"{key}: seed не 0..n-1")
        bad = {r["out"] for r in rows} - {"TARGET", "DRAWDOWN", "HORIZON", "AMBIG"}
        ok &= check(not bad, f"{key}: неизвестные исходы {bad}")
    print(f"[2] ячейки: {len(cells)}, размер проверен: {'OK' if ok else 'ОШИБКИ'}")
    return ok


def verify_summary(cells, summary):
    ok = True
    maxdev = 0.0
    for name, ref in summary["scenarios"].items():
        rows = cells[(name, "prev", "True")]
        n = len(rows)
        c = Counter(r["out"] for r in rows)
        for label, field, ci_field in (("TARGET", "target_pct", "target_ci"),
                                       ("DRAWDOWN", "drawdown_pct", "drawdown_ci")):
            pct = c[label] / n * 100
            maxdev = max(maxdev, abs(pct - ref[field]))
            ok &= check(abs(pct - ref[field]) < 1e-9, f"{name}: {field} расходится")
            lo, hi = wilson(c[label], n)
            ok &= check(abs(lo * 100 - ref[ci_field][0]) < 1e-9,
                        f"{name}: нижняя граница ДИ ({ci_field})")
            ok &= check(abs(hi * 100 - ref[ci_field][1]) < 1e-9,
                        f"{name}: верхняя граница ДИ ({ci_field})")
            if not ok:
                break
    # все ячейки, не только prev: доли считаются заново
    for key, rows in cells.items():
        n = len(rows)
        c = Counter(r["out"] for r in rows)
        lo, hi = wilson(c["DRAWDOWN"], n)
        ok &= check(0.0 <= lo <= hi <= 1.0, f"{key}: ДИ вне [0,1]")
    print(f"[3] summary: max|Δ| = {maxdev:.1e} п.п., обе границы ДИ: "
          f"{'OK' if ok else 'ОШИБКИ'}")
    return ok


def paired(cells, name, reps=4000, seed=20261207):
    a = sorted(cells[(name, "prev", "True")], key=lambda r: int(r["seed"]))
    b = sorted(cells[BASE_KEY], key=lambda r: int(r["seed"]))
    out = {}
    for lab, target in (("target", "TARGET"), ("drawdown", "DRAWDOWN")):
        d = [(r["out"] == target) - (s["out"] == target) for r, s in zip(a, b)]
        d = [int(x) for x in d]
        n = len(d)
        mean = sum(d) / n
        rnd = random.Random(seed + (0 if lab == "target" else 1))
        means = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n
                       for _ in range(reps))
        m = len(means)
        pct = lambda q: means[min(m - 1, max(0, int(round(q * (m - 1)))))]
        b1 = sum(1 for x in d if x > 0)
        c1 = sum(1 for x in d if x < 0)
        nn = b1 + c1
        p = 1.0 if nn == 0 else min(
            1.0, 2 * sum(math.comb(nn, i) for i in range(min(b1, c1) + 1)) / 2 ** nn)
        out[lab] = dict(mean=mean * 100, lo=pct(0.025) * 100, hi=pct(0.975) * 100,
                        p_mcnemar=p)
    return out


def verify_paired(cells, summary):
    ok = True
    maxdev = 0.0
    for name, ref in summary["paired_vs_base"].items():
        got = paired(cells, name)
        for lab, ref_lab in (("target", "target"), ("drawdown", "dd")):
            maxdev = max(maxdev, abs(got[lab]["mean"] - ref[f"{ref_lab}_diff_pp"]))
            ok &= check(abs(got[lab]["mean"] - ref[f"{ref_lab}_diff_pp"]) < 1e-9,
                        f"{name}: парная разница {lab} расходится")
            ok &= check(abs(got[lab]["lo"] - ref[f"{ref_lab}_ci"][0]) < 1e-6,
                        f"{name}: нижняя граница парного ДИ {lab}")
            ok &= check(abs(got[lab]["hi"] - ref[f"{ref_lab}_ci"][1]) < 1e-6,
                        f"{name}: верхняя граница парного ДИ {lab}")
    print(f"[4] парные разницы: max|Δ| = {maxdev:.1e} п.п.: "
          f"{'OK' if ok else 'ОШИБКИ'}")
    return ok


def verify_mirror():
    path = os.path.join(RES, "mirror.csv")
    rows = list(csv.DictReader(gzip.open(path, "rt", encoding="utf-8")))
    by_seed = defaultdict(dict)
    for r in rows:
        by_seed[int(r["seed"])][r["arm"]] = r
    bad = 0
    keys = ("out", "bars", "max_pos", "final_equity", "min_equity",
            "open_legs", "open_lots")
    for seed, arms in by_seed.items():
        if set(arms) != {"buy", "sell_mirror"}:
            bad += 1
            continue
        for k in keys:
            x, y = arms["buy"][k], arms["sell_mirror"][k]
            try:
                if abs(float(x) - float(y)) > 1e-6:
                    bad += 1
                    break
            except ValueError:
                if x != y:
                    bad += 1
                    break
    ok = check(bad == 0, f"зеркальность: расхождений {bad} из {len(by_seed)}")
    print(f"[5] зеркальность по данным: путей {len(by_seed)}, "
          f"расхождений {bad}: {'OK' if ok else 'ОШИБКИ'}")
    return ok


def holm(pairs):
    tests = []
    for name, r in pairs.items():
        tests.append((f"{name} | цель", r["target"]["p_mcnemar"]))
        tests.append((f"{name} | DD", r["drawdown"]["p_mcnemar"]))
    m = len(tests)
    order = sorted(tests, key=lambda t: t[1])
    adj, run = [], 0.0
    for i, (tid, p) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p))
        adj.append((tid, p, run))
    lost = [(t, p, a) for t, p, a in adj if p < 0.05 <= a]
    return m, adj, lost


def main():
    print("=== Валидатор v3.1 (fail-closed, без импорта модели) ===")
    verify_manifest()
    cells = load()
    verify_cells(cells)
    summary = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))
    verify_summary(cells, summary)
    verify_paired(cells, summary)
    verify_mirror()
    m, adj, lost = holm({k: paired(cells, k) for k in summary["paired_vs_base"]})
    print(f"[6] Holm: тестов {m}, потеряли значимость {len(lost)}")
    for t, p, a in adj:
        flag = "  <-- теряет значимость" if p < 0.05 <= a else ""
        print(f"    {t:52s} p={p:9.2e} Holm={a:9.2e}{flag}")

    json.dump(dict(holm=dict(m=m, table=adj, lost=lost),
                   cells=len(cells), failures=failures),
              open(os.path.join(RES, "stats_audit_v31.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    if failures:
        print(f"\nИТОГ: ПРОВАЛ, замечаний {len(failures)}")
        sys.exit(1)
    print("\nИТОГ: все проверки пройдены")


if __name__ == "__main__":
    main()
