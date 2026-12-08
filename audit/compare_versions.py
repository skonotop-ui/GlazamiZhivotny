#!/usr/bin/env python3
"""DEF-MODEL-32: парное сравнение v3.1.1 и v3.1.2 на одних и тех же seed.

Сравниваются не два отдельных доверительных интервала, а исходы на каждом
пути: сколько путей поменяли результат, парная разница попаданий в -40 %,
её ДИ (бутстрэп по путям) и точный тест МакНемара на дискордантных парах.

Старая модель берётся из git (`b0c962c:audit/pyramid_model_v31.py`), а не
переписывается вручную: сравниваются именно те два файла, что были
опубликованы.
"""
import gzip
import importlib.util
import json
import math
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "audit", "results_v31")
OLD_COMMIT = "b0c962c"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mcnemar_exact(b, c):
    """Двусторонний точный тест МакНемара (биномиальный на b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) для X ~ Bin(n, 1/2), в лог-пространстве
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            - n * math.log(2.0) for i in range(k + 1)]
    p = sum(math.exp(x) for x in logs)
    return min(1.0, 2.0 * p)


def boot_diff(a, b, reps, rnd):
    """ДИ парной разницы двух бинарных векторов (bootstrap по путям)."""
    n = len(a)
    ds = []
    for _ in range(reps):
        idx = [rnd.randrange(n) for _ in range(n)]
        ds.append(sum(b[i] - a[i] for i in idx) / n)
    ds.sort()
    lo = ds[int(0.025 * reps)]
    hi = ds[int(0.975 * reps) - 1]
    return 100 * lo, 100 * hi


def main():
    global OLD_COMMIT
    if len(sys.argv) > 2:
        OLD_COMMIT = sys.argv[2]
    old_src = f"/tmp/old_model_{OLD_COMMIT}.py"
    with open(old_src, "w", encoding="utf-8") as fh:
        fh.write(subprocess.run(
            ["git", "-C", ROOT, "show",
             f"{OLD_COMMIT}:audit/pyramid_model_v31.py"],
            check=True, capture_output=True, text=True).stdout)
    old = load(old_src, "model_v311")
    new = load(os.path.join(ROOT, "audit", "pyramid_model_v31.py"), "model_v312")

    # один и тот же генератор путей — иначе парность фиктивна
    same = 0
    for s in range(50):
        po, pn = old.gen_path(s), new.gen_path(s)
        same += (po == pn)
    print(f"генератор путей идентичен на {same}/50 seed")
    if same != 50:
        sys.exit("пути различаются — парное сравнение невозможно")

    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    cells = {
        "база (пирамидинг, без SL)": {},
        "без пирамидинга (maxpos 1)": dict(maxpos=1),
        "+ SL 150 на каждой ноге": dict(initial_sl=150),
    }
    out = {"old_commit": OLD_COMMIT, "seeds": seeds, "cells": {}}

    for name, sp in cells.items():
        o, n = [], []
        for s in range(seeds):
            path = old.gen_path(s)
            ro = old.run_one(path, dict(old.CONFIG), seed_for_noise=s,
                             **{**old.BASE, **sp})
            rn = new.run_one(path, dict(new.CONFIG), seed_for_noise=s,
                             **{**new.BASE, **sp})
            o.append(ro["out"])
            n.append(rn["out"])

        dd_o = [1 if x == "DRAWDOWN" else 0 for x in o]
        dd_n = [1 if x == "DRAWDOWN" else 0 for x in n]
        b = sum(1 for x, y in zip(dd_o, dd_n) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(dd_o, dd_n) if x == 0 and y == 1)
        changed = sum(1 for x, y in zip(o, n) if x != y)
        lo, hi = boot_diff(dd_o, dd_n, 4000, random.Random(20261207))
        p11 = 100 * sum(dd_o) / seeds
        p12 = 100 * sum(dd_n) / seeds
        rec = {
            "dd_old_pct": round(p11, 2),
            "dd_new_pct": round(p12, 2),
            "dd_diff_pp": round(p12 - p11, 2),
            "dd_diff_ci_pp": [round(lo, 2), round(hi, 2)],
            "n_changed": changed,
            "changed_share_pct": round(100 * changed / seeds, 2),
            "mcnemar_b_old_only": b,
            "mcnemar_c_new_only": c,
            "mcnemar_p": mcnemar_exact(b, c),
            "target_old_pct": round(100 * sum(1 for x in o if x == "TARGET") / seeds, 2),
            "target_new_pct": round(100 * sum(1 for x in n if x == "TARGET") / seeds, 2),
            "ambig_old_pct": round(100 * sum(1 for x in o if x == "AMBIG") / seeds, 2),
            "ambig_new_pct": round(100 * sum(1 for x in n if x == "AMBIG") / seeds, 2),
        }
        out["cells"][name] = rec
        print(f"\n{name}")
        print(f"  −40 %: {p11:.1f} % → {p12:.1f} %  Δ {p12 - p11:+.2f} п.п. "
              f"[{lo:+.2f}; {hi:+.2f}]")
        print(f"  поменяли исход {changed} путей ({100 * changed / seeds:.1f} %), "
              f"дискордантных пар b={b}, c={c}, МакНемар p={mcnemar_exact(b, c):.3g}")
        print(f"  цель: {rec['target_old_pct']} % → {rec['target_new_pct']} %, "
              f"AMBIG: {rec['ambig_old_pct']} % → {rec['ambig_new_pct']} %")

    out_name = ("version_diff.json" if OLD_COMMIT == "b0c962c"
                else f"version_diff_{OLD_COMMIT}.json")
    with open(os.path.join(RES, out_name), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"\nзаписано audit/results_v31/{out_name}")


if __name__ == "__main__":
    main()
