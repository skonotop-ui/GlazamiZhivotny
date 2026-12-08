#!/usr/bin/env python3
"""DEF-MODEL-33: факторный эксперимент 2x2 «пирамидинг × начальный SL».

Проблема наивного сравнения: конфигурация maxpos=1 имеет меньший размер
позиции, чем пирамида, поэтому разница исходов смешивает структуру и размер.
Здесь размер сопоставляется: плоская позиция берётся такого размера L, что
пиковый объём совпадает с медианным пиковым объёмом пирамиды на тех же путях.
Дополнительно снимается кривая «риск против размера» для плоской позиции,
чтобы видно было, где именно проходит эффект.
"""
import json
import math
import os
import random
import sys

import importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "audit", "results_v31")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load(os.path.join(ROOT, "audit", "pyramid_model_v31.py"), "model")


def peak_lots(k, mult=1.30, first=0.10):
    """Пиковый объём пирамиды из k ног (лоты округляются как в модели)."""
    tot, lot = 0.0, first
    for _ in range(k):
        tot += lot
        lot = round(lot * mult, 2)
    return tot


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1)
                     - math.lgamma(n - i + 1) - n * math.log(2.0))
            for i in range(k + 1))
    return min(1.0, 2.0 * p)


def boot(a, b, reps, rnd):
    n = len(a)
    ds = sorted(sum(b[i] - a[i] for i in [rnd.randrange(n) for _ in range(n)]) / n
                for _ in range(reps))
    return 100 * ds[int(0.025 * reps)], 100 * ds[int(0.975 * reps) - 1]


def run_cell(seeds, **kw):
    outs, peaks = [], []
    for s in range(seeds):
        r = M.run_one(M.gen_path(s), dict(M.CONFIG), seed_for_noise=s,
                      **{**M.BASE, **kw})
        outs.append(r["out"])
        peaks.append(r["max_pos"])
    return outs, peaks


def dd(v):
    return [1 if x == "DRAWDOWN" else 0 for x in v]


def tgt(v):
    return [1 if x == "TARGET" else 0 for x in v]


def summarize(name, outs, pk):
    n = len(outs)
    return {
        "name": name,
        "n": n,
        "dd_pct": round(100 * sum(dd(outs)) / n, 2),
        "target_pct": round(100 * sum(tgt(outs)) / n, 2),
        "ambig_pct": round(100 * sum(1 for x in outs if x == "AMBIG") / n, 2),
        "peak_lots_median": round(sorted(pk)[n // 2], 3),
        "peak_lots_mean": round(sum(pk) / n, 3),
        "peak_lots_max": round(max(pk), 3),
    }


def effect(a, b, rnd, label):
    """Парный эффект перехода a -> b (доли в п.п.)."""
    da, db = dd(a), dd(b)
    diff = 100 * sum(y - x for x, y in zip(da, db)) / len(da)
    lo, hi = boot(da, db, 4000, rnd)
    ba = sum(1 for x, y in zip(da, db) if x and not y)
    ca = sum(1 for x, y in zip(da, db) if not x and y)
    ta, tb = tgt(a), tgt(b)
    dt = 100 * sum(y - x for x, y in zip(ta, tb)) / len(ta)
    return {"effect": label, "dd_effect_pp": round(diff, 2),
            "dd_ci_pp": [round(lo, 2), round(hi, 2)],
            "discordant": [ba, ca], "mcnemar_p": mcnemar_exact(ba, ca),
            "target_effect_pp": round(dt, 2)}


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rnd = random.Random(20261207)
    print(f"факторный эксперимент 2x2, seed 0…{seeds - 1}")

    # --- пирамида как есть (включён) и её пиковый объём
    a_out, a_pk = run_cell(seeds)                       # пирамидинг, без SL
    b_out, b_pk = run_cell(seeds, initial_sl=150)       # пирамидинг, SL 150
    L = round(sorted(peak_lots(k) for k in a_pk)[seeds // 2], 2)
    print(f"медианный пиковый объём пирамиды: {L} ln — размер плоской позиции")

    c_out, c_pk = run_cell(seeds, maxpos=1, lot0=L)     # плоско, без SL
    d_out, d_pk = run_cell(seeds, maxpos=1, lot0=L, initial_sl=150)

    cells = {
        "A_пирамида_без_SL": summarize("A пирамида, без SL", a_out,
                                       [peak_lots(k, 1.30) for k in a_pk]),
        "B_пирамида_SL150": summarize("B пирамида, SL 150", b_out,
                                      [peak_lots(k, 1.30) for k in b_pk]),
        "C_плоско_без_SL": summarize(f"C плоско {L} ln, без SL", c_out, [L] * seeds),
        "D_плоско_SL150": summarize(f"D плоско {L} ln, SL 150", d_out, [L] * seeds),
    }
    for k, v in cells.items():
        print(f"  {v['name']:<28} −40 % {v['dd_pct']:5.1f} %  цель {v['target_pct']:4.1f} %"
              f"  пик {v['peak_lots_median']:6.2f} ln (сред. {v['peak_lots_mean']:6.2f})")

    effs = [
        effect(a_out, b_out, rnd, "эффект начального SL при пирамиде (A→B)"),
        effect(c_out, d_out, rnd, "эффект начального SL при плоской позиции (C→D)"),
        effect(a_out, c_out, rnd, "эффект пирамидинга без SL (A→C)"),
        effect(b_out, d_out, rnd, "эффект пирамидинга с SL (B→D)"),
    ]
    for e in effs:
        print(f"  {e['effect']}: Δ−40 % {e['dd_effect_pp']:+.2f} п.п. "
              f"[{e['dd_ci_pp'][0]:+.2f}; {e['dd_ci_pp'][1]:+.2f}], p={e['mcnemar_p']:.2g}")

    # --- кривая «риск против размера» для плоской позиции
    sweep = []
    for lot in sorted({0.10, 0.5, 1.0, 2.0, 4.0, L, 8.0, 16.0}):
        o1, _ = run_cell(seeds, maxpos=1, lot0=lot)
        o2, _ = run_cell(seeds, maxpos=1, lot0=lot, initial_sl=150)
        amb = lambda v: round(100 * sum(1 for x in v if x == "AMBIG") / seeds, 2)
        sweep.append({"lot": lot,
                      "dd_no_sl": round(100 * sum(dd(o1)) / seeds, 2),
                      "dd_sl150": round(100 * sum(dd(o2)) / seeds, 2),
                      "ambig_no_sl": amb(o1), "ambig_sl150": amb(o2),
                      "target_no_sl": round(100 * sum(tgt(o1)) / seeds, 2),
                      "target_sl150": round(100 * sum(tgt(o2)) / seeds, 2)})
    print("\n  размер | −40 % без SL / с SL150 | AMBIG без / с | цель без / с")
    for r in sweep:
        print(f"  {r['lot']:6.2f} ln | {r['dd_no_sl']:6.1f} / {r['dd_sl150']:6.1f}"
              f" | {r['ambig_no_sl']:5.1f} / {r['ambig_sl150']:5.1f}"
              f" | {r['target_no_sl']:5.1f} / {r['target_sl150']:5.1f}")

    out = {"seeds": seeds, "matched_lots": L, "cells": cells,
           "effects": effs, "size_sweep": sweep}
    with open(os.path.join(RES, "factorial.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, sort_keys=True)
    print("\nзаписано audit/results_v31/factorial.json")


if __name__ == "__main__":
    main()
