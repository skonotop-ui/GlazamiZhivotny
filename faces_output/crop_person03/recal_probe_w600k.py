#!/usr/bin/env python3
"""Route-B recalibration probe for w600k_mbf.onnx (in-memory MODEL patch only).

No production constants are touched and nothing is written. Measures, for
every cfg in arcface_calibrate.CONFIGS, genuine/impostor separation in BOTH
domains used by the protocol:
  - calibration domain: raw person_NN.png vs operative gen (side/seated_gen)
  - finals domain:      raw person_NN.png vs canon v16 1x slot face
                        (gate.align112_at, centre-guided mesh_roi)
Selection mirrors arcface_calibrate.main: Youden J first, then
sep_margin = genuine_min - impostor_p95 (never genuine level alone).
Exit 0 iff the harness-chosen cfg is separable (genuine_min > impostor_max)
in both domains and all finals ROI verdicts are OK; else exit 3.
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'skills', 'castle-banquet-uploads', 'scripts'))

_spec = importlib.util.spec_from_file_location(
    'arcface_gate', os.path.join(ROOT, 'skills', 'castle-inpaint-refine',
                                 'scripts', 'arcface_gate.py'))
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)
cal = gate.cal
import cv2
import seat_receding_hall as srh

assert len(srh.SLOTS) == 12, f'slot_count={len(srh.SLOTS)} != 12'

W600K = os.path.join(ROOT, 'skills', 'castle-inpaint-refine', 'models', 'w600k_mbf.onnx')
EXPECT_SHA = '9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f'
EXPECT_SIZE = 13616099
import hashlib
sha = hashlib.sha256(open(W600K, 'rb').read()).hexdigest()
assert sha == EXPECT_SHA and os.path.getsize(W600K) == EXPECT_SIZE, (sha, os.path.getsize(W600K))
cal.MODEL = W600K  # in-memory only; ArcFace() reads this module global
print(f'[recal-probe] model={W600K} sha256={sha} (monkeypatched in-memory only)')
arc = cal.ArcFace()

PERSONS = [n for n in range(1, 13) if n != 9]

# --- calibration domain alignments ---
al_raw, al_gen = {}, {}
for n in PERSONS:
    al_raw[n], why_r = cal.load_aligned(os.path.join(cal.UP, f'person_{n:02d}.png'))
    al_gen[n], why_g = cal.load_aligned(cal.gen_path(n))
    print(f'[recal-probe] cal-align p{n:02d} raw={why_r} gen={why_g}')
core_cal = [n for n in PERSONS if al_raw[n] is not None and al_gen[n] is not None]
print(f'[recal-probe] calibration core n={len(core_cal)}/{len(PERSONS)} {core_cal}')

# --- finals domain alignments (canon 1x) ---
final = cv2.imread(os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg'))
assert final is not None
slotf = final.shape[1] / 1792.0
al_fin, verdicts = {}, {}
for n in PERSONS:
    s = next(x for x in srh.SLOTS if x[0] == n)
    _, _fcx, _fcy, _fh = s[0], s[1], s[2], s[3]
    fcx, fcy = int(_fcx * slotf), int(_fcy * slotf)
    half = int(_fh * slotf * 1.3)
    x0, y0 = max(0, fcx - half), max(0, fcy - half)
    crop = final[y0:fcy + half, x0:fcx + half]
    al, why, info = gate.align112_at(crop, (fcx - x0, fcy - y0), _fh * slotf)
    al_fin[n] = al
    verdicts[n] = (why, info[3] if info else None)
    print(f'[recal-probe] fin-align p{n:02d} {why} verdict={verdicts[n][1]}')
core_fin = [n for n in PERSONS if al_raw[n] is not None and al_fin[n] is not None]
print(f'[recal-probe] finals core n={len(core_fin)}/{len(PERSONS)} {core_fin}')


def stats(g, im):
    g = np.asarray(g, float); im = np.asarray(im, float)
    grid = np.linspace(-1, 1, 401)
    jvals = [(g >= t).mean() + (im < t).mean() for t in grid]
    k = int(np.argmax(jvals)); thr = float(grid[k])
    return {
        'gen_min': float(g.min()), 'gen_median': float(np.median(g)),
        'gen_max': float(g.max()),
        'imp_mean': float(im.mean()), 'imp_p95': float(np.percentile(im, 95)),
        'imp_max': float(im.max()),
        'margin_min_max': float(g.min() - im.max()),
        'sep_margin': float(g.min() - np.percentile(im, 95)),
        'J': float(jvals[k] - 1.0), 'youden_thr': thr,
        'FAR': float((im >= thr).mean()), 'FRR': float((g < thr).mean()),
        'gen': [float(x) for x in g],
    }


rows = []
for ci, cfg in enumerate(cal.CONFIGS):
    er = {n: arc.embed_aligned(al_raw[n], cfg) for n in core_cal}
    eg = {n: arc.embed_aligned(al_gen[n], cfg) for n in core_cal}
    g_cal = [cal.cos(er[n], eg[n]) for n in core_cal]
    im_cal = [cal.cos(er[i], eg[j]) for i in core_cal for j in core_cal if i != j]
    ef = {n: arc.embed_aligned(al_fin[n], cfg) for n in core_fin}
    er_f = {n: er[n] for n in core_fin}
    g_fin = [cal.cos(er_f[n], ef[n]) for n in core_fin]
    im_fin = [cal.cos(er_f[i], ef[j]) for i in core_fin for j in core_fin if i != j]
    sc, sf = stats(g_cal, im_cal), stats(g_fin, im_fin)
    rows.append({'cfg': cfg, 'ci': ci, 'cal': sc, 'fin': sf})
    print(f"[recal-probe] cfg={cfg} CAL gen[min/med/max]="
          f"{sc['gen_min']:.3f}/{sc['gen_median']:.3f}/{sc['gen_max']:.3f} "
          f"imp[p95/max]={sc['imp_p95']:.3f}/{sc['imp_max']:.3f} "
          f"margin={sc['margin_min_max']:+.3f} J={sc['J']:.3f} thrY={sc['youden_thr']:.3f}")
    print(f"[recal-probe] cfg={cfg} FIN gen[min/med/max]="
          f"{sf['gen_min']:.3f}/{sf['gen_median']:.3f}/{sf['gen_max']:.3f} "
          f"imp[p95/max]={sf['imp_p95']:.3f}/{sf['imp_max']:.3f} "
          f"margin={sf['margin_min_max']:+.3f} J={sf['J']:.3f} thrY={sf['youden_thr']:.3f}")

ranked = sorted(rows, key=lambda r: (-r['cal']['J'], -r['cal']['sep_margin'], r['ci']))
best = ranked[0]
print(f"[recal-probe] HARNESS-CHOICE (calibration J, then sep_margin): {best['cfg']}")
for tag, dom in (('CAL', 'cal'), ('FIN', 'fin')):
    s = best[dom]
    thr_mid = 0.5 * (s['gen_min'] + s['imp_max'])
    print(f"[recal-probe] chosen {tag}: gen_min={s['gen_min']:.3f} imp_max={s['imp_max']:.3f} "
          f"margin={s['margin_min_max']:+.3f} separable={s['gen_min'] > s['imp_max']} "
          f"gap_midpoint={thr_mid:.3f} youden={s['youden_thr']:.3f} (FAR={s['FAR']:.3f} FRR={s['FRR']:.3f})")
    print(f"[recal-probe] chosen {tag} per-person genuine: "
          + ' '.join(f"p{n:02d}={v:.3f}" for n, v in zip(core_cal if dom == 'cal' else core_fin, s['gen'])))

# test anchors under chosen cfg (calibration domain)
cfg = best['cfg']
er = {n: arc.embed_aligned(al_raw[n], cfg) for n in core_cal}
eg = {n: arc.embed_aligned(al_gen[n], cfg) for n in core_cal}
print(f"[recal-probe] anchor p01 genuine(cal)={cal.cos(er[1], eg[1]):.3f}")
print(f"[recal-probe] anchor impostor p01raw-vs-p02gen(cal)={cal.cos(er[1], eg[2]):.3f}")
order = 'BGR' if cfg[0] == 'RGB' else 'RGB'
cross = cal.cos(arc.embed_aligned(al_raw[1], cfg),
                arc.embed_aligned(al_raw[1], (order, cfg[1])))
print(f"[recal-probe] anchor channel cross-cos p01raw {cfg[0]}-vs-{order} ({cfg[1]})={cross:.3f}")

all_ok = all(v[1] == 'OK' for v in verdicts.values())
separable = best['cal']['margin_min_max'] > 0 and best['fin']['margin_min_max'] > 0
print(f"[recal-probe] verdicts_all_OK={all_ok} separable_both={separable} "
      f"core_cal={len(core_cal)} core_fin={len(core_fin)}")
sys.exit(0 if (all_ok and separable and len(core_cal) == 11 and len(core_fin) == 11) else 3)
