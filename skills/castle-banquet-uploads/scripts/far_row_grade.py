#!/usr/bin/env python3
"""Far-row (p05-p08) peer skin-exposure normalization — production step.

Adopted 2026-12-27 after user lifted all bans (canon unfreeze).
Design ("b2", defect-log): peer-group normalization, NOT the failed
clean-(b) BG-target statistic (spread 1.69->1.437 FAIL). The preview
fargrade_ab.py proved the peer target on the 2x final (spread 1.16);
this script applies the identical algorithm as a scripted pipeline
step on BOTH finals (post seater+polish), reusing fargrade_ab's
measurement helpers (oval_median, hood_contrast) as the single
implementation. Deviation from the log's "inside the seater" route
is deliberate: effects are measured on shipped pixels.

Per scale: factors f_n = clip(group_median/oval_n, 0.68, 1.0),
RGB scaled by f_n inside a feathered ellipse (0.72F x 0.62F,
Gaussian sigma 7*scale). Repeats (max 2 passes) while spread > 1.20.

Acceptance (measured here + by arcface_gate afterwards):
  PRIMARY: post oval-median spread <= 1.20 (old full-(b) bar was 1.30)
  GUARDRAIL hood: hood-rect contrast change <= 5% per seat
  GUARDRAIL identity: ArcFace final-vs-raw drop <= 0.005 for p05-p08
    vs the pre-grade gate manifest (checked outside this script).

Run from repo root AFTER seater+polish, BEFORE final gating:
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    skills/castle-banquet-uploads/scripts/far_row_grade.py

Safe explicit mode (candidates/copies only, never the registered canon
finals in place):  .../far_row_grade.py --files /tmp/copy.jpg:1
grade() refuses to overwrite a file whose sha256 is a registered canon
final (v16 1x/2x) unless FAR_ROW_GRADE_ALLOW_CANON=1 (double-grade guard).
"""
import cv2
import hashlib
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fargrade_ab as fg
import seat_receding_hall as srh

ROOT = srh.ROOT
FILES = [(os.path.join(ROOT, 'faces_output',
                       'masterpiece_hall_costumed.jpg'), 1.0),
         (os.path.join(ROOT, 'faces_output',
                       'masterpiece_hall_costumed_2x.jpg'), 2.0)]
# Registered canon v16 finals: grade() refuses these by content sha
# (double-grade guard; production inputs are pre-grade seater outputs
# whose sha never equals a finished canon sha).
REGISTERED_CANON_SHA256 = {
    '40aa7e5b4e1e91fbe0243e4a70f6790504bf783ee8e5dda9e2df3b1446b8e208',  # v22 1x (restored 2026-12-29: owner decision NO headwear/coverings in final photo)
    'db6ad10e47bb246cd855818b55ec97c38376bf75b7154516854859f063597320',  # v22 2x (restored 2026-12-29)
}
# Superseded canon v16: 0dc15db2... (1x), 72e6d72e... (2x) - retained in git history.
# Superseded canon v19: dc6e0677... (1x), ee949153... (2x) - retained as
# faces_output/crop_person03/masterpiece_hall_p04soft_plus_v17_cand_v19{,_2x}.jpg.
# Superseded canon v20: 31cf1c5d... (1x), ff393872... (2x) - retained as
# faces_output/crop_person03/masterpiece_hall_p3d1d2_cand_v20b{,_2x}.jpg.
# Current canon v22: 40aa7e5b... (1x), db6ad10e... (2x) - restored 2026-12-29
# (owner: no headwear/coverings in final photo; p12 beret reverted).
# Superseded canon v23: 9aab007f... (1x), db210c21... (2x) - retained as
# faces_output/crop_person03/masterpiece_hall_p5p12beret_cand_v23b{,_2x}.jpg.
FAR = [s for s in srh.SLOTS if s[0] in (5, 6, 7, 8)]
ACCEPT = 1.20


def medians(img, S):
    return {n: fg.oval_median(img, cx * S, cy * S, fh * S)
            for (n, cx, cy, fh, _e, _d) in FAR}


def apply_pass(img, S, factors):
    cand = img.astype(np.float32).copy()
    for (n, cx0, cy0, fh0, _e, _d) in FAR:
        f = factors[n]
        if f >= 0.999:
            continue
        cx, cy, F = cx0 * S, cy0 * S, fh0 * S
        m = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (int(0.72 * F), int(0.62 * F)),
                    0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 7 * S)
        cand = cand * (1 - m[:, :, None] * (1 - f))
    return np.clip(cand, 0, 255).astype(np.uint8)


def grade(path, S):
    img = cv2.imread(path)
    assert img is not None, path
    _sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    if _sha in REGISTERED_CANON_SHA256 and not os.environ.get('FAR_ROW_GRADE_ALLOW_CANON'):
        print(f'[fargrade2] REFUSED {path}: sha256 is a registered canon final; '
              'refusing in-place grade (double-grade guard). '
              'Set FAR_ROW_GRADE_ALLOW_CANON=1 to override.')
        return False
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    med0 = medians(img, S)
    spread0 = max(med0.values()) / min(med0.values())
    print(f'[fargrade2] {os.path.basename(path)} S={S} pre medians='
          f'{ {n: round(v, 1) for n, v in med0.items()} } '
          f'spread={spread0:.3f}')
    passes = 0
    cur = img
    while passes < 2:
        med = medians(cur, S)
        spread = max(med.values()) / min(med.values())
        if spread <= ACCEPT and passes > 0:
            break
        target = float(np.median(list(med.values())))
        factors = {n: float(np.clip(target / med[n], 0.68, 1.0))
                   for n in med}
        print(f'[fargrade2] pass {passes + 1}: target={target:.1f} '
              f'factors={ {n: round(f, 3) for n, f in factors.items()} } '
              f'spread_in={spread:.3f}')
        cur = apply_pass(cur, S, factors)
        passes += 1
    med1 = medians(cur, S)
    spread1 = max(med1.values()) / min(med1.values())
    gray1 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for (n, cx0, cy0, fh0, _e, _d) in FAR:
        cx, cy, F = cx0 * S, cy0 * S, fh0 * S
        h0 = fg.hood_contrast(gray0, cx, cy, F)
        h1 = fg.hood_contrast(gray1, cx, cy, F)
        print(f'[fargrade2] p{n:02d} oval {med0[n]:.0f} -> {med1[n]:.0f} '
              f'hoodContrast {h0:.1f} -> {h1:.1f} '
              f'({100 * (h1 - h0) / max(h0, 1e-6):+.1f}%)')
    print(f'[fargrade2] PRIMARY spread {spread0:.3f} -> {spread1:.3f} '
          f'after {passes} pass(es): '
          f'{"PASS" if spread1 <= ACCEPT else "FAIL"} (accept <={ACCEPT})')
    cv2.imwrite(path, cur, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'[fargrade2] written -> {path}')
    return spread1 <= ACCEPT


if __name__ == '__main__':
    _args = sys.argv[1:]
    if _args and _args[0] == '--files':
        _targets = []
        for _a in _args[1:]:
            _p, _s = _a.rsplit(':', 1)
            _targets.append((_p, float(_s)))
    else:
        _targets = FILES
    ok = all([grade(p, s) for p, s in _targets])
    print(f'[fargrade2] overall: {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)
