#!/usr/bin/env python3
"""Slot-count / dedup audit (acceptance constraint: assert slot_count == 12
BEFORE masks/refine). Centre-guided per-slot lock on canon 1x using the
shared face_tools.roi_faces contract via arcface_gate's align geometry:
every slot must (a) lock a face with ROI verdict OK (gate.roi_verdict),
and (b) that face's iris-mid must be nearest to its OWN slot centre among
all 12 (no two slots locking the same face = dedup uniqueness).
Exit 0 iff 12/12 OK and unique; else 3. Read-only; writes nothing.
"""
import importlib.util
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'skills', 'castle-banquet-uploads', 'scripts'))
_spec = importlib.util.spec_from_file_location(
    'arcface_gate', os.path.join(ROOT, 'skills', 'castle-inpaint-refine',
                                 'scripts', 'arcface_gate.py'))
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)
srh = gate.srh
ft = gate.cal.ft

assert len(srh.SLOTS) == 12, f'slot_count={len(srh.SLOTS)} != 12'
print(f'[slot-audit] slot_count==12 asserted ({len(srh.SLOTS)} SLOTS entries)')

final = cv2.imread(os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg'))
assert final is not None
slotf = final.shape[1] / 1792.0
centres = {s[0]: (s[1] * slotf, s[2] * slotf) for s in srh.SLOTS}

locks = {}
for s in srh.SLOTS:
    n = s[0]
    _fcx, _fcy, _fh = s[1], s[2], s[3]
    fcx, fcy = int(_fcx * slotf), int(_fcy * slotf)
    half = int(_fh * slotf * 1.3)
    x0, y0 = max(0, fcx - half), max(0, fcy - half)
    crop = final[y0:fcy + half, x0:fcx + half]
    faces = ft.roi_faces(crop, fcx - x0, fcy - y0, _fh * slotf)
    if not faces:
        print(f'[slot-audit] p{n:02d} NO_FACE')
        locks[n] = (None, 'NO_FACE')
        continue
    dist, pts, _mid, eye = faces[0]
    second = faces[1][0] if len(faces) > 1 else None
    verdict = gate.roi_verdict(dist, eye, second)
    iris = ((float(pts[468][0]) + float(pts[473][0])) / 2 + x0,
            (float(pts[468][1]) + float(pts[473][1])) / 2 + y0)
    locks[n] = (iris, verdict)
    print(f'[slot-audit] p{n:02d} verdict={verdict} dist={dist:.1f}px eye={eye:.1f}px '
          f'iris=({iris[0]:.0f},{iris[1]:.0f})')

ok = True
seen = {}
for n in range(1, 13):
    iris, verdict = locks.get(n, (None, 'NO_FACE'))
    if iris is None or verdict != 'OK':
        print(f'[slot-audit] FAIL p{n:02d} verdict={verdict}')
        ok = False
        continue
    nearest = min(centres, key=lambda m: (centres[m][0] - iris[0]) ** 2 + (centres[m][1] - iris[1]) ** 2)
    if nearest != n:
        print(f'[slot-audit] FAIL p{n:02d} iris nearest to slot {nearest} (duplicate/wrong lock)')
        ok = False
    key = (round(iris[0] / 10), round(iris[1] / 10))
    if key in seen:
        print(f'[slot-audit] FAIL p{n:02d} iris coincides with p{seen[key]:02d}')
        ok = False
    seen[key] = n
print(f'[slot-audit] {"PASS 12/12 unique OK locks" if ok else "FAIL"}')
sys.exit(0 if ok else 3)
