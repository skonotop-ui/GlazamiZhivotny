#!/usr/bin/env python3
"""P3 F1 follow-up crops (100% native 2x) around the two FG knives (D1)
and FG chargers (D2) on promoted canon v19, with knife geometry rebuilt
from polish_settings.draw_fg_cutlery math (FG_KNIVES, VP direction) and
outlined on annotated copies. Read-only on canon (sha asserted).
Outputs (gitignored PNGs): p3_f1_left.png, p3_f1_right.png
(each: plain crop left, annotated crop right)."""
import hashlib
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC2X = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')
EXPECT = 'ee9491534c25cf1ad83a0e8dc0a57b7841078cee578aa5ca448351c276a36495'
sha = hashlib.sha256(open(SRC2X, 'rb').read()).hexdigest()
assert sha == EXPECT, sha
img = cv2.imread(SRC2X)
assert img is not None

VP = (682.0, 300.0)
FG_KNIVES = [(405, 780, 90), (1310, 800, 75)]  # 1x: centre_x, centre_y, length
CROPS = {'left': (300, 650, 640, 920), 'right': (1150, 690, 1500, 920)}  # 1x coords


def geoms_1x(cx, cy, L):
    """Blade/handle polygons in 1x coords (same formulas as polish_settings, scale=1)."""
    d = np.array([VP[0] - cx, VP[1] - cy], float)
    d = d / np.linalg.norm(d)
    v = np.array([-d[1], d[0]])
    C = np.array([cx, cy], float)
    def P(a, b):
        return (C + d * a + v * b).round().astype(np.int32)
    hw = 4.6
    blade = np.array([P(-0.02 * L, -hw * 0.75), P(0.16 * L, -hw), P(0.36 * L, -hw * 0.55),
                      P(0.50 * L, 0), P(0.36 * L, hw * 0.55), P(0.16 * L, hw),
                      P(-0.02 * L, hw * 0.75)], np.int32)
    handle = np.array([P(-0.50 * L, -3.4), P(-0.03 * L, -3.4),
                       P(-0.03 * L, 3.4), P(-0.50 * L, 3.4)], np.int32)
    return blade, handle, C, d


def label_strip(w, text):
    s = np.full((34, w, 3), 30, np.uint8)
    cv2.putText(s, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    return s


for side, (x0, y0, x1, y1) in CROPS.items():
    crop = img[y0 * 2:y1 * 2, x0 * 2:x1 * 2].copy()
    annot = crop.copy()
    knives = FG_KNIVES if side == 'left' else FG_KNIVES[1:]
    knives = FG_KNIVES[:1] if side == 'left' else FG_KNIVES[1:]
    for (cx, cy, L) in knives:
        blade, handle, C, d = geoms_1x(cx, cy, L)
        tip = C + d * 0.50 * L
        hend = C - d * 0.50 * L
        print(f'[f1-{side}] knife centre1x=({cx},{cy}) L={L} tip1x=({tip[0]:.0f},{tip[1]:.0f}) '
              f'handle_end1x=({hend[0]:.0f},{hend[1]:.0f})')
        for poly, col in ((blade, (0, 255, 255)), (handle, (255, 255, 0))):
            p2 = (poly * 2 - np.array([x0 * 2, y0 * 2])).reshape(-1, 1, 2).astype(np.int32)
            cv2.polylines(annot, [p2], True, col, 3)
        cpt = (int((C[0] - x0) * 2), int((C[1] - y0) * 2))
        cv2.circle(annot, cpt, 7, (0, 0, 255), -1)
    plain_lab = np.vstack([label_strip(crop.shape[1], f'F1 {side} PLAIN 2x-native 1x[{x0},{y0},{x1},{y1}]'), crop])
    annot_lab = np.vstack([label_strip(annot.shape[1], 'ANNOT knife outline (yellow=blade cyan=handle)'), annot])
    sheet = np.hstack([plain_lab, annot_lab])
    out = os.path.join(HERE, f'p3_f1_{side}.png')
    assert cv2.imwrite(out, sheet), out
    print(f'[f1-{side}] saved {out} shape={sheet.shape}')
print('[f1] DONE')
