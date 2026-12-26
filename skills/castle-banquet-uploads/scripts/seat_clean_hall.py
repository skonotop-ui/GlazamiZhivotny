#!/usr/bin/env python3
"""Seat all 12 people from the crops into the clean castle hall.

User request 2026-12-26: take the people from person_01..12 crops and
place all 12 at the table, each on their own chair in the castle
(faces_input/clean_start/castle_hall_clean.jpg), arranged like the
attached original group photo: left row receding (p01 near ->
p05 far), far-end pair (p06, p07), right row coming forward
(p08 far -> p12 near).  Everyone turned to camera, as in the original.

Method: bust cutouts from build_masterpiece.bust_cutout (selfie-seg +
head/torso ellipse union, proven clips for occluded crops, mirrored
reconstruction for p09), scaled by depth slot, luminance grade toward
the local background + warm candlelight gains, depth blur for far
slots, soft contact shadow, alpha clipped at each slot's table line.
Composite order back-to-front (ascending bottom_y).

Output: faces_output/masterpiece_hall_costumed.jpg (costumed pass;
the plain-clothes seating remains masterpiece_hall_clean_start.jpg)
Run from repo root:
  python3 skills/castle-banquet-uploads/scripts/seat_clean_hall.py
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_masterpiece as B
import face_tools as ft  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BG = os.path.join(ROOT, 'faces_input', 'clean_start', 'castle_hall_clean.jpg')
OUT = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg')

# slots: (person, face_cx, face_cy, target_faceH_px, clip_y) — faces are
# placed by their oval centres (bust-cut centres are off-face by up to
# 13% of width); clip_y is the table/chair line where alpha ends.
# Face sizes follow the hall's perspective (wide shot: heads 75-118px).
SLOTS = [
    (1, 215, 705, 112, 905),
    (2, 380, 695, 100, 890),
    (3, 520, 685, 92, 875),
    (4, 650, 678, 85, 862),
    (5, 765, 672, 79, 852),
    (6, 855, 668, 75, 845),
    (7, 935, 668, 75, 845),
    (8, 1020, 675, 81, 855),
    (9, 1110, 685, 87, 872),
    (10, 1215, 700, 95, 892),
    (11, 1340, 720, 105, 918),
    (12, 1480, 745, 118, 950),
]


def main():
    base = cv2.imread(BG)
    assert base is not None, BG
    H, W = base.shape[:2]
    print(f'[clean-hall] bg {W}x{H}')
    canvas = base.copy().astype(np.float32)
    figs = {}
    for n in range(1, 13):
        figs[n] = B.bust_cutout(n)
        print(f'[clean-hall] p{n:02d} cut {figs[n][0].shape[1]}x{figs[n][0].shape[0]}')
    # back-to-front: smaller bottom_y (farther) first
    for n, fcx, fcy, faceH_t, clip_y in sorted(SLOTS, key=lambda s: s[4]):
        cut, m = figs[n]
        # scale by FACE height and place by FACE centre (bust cuts are
        # head-dominated; scaling by cut height made giant floating
        # heads on QA v1, and cut-centre placement misaligns faces)
        pts = ft.source_landmarks(cut)
        if pts is not None:
            ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
            fh_cut = float(ov[:, 1].max() - ov[:, 1].min())
            ocx = float(ov[:, 0].mean()); ocy = float(ov[:, 1].mean())
        else:
            fh_cut = cut.shape[0] * 0.52
            ocx = cut.shape[1] / 2; ocy = cut.shape[0] * 0.35
        scale = faceH_t / max(1.0, fh_cut)
        h2 = int(round(cut.shape[0] * scale))
        w2 = int(round(cut.shape[1] * scale))
        fig = cv2.resize(cut, (w2, h2), interpolation=cv2.INTER_AREA)
        blur = 0.35 if faceH_t < 80 else 0.15 if faceH_t < 100 else 0.0
        if blur > 0.05:
            fig = cv2.GaussianBlur(fig, (0, 0), blur)
        alpha = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4)
        x0 = int(round(fcx - scale * ocx)); y0 = int(round(fcy - scale * ocy))
        cx = fcx; bottom_y = clip_y
        # clip at the slot's table/chair line (feathered by the blur above)
        alpha[(np.arange(h2) + y0) > clip_y + 1.5, :] = 0
        xs0, xs1 = max(0, x0), min(W, x0 + w2); ys0, ys1 = max(0, y0), min(H, y0 + h2)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        fy0, fy1 = ys0 - y0, ys1 - y0; fx0, fx1 = xs0 - x0, xs1 - x0
        sub_a = alpha[fy0:fy1, fx0:fx1]
        sel = sub_a > 0.5
        f = 1.0
        if sel.sum() > 100:
            figm = float(fig[fy0:fy1, fx0:fx1][sel].mean())
            basem = float(canvas[ys0:ys1, xs0:xs1][sel].mean())
            f = float(np.clip((basem / max(1.0, figm)) ** 0.32, 0.82, 1.02))
        figf = fig.astype(np.float32) * f
        figf[:, :, 0] *= 0.90; figf[:, :, 2] *= 1.07  # candlelight warmth (BGR)
        figf = np.clip(figf, 0, 255)
        sh = cv2.GaussianBlur(sub_a, (0, 0), 5) * 0.18
        canvas[ys0:ys1, xs0:xs1] *= (1 - sh[:, :, None])
        a3 = sub_a[:, :, None]
        canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a3) + figf[fy0:fy1, fx0:fx1] * a3
        print(f'[clean-hall] p{n:02d} cx={cx} h={h2} bottom={bottom_y} lumF={f:.3f} blur={blur:.2f}')
    cv2.imwrite(OUT, np.clip(canvas, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print('saved', OUT)


if __name__ == '__main__':
    main()
