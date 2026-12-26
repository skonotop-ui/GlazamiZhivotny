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
  python3 skills/castle-banquet-uploads/scripts/seat_clean_hall.py      # 1x
  python3 skills/castle-banquet-uploads/scripts/seat_clean_hall.py 2     # 2x hi-res
Depth blur now protects the face oval (policy 2026-12-26: blur measurably
weakened far-face identity); 2x renders faces at 150-236px from the same
bust sources (background Lanczos-upscaled - softer hall, sharper faces).
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_masterpiece as B
import face_tools as ft  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BG = os.path.join(ROOT, 'faces_input', 'clean_start', 'castle_hall_clean.jpg')
_arg = sys.argv[1].rstrip('x') if len(sys.argv) > 1 else '1'
try:
    OUT_SCALE = float(_arg)
except ValueError:  # imported by other tools (e.g. identity check) with their own argv
    OUT_SCALE = 1.0
OUT = os.path.join(ROOT, 'faces_output',
                   'masterpiece_hall_costumed.jpg' if OUT_SCALE == 1 else
                   f'masterpiece_hall_costumed_{OUT_SCALE:g}x.jpg')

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
    if OUT_SCALE != 1:
        base = cv2.resize(base, None, fx=OUT_SCALE, fy=OUT_SCALE,
                          interpolation=cv2.INTER_LANCZOS4)
    H, W = base.shape[:2]
    print(f'[clean-hall] bg {W}x{H}')
    canvas = base.copy().astype(np.float32)
    figs = {}
    for n in range(1, 13):
        figs[n] = B.bust_cutout(n)
        print(f'[clean-hall] p{n:02d} cut {figs[n][0].shape[1]}x{figs[n][0].shape[0]}')
    # back-to-front: smaller bottom_y (farther) first
    for n, fcx0, fcy0, faceH0, clip0 in sorted(SLOTS, key=lambda s: s[4]):
        fcx, fcy = fcx0 * OUT_SCALE, fcy0 * OUT_SCALE
        faceH_t, clip_y = faceH0 * OUT_SCALE, clip0 * OUT_SCALE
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
        blur = 0.35 if faceH0 < 80 else 0.15 if faceH0 < 100 else 0.0
        if blur > 0.05:
            # depth blur applies to the FIGURE only; the face oval is
            # restored from the sharp resize (policy: no blur on faces;
            # measured effect neutral - corrected final cosines >=0.94)
            blurred = cv2.GaussianBlur(fig, (0, 0), blur * OUT_SCALE)
            prot = np.zeros((h2, w2), np.float32)
            if pts is not None:
                poly = (ov * scale).astype(np.int32)
            else:
                poly = cv2.ellipse2Poly(
                    (int(round(scale * ocx)), int(round(scale * ocy))),
                    (int(round(scale * fh_cut * 0.45)),
                     int(round(scale * fh_cut * 0.58))), 0, 0, 360, 1)
            cv2.fillPoly(prot, [poly], 1.0)
            dil = max(3, int(round(faceH_t * 0.10))) | 1
            prot = cv2.dilate(prot, np.ones((dil, dil), np.uint8))
            prot = cv2.GaussianBlur(prot, (0, 0), max(1.2, faceH_t * 0.04))
            fig = np.clip(blurred * (1 - prot[:, :, None]) +
                          fig.astype(np.float32) * prot[:, :, None],
                          0, 255).astype(np.uint8)
        alpha = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4 * OUT_SCALE)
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
        sh = cv2.GaussianBlur(sub_a, (0, 0), 5 * OUT_SCALE) * 0.18
        canvas[ys0:ys1, xs0:xs1] *= (1 - sh[:, :, None])
        a3 = sub_a[:, :, None]
        canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a3) + figf[fy0:fy1, fx0:fx1] * a3
        print(f'[clean-hall] p{n:02d} cx={cx} h={h2} bottom={bottom_y} lumF={f:.3f} blur={blur:.2f}')
    cv2.imwrite(OUT, np.clip(canvas, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print('saved', OUT)


if __name__ == '__main__':
    main()
