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
BG_V2 = os.path.join(ROOT, 'faces_input', 'clean_start', 'castle_hall_clean_v2.jpg')
if os.path.exists(BG_V2):
    BG = BG_V2
CHAIR_PNG = os.path.join(ROOT, 'faces_input', 'clean_start', 'chair_back_cutout.png')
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
    (1, 215, 613, 95, 905),
    (2, 380, 614, 85, 890),
    (3, 520, 612, 78, 875),
    (4, 650, 609, 72, 862),
    (5, 765, 606, 67, 852),
    (6, 855, 601, 64, 845),
    (7, 935, 592, 64, 845),
    (8, 1020, 615, 69, 855),
    (9, 1110, 649, 74, 872),
    (10, 1215, 677, 81, 892),
    (11, 1340, 671, 89, 918),
    (12, 1480, 641, 100, 950),
]
# Table far-edge polyline in the hall background (1x coords, measured on
# castle_hall_clean.jpg): figures terminate along this line (they sit
# BEHIND the far edge; tabletop/dishes in front stay visible). Face
# centres above are placed R*faceH above the edge at their cx
# (R=2.60 anatomical front-seated crown->table edge, set 2026-12-26
# after classroom-R transfer left side-row seats cut at the chest;
# originally per-seat classroom R, see defect-log; crown->tabletop
# in head heights, per seat; head,
# neck and upper chest above the table, per-person lean jitter included).
EDGE_PTS = [(0, 838), (200, 814), (500, 778), (800, 742), (950, 725),
            (1100, 800), (1250, 862), (1792, 837)]
# small per-figure roll (degrees, + = counter-clockwise) so the row is
# not a clone stamp of identical upright busts
ROT = {1: -2.0, 2: 1.5, 3: -1.0, 4: 2.0, 5: -1.5, 6: 1.0,
       7: -1.0, 8: 1.5, 9: -2.0, 10: 1.0, 11: -1.5, 12: 2.0}


def edge_y(x1):
    xs = np.array([p[0] for p in EDGE_PTS], float)
    ys = np.array([p[1] for p in EDGE_PTS], float)
    return np.interp(x1, xs, ys)


def main():
    base = cv2.imread(BG)
    assert base is not None, BG
    if OUT_SCALE != 1:
        base = cv2.resize(base, None, fx=OUT_SCALE, fy=OUT_SCALE,
                          interpolation=cv2.INTER_LANCZOS4)
    H, W = base.shape[:2]
    print(f'[clean-hall] bg {W}x{H}')
    canvas = base.copy().astype(np.float32)
    chair = cv2.imread(CHAIR_PNG, cv2.IMREAD_UNCHANGED)
    assert chair is not None and chair.ndim == 3 and chair.shape[2] == 4, CHAIR_PNG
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
        # guided-filter edge snap (benchmarked 2026-12-26: outer-ring
        # spill p01 64.9->51.4, p12 55.2->51.4; no artefacts)
        alpha = ft.guided_alpha(fig, alpha,
                                r=max(2, int(round(6 * OUT_SCALE))), eps=2e-3)
        # per-figure roll around the face centre (posture variety)
        ang = ROT.get(n, 0.0)
        if abs(ang) > 0.01:
            Mrot = cv2.getRotationMatrix2D(
                (scale * ocx, scale * ocy), ang, 1.0)
            fig = cv2.warpAffine(fig, Mrot, (w2, h2), flags=cv2.INTER_CUBIC,
                                 borderValue=(0, 0, 0))
            alpha = cv2.warpAffine(alpha, Mrot, (w2, h2),
                                   flags=cv2.INTER_LINEAR,
                                   borderValue=0.0)
        # seated gens frame hands ~3x faceH below the face centre
        # (empty headroom above the head); compress below the chin
        # (torso is hidden behind the table anyway) so forearms and
        # hands land just below the table edge line, visible
        if pts is not None and os.path.exists(os.path.join(
                B.UP, f'person_{n:02d}_seated_gen.jpg')):
            chin_s = float(ov[:, 1].max()) * scale
            rsrc = np.arange(h2, dtype=np.float32)
            below = rsrc > chin_s
            rsrc[below] = chin_s + (rsrc[below] - chin_s) / 0.75
            mapy = np.repeat(rsrc[:, None], w2, axis=1)
            # horizontal body-to-head fit below the chin (faces untouched)
            _ocxs = scale * ocx
            # per-person body-to-head fit (2026-12-26): horizontal
            # factor below the chin so shoulder width at
            # chin+0.35*faceH (source rows) hits 2.15*faceH for every
            # seat (classroom frontal median p06/p07/p08 = 2.06-2.21).
            # Gen ratios were 1.74-2.88 -> factors clamped [0.75,1.15].
            _TAPER = {1: 1.15, 2: 1.15, 3: 1.14, 4: 1.15, 5: 1.15,
                      6: 0.78, 7: 0.96, 8: 1.09, 9: 1.15, 10: 0.93,
                      11: 0.75, 12: 0.89}
            _depth = np.clip((rsrc - chin_s) /
                             max(1.0, 0.35 * faceH_t), 0.0, 1.0)
            _k = (1.0 + (_TAPER.get(n, 1.0) - 1.0) * _depth)[:, None]
            mapx = (_ocxs + (np.arange(w2, dtype=np.float32)[None, :] - _ocxs) / _k).astype(np.float32)
            fig = cv2.remap(fig, mapx, mapy, cv2.INTER_LINEAR,
                            borderValue=(0, 0, 0))
            alpha = cv2.remap(alpha, mapx, mapy, cv2.INTER_LINEAR,
                              borderValue=0.0)
        x0 = int(round(fcx - scale * ocx)); y0 = int(round(fcy - scale * ocy))
        cx = fcx
        # terminate at the table far-edge line (soft clip); seated v3
        # busts extend further (forearms/hands resting on the table)
        seated = os.path.exists(os.path.join(
            B.UP, f'person_{n:02d}_seated_gen.jpg'))
        ext = faceH_t * (0.45 if seated else 0.10)
        bottom_y = edge_y(fcx / OUT_SCALE) * OUT_SCALE + ext
        gxs = (np.arange(w2) + x0) / OUT_SCALE
        yline = edge_y(gxs) * OUT_SCALE + ext
        rows = (np.arange(h2) + y0)[:, None]
        soft = np.clip(0.5 + (yline[None, :] - rows) /
                       max(2.0, faceH_t * 0.10), 0.0, 1.0)
        alpha = alpha * soft.astype(np.float32)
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
        # soft contact shadow where the torso meets the table edge
        _ex = int(round((edge_y(fcx / OUT_SCALE) * OUT_SCALE + ext * 0.4)))
        _rx, _ry = int(faceH_t * 1.25), max(4, int(faceH_t * 0.30))
        _pad = int(faceH_t * 0.6) + 8
        _cx0, _cy0 = max(0, int(fcx) - _rx - _pad), max(0, _ex - _ry - _pad)
        _cx1 = min(W, int(fcx) + _rx + _pad); _cy1 = min(H, _ex + _ry + _pad)
        if _cx1 > _cx0 and _cy1 > _cy0:
            _sm = np.zeros((_cy1 - _cy0, _cx1 - _cx0), np.float32)
            cv2.ellipse(_sm, (int(fcx) - _cx0, _ex - _cy0), (_rx, _ry),
                        0, 0, 360, 1.0, -1)
            _sm = cv2.GaussianBlur(_sm, (0, 0), max(2.0, faceH_t * 0.18))
            canvas[_cy0:_cy1, _cx0:_cx1] *= (1 - 0.22 * _sm[:, :, None])
        # wooden chair back behind the sitter (12 chairs, one per guest),
        # occluded by the table far-edge line like the bg furniture
        _sp = min([abs(fcx0 - _ocx) for _m2, _ocx, _ocy2, _of2, _oc2 in SLOTS if _m2 != n] or [9999])
        cw = int(round(min(faceH_t * 2.1, _sp * OUT_SCALE * 1.25)))
        chh = int(round(cw * chair.shape[0] / chair.shape[1]))
        cres = cv2.resize(chair, (cw, chh), interpolation=cv2.INTER_AREA)
        if blur > 0.05:
            cres = cv2.GaussianBlur(cres, (0, 0), blur * OUT_SCALE)
        cx0 = int(round(fcx - cw / 2))
        cy0c = int(round(fcy - faceH_t * 0.60))
        ca = cres[:, :, 3].astype(np.float32) / 255.0
        grows = (np.arange(chh) + cy0c)[:, None]
        cgx = (np.arange(cw) + cx0) / OUT_SCALE
        cline = edge_y(cgx) * OUT_SCALE
        csoft = np.clip(0.5 + (cline[None, :] - grows) / max(2.0, faceH_t * 0.10), 0.0, 1.0)
        ca = ca * csoft.astype(np.float32)
        ca = cv2.GaussianBlur(ca, (0, 0), 1.2 * OUT_SCALE)
        # never paint chair wood over a neighbour's face (dense centre
        # slots: chair width exceeds slot spacing)
        for _m, _mcx0, _mcy0, _mfh0, _ in SLOTS:
            if _m == n:
                continue
            _ex = int(round(_mcx0 * OUT_SCALE - cx0)); _ey = int(round(_mcy0 * OUT_SCALE - cy0c))
            _erx = int(round(_mfh0 * OUT_SCALE * 0.66)); _ery = int(round(_mfh0 * OUT_SCALE * 0.80))
            cv2.ellipse(ca, (_ex, _ey), (_erx, _ery), 0, 0, 360, 0.0, -1)
        xs0c, xs1c = max(0, cx0), min(W, cx0 + cw)
        ys0c, ys1c = max(0, cy0c), min(H, cy0c + chh)
        if xs1c > xs0c and ys1c > ys0c:
            fy0c, fy1c = ys0c - cy0c, ys1c - cy0c
            fx0c, fx1c = xs0c - cx0, xs1c - cx0
            sub_c = ca[fy0c:fy1c, fx0c:fx1c]
            selc = sub_c > 0.5
            fc = 1.0
            if selc.sum() > 100:
                cm = float(cres[fy0c:fy1c, fx0c:fx1c][selc].mean())
                bm = float(canvas[ys0c:ys1c, xs0c:xs1c][selc].mean())
                fc = float(np.clip((bm / max(1.0, cm)) ** 0.32, 0.60, 1.08))
            chf = cres[fy0c:fy1c, fx0c:fx1c][:, :, :3].astype(np.float32) * fc
            chf[:, :, 0] *= 0.90; chf[:, :, 2] *= 1.07
            chf = np.clip(chf, 0, 255)
            a3c = sub_c[:, :, None]
            canvas[ys0c:ys1c, xs0c:xs1c] = canvas[ys0c:ys1c, xs0c:xs1c] * (1 - a3c) + chf * a3c
        a3 = sub_a[:, :, None]
        canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a3) + figf[fy0:fy1, fx0:fx1] * a3
        print(f'[clean-hall] p{n:02d} cx={cx} h={h2} bottom={bottom_y} lumF={f:.3f} blur={blur:.2f}')
    cv2.imwrite(OUT, np.clip(canvas, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print('saved', OUT)


if __name__ == '__main__':
    main()
