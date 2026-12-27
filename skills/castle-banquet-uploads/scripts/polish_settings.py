#!/usr/bin/env python3
"""Blend per-person place settings from the settings polish edit
(faces_input/clean_start/polish_settings_source.jpg, 1365x768) into a
seater+tabletop-polished final. Mask: tabletop trapezoid minus the
twelve hand rectangles (inflated), feathered — the generator's hands
never reach the final; only plates/goblets on the table surface do.
Run AFTER polish_tabletop.py. Faces/hands stay pixel-identical.

Usage (repo root):
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    skills/castle-banquet-uploads/scripts/polish_settings.py \
    faces_output/masterpiece_hall_costumed.jpg 1 OUT.jpg
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SRC = os.path.join(ROOT, 'faces_input', 'clean_start',
                   'polish_settings_source.jpg')

POLY_1X = [(645, 668), (1150, 668), (1330, 900), (1400, 1008),
           (360, 1008), (505, 900)]
# hand rectangles (x0, y0, x1, y1) in 1x coords, inflated ~8px;
# settings pixels under hands are excluded (generator hands banned)
HAND_RECTS = [
    (290, 780, 570, 900), (420, 730, 580, 820), (535, 705, 700, 785),
    (600, 680, 750, 750), (635, 635, 765, 695), (755, 640, 885, 700),
    (865, 640, 995, 700), (940, 635, 1070, 695), (1110, 695, 1210, 750),
    (1240, 700, 1360, 780), (1160, 735, 1290, 805), (1300, 790, 1510, 900),
]


VP = (682.0, 300.0)
# foreground cutlery (residuals pass 2026-12-27): FG chargers fall
# outside POLY so settings-source cutlery cannot reach them; draw
# two knives in final space in the visible table slivers beside the
# FG goblets (p01 right of goblet, p12 left of goblet), direction
# toward the vanishing point like the mid-table cutlery. Coordinates
# in 1x space: (centre_x, centre_y, knife_length).
# v17 deep pass: moved onto the empty front tabletop below the FG
# chargers — the v16 spots (405,780)/(1310,800) drew the blades over
# the p01/p02 hands and a floating tip by p11 (critique pass, 2x)
FG_KNIVES = [(520, 845, 58), (1120, 855, 54)]


def draw_fg_cutlery(img, scale):
    # v19: opaque eroded core + soft dark edge band (v18's blurred
    # thin blade peaked below alpha 1 and read as a transparent ghost)
    steel = np.array([98, 102, 110], np.float32)       # BGR blade core (v20 darker)
    steel_edge = np.array([74, 78, 86], np.float32)    # soft edge band
    steel_hi = np.array([136, 141, 150], np.float32)   # spine light
    wood = np.array([36, 50, 68], np.float32)          # handle (BGR warm brown)
    wood_edge = np.array([28, 40, 56], np.float32)
    geoms = []
    for (cx, cy, L) in FG_KNIVES:
        cx, cy, L = cx * scale, cy * scale, L * scale
        d = np.array([VP[0] * scale - cx, VP[1] * scale - cy], float)
        d = d / np.linalg.norm(d)
        v = np.array([-d[1], d[0]])
        C = np.array([cx, cy])
        def P(a, b, C=C, d=d, v=v):
            return (C + d * a + v * b).round().astype(int)
        hw = 5.4 * scale  # v20 wider blade (reads solid, not a sliver)
        blade = np.array([P(-0.02 * L, -hw * 0.75), P(0.16 * L, -hw),
                          P(0.36 * L, -hw * 0.55), P(0.50 * L, 0),
                          P(0.36 * L, hw * 0.55), P(0.16 * L, hw),
                          P(-0.02 * L, hw * 0.75)], np.int32)
        spine = np.array([P(0.02 * L, -hw * 0.35), P(0.34 * L, -hw * 0.30),
                          P(0.46 * L, 0), P(0.34 * L, hw * 0.10),
                          P(0.02 * L, hw * 0.15)], np.int32)
        handle = np.array([P(-0.50 * L, -3.4 * scale),
                           P(-0.03 * L, -3.4 * scale),
                           P(-0.03 * L, 3.4 * scale),
                           P(-0.50 * L, 3.4 * scale)], np.int32)
        geoms.append((blade, spine, handle, P, L))
    H, W = img.shape[:2]
    shadow = np.zeros((H, W), np.float32)
    sh_off = np.array([2.5 * scale, 4.0 * scale], np.int32)
    for blade, spine, handle, P, L in geoms:
        cv2.fillPoly(shadow, [blade + sh_off], 0.5)
        cv2.fillPoly(shadow, [handle + sh_off], 0.5)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 1.4 * scale)
    out = img.astype(np.float32) * (1 - shadow[:, :, None] * 0.85)
    def blend(poly, color, alpha=1.0, sigma=1.4):
        nonlocal out
        m = np.zeros((H, W), np.float32)
        cv2.fillPoly(m, [poly], alpha)
        m = cv2.GaussianBlur(m, (0, 0), sigma * scale)
        out = out * (1 - m[:, :, None]) + color[None, None, :] * m[:, :, None]
    def blend_core(poly, color):
        # opaque interior: eroded polygon at alpha 1 over the soft edge
        nonlocal out
        m = np.zeros((H, W), np.float32)
        cv2.fillPoly(m, [poly], 1.0)
        k = max(3, int(round(3 * scale)) | 1)
        core = cv2.erode(m, np.ones((k, k), np.uint8))
        out = out * (1 - core[:, :, None]) + color[None, None, :] * core[:, :, None]
    for blade, spine, handle, P, L in geoms:
        blend(blade, steel_edge)
        blend_core(blade, steel)
        blend(spine, steel_hi, 0.25)
        blend(handle, wood_edge)
        blend_core(handle, wood)
        for fa in (-0.38, -0.18):
            m = np.zeros((H, W), np.float32)
            cv2.circle(m, tuple(P(fa * L, 0)), max(1, int(1.0 * scale)),
                       0.6, -1)
            m = cv2.GaussianBlur(m, (0, 0), 0.8 * scale)
            out = out * (1 - m[:, :, None]) + \
                np.array([122, 116, 106], np.float32)[None, None, :] * \
                m[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _gc_cut(roi):
    """GrabCut item cutout (sheet1-verified): rect init, keep
    non-border components >60px, fill holes."""
    h, w = roi.shape[:2]
    gm = np.zeros((h, w), np.uint8)
    cv2.grabCut(roi, gm, (4, 4, w - 8, h - 8),
                np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64), 5, cv2.GC_INIT_WITH_RECT)
    fg = np.where((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD),
                  255, 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    border = set(np.unique(np.concatenate(
        [lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])))
    keep = np.zeros_like(fg)
    for i in range(1, n):
        if i not in border and stats[i, cv2.CC_STAT_AREA] > 60:
            keep[lab == i] = 255
    inv = np.where(keep > 0, 0, 255).astype(np.uint8)
    n2, lab2 = cv2.connectedComponents(inv, 4)
    bord = set(np.unique(np.concatenate(
        [lab2[0, :], lab2[-1, :], lab2[:, 0], lab2[:, -1]])))
    for i in range(1, n2):
        if i not in bord:
            keep[lab2 == i] = 255
    return keep


def main():
    fin_path, scale_s, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    scale = float(scale_s)
    fin = cv2.imread(fin_path)
    src = cv2.imread(SRC)
    assert fin is not None and src is not None
    H, W = fin.shape[:2]
    src_r = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4)
    out = fin.astype(np.float32)

    def sc(v):
        return int(round(v * scale))

    def paste_alpha(x0, y0, alpha255):
        """Composite src_r crop at (x0,y0) [final-scale coords] with
        hard alpha: 1px erode + 1.1px feather (v26 user item 3)."""
        h, w = alpha255.shape
        a = alpha255.astype(np.float32) / 255.0
        k = max(3, int(round(3 * scale)) | 1)
        a = cv2.erode(a, np.ones((k, k), np.uint8))
        a = cv2.GaussianBlur(a, (0, 0), 1.1 * scale)
        a = np.clip(a, 0, 1)[:, :, None]
        crop = src_r[y0:y0 + h, x0:x0 + w].astype(np.float32)
        out[y0:y0 + h, x0:x0 + w] = crop * a + out[y0:y0 + h, x0:x0 + w] * (1 - a)

    def gc_item(box1x):
        x0, y0, x1, y1 = [sc(v) for v in box1x]
        pad = sc(6)
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        roi = src_r[y0:y1 + pad, x0:x1 + pad].copy()
        return x0, y0, _gc_cut(roi)

    # --- GrabCut items: FG chargers + centre bread (with its plate)
    # boxes measured on v26 item crops (fractions of crop frames)
    for box in [(510, 790, 715, 840), (1045, 810, 1285, 860),
                (810, 718, 1040, 808)]:
        x0, y0, m = gc_item(box)
        paste_alpha(x0, y0, m)

    # --- polygon silhouettes: standing goblets + candles (1x coords,
    # fraction-measured on v26_crop_*.jpg item crops)
    def poly_item(box1x, polys, ellipses):
        bx0, by0, bx1, by1 = box1x
        x0, y0 = sc(bx0), sc(by0)
        w, h = sc(bx1 - bx0), sc(by1 - by0)
        m = np.zeros((h, w), np.uint8)
        for poly in polys:
            pts = np.array([(sc(px - bx0), sc(py - by0))
                            for px, py in poly], np.int32)
            cv2.fillPoly(m, [pts], 255)
        for (cx, cy, rx, ry) in ellipses:
            cv2.ellipse(m, (sc(cx - bx0), sc(cy - by0)),
                        (max(1, sc(rx)), max(1, sc(ry))), 0, 0, 360, 255, -1)
        paste_alpha(x0, y0, m)

    # goblet left: cup trapezoid + stem + foot dome (v26_crop_gobletL)
    poly_item((678, 708, 742, 842),
              [[(686, 720), (700, 714), (726, 713), (737, 720), (733, 760), (724, 778), (702, 780), (692, 762)],
               [(707, 776), (720, 776), (720, 815), (707, 815)]],
              [(713, 826, 24, 12)])
    # goblet right (v26_crop_gobletR)
    poly_item((1062, 710, 1118, 826),
              [[(1069, 718), (1110, 716), (1106, 770), (1073, 772)],
               [(1084, 770), (1096, 770), (1096, 810), (1084, 810)]],
              [(1090, 815, 19, 9)])
    # candles: flame teardrop + column + saucer (v26_crop_candleLR)
    poly_item((790, 700, 850, 782),
              [[(822, 706), (830, 718), (828, 728), (816, 726), (814, 715)],
               [(808, 722), (836, 722), (837, 772), (807, 772)]],
              [(822, 773, 26, 6)])
    poly_item((960, 694, 1012, 774),
              [[(989, 700), (997, 712), (995, 722), (985, 720), (983, 709)],
               [(977, 716), (1003, 716), (1004, 764), (976, 764)]],
              [(990, 765, 24, 5)])

    # --- far-row place plates: ONE cut plate cloned per far seat
    # (alternating mirror), aligned to seat centres on the far edge
    _px0, _py0 = sc(620), sc(740)
    _plate_roi = src_r[_py0:sc(770), _px0:sc(715)].astype(np.float32)
    _pm = np.zeros(_plate_roi.shape[:2], np.uint8)
    cv2.ellipse(_pm, (sc(667 - 620), sc(754 - 740)),
                (max(1, sc(39)), max(1, sc(8))), 0, 0, 360, 255, -1)
    _pa = cv2.GaussianBlur(_pm.astype(np.float32) / 255.0,
                           (0, 0), 1.1 * scale)[:, :, None]
    for idx, cx1x in enumerate([813, 888, 963, 1038]):
        tw, th = sc(70), sc(15)
        tim = cv2.resize(_plate_roi, (tw, th),
                         interpolation=cv2.INTER_LINEAR)
        ta = cv2.resize(_pa, (tw, th), interpolation=cv2.INTER_LINEAR)
        if ta.ndim == 2: ta = ta[:, :, None]
        if idx % 2:
            tim = tim[:, ::-1]; ta = ta[:, ::-1]
        tx, ty = sc(cx1x) - tw // 2, sc(664) - th // 2
        out[ty:ty + th, tx:tx + tw] = tim * ta + out[ty:ty + th, tx:tx + tw] * (1 - ta)

    out = np.clip(out, 0, 255).astype(np.uint8)
    # v26: remove the settings-source lollipop artifact on the right
    # charger (circle ~(1150,824) + stick to ~(1168,862), 1x coords;
    # the old (1195,835) patch missed it, leaving the grey blur spot)
    _ring = np.zeros((H, W), np.uint8)
    cv2.ellipse(_ring, (sc(1189), sc(848)), (sc(13), sc(15)), 0, 0, 360, 1, -1)
    cv2.line(_ring, (sc(1192), sc(858)), (sc(1225), sc(910)),
             1, max(1, sc(5)))
    out = cv2.inpaint(out, _ring, 8 * scale, cv2.INPAINT_TELEA)
    _rb = cv2.GaussianBlur(out, (0, 0), 1.2 * scale).astype(np.float32)
    _rm = cv2.GaussianBlur(_ring.astype(np.float32) / 255.0,
                           (0, 0), 3 * scale)[:, :, None]
    out = np.clip(out.astype(np.float32) * (1 - _rm) + _rb * _rm,
                  0, 255).astype(np.uint8)
    out = draw_fg_cutlery(out, scale)
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'[settings] {fin_path} x{scale:g} -> {out_path}')


if __name__ == '__main__':
    main()
