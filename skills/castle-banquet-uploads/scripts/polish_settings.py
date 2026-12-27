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
    SPR = os.path.join(ROOT, 'faces_input', 'clean_start', 'sprites')

    def sc(v):
        return int(round(v * scale))

    def load_sprite(name):
        img = cv2.imread(os.path.join(SPR, name), cv2.IMREAD_UNCHANGED)
        assert img is not None, name
        return img

    def shadow(cx, cy, rx, ry, strength=0.22, sigma=3.0):
        m = np.zeros((max(1, 2 * ry + 12), max(1, 2 * rx + 12)), np.float32)
        cv2.ellipse(m, (m.shape[1] // 2, m.shape[0] // 2), (rx, ry),
                    0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), sigma * scale)
        x0, y0 = cx - m.shape[1] // 2, cy - m.shape[0] // 2
        x1, y1 = x0 + m.shape[1], y0 + m.shape[0]
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(W, x1), min(H, y1)
        if sx1 <= sx0 or sy1 <= sy0:
            return
        sub = m[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        out[sy0:sy1, sx0:sx1] *= (1 - strength * sub[:, :, None])

    def paste_sprite(spr, cx, cy, tw=None, th=None, flip=False, tint=1.0,
                     anchor='center'):
        h0, w0 = spr.shape[:2]
        if tw is None:
            tw = max(2, int(round(w0 * th / h0)))
        if th is None:
            th = max(2, int(round(h0 * tw / w0)))
        interp = cv2.INTER_AREA if (tw < w0 or th < h0) else cv2.INTER_LINEAR
        s = cv2.resize(spr, (tw, th), interpolation=interp)
        if flip:
            s = s[:, ::-1]
        x0 = sc(cx) - tw // 2
        y0 = sc(cy) - th // 2 if anchor == 'center' else sc(cy) - th
        a = np.clip(s[:, :, 3].astype(np.float32) / 255.0 * 1.12 - 0.05,
                    0, 1)[:, :, None]
        rgb = s[:, :, :3].astype(np.float32) * tint
        xa, ya = max(0, x0), max(0, y0)
        xb, yb = min(W, x0 + tw), min(H, y0 + th)
        if xb <= xa or yb <= ya:
            return
        aa = a[ya - y0:yb - y0, xa - x0:xb - x0]
        out[ya:yb, xa:xb] = rgb[ya - y0:yb - y0, xa - x0:xb - x0] * aa + \
            out[ya:yb, xa:xb] * (1 - aa)

    plate = load_sprite('plate_charger.png')
    goblet = load_sprite('goblet_p01.png')
    # --- plates: far row (1.1 * head fh per seat), FG chargers, bread plate
    for idx, (cx, fh) in enumerate([(813, 53), (888, 52), (963, 52),
                                    (1038, 53)]):
        pw = int(round(1.13 * fh))
        ph = max(4, int(round(pw * plate.shape[0] / plate.shape[1])))
        shadow(sc(cx), sc(673), sc(pw * 0.52), max(2, sc(ph * 0.62)), 0.30)
        paste_sprite(plate, cx, 668, tw=sc(pw), flip=(idx % 2 == 1))
    shadow(sc(618), sc(818), sc(104), sc(26), 0.34)  # v28: shadow shifted down
    paste_sprite(plate, 618, 802, tw=sc(200))          # FG left charger (up 1/3h from edge)
    shadow(sc(1208), sc(810), sc(96), sc(24), 0.34)
    paste_sprite(plate, 1208, 795, tw=sc(185))         # FG right charger (on-table, up from edge)
    shadow(sc(922), sc(812), sc(106), sc(26), 0.30)
    paste_sprite(plate, 922, 799, tw=sc(205))          # bread plate
    # --- bread loaf (GrabCut, as v26) over its sprite plate
    bx0, by0 = sc(804), sc(712)
    roi = src_r[by0:sc(814), bx0:sc(1046)].copy()
    bm = _gc_cut(roi)
    ba = bm.astype(np.float32) / 255.0
    ba = cv2.erode(ba, np.ones((max(3, int(round(3 * scale)) | 1),) * 2,
                               np.uint8))
    ba = np.clip(cv2.GaussianBlur(ba, (0, 0), 1.1 * scale), 0, 1)[:, :, None]
    bh, bw = ba.shape[:2]
    out[by0:by0 + bh, bx0:bx0 + bw] = \
        roi.astype(np.float32) * ba + out[by0:by0 + bh, bx0:bx0 + bw] * (1 - ba)
    # --- v30: food abundance (user-authorized): two smaller loaf clones
    # from the same GrabCut loaf (one flipped) with contact shadows, in
    # the open tabletop between the FG chargers and the candles.
    for _lcx, _lcy, _lw, _flip in [(758, 768, 95, False), (1108, 762, 95, True)]:
        shadow(sc(_lcx), sc(_lcy + 26), sc(_lw * 0.5), sc(10), 0.30)
        _tw2 = sc(_lw)
        _th2 = max(2, int(round(bh * _tw2 / bw)))
        _interp = cv2.INTER_AREA if _tw2 < bw else cv2.INTER_LINEAR
        _r2 = cv2.resize(roi, (_tw2, _th2), interpolation=_interp)
        _a2 = cv2.resize(ba, (_tw2, _th2), interpolation=_interp)
        if _flip:
            _r2 = _r2[:, ::-1]
            _a2 = _a2[:, ::-1]
        _x0 = sc(_lcx) - _tw2 // 2
        _y0 = sc(_lcy) - _th2 // 2
        _xa, _ya = max(0, _x0), max(0, _y0)
        _xb, _yb = min(W, _x0 + _tw2), min(H, _y0 + _th2)
        if _xb > _xa and _yb > _ya:
            _aa = _a2[_ya - _y0:_yb - _y0, _xa - _x0:_xb - _x0][:, :, None]  # resize drops the singleton channel
            out[_ya:_yb, _xa:_xb] = \
                _r2[_ya - _y0:_yb - _y0, _xa - _x0:_xb - _x0].astype(np.float32) * _aa + \
                out[_ya:_yb, _xa:_xb] * (1 - _aa)
    # --- candles on saucers (plate sprite darkened as holder dish)
    # v28 (user): saucer FIRST, candle anchored by its bottom-centre
    # point on the saucer; right candle moved away from the bread.
    for spr_name, cx, saucer_cy, th1x in [('candleL.png', 812, 776, 64),
                                          ('candleR.png', 1060, 770, 67)]:
        shadow(sc(cx), sc(saucer_cy + 6), sc(36), sc(8), 0.32, 2.5)
        paste_sprite(plate, cx, saucer_cy, tw=sc(66), tint=0.62)
        paste_sprite(load_sprite(spr_name), cx, saucer_cy + 2, th=sc(th1x),
                     anchor='base')
    # --- standing goblets: p01 sprite, height 0.74 * neighbour head fh
    # v28 (user): standing goblet REMOVED - a guest without a goblet
    # looks normal; the synthesized sprite read as a thimble with a
    # cut bowl. Sprite file retained unused.
    # v27 (user): FG knives REMOVED entirely (read as splinters over
    # the table edge); draw_fg_cutlery retained unused for reference.
    out = np.clip(out, 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'[settings] {fin_path} x{scale:g} -> {out_path}')


if __name__ == '__main__':
    main()
