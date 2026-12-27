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


def main():
    fin_path, scale_s, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    scale = float(scale_s)
    fin = cv2.imread(fin_path)
    src = cv2.imread(SRC)
    assert fin is not None and src is not None
    H, W = fin.shape[:2]
    src_r = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4)
    mask = np.zeros((H, W), np.float32)
    poly = (np.array(POLY_1X, np.float32) * scale).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1.0)
    for (x0, y0, x1, y1) in HAND_RECTS:
        cv2.rectangle(mask, (int(x0 * scale), int(y0 * scale)),
                      (int(x1 * scale), int(y1 * scale)), 0.0, -1)
    # v25: clean the far band beside the bread/candles — the source's
    # offset far plates ghosted translucent there (user item 3);
    # centre (bread+candles) and foreground settings untouched.
    for (_x0, _y0, _x1, _y1) in [(380, 690, 700, 770), (1090, 690, 1410, 770)]:
        cv2.rectangle(mask, (int(_x0 * scale), int(_y0 * scale)),
                      (int(_x1 * scale), int(_y1 * scale)), 0.0, -1)
    # source table near-edge sits ~10px above ours at the right lobe:
    # exclude the apron band under the FG-right plate (bar artifact)
    cv2.rectangle(mask, (int(1180 * scale), int(855 * scale)),
                  (int(1420 * scale), int(1008 * scale)), 0.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 3.5 * scale)  # v25: 9px feather ghosted far settings
    mask = np.clip(mask, 0, 1)[:, :, None]
    out = fin.astype(np.float32) * (1 - mask) + \
        src_r.astype(np.float32) * mask
    out = np.clip(out, 0, 255)
    rng = np.random.default_rng(23)
    noise = rng.normal(0, 2.2 * scale, (H, W, 1)).astype(np.float32)
    out = np.clip(out + noise * mask, 0, 255).astype(np.uint8)
    # v20: remove the settings-source ring artifact sitting on the
    # right charger rim (1x ~(1195,835), user full-frame review)
    _ring = np.zeros((H, W), np.uint8)
    cv2.ellipse(_ring, (int(1195 * scale), int(835 * scale)),
                (int(27 * scale), int(15 * scale)), 0, 0, 360, 1, -1)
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
