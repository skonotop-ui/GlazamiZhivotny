#!/usr/bin/env python3
"""P5 cumulative colour batch v22: p10 pilot (locked params) + p11 pilot,
applied to canon v20 decoded pixels, encoded ONCE (no double JPEG).

p10 stage replicates p5_p10_pilot.py exactly (mask counts asserted).
p11 stage: brown velvet (canon) -> blue Schaube (ref Eberhard 1492):
hue rotation to H~108 with S x0.78 (pale steel-blue ref under candlelight),
tight polygon + hand/neck exclusion rects + component filter + p11 oval lock.
Canon p11 is clean-shaven (beard at right belongs to p12) — beard never added,
p12 beard/garment protected spatially.

Outputs: masterpiece_hall_p5batch_cand_v22.jpg / _2x.jpg, sheets
p5_p11_sheet.png (canon|ref|v22), p5_p10_retained_sheet.png (v21|v22).
Asserts: canon v20 shas; p10 mask counts (740@1x/3437@2x); ovals pre-encode
maxdiff==0 (p10+p11); escape vs canon outside union support == 0;
diff vs v21 confined to p11 support (cumulative equivalence).
"""
import hashlib
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CANON_SHA = {1: '31cf1c5d3752053fa48f5b24c6c61fbe3e8e22d47e57b51bbb4c06274361d85e',
             2: 'ff3938728722658403196cf92f885761b9a2f6e44a2ccfcb2699349f3de4de24'}
CANON_PATH = {1: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg'),
              2: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')}
CAND_NAME = {1: 'masterpiece_hall_p5batch_cand_v22e.jpg', 2: 'masterpiece_hall_p5batch_cand_v22e_2x.jpg'}
V21_PATH = {1: os.path.join(HERE, 'masterpiece_hall_p5p10_cand_v21.jpg'),
            2: os.path.join(HERE, 'masterpiece_hall_p5p10_cand_v21_2x.jpg')}
SLOT10 = (1307, 574, 94)
SLOT11 = (1382, 562, 114)
POLY10 = [(1190, 645), (1355, 645), (1360, 770), (1320, 885), (1200, 890), (1155, 790), (1170, 685)]
POLY11 = [(1346, 652), (1402, 662), (1428, 702), (1508, 715), (1510, 802), (1465, 850),
          (1436, 816), (1390, 844), (1346, 796), (1336, 712), (1338, 672)]
EXCL11 = [(1405, 685, 1512, 732),   # fur collar band (centre) — keep fur untouched
          (1428, 712, 1528, 862),   # goblet (metal classified brown in shadow) — v22 defect fix
          (1402, 782, 1498, 878),   # gripping hand + goblet base zone
          (1322, 808, 1402, 862),   # left fingers behind cuff
          (1488, 792, 1625, 872),   # flat hand on table (right)
          (1362, 628, 1408, 660)]   # neck skin strip (narrowed: shoulder cap stays)
EXPECT_P10_MASK = {1: 740, 2: 3437}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_mask(img, scale, poly1x, h_lo, h_hi, s_min, v_min, v_max, min_area,
               slot, excl_rects=(), v_grow_min=None, grow_px=0):
    H, W = img.shape[:2]
    poly = np.array([[int(x * scale), int(y * scale)] for x, y in poly1x], np.int32)
    pmask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(pmask, [poly], 255)
    cls = cv2.GaussianBlur(img, (0, 0), 1.2 * scale)
    hsv_c = cv2.cvtColor(cls, cv2.COLOR_BGR2HSV)
    h, s, v = hsv_c[:, :, 0].astype(int), hsv_c[:, :, 1].astype(int), hsv_c[:, :, 2].astype(int)
    sel = ((h >= h_lo) & (h <= h_hi) & (s >= s_min) & (v >= v_min) & (v <= v_max) & (pmask > 0)).astype(np.uint8)
    for (rx0, ry0, rx1, ry1) in excl_rects:
        sel[int(ry0 * scale):int(ry1 * scale), int(rx0 * scale):int(rx1 * scale)] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sel, 8)
    keep = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area * scale * scale:
            keep[lab == i] = 255
    if v_grow_min is not None and grow_px > 0:
        # grow into adjacent shadowed velvet (same hue/sat class, darker V):
        # catches dark sleeve top that V>=v_min missed, without reaching fur/table
        cand2 = ((h >= h_lo) & (h <= h_hi) & (s >= s_min) & (v >= v_grow_min) & (v <= v_max)
                 & (pmask > 0)).astype(np.uint8)
        for (rx0, ry0, rx1, ry1) in excl_rects:
            cand2[int(ry0 * scale):int(ry1 * scale), int(rx0 * scale):int(rx1 * scale)] = 0
        kg = int(round(grow_px * scale)) * 2 + 1
        near = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))) > 0
        keep[(cand2 > 0) & near] = 255
    cx, cy, fh = slot[0] * scale, slot[1] * scale, slot[2] * scale
    oval = np.zeros((H, W), np.uint8)
    cv2.ellipse(oval, (cx, cy), (int(fh * 0.52), int(fh * 0.66)), 0, 0, 360, 255, -1)
    k = int(round(14 * scale + 6)) * 2 + 1
    oval_d = cv2.dilate(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    keep[oval_d > 0] = 0
    return keep, oval


def transform(img, scale, mask, target_h, s_scale=1.0, s_cap=255):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = mask > 0
    med_h = float(np.median(hsv[:, :, 0][m]))
    delta = (target_h - med_h) % 180.0
    shifted = hsv.copy()
    shifted[:, :, 0] = ((hsv[:, :, 0].astype(np.float32) + delta) % 180.0).astype(np.uint8)
    if s_scale != 1.0 or s_cap < 255:
        shifted[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * s_scale, 0, s_cap).astype(np.uint8)
    shifted_bgr = cv2.cvtColor(shifted, cv2.COLOR_HSV2BGR).astype(np.float32)
    alpha = np.clip(cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3.5 * scale), 0, 1)[:, :, None]
    out = np.clip(img.astype(np.float32) * (1 - alpha) + shifted_bgr * alpha, 0, 255).astype(np.uint8)
    return out, med_h, delta


def support_of(mask, scale):
    k = int(round(20 * scale)) * 2 + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def oval_eroded(oval):
    return cv2.erode(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0


def process(scale):
    canon = cv2.imread(CANON_PATH[scale])
    # --- stage 1: p10 (locked pilot params) ---
    mask10, oval10 = build_mask(canon, scale, POLY10, 48, 95, 20, 8, 255, 200, SLOT10)
    assert int((mask10 > 0).sum()) == EXPECT_P10_MASK[scale], \
        f'p10 mask drift {scale}x: {int((mask10>0).sum())} != {EXPECT_P10_MASK[scale]}'
    stage1, med10, d10 = transform(canon, scale, mask10, 177.0, 1.0)
    print(f'[v22] {scale}x p10 mask={int((mask10>0).sum())} medianH={med10:.1f} delta={d10:.1f}')
    # --- stage 2: p11 brown -> blue ---
    mask11, oval11 = build_mask(stage1, scale, POLY11, 5, 32, 22, 20, 165, 250, SLOT11, EXCL11,
                                v_grow_min=10, grow_px=10)
    n11 = int((mask11 > 0).sum())
    assert n11 >= 800 * scale * scale, f'p11 mask too small {scale}x: {n11}'
    stage2, med11, d11 = transform(stage1, scale, mask11, 112.0, 0.55, 120)
    print(f'[v22] {scale}x p11 mask={n11} medianH={med11:.1f} delta={d11:.1f} S x0.55 cap120')
    # oval identity lock pre-encode (both slots) vs canon
    d_pre = np.abs(stage2.astype(int) - canon.astype(int)).max(axis=2)
    pre10 = int(d_pre[oval_eroded(oval10)].max()); pre11 = int(d_pre[oval_eroded(oval11)].max())
    print(f'[v22] {scale}x pre-encode oval maxdiff p10={pre10} p11={pre11}')
    assert pre10 == 0 and pre11 == 0
    cand = os.path.join(HERE, CAND_NAME[scale])
    assert cv2.imwrite(cand, stage2, [cv2.IMWRITE_JPEG_QUALITY, 95]), cand
    cand_im = cv2.imread(cand)
    sup_union = support_of(mask10, scale) | support_of(mask11, scale)
    d = np.abs(cand_im.astype(int) - canon.astype(int)).max(axis=2)
    esc_canon = int(((d > 8) & ~sup_union).sum())
    v21 = cv2.imread(V21_PATH[scale])
    d21 = np.abs(cand_im.astype(int) - v21.astype(int)).max(axis=2)
    esc_v21 = int(((d21 > 8) & ~support_of(mask11, scale)).sum())
    rep = {'mask10': int((mask10 > 0).sum()), 'mask11': n11,
           'changed_gt8_vs_canon': int((d > 8).sum()), 'escape_vs_canon': esc_canon,
           'escape_vs_v21_outside_p11': esc_v21, 'sha256': sha256(cand)}
    print(f'[v22] {scale}x candidate: {rep}')
    assert esc_canon == 0 and esc_v21 == 0, rep
    return cand, rep


def bar(txt, w):
    b = np.zeros((34, w, 3), np.uint8)
    cv2.putText(b, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    return b


def sheet_p11():
    canon2 = cv2.imread(CANON_PATH[2]); cand2 = cv2.imread(os.path.join(HERE, CAND_NAME[2]))
    board = cv2.imread(os.path.join(ROOT, 'costume_refs_baden_wuerttemberg_15c', 'assignment_board_12.jpg'))
    H, W = board.shape[:2]
    ref = board[int(2 * H / 3):H, int(2 * W / 4):int(3 * W / 4)]
    x0, y0, x1, y1 = [int(v * 2) for v in (1290, 470, 1620, 950)]
    cz, kz = canon2[y0:y1, x0:x1], cand2[y0:y1, x0:x1]
    ref_r = cv2.resize(ref, (cz.shape[1], cz.shape[0]))
    cols = []
    for lab, im in (('CANON v20 p11 zone (brown)', cz), ('REF p11 (blue Schaube)', ref_r), ('CANDIDATE v22 (brown->blue)', kz)):
        cols.append(np.concatenate([bar(lab, im.shape[1]), im], axis=0))
    cv2.imwrite(os.path.join(HERE, 'p5_p11_sheet.png'), np.concatenate(cols, axis=1))


def sheet_p10retained():
    v21 = cv2.imread(V21_PATH[2]); cand2 = cv2.imread(os.path.join(HERE, CAND_NAME[2]))
    x0, y0, x1, y1 = [int(v * 2) for v in (1120, 480, 1500, 950)]
    a, b = v21[y0:y1, x0:x1], cand2[y0:y1, x0:x1]
    cols = []
    for lab, im in (('V21 p10 retained?', a), ('V22 p10 zone', b)):
        cols.append(np.concatenate([bar(lab, im.shape[1]), im], axis=0))
    cv2.imwrite(os.path.join(HERE, 'p5_p10_retained_sheet.png'), np.concatenate(cols, axis=1))


def main():
    for scale in (1, 2):
        assert sha256(CANON_PATH[scale]) == CANON_SHA[scale], f'canon {scale}x sha mismatch'
        assert sha256(V21_PATH[scale]) in ('ddcd7428e350d6b247715842ecf8d1112f3aff816f79510086d514be7488e99a',
                                           'a1647f6dec39c90bf21fc57d44c07f27f36a3d843eea159f9b09a002e997f1ab')
    print('[v22] canon v20 + v21 shas asserted OK')
    results = {}
    for scale in (1, 2):
        cand, rep = process(scale)
        results[scale] = rep
    sheet_p11(); sheet_p10retained()
    print('[v22] sheets saved')
    for s, r in results.items():
        print(s, r)


if __name__ == '__main__':
    main()
