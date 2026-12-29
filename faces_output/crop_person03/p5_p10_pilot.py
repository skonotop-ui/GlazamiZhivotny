#!/usr/bin/env python3
"""P5 pilot: slot p10 garment colour alignment (canon green velvet -> ref red).

Costume mapping (frozen): ref p10 = c1490 housebook RED dress; canon v20
p10 garment = green velvet + gold brocade sleeve + fur collar. Pilot
recolours ONLY the green-velvet pixels (hue rotation in HSV, S/V kept)
inside a generous polygon, classified by colour + connected component.
Face oval hard-locked (maxdiff must be 0), gold brocade/fur/skin excluded
by classification. Feather ~14px at 2x (7px at 1x).

Outputs candidates (gitignored):
  masterpiece_hall_p5p10_cand_v21.jpg / masterpiece_hall_p5p10_cand_v21_2x.jpg
  p5_p10_sheet.png (canon | ref cell | candidate)
Asserts canon v20 shas; reports changed px, escape outside support, oval maxdiff.
"""
import hashlib
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CANON_SHA = {1: '31cf1c5d3752053fa48f5b24c6c61fbe3e8e22d47e57b51bbb4c06274361d85e',
             2: 'ff3938728722658403196cf92f885761b9a2f6e44a2ccfcb2699349f3de4de24'}
CANON_PATH = {1: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg'),
              2: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')}
CAND_NAME = {1: 'masterpiece_hall_p5p10_cand_v21.jpg', 2: 'masterpiece_hall_p5p10_cand_v21_2x.jpg'}
SLOT10 = (1307, 574, 94)  # 1x cx, cy, faceH
# generous polygon (1x) around p10 green velvet; colour classification trims it
POLY1X = [(1190, 645), (1355, 645), (1360, 770), (1320, 885), (1200, 890), (1155, 790), (1170, 685)]
TARGET_RED_H = 177.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_mask(shape, scale):
    H, W = shape[:2]
    poly = np.array([[int(x * scale), int(y * scale)] for x, y in POLY1X], np.int32)
    pmask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(pmask, [poly], 255)
    img = cv2.imread(CANON_PATH[scale])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # classify on lightly blurred copy: dark velvet hue is noisy per-pixel (V~8-25)
    cls = cv2.GaussianBlur(img, (0, 0), 1.2 * scale)
    hsv_c = cv2.cvtColor(cls, cv2.COLOR_BGR2HSV)
    h, s, v = hsv_c[:, :, 0].astype(int), hsv_c[:, :, 1].astype(int), hsv_c[:, :, 2].astype(int)
    # velvet is deep/dark (measured V~8-25 at 100%); gold brocade H~13-25 excluded by hue
    green = ((h >= 48) & (h <= 95) & (s >= 20) & (v >= 8) & (pmask > 0)).astype(np.uint8)
    # connected components: keep those touching polygon interior with area >= 300*scale^2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(green, 8)
    keep = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 200 * scale * scale:
            keep[lab == i] = 255
    # face oval lock (ellipse radii 0.52/0.66 * faceH), dilated by feather+margin
    cx, cy, fh = SLOT10[0] * scale, SLOT10[1] * scale, SLOT10[2] * scale
    oval = np.zeros((H, W), np.uint8)
    cv2.ellipse(oval, (cx, cy), (int(fh * 0.52), int(fh * 0.66)), 0, 0, 360, 255, -1)
    k = int(round((14 * scale) + 6)) * 2 + 1
    oval_d = cv2.dilate(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    keep[oval_d > 0] = 0
    return img, hsv, keep, oval


def recolor(scale):
    img, hsv, mask, oval = build_mask(cv2.imread(CANON_PATH[scale]).shape, scale)
    m = mask > 0
    assert int(m.sum()) >= 500 * scale * scale, f'mask too small at {scale}x: {int(m.sum())}px — aborting (fail-closed)'
    med_h = float(np.median(hsv[:, :, 0][m]))
    delta = (TARGET_RED_H - med_h) % 180.0
    print(f'[p5p10] {scale}x mask_px={int(m.sum())} medianH={med_h:.1f} delta={delta:.1f} -> target {TARGET_RED_H}')
    hsv_f = hsv.astype(np.float32)
    h_new = (hsv_f[:, :, 0] + delta) % 180.0
    shifted = hsv.copy()
    shifted[:, :, 0] = h_new.astype(np.uint8)
    shifted_bgr = cv2.cvtColor(shifted, cv2.COLOR_HSV2BGR).astype(np.float32)
    # feathered alpha: blur mask (sigma ~ feather/4), clamp
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3.5 * scale)
    alpha = np.clip(alpha, 0, 1)[:, :, None]
    out = img.astype(np.float32) * (1 - alpha) + shifted_bgr * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)
    # identity lock measured PRE-encode (JPEG q95 re-encode adds uniform +-3 noise
    # frame-wide; the recolor itself must not touch a single oval pixel)
    oval_er0 = cv2.erode(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    pre_max = int(np.abs(out.astype(int) - img.astype(int))[oval_er0].max())
    print(f'[p5p10] {scale}x pre-encode oval maxdiff={pre_max}')
    assert pre_max == 0, pre_max
    cand = os.path.join(HERE, CAND_NAME[scale])
    assert cv2.imwrite(cand, out, [cv2.IMWRITE_JPEG_QUALITY, 95]), cand
    cand_im = cv2.imread(cand)
    # verification on encoded candidate vs canon
    d = np.abs(cand_im.astype(int) - img.astype(int)).max(axis=2)
    k = int(round(20 * scale)) * 2 + 1
    support = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    esc = (d > 8) & ~support
    oval_m = oval > 0
    km = int(round(0.60 * scale)) | 1
    oval_er = cv2.erode(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (km, km))) > 0
    rep = {'changed_gt8': int((d > 8).sum()), 'escape_gt8': int(esc.sum()),
           'oval_maxdiff_post_jpeg': int(d[oval_er].max()) if oval_er.any() else -1,
           'oval_maxdiff_pre_encode': pre_max,
           'sha256': sha256(cand)}
    print(f'[p5p10] {scale}x candidate: {rep}')
    assert rep['escape_gt8'] == 0 and pre_max == 0, rep
    return cand, rep


def main():
    for scale in (1, 2):
        assert sha256(CANON_PATH[scale]) == CANON_SHA[scale], f'canon {scale}x sha mismatch (v20 expected)'
    print('[p5p10] canon v20 shas asserted OK')
    results = {}
    for scale in (1, 2):
        cand, rep = recolor(scale)
        results[scale] = rep
    # sheet at 2x: canon | ref cell | candidate (p10 zone)
    canon2 = cv2.imread(CANON_PATH[2]); cand2 = cv2.imread(os.path.join(HERE, CAND_NAME[2]))
    board = cv2.imread(os.path.join(ROOT, 'costume_refs_baden_wuerttemberg_15c', 'assignment_board_12.jpg'))
    H, W = board.shape[:2]
    rx0, ry0, rx1, ry1 = int(W / 4), int(2 * H / 3), int(2 * W / 4), H
    ref = board[ry0:ry1, rx0:rx1]
    x0, y0, x1, y1 = [int(v * 2) for v in (1120, 480, 1500, 950)]
    cz, kz = canon2[y0:y1, x0:x1], cand2[y0:y1, x0:x1]
    th = cz.shape[0]
    ref_r = cv2.resize(ref, (cz.shape[1], th))
    def bar(txt, w):
        b = np.zeros((34, w, 3), np.uint8)
        cv2.putText(b, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
        return b
    sheet = np.concatenate([
        bar('CANON v20 p10 zone', cz.shape[1]), cz.T if False else cz,
    ], axis=0) if False else None
    cols = []
    for lab, im in (('CANON v20 (green velvet)', cz), ('REF p10 board cell (red dress)', ref_r), ('CANDIDATE v21 (velvet->red)', kz)):
        cols.append(np.concatenate([bar(lab, im.shape[1]), im], axis=0))
    sheet = np.concatenate(cols, axis=1)
    cv2.imwrite(os.path.join(HERE, 'p5_p10_sheet.png'), sheet)
    print('[p5p10] sheet saved', sheet.shape)
    for s, r in results.items():
        print(s, r)


if __name__ == '__main__':
    main()
