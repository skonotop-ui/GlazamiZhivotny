#!/usr/bin/env python3
"""P5 structural pilot p12: red beret overlay (Christoph I ref) on canon v22.

Drawn-shape overlay with photographic integration (D2 technique):
gradient-shaded cap silhouette traced on the 100% head crop, fold arcs,
button + small gold jewel, contact shadow under the lower edge,
micro-blur + matched grain, feathered alpha. Identity lock adapted for
headwear: ZERO change at/below y>=498 (1x) frame-wide (rows assert),
i.e. brows/face/neck untouched pre-encode; ArcFace gate is the arbiter.
Candidate only; canon v22 asserted untouched.
Outputs: masterpiece_hall_p5p12beret_cand_v23.jpg / _2x.jpg, p5_p12_sheet.png
"""
import hashlib
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CANON_SHA = {1: '40aa7e5b4e1e91fbe0243e4a70f6790504bf783ee8e5dda9e2df3b1446b8e208',
             2: 'db6ad10e47bb246cd855818b55ec97c38376bf75b7154516854859f063597320'}
CANON_PATH = {1: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg'),
              2: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')}
CAND_NAME = {1: 'masterpiece_hall_p5p12beret_cand_v23b.jpg', 2: 'masterpiece_hall_p5p12beret_cand_v23b_2x.jpg'}
POLY1X = [(1458, 482), (1464, 450), (1496, 430), (1548, 419), (1602, 426),
          (1628, 450), (1632, 486), (1604, 476), (1552, 482), (1502, 484), (1476, 486)]
BASE = np.array([40.0, 42.0, 118.0])      # ref beret median BGR[53,56,157] x0.75 scene light
HI = np.array([52.0, 55.0, 150.0])
LO = np.array([22.0, 23.0, 64.0])
BUTTON = (1550, 431)
JEWEL = (1566, 448)
LOCK_Y1X = 498  # rows >= this (1x) must be pixel-identical pre-encode


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def render(img, scale):
    H, W = img.shape[:2]
    poly = np.array([[int(x * scale), int(y * scale)] for x, y in POLY1X], np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    # gradient colour field (vertical: HI top -> BASE mid -> LO bottom)
    ys = np.arange(H, dtype=np.float32)[:, None]
    y_top, y_bot = 419.0 * scale, 486.0 * scale
    t = np.clip((ys - y_top) / max(1.0, (y_bot - y_top)), 0, 1)[:, :, None]
    col = np.where(t < 0.45, HI[None, None, :] * (1 - (t / 0.45)) + BASE[None, None, :] * (t / 0.45),
                   BASE[None, None, :] * (1 - ((t - 0.45) / 0.55)) + LO[None, None, :] * ((t - 0.45) / 0.55))
    layer = np.repeat(col, W, axis=1).astype(np.float32)
    m = mask > 0
    # soft radial highlight upper-left
    hl = np.zeros((H, W), np.float32)
    cv2.ellipse(hl, (int(1512 * scale), int(444 * scale)), (int(58 * scale), int(24 * scale)),
                -8, 0, 360, 0.16, -1)
    hl = cv2.GaussianBlur(hl, (0, 0), 6.0 * scale)
    layer = layer + np.array([30.0, 34.0, 44.0])[None, None, :] * hl[:, :, None]
    # fold arcs from button (dark soft strokes)
    folds = np.zeros((H, W), np.float32)
    bx, by = BUTTON[0] * scale, BUTTON[1] * scale
    for (ex, ey) in []:  # v23b: radiating folds removed (read as umbrella spokes)
        pts = []
        for i in range(21):
            u = i / 20.0
            px = bx + (ex * scale - bx) * u
            py = by + (ey * scale - by) * u + np.sin(u * np.pi) * 5.0 * scale
            pts.append([px, py])
        cv2.polylines(folds, [np.array(pts, np.int32)], False, 0.30, max(1, int(round(2.2 * scale))),
                      cv2.LINE_AA)
    folds = cv2.GaussianBlur(folds, (0, 0), 1.1 * scale)
    layer = layer * (1 - folds[:, :, None])
    # button (small, same-family red — v23 black dot read as sticker)
    cv2.circle(layer, (int(bx), int(by)), max(1, int(round(3.2 * scale))), (BASE * 0.8).tolist(), -1)
    # jewel removed in v23b (yellow dot read as sticker pin)
    # fabric blotch texture (breaks the flat gradient)
    rng0 = np.random.default_rng(7)
    blotch = cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 7.0 * scale)
    blotch = blotch / (np.abs(blotch).max() + 1e-6)
    mf = (mask > 0).astype(np.float32)
    layer = layer * (1 + 0.16 * blotch[:, :, None] * mf[:, :, None])
    # radial light falloff from candle side (upper-left)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.sqrt((xx - 1465 * scale) ** 2 + (yy - 432 * scale) ** 2)
    fall = np.clip(1.06 - dist / (300.0 * scale), 0.80, 1.06)
    layer = layer * (fall[:, :, None] * mf[:, :, None] + (1 - mf[:, :, None]))
    # brim band shadow just inside the lower edge
    kb = int(round(9 * scale)) | 1
    er = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb)))
    band = ((mask > 0) & (er == 0)).astype(np.float32)
    band = cv2.GaussianBlur(band, (0, 0), 1.2 * scale)
    layer = layer * (1 - 0.22 * band[:, :, None])
    # composite with feathered alpha + grain
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.6 * scale)
    layer_b = cv2.GaussianBlur(layer, (0, 0), 0.45 * scale)
    a = np.clip(alpha, 0, 1)[:, :, None]
    out = img.astype(np.float32) * (1 - a) + layer_b * a
    # contact shadow under lower edge (subtle, on hair)
    sh = np.zeros((H, W), np.float32)
    edge = np.array([[int(x * scale), int(y * scale)] for x, y in
                     [(1632, 486), (1604, 476), (1552, 482), (1502, 484), (1476, 486), (1458, 482)]], np.int32)
    cv2.polylines(sh, [edge], False, 0.20, max(1, int(round(3.0 * scale))), cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), 1.3 * scale)
    # shadow only just below the beret (rows 482..498 1x band matters; blur keeps it <498)
    out = out * (1 - sh[:, :, None] * 0.9)
    rng = np.random.default_rng(23)
    out = out + rng.normal(0, 3.0, (H, W, 1)).astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8), mask


def process(scale):
    canon = cv2.imread(CANON_PATH[scale])
    out, mask = render(canon, scale)
    d_pre = np.abs(out.astype(int) - canon.astype(int)).max(axis=2)
    lock_rows = int(LOCK_Y1X * scale)
    lock_max = int(d_pre[lock_rows:, :].max())
    print(f'[beret] {scale}x pre-encode lock rows>={LOCK_Y1X}: maxdiff={lock_max}')
    assert lock_max == 0, lock_max
    cand = os.path.join(HERE, CAND_NAME[scale])
    assert cv2.imwrite(cand, out, [cv2.IMWRITE_JPEG_QUALITY, 95]), cand
    cand_im = cv2.imread(cand)
    k = int(round(20 * scale)) * 2 + 1
    support = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    d = np.abs(cand_im.astype(int) - canon.astype(int)).max(axis=2)
    rep = {'mask_px': int((mask > 0).sum()), 'changed_gt8_vs_canon': int((d > 8).sum()),
           'escape_gt8': int(((d > 8) & ~support).sum()), 'sha256': sha256(cand)}
    print(f'[beret] {scale}x candidate: {rep}')
    assert rep['escape_gt8'] == 0, rep
    return cand, rep


def bar(txt, w):
    b = np.zeros((34, w, 3), np.uint8)
    cv2.putText(b, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    return b


def main():
    for scale in (1, 2):
        assert sha256(CANON_PATH[scale]) == CANON_SHA[scale], f'canon {scale}x sha mismatch (v22 expected)'
    print('[beret] canon v22 shas asserted OK')
    results = {}
    for scale in (1, 2):
        cand, rep = process(scale)
        results[scale] = rep
    canon2 = cv2.imread(CANON_PATH[2]); cand2 = cv2.imread(os.path.join(HERE, CAND_NAME[2]))
    ref = cv2.imread(os.path.join(HERE, 'p5_p12_refcell.png'))
    x0, y0, x1, y1 = [int(v * 2) for v in (1415, 395, 1695, 710)]
    cz, kz = canon2[y0:y1, x0:x1], cand2[y0:y1, x0:x1]
    ref_r = cv2.resize(ref, (cz.shape[1], cz.shape[0]))
    cols = []
    for lab, im in (('CANON v22 p12 head', cz), ('REF Christoph beret', ref_r), ('CANDIDATE v23 beret', kz)):
        cols.append(np.concatenate([bar(lab, im.shape[1]), im], axis=0))
    cv2.imwrite(os.path.join(HERE, 'p5_p12_sheet.png'), np.concatenate(cols, axis=1))
    print('[beret] sheet saved')
    for s, r in results.items():
        print(s, r)


if __name__ == '__main__':
    main()
