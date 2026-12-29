#!/usr/bin/env python3
"""P5 cumulative structural batch v24: p12 beret (locked render, pixels
reproduced from canon v22) + p04 kruseler veil, single JPEG encode.

Kruseler: procedural white linen veil over p04 hair — dome + side panels
ending at the fur collar line, scalloped front edge at the hairline,
vertical fold shading, blotch texture, contact shadow, feather+grain.
Identity lock: zero change in p04 oval at/below y>=568 (1x) pre-encode,
and beret zone (x>=1400, rows>=498) still zero vs canon.
Outputs: masterpiece_hall_p5struct_cand_v24.jpg / _2x.jpg,
p5_p04_sheet.png, p5_p12_retained_sheet.png. Canon v22 + v23b asserted.
"""
import hashlib
import importlib.util
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CANON_SHA = {1: '40aa7e5b4e1e91fbe0243e4a70f6790504bf783ee8e5dda9e2df3b1446b8e208',
             2: 'db6ad10e47bb246cd855818b55ec97c38376bf75b7154516854859f063597320'}
CANON_PATH = {1: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg'),
              2: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')}
V23B_SHA = {1: '9aab007f37aed5f960bb881db700ff5d2ded3744e02d2ed17fbcf98e9eebcd4b',
            2: 'db210c21c40fc0a04dea3b6d0104d5481f438e0aff46f9c114f18cbc9b2e4b18'}
V23B_PATH = {1: os.path.join(HERE, 'masterpiece_hall_p5p12beret_cand_v23b.jpg'),
             2: os.path.join(HERE, 'masterpiece_hall_p5p12beret_cand_v23b_2x.jpg')}
CAND_NAME = {1: 'masterpiece_hall_p5struct_cand_v24d.jpg', 2: 'masterpiece_hall_p5struct_cand_v24d_2x.jpg'}
SLOT4 = (598, 582, 78)
EXPECT_BERET_MASK = {1: 9026, 2: 35697}
BASE = np.array([168.0, 184.0, 202.0])   # ref [192,203,209] warmed+brightened for candlelight (R>G>B)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_beret_module():
    spec = importlib.util.spec_from_file_location('beret_pilot',
                                                  os.path.join(HERE, 'p5_p12_beret_pilot.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kruseler_poly(scale):
    """Veil outline (1x coords): scalloped front edge across hairline,
    side panels down to fur collar line, bottom edge follows fur top."""
    pts = []
    # front edge left->right with scallop bumps
    for x in np.arange(532, 665, 7):
        y = 537 + ((x - 598) / 66.0) ** 2 * 19 + np.sin((x - 532) / 7.0 * np.pi) * 2.2
        pts.append((x, y))
    pts += [(670, 560), (664, 605), (656, 642), (632, 650), (598, 656), (560, 650),
            (534, 652), (526, 600), (522, 560)]
    return np.array([[int(x * scale), int(y * scale)] for x, y in pts], np.int32)


def render_kruseler(img, scale):
    H, W = img.shape[:2]
    poly = kruseler_poly(scale)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    # dome over the hair top (outer poly alone only had the front-edge band)
    dome1x = [(532, 556)] + [(float(x), float(y)) for x, y in
                             [(598 + dx, 537 + (dx / 66.0) ** 2 * 19) for dx in range(-66, 67, 7)]] + \
             [(664, 556), (668, 528), (654, 506), (628, 492), (596, 486), (562, 494), (536, 508), (524, 532)]
    dome = np.array([[int(x * scale), int(y * scale)] for x, y in dome1x], np.int32)
    cv2.fillPoly(mask, [dome], 255)
    # face opening: veil is an arch over the hair — subtract the face opening
    # (top edge follows hairline, sides beside cheeks, bottom merges at fur line)
    opening1x = [(545, 550), (570, 543), (598, 541), (626, 543), (651, 550),
                 (646, 600), (640, 646), (598, 652), (556, 646), (550, 600)]
    opening = np.array([[int(x * scale), int(y * scale)] for x, y in opening1x], np.int32)
    cv2.fillPoly(mask, [opening], 0)
    m = (mask > 0).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x1 = xx / scale
    y1 = yy / scale
    # vertical fold shading: irregular phase, attenuated on the dome (y<545)
    phase = 2 * np.pi * x1 / 30.0 + 1.8 * np.sin(y1 / 55.0) + 0.9 * np.sin(y1 / 23.0 + x1 / 40.0)
    amp_y = np.clip((y1 - 535.0) / 55.0, 0.35, 1.0)
    amp_x = np.clip((np.abs(x1 - 598.0) - 40.0) / 30.0, 0.30, 1.0)  # folds live on side panels
    fold = 0.92 + 0.08 * np.sin(phase) * amp_y * amp_x
    # large soft blotches
    rng0 = np.random.default_rng(11)
    blotch = cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6.0 * scale)
    blotch = blotch / (np.abs(blotch).max() + 1e-6)
    # light falloff: brighter top-left, shaded lower sides
    fall = np.clip(1.06 - (y1 - 495) / 420.0, 0.88, 1.06)
    tone = fold * (1 + 0.13 * blotch) * fall
    layer = BASE[None, None, :] * tone[:, :, None]
    layer = np.repeat(layer, 1, axis=2) if False else layer * np.ones((1, 1, 3), np.float32)
    # contact shadow under front edge on hair (thin soft line just below edge)
    sh = np.zeros((H, W), np.float32)
    front = kruseler_poly(scale)[:19]
    edge = front + np.array([0, int(3 * scale)], np.int32)
    cv2.polylines(sh, [edge], False, 0.16, max(1, int(round(3.0 * scale))), cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), 1.2 * scale)
    alpha = np.clip(cv2.GaussianBlur(m, (0, 0), 1.6 * scale), 0, 1)
    layer_b = cv2.GaussianBlur(layer, (0, 0), 0.45 * scale)
    out = img.astype(np.float32) * (1 - alpha[:, :, None]) + layer_b * alpha[:, :, None]
    out = out * (1 - sh[:, :, None] * 0.85)
    rng = np.random.default_rng(29)
    out = out + rng.normal(0, 3.0, (H, W, 1)).astype(np.float32) * alpha[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8), mask


def support_of(mask, scale):
    k = int(round(20 * scale)) * 2 + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def oval_mask(shape, scale):
    H, W = shape[:2]
    cx, cy, fh = SLOT4[0] * scale, SLOT4[1] * scale, SLOT4[2] * scale
    oval = np.zeros((H, W), np.uint8)
    cv2.ellipse(oval, (cx, cy), (int(fh * 0.52), int(fh * 0.66)), 0, 0, 360, 255, -1)
    return oval > 0


def process(scale, beret):
    canon = cv2.imread(CANON_PATH[scale])
    stage1, bmask = beret.render(canon, scale)
    assert int((bmask > 0).sum()) == EXPECT_BERET_MASK[scale], 'beret mask drift'
    out, kmask = render_kruseler(stage1, scale)
    d_pre = np.abs(out.astype(int) - canon.astype(int)).max(axis=2)
    oval = oval_mask(canon.shape, scale)
    yy = np.arange(canon.shape[0])[:, None]
    lock_face = oval & (yy >= 568 * scale)
    face_max = int(d_pre[lock_face].max())
    beret_zone = (yy >= 498 * scale) & (np.arange(canon.shape[1])[None, :] >= 1400 * scale)
    beret_max = int(d_pre[beret_zone].max())
    print(f'[v24] {scale}x locks: p04 oval(y>=568) maxdiff={face_max} beret-zone maxdiff={beret_max}')
    assert face_max == 0 and beret_max == 0
    cand = os.path.join(HERE, CAND_NAME[scale])
    assert cv2.imwrite(cand, out, [cv2.IMWRITE_JPEG_QUALITY, 95]), cand
    cand_im = cv2.imread(cand)
    sup = support_of(bmask, scale) | support_of(kmask, scale)
    d = np.abs(cand_im.astype(int) - canon.astype(int)).max(axis=2)
    v23b = cv2.imread(V23B_PATH[scale])
    d21 = np.abs(cand_im.astype(int) - v23b.astype(int)).max(axis=2)
    rep = {'beret_mask': int((bmask > 0).sum()), 'kruseler_mask': int((kmask > 0).sum()),
           'changed_gt8_vs_canon': int((d > 8).sum()), 'escape_vs_canon': int(((d > 8) & ~sup).sum()),
           'escape_vs_v23b_outside_kruseler': int(((d21 > 8) & ~support_of(kmask, scale)).sum()),
           'sha256': sha256(cand)}
    print(f'[v24] {scale}x candidate: {rep}')
    assert rep['escape_vs_canon'] == 0 and rep['escape_vs_v23b_outside_kruseler'] == 0, rep
    return cand, rep


def bar(txt, w):
    b = np.zeros((34, w, 3), np.uint8)
    cv2.putText(b, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    return b


def main():
    for scale in (1, 2):
        assert sha256(CANON_PATH[scale]) == CANON_SHA[scale]
        assert sha256(V23B_PATH[scale]) == V23B_SHA[scale]
    print('[v24] canon v22 + v23b shas asserted OK')
    beret = load_beret_module()
    results = {}
    for scale in (1, 2):
        cand, rep = process(scale, beret)
        results[scale] = rep
    canon2 = cv2.imread(CANON_PATH[2]); cand2 = cv2.imread(os.path.join(HERE, CAND_NAME[2]))
    v23b2 = cv2.imread(V23B_PATH[2])
    ref = cv2.imread(os.path.join(HERE, 'p5_p04_refcell.png'))
    x0, y0, x1, y1 = [int(v * 2) for v in (495, 425, 705, 725)]
    cz, kz = canon2[y0:y1, x0:x1], cand2[y0:y1, x0:x1]
    ref_r = cv2.resize(ref, (cz.shape[1], cz.shape[0]))
    cols = []
    for lab, im in (('CANON v22 p04 head', cz), ('REF p04 kruseler', ref_r), ('CANDIDATE v24 kruseler', kz)):
        cols.append(np.concatenate([bar(lab, im.shape[1]), im], axis=0))
    cv2.imwrite(os.path.join(HERE, 'p5_p04_sheet.png'), np.concatenate(cols, axis=1))
    bx0, by0, bx1, by1 = [int(v * 2) for v in (1415, 395, 1695, 710)]
    a_, b_ = v23b2[by0:by1, bx0:bx1], cand2[by0:by1, bx0:bx1]
    cols = []
    for lab, im in (('V23B beret retained?', a_), ('V24 beret zone', b_)):
        cols.append(np.concatenate([bar(lab, im.shape[1]), im], axis=0))
    cv2.imwrite(os.path.join(HERE, 'p5_p12_retained_sheet.png'), np.concatenate(cols, axis=1))
    print('[v24] sheets saved')
    for s, r in results.items():
        print(s, r)


if __name__ == '__main__':
    main()
