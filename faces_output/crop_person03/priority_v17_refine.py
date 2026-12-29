#!/usr/bin/env python3
"""Priority-package refine pass v17 for masterpiece hall finals.

Priority 3 (slot04 domain alignment): photometric grade inside
mask_slot04_color_seam (normalized box intersected with an ellipse gate
around the p04 bust so neighbour slot05 face pixels are protected):
per-channel gain toward the median tone interpolated from slots 03/05,
local contrast scaled toward neighbour RMS. Geometry untouched,
feather sigma 6*sf (transition ~15px at 2x full-res).

Priority 2 (slot10 hand seam, separate pass): inside
mask_slot10_hand_seam restricted to y > 655*sf (below p10 chin, so her
face is pixel-identical): gradient-weighted edge-band soften plus a
contact-AO ellipse under the goblet rim. No geometry change.
(cluster 08-09-10 occlusion rebuild NOT applied: refs 3455.jpg/3507.png
and audit 1798488243957.png are not in the repo; p09 second-face defect
is already absent in canon v16 via the v14 bust guard — see manifest.)

Gates printed: outside-edit maxdiff on the pre-encode array (feather
tails may round to <=1), slot03/04/05 median+RMS before/after, hand-box
gradient mean before/after. Canon files are never modified in place.

Usage (repo root):
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    faces_output/crop_person03/priority_v17_refine.py IN.jpg OUT.jpg
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, 'skills/castle-banquet-uploads/scripts')
import face_tools as ft

SLOTS = {3: (485, 574, 94), 4: (598, 582, 78), 5: (725, 556, 69)}
BOX04 = (0.305, 0.355, 0.445, 0.675)
BOXHAND = (0.665, 0.565, 0.760, 0.760)
LUM = np.array([0.114, 0.587, 0.299], np.float32)


def face_stats(im, n):
    cx, cy, fh = SLOTS[n]
    H, W = im.shape[:2]
    sf = W / 1792.0
    r = ft.roi_faces(im, int(cx * sf), int(cy * sf), int(fh * sf * 2.8))
    lm = np.array(r[0][1], np.float32)
    ov = ft.oval_points(lm)
    iris = (lm[468] + lm[473]) / 2
    shr = iris + (ov - iris) * 0.62
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [shr.astype(np.int32)], 255)
    sel = m > 0
    med = np.median(im[sel].astype(np.float32), axis=0)
    lum = im[sel].astype(np.float32) @ LUM
    return med, float(lum.std())


def rectmask(H, W, box, sigma):
    x0, y0, x1, y1 = [int(round(v * s)) for v, s in zip(box, (W, H, W, H))]
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (x0, y0), (x1, y1), 255, -1)
    return np.clip(cv2.GaussianBlur(m.astype(np.float32) / 255., (0, 0), sigma), 0, 1), (x0, y0, x1, y1)


def gradmean(arr, box, ycut):
    g = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    x0, y0, x1, y1 = box
    return float(grad[y0:y1, x0:x1][ycut - y0:].mean())


def refine(in_path, out_path):
    im = cv2.imread(in_path)
    assert im is not None, in_path
    H, W = im.shape[:2]
    sf = W / 1792.0
    print(in_path, (W, H), 'sf', sf)
    stats = {}
    for n in (3, 4, 5):
        med, rms = face_stats(im, n)
        stats[n] = (med, rms)
        print(f' slot{n:02d} BEFORE medianBGR={np.round(med, 1)} lumRMS={rms:.1f}')
    tgt = 0.5 * stats[3][0] + 0.5 * stats[5][0]
    rms_tgt = 0.5 * stats[3][1] + 0.5 * stats[5][1]
    gain = np.clip(tgt / np.maximum(stats[4][0], 1), 0.88, 1.15)
    k = float(np.clip(rms_tgt / max(stats[4][1], 1), 0.78, 1.0))
    print(' slot04 gain(BGR)=', np.round(gain, 3), 'contrast k=', round(k, 3))
    imgf = im.astype(np.float32)
    graded = imgf * gain[None, None, :]
    loc = cv2.GaussianBlur(graded, (0, 0), 10 * sf)
    graded2 = loc + k * (graded - loc)
    mrect, _ = rectmask(H, W, BOX04, 6 * sf)
    cx, cy, rx, ry = 598 * sf, 615 * sf, 102 * sf, 172 * sf
    XX = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    YY = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    ell = (((XX - cx) / rx) ** 2 + ((YY - cy) / ry) ** 2 <= 1).astype(np.float32)
    ell = cv2.GaussianBlur(ell, (0, 0), 6 * sf)
    m04 = np.clip(mrect * np.clip(ell * 1.6, 0, 1), 0, 1)
    res = imgf * (1 - m04[:, :, None]) + graded2 * m04[:, :, None]
    # slot10 hand seam pass
    mh, bx = rectmask(H, W, BOXHAND, 6 * sf)
    ycut = int(655 * sf)
    mh[:ycut, :] = 0
    g0 = gradmean(res, bx, ycut)
    gray = cv2.cvtColor(np.clip(res, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    soft = cv2.GaussianBlur(res, (0, 0), 2.2 * sf)
    wgrad = np.clip((grad - 25 * sf) / 110., 0, 1)
    a = 0.38 * wgrad * mh
    res2 = res * (1 - a[:, :, None]) + soft * a[:, :, None]
    ao = np.zeros((H, W), np.float32)
    cv2.ellipse(ao, (int(1280 * sf), int(750 * sf)), (int(48 * sf), int(13 * sf)), 0, 0, 360, 1, -1)
    ao = cv2.GaussianBlur(ao, (0, 0), 4 * sf) * mh
    res2 = res2 * (1 - 0.16 * ao[:, :, None])
    out = np.clip(res2, 0, 255).astype(np.uint8)
    editmask = np.maximum(m04, mh)
    outside = np.abs(out.astype(np.float32) - imgf)
    print(f' outside-edit maxdiff={outside[editmask < 0.01].max()} (<=1 rounding at feather tails)')
    print(f' handbox gradmean y>655: before={g0:.1f} after={gradmean(out, bx, ycut):.1f}')
    ok = cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok, out_path
    for n in (3, 4, 5):
        med, rms = face_stats(out, n)
        print(f' slot{n:02d} AFTER  medianBGR={np.round(med, 1)} lumRMS={rms:.1f}')
    print('saved', out_path)


if __name__ == '__main__':
    refine(sys.argv[1], sys.argv[2])
