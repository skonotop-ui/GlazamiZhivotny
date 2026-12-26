#!/usr/bin/env python3
"""Remove small dark skin spots (extra freckles / speckle mottle) from a
generated bust portrait, pixel-locked everywhere else.

Method (deterministic, no generation): MediaPipe iris-refined landmarks
-> face oval (eroded interior, per the mottle-v5 lesson: never touch the
oval edge); skin baseline = median blur (ksize 21); spots = compact
dark-residual components vs baseline inside the oval, excluding eyes /
brows / lips / nostrils by landmark polygons; Telea inpaint (radius 3,
thin spots only - exemplar on skin was rejected historically for grey
slabs); feathered blend back so untouched pixels stay bit-identical
outside the feathered mask.

Usage from repo root:
  python3 skills/castle-banquet-uploads/scripts/clean_skin_spots.py \
      --input faces_input/new_20261226/person_03_costumed_gen.jpg \
      --output /tmp/p03_clean.jpg --preview /tmp/p03_preview.jpg \
      --threshold 14
Verify identity afterwards with identity_embeddings.py (cosine vs the
source crop must stay in the PASS band).
"""
import argparse, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import face_tools as ft  # noqa: E402
import identity_embeddings as ie  # noqa: E402

EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_R = [362, 398, 384, 385, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
BROW_L = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROW_R = [336, 296, 334, 293, 300, 383, 372, 340, 357, 355]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


def feature_exclusion(shape, pts, fh):
    h, w = shape[:2]
    ex = np.zeros((h, w), np.uint8)
    for idx in (EYE_L, EYE_R, BROW_L, BROW_R, LIPS):
        poly = np.array([pts[i] for i in idx], np.int32)
        cv2.fillPoly(ex, [poly], 255)
    for i in (64, 294):  # nostril wings
        cv2.circle(ex, tuple(np.round(pts[i]).astype(int)),
                   max(4, int(fh * 0.045)), 255, -1)
    dil = max(5, int(fh * 0.035)) | 1
    return cv2.dilate(ex, np.ones((dil, dil), np.uint8))


def spot_mask(img, threshold=14.0):
    pts = ie.mesh_full(img)
    assert pts is not None, 'no face mesh'
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    fh = float(ov[:, 1].max() - ov[:, 1].min())
    oval = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(oval, [ov.astype(np.int32)], 255)
    er = max(5, int(fh * 0.06)) | 1
    oval = cv2.erode(oval, np.ones((er, er), np.uint8))
    excl = feature_exclusion(img.shape, pts, fh)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    base = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 21).astype(np.int16)
    resid = (base - gray).astype(np.float32)
    hot = ((resid > threshold) & (oval > 0) & (excl == 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, 8)
    mask = np.zeros_like(hot)
    kept = 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 3 or area > 400:
            continue
        if bw == 0 or bh == 0 or not (0.25 <= bw / bh <= 4.0):
            continue
        mask[lab == i] = 255
        kept += 1
    return mask, kept, pts


def clean(img, threshold=14.0):
    mask, kept, _ = spot_mask(img, threshold)
    if mask.sum() == 0:
        return img.copy(), mask, kept
    filled = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.2)
    out = np.clip(filled * soft[:, :, None] +
                  img.astype(np.float32) * (1 - soft[:, :, None]), 0, 255)
    return out.astype(np.uint8), mask, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--preview', default=None)
    ap.add_argument('--threshold', type=float, default=14.0)
    a = ap.parse_args()
    img = cv2.imread(a.input)
    assert img is not None, a.input
    out, mask, kept = clean(img, a.threshold)
    cv2.imwrite(a.output, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'[spots] {a.input} spots={kept} mask_px={int((mask > 0).sum())} thr={a.threshold}')
    print(f'[spots] saved {a.output}')
    if a.preview:
        ov = img.copy()
        ov[mask > 0] = (0, 0, 255)
        sheet = np.hstack([ov, out])
        cv2.imwrite(a.preview, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'[spots] preview {a.preview} (left=mask overlay, right=result)')


if __name__ == '__main__':
    main()
