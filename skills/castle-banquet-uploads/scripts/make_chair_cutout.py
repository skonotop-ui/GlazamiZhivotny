#!/usr/bin/env python3
"""Cutout the generated chair-back asset by colour keying.

Source: faces_input/clean_start/chair_back_asset_raw.jpg (dark oak
ladder-back on plain warm beige). Alpha from distance to the corner-
sampled background colour; trimmed to the chair bbox (+6px margin).
Output: faces_input/clean_start/chair_back_cutout.png (BGRA).

Run from repo root:
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    skills/castle-banquet-uploads/scripts/make_chair_cutout.py
"""
import cv2, numpy as np, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import face_tools as ft

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SRC = os.path.join(ROOT, 'faces_input', 'clean_start',
                   'chair_back_asset_raw2.jpg')
OUT = os.path.join(ROOT, 'faces_input', 'clean_start',
                   'chair_back_cutout.png')


def main():
    im = cv2.imread(SRC).astype(np.float32)
    H, W = im.shape[:2]
    # background is a smooth vignette: fit a per-channel plane to the
    # outer border band and measure distance to the extrapolated bg
    band = np.zeros((H, W), bool)
    band[:40, :] = band[-40:, :] = True
    band[:, :40] = band[:, -40:] = True
    yy, xx = np.mgrid[0:H, 0:W]
    A = np.stack([xx[band] / W, yy[band] / H,
                  np.ones(band.sum())], axis=1)
    bg = np.zeros_like(im)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A, im[:, :, c][band], rcond=None)
        bg[:, :, c] = coef[0] * xx / W + coef[1] * yy / H + coef[2]
    dist = np.sqrt(((im - bg) ** 2).sum(axis=2))
    alpha = np.clip((dist - 18) / 40.0, 0, 1)
    alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)
    ys, xs = np.where(alpha > 0.5)
    y0, y1 = max(0, ys.min() - 6), min(H, ys.max() + 7)
    x0, x1 = max(0, xs.min() - 6), min(W, xs.max() + 7)
    bgr = cv2.imread(SRC)[y0:y1, x0:x1]
    a = (np.clip(alpha[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
    bgra = np.dstack([bgr, a])
    cv2.imwrite(OUT, bgra)
    print(f'[chair] cutout {bgra.shape[1]}x{bgra.shape[0]} -> {OUT}')


if __name__ == '__main__':
    main()
