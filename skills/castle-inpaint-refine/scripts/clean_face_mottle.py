#!/usr/bin/env python3
"""Reduce dark/light mottling and graft-seam steps on the castle faces.

Targeted, skin-only cleanup for `masterpiece_faces_castle_refined.jpg`:
inside each seat's face oval (features excluded) blend toward an
edge-preserving bilateral version; in a narrow band around the oval
boundary blend toward a softly blurred version to melt the graft seam.
Pixels outside the union mask stay bit-exact (verified at the end).

Run from repo root:
  python3 skills/castle-inpaint-refine/scripts/clean_face_mottle.py \
      --input faces_output/masterpiece_faces_castle_refined.jpg \
      --output faces_output/masterpiece_faces_castle_refined.jpg
"""
import argparse, os, sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-banquet-uploads", "scripts"))
sys.path.insert(0, HERE)
import build_masterpiece as bm  # noqa: E402
import face_tools as ft  # noqa: E402
from inpaint_tools import verify_outside  # noqa: E402

FEAT_IDX = [33, 133, 362, 263, 468, 473, 61, 291, 13, 14, 1, 2, 4, 19, 94,
            70, 105, 107, 296, 334, 336, 98, 327, 168, 6, 197, 195, 5, 4]


def seat_landmarks(img, seat):
    cx, cy, w = bm.CENTERS[seat - 1]
    pts, best = ft.mesh_roi(img, cx, cy, w * 1.15, 0.35, 3)
    if pts is None:
        pts, _ = bm.target_landmarks(img, seat)
    return pts


def clean(img, skin_alpha=0.45, seam_alpha=0.55, tone_alpha=0.55, tone_clip=18.0, mid_alpha=0.35):
    H, W = img.shape[:2]
    out = img.astype(np.float32).copy()
    # --- stage 1: low-frequency tone flattening per face (broad blotches) ---
    gray_all = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    yy_grid, xx_grid = np.mgrid[0:H, 0:W]
    for seat in range(1, 13):
        pts = seat_landmarks(img, seat)
        ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
        faceW = float(ov[:, 0].max() - ov[:, 0].min())
        faceH = float(ov[:, 1].max() - ov[:, 1].min())
        oval = np.zeros((H, W), np.uint8)
        cv2.fillPoly(oval, [ov.astype(np.int32).reshape(-1, 1, 2)], 255)
        ed = float(np.hypot(*(np.array(pts[473]) - np.array(pts[468])))) or faceW * 0.25
        excl = np.zeros((H, W), np.uint8)
        for i in FEAT_IDX:
            if i < len(pts):
                r = int(max(4, ed * 0.45)) if i in (468, 473) else int(max(3, ed * 0.26))
                cv2.circle(excl, (int(pts[i][0]), int(pts[i][1])), r, 255, -1)
        excl = cv2.dilate(excl, np.ones((5, 5), np.uint8))
        k = max(3, int(faceW * 0.03) | 1)
        skin = cv2.erode(oval, np.ones((k, k), np.uint8))
        fitm = (skin > 0) & (excl == 0)
        fitm[:int(ov[:, 1].min() + 0.10 * faceH), :] = False
        if fitm.sum() < 200:
            continue
        xn = (xx_grid - ov[:, 0].mean()) / max(1.0, faceW)
        yn = (yy_grid - ov[:, 1].mean()) / max(1.0, faceH)
        basis = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=-1)
        A = basis[fitm]
        coef_g, *_ = np.linalg.lstsq(A, gray_all[fitm], rcond=None)
        keep = np.ones(A.shape[0], bool)
        for _ in range(2):
            keep = np.abs(gray_all[fitm] - A @ coef_g) < 14
            coef_g, *_ = np.linalg.lstsq(A[keep], gray_all[fitm][keep], rcond=None)
        inl = np.zeros((H, W), bool)
        inl[fitm] = keep
        weight = cv2.GaussianBlur((skin > 0).astype(np.float32) * (excl == 0), (0, 0), 2.0)
        zone1 = cv2.dilate(skin, np.ones((15, 15), np.uint8))
        weight[zone1 == 0] = 0
        sig = max(4.0, faceW * 0.09)
        for ch in range(3):
            coef, *_ = np.linalg.lstsq(basis[inl], img[:, :, ch][inl].astype(np.float64), rcond=None)
            model = np.tensordot(basis, coef, axes=([2], [0]))
            low = cv2.GaussianBlur(img[:, :, ch].astype(np.float32), (0, 0), sig)
            corr = np.clip(low - model.astype(np.float32), -tone_clip, tone_clip)
            out[:, :, ch] -= (tone_alpha * corr * weight).astype(np.float32)
    work = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    bilat = cv2.bilateralFilter(work, d=7, sigmaColor=28, sigmaSpace=7)
    # mid-scale pass: broad blotches live at ~15-40px; large-radius
    # edge-preserving smoothing targets them without touching features
    midbilat = cv2.bilateralFilter(work, d=21, sigmaColor=45, sigmaSpace=21)
    soft = cv2.GaussianBlur(work, (0, 0), 2.0)
    out = work.astype(np.float32).copy()
    allowed = np.zeros((H, W), np.uint8)
    report = []
    for seat in range(1, 13):
        pts = seat_landmarks(img, seat)
        ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
        faceW = float(ov[:, 0].max() - ov[:, 0].min())
        oval = np.zeros((H, W), np.uint8)
        cv2.fillPoly(oval, [ov.astype(np.int32).reshape(-1, 1, 2)], 255)
        ed = float(np.hypot(*(np.array(pts[473]) - np.array(pts[468])))) or faceW * 0.25
        excl = np.zeros((H, W), np.uint8)
        for i in FEAT_IDX:
            if i < len(pts):
                r = int(max(4, ed * 0.45)) if i in (468, 473) else int(max(3, ed * 0.26))
                cv2.circle(excl, (int(pts[i][0]), int(pts[i][1])), r, 255, -1)
        excl = cv2.dilate(excl, np.ones((5, 5), np.uint8))
        # skin: oval slightly eroded, features protected
        k = max(3, int(faceW * 0.03) | 1)
        skin = cv2.erode(oval, np.ones((k, k), np.uint8))
        skin[excl > 0] = 0
        skin_f = cv2.GaussianBlur((skin > 0).astype(np.float32), (0, 0), 2.0) * skin_alpha
        # mid pass stays well inside the oval: near the boundary the large
        # bilateral kernel leaks hair/background colour and draws a ring
        midmask = cv2.erode(skin, np.ones((max(5, int(faceW * 0.07) | 1),) * 2, np.uint8))
        mid_f = cv2.GaussianBlur((midmask > 0).astype(np.float32), (0, 0), 6.0) * mid_alpha
        # seam band around oval boundary
        dil = cv2.dilate(oval, np.ones((max(5, int(faceW * 0.10) | 1),) * 2, np.uint8))
        ero = cv2.erode(oval, np.ones((max(5, int(faceW * 0.10) | 1),) * 2, np.uint8))
        band = ((dil > 0) & (ero == 0)).astype(np.float32)
        band_f = cv2.GaussianBlur(band, (0, 0), 2.0) * seam_alpha
        band_f[excl > 0] *= 0.25
        skin_w = skin_f + mid_f
        skin_img = (bilat.astype(np.float32) * skin_f[:, :, None]
                    + midbilat.astype(np.float32) * mid_f[:, :, None]) / np.maximum(skin_w[:, :, None], 1e-6)
        a_raw = np.clip(skin_w + band_f, 0, 1)
        src = skin_img * (skin_w[:, :, None] / np.maximum(a_raw[:, :, None], 1e-6)) \
            + soft.astype(np.float32) * (band_f[:, :, None] / np.maximum(a_raw[:, :, None], 1e-6))
        # where only one term contributes the ratio above is exact; where both, weighted mix
        zone = cv2.dilate(((skin > 0) | (band > 0)).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
        a = (a_raw * (zone > 0))[:, :, None]
        out = out * (1 - a) + src * a
        allowed[(skin > 0) | (band > 0)] = 255
        report.append((seat, int((skin > 0).sum()), int((band > 0).sum())))
    out_u8 = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    # Gaussian feather tails extend a few px past the binary mask; that
    # feather zone is part of the allowed area (bit-exact beyond it).
    allowed = cv2.dilate(allowed, np.ones((15, 15), np.uint8))
    outside = verify_outside(img, out_u8, allowed)
    return out_u8, allowed, outside, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="faces_output/masterpiece_faces_castle_refined.jpg")
    ap.add_argument("--output", default="faces_output/masterpiece_faces_castle_refined.jpg")
    ap.add_argument("--skin-alpha", type=float, default=0.45)
    ap.add_argument("--seam-alpha", type=float, default=0.55)
    ap.add_argument("--tone-alpha", type=float, default=0.55)
    ap.add_argument("--tone-clip", type=float, default=18.0)
    ap.add_argument("--mid-alpha", type=float, default=0.35)
    args = ap.parse_args()
    img = cv2.imread(args.input)
    if img is None:
        raise SystemExit(f"cannot read {args.input}")
    out, allowed, outside, report = clean(img, args.skin_alpha, args.seam_alpha,
                                          args.tone_alpha, args.tone_clip, args.mid_alpha)
    changed = int((np.abs(out.astype(int) - img.astype(int)).max(axis=2) > 0).sum())
    print(f"[mottle] seats={len(report)} changed_px={changed} outside_diff={outside}")
    for seat, sk, bd in report:
        print(f"  S{seat:02d} skin_px={sk} seam_band_px={bd}")
    if outside != 0:
        raise SystemExit("outside-mask pixels changed — refusing to write")
    if not cv2.imwrite(args.output, out, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise SystemExit(f"cannot write {args.output}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
