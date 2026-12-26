#!/usr/bin/env python3
"""Targeted head/hairline repair for seat 2 (person_02) on the castle photo.

Defects addressed (diagnosed on the native crop):
 1+2. pale desaturated band along the hairline + dark "headband" arc above
      it -> rebuild the strip along the oval top arc as a smooth vertical
      gradient hair-colour -> forehead-skin, preserving fine detail via a
      low-frequency delta (out = img + alpha*(target - blur(img))).
 4.   reddish S03 hair strands ghosting over S02's hair on the right
      -> DEFERRED (--ghost off by default): the overlap is a solid mass,
      not thin strands; v1 exemplar mosaic and v2 Telea smear column both
      looked worse than the original on QA. Left as-is pending a better
      method; do not re-enable without visual A/B.
 3.   fuzzy halo on the outer hair contour (top-left against the pillar)
      -> narrow contour-band blend toward a blurred copy.
 5.   hard straight hair edge at the left temple
      -> narrow band along that oval-arc segment blended toward blurred.

Everything is masked; verify_outside gate refuses to write if any pixel
outside the allowed union changes.  No generative imagery.

Usage:
  python3 fix_s02_head.py [--input IMG] [--output IMG] [--seat 2]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "castle-banquet-uploads" / "scripts"))

import clean_face_mottle as cfm  # noqa: E402  (seat_landmarks, FEAT_IDX)
import face_tools as ft  # noqa: E402
from inpaint_tools import verify_outside  # noqa: E402


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def col_median(img, x0, x1, y0, y1):
    patch = img[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
    if patch.size == 0:
        return np.array([0.0, 0.0, 0.0])
    return np.median(patch, axis=0)


def fix_ghost(img, cx, w, allowed):
    """Stage A: exemplar-inpaint S03's reddish strands off S02's hair."""
    H, W = img.shape[:2]
    b, g, r = [img[:, :, i].astype(np.int16) for i in range(3)]
    reddish = ((r - b > 42) & (r > 85) & (r >= g)).astype(np.uint8) * 255
    # ghost zone: ONLY over S02's own hair (right of her oval edge, left of
    # S03's hair mass) — wider masks eat S03's hair front (seen in v1 QA)
    zone = np.zeros((H, W), np.uint8)
    zone[725:885, 676:716] = 255
    cand = np.where((reddish > 0) & (zone > 0), 255, 0).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    keep = np.zeros((H, W), np.uint8)
    kept = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 40:
            keep[lab == i] = 255
            kept += 1
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    print(f"[fix] ghost components kept={kept} mask_px={int((keep > 0).sum())}")
    if int((keep > 0).sum()) < 50:
        return img, keep
    # thin strands -> Telea (pipeline rule: exemplar is for textured
    # backgrounds, Telea for thin masks); v1 exemplar mosaic rejected on QA
    x0, y0 = 480, 560
    x1, y1 = 880, 1040
    roi = img[y0:y1, x0:x1].copy()
    filled = cv2.inpaint(roi, keep[y0:y1, x0:x1], 5, cv2.INPAINT_TELEA)
    out = img.copy()
    m = keep[y0:y1, x0:x1] > 0
    out[y0:y1, x0:x1][m] = filled[m]
    allowed[keep > 0] = 255
    return out, keep


def fix_hairline(img, pts, allowed):
    """Stage B: rebuild hairline strip (pale band + dark arc) as gradient."""
    H, W = img.shape[:2]
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    faceW = float(ov[:, 0].max() - ov[:, 0].min())
    faceH = float(ov[:, 1].max() - ov[:, 1].min())
    top_y = ov[:, 1].min()
    # upper arc: points in the top 35% of the oval, sorted by x
    arc = ov[ov[:, 1] < top_y + 0.35 * faceH]
    arc = arc[np.argsort(arc[:, 0])]
    xs = np.arange(int(ov[:, 0].min()) + 4, int(ov[:, 0].max()) - 3)
    ytop = np.interp(xs, arc[:, 0], arc[:, 1])
    strip_top = ytop - 0.40 * faceH
    strip_bot = ytop + 0.08 * faceH
    # feature protection (brows etc.)
    ed = float(np.hypot(*(np.array(pts[473]) - np.array(pts[468])))) or faceW * 0.25
    excl = np.zeros((H, W), np.uint8)
    for i in cfm.FEAT_IDX:
        if i < len(pts):
            r_ = int(max(4, ed * 0.45)) if i in (468, 473) else int(max(3, ed * 0.26))
            cv2.circle(excl, (int(pts[i][0]), int(pts[i][1])), r_, 255, -1)
    excl = cv2.dilate(excl, np.ones((5, 5), np.uint8))
    # per-column endpoint colours
    hair_col = np.zeros((len(xs), 3))
    skin_col = np.zeros((len(xs), 3))
    for j, x in enumerate(xs):
        hair_col[j] = col_median(img, x - 5, x + 6, int(strip_top[j]) - 6, int(strip_top[j]) + 7)
        skin_col[j] = col_median(img, x - 5, x + 6, int(strip_bot[j]) + 3, int(strip_bot[j]) + 14)
    # gentle warmth clamp on skin endpoint (pale band is desaturated grey)
    skin_col[:, 0] = np.minimum(skin_col[:, 0], skin_col[:, 2] - 42)
    skin_col[:, 1] = np.minimum(skin_col[:, 1], skin_col[:, 2] - 22)
    for arr in (hair_col, skin_col):  # horizontal smoothing removes brow dips
        for ch in range(3):
            arr[:, ch] = cv2.GaussianBlur(arr[:, ch].reshape(-1, 1), (0, 0), 6).ravel()
    # strip mask + tapered alpha
    strip = np.zeros((H, W), np.uint8)
    poly = np.vstack([np.stack([xs, strip_top], 1), np.stack([xs[::-1], strip_bot[::-1]], 1)])
    cv2.fillPoly(strip, [poly.astype(np.int32).reshape(-1, 1, 2)], 255)
    alpha = cv2.GaussianBlur(strip.astype(np.float32) / 255.0, (0, 0), 5.0)
    taper = np.ones(len(xs))
    taper[:14] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 14))
    taper[-14:] = taper[:14][::-1]
    col_alpha = np.zeros(W)
    col_alpha[xs] = taper
    alpha *= col_alpha[None, :]
    alpha[excl > 0] *= 0.15
    zone = cv2.dilate(strip, np.ones((25, 25), np.uint8))
    alpha[zone == 0] = 0.0
    # gradient target only inside strip's column span
    target = np.zeros_like(img, dtype=np.float32)
    for j, x in enumerate(xs):
        t0, t1 = strip_top[j], strip_bot[j]
        ys = np.arange(int(t0) - 14, int(t1) + 15)
        tt = smoothstep((ys - t0) / max(1.0, t1 - t0))
        cols = hair_col[j][None, :] * (1 - tt[:, None]) + skin_col[j][None, :] * tt[:, None]
        target[ys, x] = cols
    blur = cv2.GaussianBlur(img, (0, 0), 5.0).astype(np.float32)
    delta = (target - blur) * alpha[:, :, None]
    out = np.clip(img.astype(np.float32) + delta, 0, 255)
    allowed[strip > 0] = 255
    print(f"[fix] hairline strip_px={int((strip > 0).sum())} "
          f"hairC={hair_col[len(xs)//2].round(0)} skinC={skin_col[len(xs)//2].round(0)}")
    return np.rint(out).astype(np.uint8), strip


def soften_band(img, band_mask, allowed, sigma=2.2, peak=0.55, feather=3.0):
    """Blend a narrow band toward a blurred copy (halo / temple edge)."""
    if int((band_mask > 0).sum()) < 30:
        return img
    a = cv2.GaussianBlur(band_mask.astype(np.float32), (0, 0), feather)
    a = np.clip(a / max(1e-6, a.max()) * peak, 0, 1)
    zone = cv2.dilate(band_mask, np.ones((15, 15), np.uint8))
    a[zone == 0] = 0.0
    blur = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32)
    out = img.astype(np.float32) * (1 - a[:, :, None]) + blur * a[:, :, None]
    allowed[band_mask > 0] = 255
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


def fix_halo_temple(img, pts, allowed):
    """Stage C: soften outer hair contour (top-left) and left-temple edge."""
    H, W = img.shape[:2]
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    cxo, cyo = ov.mean(axis=0)
    faceW = float(ov[:, 0].max() - ov[:, 0].min())
    faceH = float(ov[:, 1].max() - ov[:, 1].min())
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hair = ((hsv[:, :, 2] > 125) & (hsv[:, :, 1] < 0.48 * 255)).astype(np.uint8) * 255
    # keep the component touching S02's head area (seed: above oval top-left)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(hair, 8)
    seed_box = (int(cxo - 0.45 * faceW), int(ov[:, 1].min() - 0.55 * faceH),
                int(cxo + 0.10 * faceW), int(ov[:, 1].min() - 0.05 * faceH))
    seed = hair[seed_box[1]:seed_box[3], seed_box[0]:seed_box[2]] > 0
    ids = np.unique(lab[seed_box[1]:seed_box[3], seed_box[0]:seed_box[2]][seed])
    ids = [i for i in ids if i > 0]
    if not ids:
        print("[fix] halo: no hair component found, skipped")
        return img
    hairm = np.isin(lab, ids).astype(np.uint8) * 255
    dil = cv2.dilate(hairm, np.ones((13, 13), np.uint8))
    ero = cv2.erode(hairm, np.ones((13, 13), np.uint8))
    band = np.where((dil > 0) & (ero == 0), 255, 0).astype(np.uint8)
    region = np.zeros((H, W), np.uint8)
    region[:int(cyo - 0.30 * faceH), :int(cxo + 0.25 * faceW)] = 255
    band = np.where((band > 0) & (region > 0), 255, 0).astype(np.uint8)
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    print(f"[fix] halo band_px={int((band > 0).sum())}")
    img = soften_band(img, band, allowed, sigma=2.2, peak=0.5, feather=3.0)
    # left temple: upper-left oval arc segment
    top_y = ov[:, 1].min()
    seg = ov[(ov[:, 0] < cxo - 0.22 * faceW) & (ov[:, 1] < top_y + 0.42 * faceH)]
    seg = seg[np.argsort(seg[:, 1])]
    tmask = np.zeros((H, W), np.uint8)
    if len(seg) >= 2:
        cv2.polylines(tmask, [seg.astype(np.int32).reshape(-1, 1, 2)], False, 255,
                      int(max(7, faceW * 0.09)))
    print(f"[fix] temple band_px={int((tmask > 0).sum())} pts={len(seg)}")
    img = soften_band(img, tmask, allowed, sigma=1.8, peak=0.5, feather=2.5)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="faces_output/masterpiece_faces_castle_refined.jpg")
    ap.add_argument("--output", default="/tmp/s02_fix_candidate.jpg")
    ap.add_argument("--seat", type=int, default=2)
    ap.add_argument("--ghost", action="store_true",
                    help="also run the S03-ghost Telea stage (rejected on QA; see docstring)")
    args = ap.parse_args()
    img = cv2.imread(args.input)
    if img is None:
        raise SystemExit(f"cannot read {args.input}")
    import build_masterpiece as bm  # noqa: F401  (path side-effect free; CENTERS via cfm)
    cx, cy, w = bm.CENTERS[args.seat - 1]
    pts = cfm.seat_landmarks(img, args.seat)
    allowed = np.zeros(img.shape[:2], np.uint8)
    out = img
    if args.ghost:
        out, _ = fix_ghost(img, cx, w, allowed)
    out, _ = fix_hairline(out, pts, allowed)
    out = fix_halo_temple(out, pts, allowed)
    # feather tails extend past the binary masks; that zone is allowed
    # (bit-exact beyond it), same convention as clean_face_mottle.py
    allowed = cv2.dilate(allowed, np.ones((31, 31), np.uint8))
    outside = verify_outside(img, out, allowed)
    changed = int((np.abs(out.astype(int) - img.astype(int)).max(axis=2) > 0).sum())
    print(f"[fix] changed_px={changed} outside_diff={outside}")
    if outside != 0:
        raise SystemExit("outside-mask pixels changed — refusing to write")
    if not cv2.imwrite(args.output, out, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise SystemExit(f"cannot write {args.output}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
