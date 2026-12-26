#!/usr/bin/env python3
"""Seat one uploaded person at the far side of the long table in the
Baden/Württemberg-chairs hall variant, left-to-right, deterministically.

Base by default: faces_output/masterpiece_hall_baden_chairs_realistic_final.jpg
Identity cutout: build_masterpiece.bust_cutout(person) (selfie-seg bust,
same pipeline as the hall builder). The figure is candlelit-graded,
clipped at the far table edge and feather-faded into the table shadow
so the torso seats behind the tabletop instead of floating.

Run from repo root, e.g.:
  python3 skills/castle-banquet-uploads/scripts/seat_hall_chairs.py \
      --person 1 --cx 0.187 --hf 0.158 \
      --input faces_output/masterpiece_hall_baden_chairs_realistic_final.jpg \
      --output faces_output/masterpiece_hall_baden_chairs_person01.jpg
For the next person, pass the previous output as --input.
"""
import argparse, os, sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_masterpiece as bm  # noqa: E402


def place_person(base, person, cx_frac, hf, far_a=(0.10, 0.695), far_b=(0.56, 0.635),
                 off=0.24, fade_frac=0.24):
    H, W = base.shape[:2]
    canvas = base.copy().astype(np.float32)
    cut, m = bm.bust_cutout(person)
    fa = (far_a[0] * W, far_a[1] * H)
    fb = (far_b[0] * W, far_b[1] * H)
    cx = cx_frac * W
    h2 = int(round(hf * H))
    w2 = int(round(cut.shape[1] * h2 / cut.shape[0]))
    fig = cv2.resize(cut, (w2, h2), interpolation=cv2.INTER_AREA)
    fig = cv2.GaussianBlur(fig, (0, 0), 1.15)
    alpha = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), 2.0)
    clip_cx = fa[1] + (fb[1] - fa[1]) * (cx - fa[0]) / (fb[0] - fa[0])
    x0 = int(cx - w2 / 2)
    y0 = int(clip_cx + off * h2 - h2)
    cols_abs = (np.arange(w2) + x0)[None, :]
    rows_abs = (np.arange(h2) + y0)[:, None]
    ly_abs = fa[1] + (fb[1] - fa[1]) * (cols_abs - fa[0]) / (fb[0] - fa[0])
    alpha[rows_abs > ly_abs + 2] = 0
    yy = np.arange(h2, dtype=np.float32)[:, None]
    vis_bottom = (ly_abs - y0).astype(np.float32)
    fade = np.clip((vis_bottom - yy) / max(1.0, fade_frac * h2), 0, 1)
    alpha *= np.clip(fade, 0, 1) ** 1.15
    alpha = cv2.GaussianBlur(alpha, (0, 0), 2.2)
    # Candlelit grade: darker/warmer than the office-light source crops,
    # with a vertical occlusion gradient into the table shadow.
    f = np.clip(fig.astype(np.float32) * 0.83 + 8, 0, 255)
    grad = (1.0 - 0.30 * np.clip(yy / max(1, h2 - 1), 0, 1)).astype(np.float32)[:, :, None]
    f = np.clip(f * grad, 0, 255)
    f[:, :, 2] *= 0.95
    f[:, :, 0] *= 1.025
    hsv = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 0.92
    f = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    xs0, xs1 = max(0, x0), min(W, x0 + w2)
    ys0, ys1 = max(0, y0), min(H, y0 + h2)
    fy0, fy1 = ys0 - y0, ys1 - y0
    fx0, fx1 = xs0 - x0, xs1 - x0
    sub_a = alpha[fy0:fy1, fx0:fx1]
    sh = cv2.GaussianBlur(sub_a, (0, 0), 5 * H / 600) * 0.24
    canvas[ys0:ys1, xs0:xs1] *= (1 - sh[:, :, None])
    a3 = sub_a[:, :, None]
    canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a3) + f[fy0:fy1, fx0:fx1] * a3
    info = dict(person=person, cx_frac=cx_frac, hf=hf, off=off, fade_frac=fade_frac,
                x0=x0, y0=y0, w2=w2, h2=h2)
    return np.clip(canvas, 0, 255).astype(np.uint8), info


def _pair(text):
    a, b = text.split(",")
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", type=int, required=True)
    ap.add_argument("--cx", type=float, required=True, help="seat centre, fraction of width")
    ap.add_argument("--hf", type=float, default=0.158, help="bust height, fraction of height")
    ap.add_argument("--input", default="faces_output/masterpiece_hall_baden_chairs_realistic_final.jpg")
    ap.add_argument("--output", required=True)
    ap.add_argument("--far-a", type=_pair, default=(0.10, 0.695))
    ap.add_argument("--far-b", type=_pair, default=(0.56, 0.635))
    args = ap.parse_args()
    base = cv2.imread(args.input)
    if base is None:
        raise SystemExit(f"cannot read {args.input}")
    out, info = place_person(base, args.person, args.cx, args.hf, args.far_a, args.far_b)
    if not cv2.imwrite(args.output, out, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise SystemExit(f"cannot write {args.output}")
    print("saved", args.output, info)


if __name__ == "__main__":
    main()
