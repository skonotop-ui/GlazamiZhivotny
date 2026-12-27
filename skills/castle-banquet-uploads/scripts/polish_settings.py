#!/usr/bin/env python3
"""Blend per-person place settings from the settings polish edit
(faces_input/clean_start/polish_settings_source.jpg, 1365x768) into a
seater+tabletop-polished final. Mask: tabletop trapezoid minus the
twelve hand rectangles (inflated), feathered — the generator's hands
never reach the final; only plates/goblets on the table surface do.
Run AFTER polish_tabletop.py. Faces/hands stay pixel-identical.

Usage (repo root):
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    skills/castle-banquet-uploads/scripts/polish_settings.py \
    faces_output/masterpiece_hall_costumed.jpg 1 OUT.jpg
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SRC = os.path.join(ROOT, 'faces_input', 'clean_start',
                   'polish_settings_source.jpg')

POLY_1X = [(645, 668), (1150, 668), (1330, 900), (1400, 1008),
           (360, 1008), (505, 900)]
# hand rectangles (x0, y0, x1, y1) in 1x coords, inflated ~8px;
# settings pixels under hands are excluded (generator hands banned)
HAND_RECTS = [
    (290, 780, 570, 900), (420, 730, 580, 820), (535, 705, 700, 785),
    (600, 680, 750, 750), (635, 635, 765, 695), (755, 640, 885, 700),
    (865, 640, 995, 700), (940, 635, 1070, 695), (1110, 695, 1210, 750),
    (1240, 700, 1360, 780), (1160, 735, 1290, 805), (1300, 790, 1510, 900),
]


def main():
    fin_path, scale_s, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    scale = float(scale_s)
    fin = cv2.imread(fin_path)
    src = cv2.imread(SRC)
    assert fin is not None and src is not None
    H, W = fin.shape[:2]
    src_r = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4)
    mask = np.zeros((H, W), np.float32)
    poly = (np.array(POLY_1X, np.float32) * scale).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1.0)
    for (x0, y0, x1, y1) in HAND_RECTS:
        cv2.rectangle(mask, (int(x0 * scale), int(y0 * scale)),
                      (int(x1 * scale), int(y1 * scale)), 0.0, -1)
    # source table near-edge sits ~10px above ours at the right lobe:
    # exclude the apron band under the FG-right plate (bar artifact)
    cv2.rectangle(mask, (int(1180 * scale), int(855 * scale)),
                  (int(1420 * scale), int(1008 * scale)), 0.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 9 * scale)
    mask = np.clip(mask, 0, 1)[:, :, None]
    out = fin.astype(np.float32) * (1 - mask) + \
        src_r.astype(np.float32) * mask
    out = np.clip(out, 0, 255)
    rng = np.random.default_rng(23)
    noise = rng.normal(0, 2.2 * scale, (H, W, 1)).astype(np.float32)
    out = np.clip(out + noise * mask, 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'[settings] {fin_path} x{scale:g} -> {out_path}')


if __name__ == '__main__':
    main()
