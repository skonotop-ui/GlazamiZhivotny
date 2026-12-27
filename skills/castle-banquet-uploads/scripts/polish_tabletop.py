#!/usr/bin/env python3
"""Blend the dressed-tabletop centre from the full-frame polish edit
(faces_input/clean_start/polish_tabletop_source.jpg, 1365x768) into a
seater final. The full-frame edit was REJECTED as a final (generator
softened far faces: gate -0.02..-0.03 on p05/p06/p08, and it returns
1365px) but its tabletop has no faces, so only that region is
harvested with a feathered polygon mask hugging below the keeping
hands. Faces and hands in the seater final stay pixel-identical.

Usage (repo root):
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    skills/castle-banquet-uploads/scripts/polish_tabletop.py \
    faces_output/masterpiece_hall_costumed.jpg 1 /tmp/out1.jpg
  ... masterpiece_hall_costumed_2x.jpg 2 /tmp/out2.jpg
Then overwrite the finals with the outputs (in-place files given as
IN and OUT is only for previewing; run with OUT=IN to apply).
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SRC = os.path.join(ROOT, 'faces_input', 'clean_start',
                   'polish_tabletop_source.jpg')

# mask polygon in 1792x1008 (1x) coords: tabletop centre below hands.
# Top edge y=705 clears far-row fingertips; left notch hugs below
# p03's hand (bottom ~775 at x<=685); right edge clears p11's fist.
# v18 (critique pass): bottom corners extended under the FG hands
# (left to x300, right via (1360,830)) so the light gen-strip below
# p01/p12 hands is covered by the same harvested tabletop wood
# instead of reading as a flat light rectangle.
POLY_1X = [(700, 710), (1100, 710), (1128, 800), (1360, 830),
           (1500, 900), (1480, 985), (300, 985), (330, 905),
           (478, 835), (565, 792), (695, 768)]


def main():
    fin_path, scale_s, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    scale = float(scale_s)
    fin = cv2.imread(fin_path)
    src = cv2.imread(SRC)
    assert fin is not None and src is not None
    H, W = fin.shape[:2]
    src_r = cv2.resize(src, (W, H), interpolation=cv2.INTER_LANCZOS4)
    mask = np.zeros((H, W), np.float32)
    poly = np.array(POLY_1X, np.float32) * scale
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 26 * scale)
    mask = np.clip(mask, 0, 1)[:, :, None]
    out = fin.astype(np.float32) * (1 - mask) + \
        src_r.astype(np.float32) * mask
    out = np.clip(out, 0, 255)
    # grain over the patch only, to match the seater grain field
    rng = np.random.default_rng(11)
    noise = rng.normal(0, 2.2 * scale, (H, W, 1)).astype(np.float32)
    out = np.clip(out + noise * mask, 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'[polish] {fin_path} x{scale:g} -> {out_path}')


if __name__ == '__main__':
    main()
