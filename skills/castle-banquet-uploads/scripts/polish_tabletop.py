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
# v19 (visual-priority pass): v18's extended bottom corners are
# REVERTED — layer diagnosis showed the harvested source carries its
# own hands at the FG seats, and the extended feathered mask pasted
# a ghost palm over p01's hand / under p12's hand and dissolved the
# left goblet base. HAND_EXCL below also protects the FG hand/goblet
# zones from the source at the polygon's feather bleed.
POLY_1X = [(700, 710), (1100, 710), (1128, 800), (1155, 905),
           (1275, 985), (575, 985), (455, 905), (478, 835),
           (565, 792), (695, 768)]
# FG hand/goblet exclusion rects (1792x1008 coords): source wood must
# never paste over p01/p02 hands+goblet (left) or p11/p12 (right)
HAND_EXCL_1X = [(140, 620, 500, 910), (1220, 620, 1640, 910)]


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
    mask = cv2.GaussianBlur(mask, (0, 0), 7 * scale)  # v25: 26px feather made the translucent ghost band before the far row
    # v19: feathered FG hand/goblet exclusions (source hands/goblets
    # in the harvested edit must not bleed through the feather)
    excl = np.zeros((H, W), np.float32)
    for (x0, y0, x1, y1) in HAND_EXCL_1X:
        cv2.rectangle(excl, (int(x0 * scale), int(y0 * scale)),
                      (int(x1 * scale), int(y1 * scale)), 1.0, -1)
    excl = cv2.GaussianBlur(excl, (0, 0), 8 * scale)
    mask = np.clip(mask * (1 - excl), 0, 1)
    mask = mask * 0.0  # v26: centre paste DISABLED — single seater contour is the table (user: three-piece read)
    mask = mask[:, :, None]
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
