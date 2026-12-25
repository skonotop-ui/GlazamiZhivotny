"""Assemble castle v38 candidates E/F: S9 sunk, no torso clones.

v38c/d torso clones read as vertical dress-doubling stripes (sheets
tests/v38_s9_check_c/d.jpg) — rejected. E/F keep the clean v38a layer shift
with layer-as-fill (no inverse-warp ghost) and tightened neighbour fronts,
no clones: torso narrowing comes from the shift/scale alone.
  E: scale .96 about (918,352), translate (+18,+10)
  F: scale .95, translate (+22,+14)
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v38c.py
"""
import argparse, hashlib, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills/castle-photo-refine/scripts"))
import swap_faces as sf            # noqa: E402
from assemble_v19 import region_faces  # noqa: E402
from assemble_v20 import head_mask2    # noqa: E402
from assemble_v38 import POLY9, poly_mask
from assemble_v38b import POLY8, POLY10, build

TESTS = os.path.join(ROOT, "faces_output/tests")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="faces_output/versions/castle_table_complete_v37.jpg",
                    help="v37 base image (explicit path; no silent fallback)")
    ap.add_argument("--expected-md5", default="f820d6948cf61eb64faa6f6fb4c23e4d",
                    help="expected md5 of --input; override explicitly when branching from a new base")
    args = ap.parse_args()
    _v37 = args.input if os.path.isabs(args.input) else os.path.join(ROOT, args.input)
    if not os.path.exists(_v37):
        raise SystemExit(f"error: input not found: {_v37} (pass --input explicitly; no silent fallback)")
    _md5 = hashlib.md5(open(_v37, "rb").read()).hexdigest()
    if _md5 != args.expected_md5:
        raise SystemExit(f"error: input md5 mismatch: {_md5} != {args.expected_md5} ({_v37}); "
                         "pass --expected-md5 explicitly to branch from a new base")
    img = cv2.imread(_v37)
    if img is None:
        raise SystemExit(f"error: cannot read input: {_v37}")
    H, W = img.shape[:2]
    sx, sy = W / 1365, H / 768
    faces = region_faces(img, sx, sy)
    def pick(lo, hi):
        c = [f for f in faces if lo < f[0][0] < hi]
        assert c, f"region detection FAIL {lo}-{hi}"
        return [(x * sx, y * sy) for x, y in c[0][2]]
    pts8, pts10 = pick(830, 895), pick(962, 1015)
    mask9 = poly_mask(POLY9, (H, W))
    front8 = np.maximum(poly_mask(POLY8, (H, W)), head_mask2(pts8, (H, W), 1.35, 1.22, 30))
    front10 = np.maximum(poly_mask(POLY10, (H, W)), head_mask2(pts10, (H, W), 1.45, 1.30, 36))
    front = np.maximum(front8, front10)

    variants = {"e": dict(scale=0.96, trans=(18, 10)), "f": dict(scale=0.95, trans=(22, 14))}
    outs = {}
    for name, prm in variants.items():
        out, zone, vis = build(img, mask9, front, (), prm["scale"], prm["trans"], 0)
        allowed = cv2.dilate((zone.astype(np.uint8) * 255), np.ones((15, 15), np.uint8)) > 0
        diff = np.abs(out.astype(int) - img.astype(int)).max(axis=2)
        print(f"variant {name}: S9 visible fraction={vis:.2f} control vs v37 outside zones "
              f"max={int(diff[~allowed].max())} px>15 outside={int((diff[~allowed] > 15).sum())} "
              f"changed px>15={int((diff > 15).sum())}")
        p = os.path.join(TESTS, f"cand_v38_s9{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")
        outs[name] = out

    src = cv2.imread(os.path.join(ROOT, "faces_input/07_woman_redblonde_black.jpg"))
    spts = sf.landmarks(src)

    def face_crop(im, pts_list, sz=460, pad=0.25):
        xs_ = [p[0] for p in pts_list]; ys_ = [p[1] for p in pts_list]
        x0, x1, y0, y1 = min(xs_), max(xs_), min(ys_), max(ys_)
        w, h = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
        x1 = min(im.shape[1], int(x1 + w * pad)); y1 = min(im.shape[0], int(y1 + h * pad))
        return cv2.resize(im[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)

    box = (812, 252, 1048, 516)
    for name, out in outs.items():
        cells = [face_crop(src, spts),
                 cv2.resize(img[box[1]:box[3], box[0]:box[2]], (460, 460), interpolation=cv2.INTER_CUBIC),
                 cv2.resize(out[box[1]:box[3], box[0]:box[2]], (460, 460), interpolation=cv2.INTER_CUBIC)]
        for i, lab in enumerate([f"S9 SOURCE crop07", f"S9 PREV v37 half", f"S9 NEW v38{name} sunk"]):
            cv2.putText(cells[i], lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
            cv2.putText(cells[i], lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        sp = os.path.join(TESTS, f"v38_s9_check_{name}.jpg")
        cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", sp)


if __name__ == "__main__":
    main()
