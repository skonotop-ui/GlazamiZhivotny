"""Assemble castle v38 candidate J: F clean shift with S9 mask top-cut.

Corridor zooms (tests/audit38_corridor_zooms.jpg, x4 upper / x3 lower):
- I (v38 final) lower junction shows patch seams (fur/dress patch edges,
  smeared plate edge) at x3 -> fails the "seam must not emerge at target
  crop" fork criterion. I rejected as final.
- F and I share an upper defect at x4: a disconnected hair-tuft wedge of
  the shifted S9 silhouette peeking between S8/S10 heads.
J = F geometry (scale .95, translate +22/+14, tight fronts, no clones) with
POLY9 top points lowered (~12px) so no tuft wedge emerges; no patches at all.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v38f.py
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
from assemble_v38 import poly_mask
from assemble_v38b import POLY8, POLY10, build

TESTS = os.path.join(ROOT, "faces_output/tests")
# POLY9 with top lowered: hair crown clipped where neighbours cover it anyway
POLY9_TOPCUT = [(885, 313), (903, 301), (927, 303), (945, 315), (950, 332), (944, 356),
                (958, 382), (962, 430), (954, 482), (932, 496), (900, 498), (878, 488),
                (868, 452), (866, 402), (872, 362), (876, 332)]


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
    mask9 = poly_mask(POLY9_TOPCUT, (H, W))
    front8 = np.maximum(poly_mask(POLY8, (H, W)), head_mask2(pts8, (H, W), 1.35, 1.22, 30))
    front10 = np.maximum(poly_mask(POLY10, (H, W)), head_mask2(pts10, (H, W), 1.45, 1.30, 36))
    front = np.maximum(front8, front10)

    out, zone, vis = build(img, mask9, front, (), 0.95, (22, 14), 0)
    allowed = cv2.dilate((zone.astype(np.uint8) * 255), np.ones((15, 15), np.uint8)) > 0
    diff = np.abs(out.astype(int) - img.astype(int)).max(axis=2)
    print(f"variant j: S9 visible fraction={vis:.2f} control vs v37 outside zones "
          f"max={int(diff[~allowed].max())} px>15 outside={int((diff[~allowed] > 15).sum())} "
          f"changed px>15={int((diff > 15).sum())}")
    p = os.path.join(TESTS, "cand_v38_s9j.jpg")
    cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")

    # corridor zooms sheet: v37 | F | J, upper x4 + lower x3
    finF = cv2.imread(os.path.join(TESTS, "cand_v38_s9f.jpg"))

    def cell(im, box, label, Wd=330):
        x0, y0, x1, y1 = box
        c = im[y0:y1, x0:x1]
        h = int(c.shape[0] * Wd / c.shape[1])
        c = cv2.resize(c, (Wd, h), interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
        cv2.putText(c, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
        return c

    rows = []
    for box, tag in [((895, 272, 978, 332), "UPPER x4"), ((878, 348, 962, 512), "LOWER x3")]:
        cells = [cell(im, box, f"{n} {tag}") for n, im in [("v37", img), ("F", finF), ("J topcut", out)]]
        h = max(c.shape[0] for c in cells)
        row = np.zeros((h, sum(c.shape[1] for c in cells), 3), np.uint8)
        x = 0
        for c in cells:
            row[:c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1]
        rows.append(row)
    Wd = max(r.shape[1] for r in rows)
    canvas = np.zeros((rows[0].shape[0] + rows[1].shape[0], Wd, 3), np.uint8)
    canvas[:rows[0].shape[0], :rows[0].shape[1]] = rows[0]
    canvas[rows[0].shape[0]:, :rows[1].shape[1]] = rows[1]
    sp = os.path.join(TESTS, "audit38_corridor_J.jpg")
    cv2.imwrite(sp, canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("saved", sp)


if __name__ == "__main__":
    main()
