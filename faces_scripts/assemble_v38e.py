"""Assemble castle v38 candidate I: F base + seamless torso corridor cover.

F (assemble_v38c) sinks the face cleanly but leaves a rust torso column in
the corridor between S8 and S10. Hard clones (C/D) striped, elastic torso
shifts (G/H) smeared neighbours and tableware. I instead transplants small
seamless-clone patches of the neighbours' own dress (S8 dark fur from the
left, S10 white/blue dress from the right) over the corridor at torso level
(y>=362 only, face untouched), plus a wall patch over the stray hair tuft
above S9's sliver. Judged on tests/v38_s9_check_i.jpg; if patch seams read,
fall back to F.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v38e.py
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


def seamless_patch(dst, src_img, src_center, poly_dst):
    xs = [p[0] for p in poly_dst]; ys = [p[1] for p in poly_dst]
    x0, x1, y0, y1 = min(xs) - 6, max(xs) + 6, min(ys) - 6, max(ys) + 6
    w, h = x1 - x0, y1 - y0
    cx, cy = src_center
    sx0, sy0 = int(cx - w // 2), int(cy - h // 2)
    patch = src_img[sy0:sy0 + h, sx0:sx0 + w]
    mask = np.zeros((h, w), np.uint8)
    rel = np.array([(x - x0, y - y0) for x, y in poly_dst], np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [rel], 255)
    p = (int((x0 + x1) // 2), int((y0 + y1) // 2))
    out = cv2.seamlessClone(patch, dst, mask, p, cv2.NORMAL_CLONE)
    zone = np.zeros(dst.shape[:2], np.uint8)
    cv2.fillPoly(zone, [np.array(poly_dst, np.int32).reshape(-1, 1, 2)], 255)
    return out, zone > 0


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

    out, zone, vis = build(img, mask9, front, (), 0.95, (22, 14), 0)  # F geometry
    print(f"base F visible fraction={vis:.2f}")
    patches = [
        # wall over hair tuft (source: wall left of S8 window edge)
        ((880, 284), [(924, 296), (950, 292), (956, 308), (936, 314)]),
        # S8 dark fur over left corridor (source: S8 fur at 852,430)
        ((852, 430), [(892, 362), (920, 362), (917, 430), (922, 492), (898, 492), (890, 430)]),
        # S10 dress over right corridor (source: S10 dress at 992,430)
        ((992, 430), [(920, 362), (946, 362), (948, 430), (944, 492), (922, 492), (916, 430)]),
    ]
    for src_center, poly in patches:
        out, z = seamless_patch(out, img, src_center, poly)
        zone |= z
    allowed = cv2.dilate((zone.astype(np.uint8) * 255), np.ones((15, 15), np.uint8)) > 0
    diff = np.abs(out.astype(int) - img.astype(int)).max(axis=2)
    print(f"variant i: control vs v37 outside zones max={int(diff[~allowed].max())} "
          f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")
    p = os.path.join(TESTS, "cand_v38_s9i.jpg")
    cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")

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
    cells = [face_crop(src, spts),
             cv2.resize(img[box[1]:box[3], box[0]:box[2]], (460, 460), interpolation=cv2.INTER_CUBIC),
             cv2.resize(out[box[1]:box[3], box[0]:box[2]], (460, 460), interpolation=cv2.INTER_CUBIC)]
    for i, lab in enumerate(["S9 SOURCE crop07", "S9 PREV v37 half", "S9 NEW v38i sunk"]):
        cv2.putText(cells[i], lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(cells[i], lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    sp = os.path.join(TESTS, "v38_s9_check_i.jpg")
    cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp)


if __name__ == "__main__":
    main()
