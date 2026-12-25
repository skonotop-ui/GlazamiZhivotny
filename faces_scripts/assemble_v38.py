"""Assemble castle v38 candidates: S9 sunk to event-photo overlap level.

User choice (2026-12-25, after external verdict on a globally-regenerated
frame): hide the redhead S9 deeper between S8 (grey woman) and S10 (blonde),
as in faces_input/screens/22_original_right_people.jpg — only part of the
face visible, almost no torso. This deliberately supersedes the v33/v37
half-overlap design (dx~34, both eyes, max recognizability).

Method (NOT the v32 slot-graft trap): S9's own pixels from v37 (head+hair+
dress silhouette, hand-traced on tests/v38_s9_grid.jpg) are taken as one
layer, rigidly scaled/shifted behind the neighbours; S8/S10 silhouettes are
restored from v37 on top bit-exact. Vacated crescent filled by inverse-warp
sampling. Face pixels themselves are never re-grafted or blended.
  A: scale .96 about (918,352), translate (+16,+8)
  B: scale .94, translate (+23,+12), plus crescent clones: S10 hair/dress
     shifted left 14px and S8 fur shifted right 8px over S9 (expansion only).
Success = sheet tests/v38_s9_check_{a,b}.jpg vs v37: face a visible sliver
between neighbours, rust torso mostly gone, no smear/doubling at borders.
Detector eyeDist on S9 will likely squeeze at this occlusion level — judge
visually (expected, not the v32 defect: pixels are a clean shifted layer).
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v38.py
"""
import hashlib, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills/castle-photo-refine/scripts"))
import swap_faces as sf            # noqa: E402
from assemble_v19 import region_faces  # noqa: E402
from assemble_v20 import head_mask2    # noqa: E402

# current-px hand-traced silhouettes from tests/v38_s9_grid.jpg
POLY9 = [(884, 306), (902, 294), (928, 296), (946, 308), (950, 332), (944, 356),
         (958, 382), (962, 430), (954, 482), (932, 496), (900, 498), (878, 488),
         (868, 452), (866, 402), (872, 362), (876, 332)]
POLY8 = [(816, 288), (844, 272), (876, 280), (894, 306), (898, 344), (904, 392),
         (908, 452), (900, 496), (864, 504), (832, 492), (816, 440), (812, 360)]
POLY10 = [(938, 302), (972, 292), (1002, 306), (1022, 344), (1032, 396), (1034, 470),
          (1018, 510), (972, 518), (940, 502), (926, 448), (924, 372), (928, 330)]
PIVOT = (918.0, 352.0)


def poly_mask(pts, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(pts, np.int32).reshape(-1, 1, 2)], 255)
    return m


def feather_alpha(mask, sigma):
    return (cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma).astype(np.float32) / 255.0)[..., None]


def warp(img, M, interp=cv2.INTER_LINEAR):
    H, W = img.shape[:2]
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def build(img, mask9, front, scale, trans, clones=()):
    s, (tx, ty) = scale, trans
    px, py = PIVOT
    M = np.array([[s, 0, tx + (1 - s) * px], [0, s, ty + (1 - s) * py]], np.float64)
    shifted = warp(mask9, M.astype(np.float32), cv2.INTER_NEAREST)
    layer = warp(img, M.astype(np.float32))
    inv = warp(img, cv2.invertAffineTransform(M).astype(np.float32))
    filled = img.copy()
    vacated = (mask9 > 0) & (shifted == 0)
    filled[vacated] = inv[vacated]
    a = feather_alpha(shifted, 2.5)
    out = np.clip(layer.astype(np.float32) * a + filled.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
    # neighbours restored from v37 on top (bit-exact inside their silhouettes)
    af = feather_alpha(front, 2.0)
    out = np.clip(img.astype(np.float32) * af + out.astype(np.float32) * (1 - af), 0, 255).astype(np.uint8)
    zone = (mask9 > 0) | (shifted > 0) | (front > 0)
    # crescent clones expanding neighbour fronts over S9 (B only)
    for src_mask, (dx, dy) in clones:
        Mc = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        cmask = warp(src_mask, Mc, cv2.INTER_NEAREST)
        crescent = (cmask > 0) & (src_mask == 0) & (shifted > 0)
        clayer = warp(img, Mc)
        ac = feather_alpha((crescent * 255).astype(np.uint8), 2.0)
        out = np.clip(clayer.astype(np.float32) * ac + out.astype(np.float32) * (1 - ac), 0, 255).astype(np.uint8)
        zone |= crescent
    # visible fraction of shifted S9 not covered by (expanded) fronts
    cover = front > 0
    for src_mask, (dx, dy) in clones:
        Mc = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        cover |= warp(src_mask, Mc, cv2.INTER_NEAREST) > 0
    vis = float(((shifted > 0) & ~cover).sum() / max(1, (shifted > 0).sum()))
    return out, zone, vis, shifted


def main():
    img = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v37.jpg"))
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

    variants = {
        "a": dict(scale=0.96, trans=(16, 8), clones=()),
        "b": dict(scale=0.94, trans=(23, 12), clones=((front10, (-14, 2)), (front8, (8, 2)))),
    }
    outs = {}
    for name, prm in variants.items():
        out, zone, vis, shifted = build(img, mask9, front, prm["scale"], prm["trans"], prm["clones"])
        allowed = cv2.dilate((zone.astype(np.uint8) * 255), np.ones((15, 15), np.uint8)) > 0
        diff = np.abs(out.astype(int) - img.astype(int)).max(axis=2)
        print(f"variant {name}: S9 visible fraction={vis:.2f} control vs v37 outside zones "
              f"max={int(diff[~allowed].max())} px>15 outside={int((diff[~allowed] > 15).sum())} "
              f"changed px>15={int((diff > 15).sum())}")
        p = os.path.join(ROOT, f"faces_output/tests/cand_v38_s9{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")
        outs[name] = out
        faces2 = region_faces(out, sx, sy)
        near = [(round(m[0], 1), round(m[1], 1), round(e, 1)) for m, e, _ in faces2 if 820 < m[0] < 1030]
        print(f"variant {name} region faces S8/S9/S10 (ref): {near}")

    # sheets: SOURCE(crop07 face) | PREV v37 | NEW, pair crop
    src = cv2.imread(os.path.join(ROOT, "faces_input/07_woman_redblonde_black.jpg"))
    spts = sf.landmarks(src)
    xs = [p[0] for p in spts]; ys = [p[1] for p in spts]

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
        sp = os.path.join(ROOT, f"faces_output/tests/v38_s9_check_{name}.jpg")
        cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", sp)


if __name__ == "__main__":
    main()
