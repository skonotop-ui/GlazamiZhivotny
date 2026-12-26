"""Assemble castle v38 candidates C/D: S9 sunk behind neighbours (revision).

Fixes vs v38 A/B (sheets tests/v38_s9_check_a/b.jpg):
- v38a inverse-warp fill created a ghost face fragment in the vacated strip;
  here the vacated crescent is filled by the shifted layer itself (extends
  left background S8/wall rightward into the strip).
- v38 front polygons were wider than the neighbours' true visible
  silhouettes and restored S9 rust-dress pixels; fronts here are tightened
  to the grid-measured edges (S8 right edge x<=894, S10 dress left x>=938).
- v38b face clones duplicated faces — rejected. Clones now only at torso
  level (y>355): S8 fur shifted right and S10 dress shifted left into the
  corridor over S9's torso (crescent masks only, feathered).
  C: scale .96 about (918,352), translate (+14,+8), torso clones 18px
  D: scale .95, translate (+20,+11), torso clones 22px
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v38b.py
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
from assemble_v38 import POLY9, poly_mask, feather_alpha, warp, PIVOT

POLY8 = [(816, 288), (844, 272), (876, 280), (890, 306), (892, 344), (894, 392),
         (892, 452), (888, 496), (864, 504), (832, 492), (816, 440), (812, 360)]
POLY10 = [(940, 302), (972, 292), (1002, 306), (1022, 344), (1032, 396), (1034, 470),
          (1018, 510), (972, 518), (946, 504), (942, 448), (938, 372), (930, 330)]
TORSO8 = [(814, 352), (892, 352), (894, 392), (892, 452), (888, 496),
          (864, 504), (832, 492), (816, 440)]
TORSO10 = [(938, 360), (1022, 360), (1032, 396), (1034, 470), (1018, 510),
           (972, 518), (946, 504), (942, 448)]


def build(img, mask9, front, torso_masks, scale, trans, clone_px):
    s, (tx, ty) = scale, trans
    px, py = PIVOT
    M = np.array([[s, 0, tx + (1 - s) * px], [0, s, ty + (1 - s) * py]], np.float64)
    shifted = warp(mask9, M.astype(np.float32), cv2.INTER_NEAREST)
    layer = warp(img, M.astype(np.float32))
    filled = img.copy()
    vacated = (mask9 > 0) & (shifted == 0)
    filled[vacated] = layer[vacated]  # shifted layer extends left background into strip
    a = feather_alpha(shifted, 2.5)
    out = np.clip(layer.astype(np.float32) * a + filled.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
    af = feather_alpha(front, 2.0)
    out = np.clip(img.astype(np.float32) * af + out.astype(np.float32) * (1 - af), 0, 255).astype(np.uint8)
    zone = (mask9 > 0) | (shifted > 0) | (front > 0)
    H, W = img.shape[:2]
    yy = np.mgrid[0:H, 0:W][0]
    shifted_dil = cv2.dilate(shifted, np.ones((9, 9), np.uint8)) > 0
    for tmask, dx in torso_masks:
        Mc = np.array([[1, 0, dx], [0, 1, 0]], np.float32)
        cmask = warp(tmask, Mc, cv2.INTER_NEAREST)
        crescent = (cmask > 0) & (front == 0) & shifted_dil & (yy > 355)
        clayer = warp(img, Mc)
        ac = feather_alpha((crescent * 255).astype(np.uint8), 3.0)
        out = np.clip(clayer.astype(np.float32) * ac + out.astype(np.float32) * (1 - ac), 0, 255).astype(np.uint8)
        zone |= crescent
    cover = front > 0
    for tmask, dx in torso_masks:
        Mc = np.array([[1, 0, dx], [0, 1, 0]], np.float32)
        cover |= (warp(tmask, Mc, cv2.INTER_NEAREST) > 0) & (yy > 355)
    vis = float(((shifted > 0) & ~cover).sum() / max(1, (shifted > 0).sum()))
    return out, zone, vis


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
    torso8, torso10 = poly_mask(TORSO8, (H, W)), poly_mask(TORSO10, (H, W))

    variants = {
        "c": dict(scale=0.96, trans=(14, 8), clones=((torso8, 18), (torso10, -18))),
        "d": dict(scale=0.95, trans=(20, 11), clones=((torso8, 22), (torso10, -22))),
    }
    outs = {}
    for name, prm in variants.items():
        out, zone, vis = build(img, mask9, front, prm["clones"], prm["scale"], prm["trans"], 0)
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
        sp = os.path.join(ROOT, f"faces_output/tests/v38_s9_check_{name}.jpg")
        cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", sp)


if __name__ == "__main__":
    main()
