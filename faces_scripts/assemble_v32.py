"""Assemble castle v32 candidate: point-by-point redo of S9 (red-haired woman,
half-covered by S10 — overlap preserved per user instruction), skill v3 st.5/8.
Fresh plain gentle PP0 grafts from crop 07 at the cfg slot (+20,0) on the
pair-restored zone of v31:
  A: wscale1.02/tscale1.04/blur5
  B: wscale1.04/tscale1.06/blur6
Transplant through graft mask EXCLUDING the current S10 silhouette (polygon
from region detection), fine_tone for S9, then S10 silhouette restored from v31
so S10 pixels stay bit-exact under the overlap. Geometry target: dx~32 ref px.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v32.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf            # noqa: E402
from assemble_v19 import build_face2, pp_M, region_faces   # noqa: E402
from assemble_v20 import head_mask2                        # noqa: E402
from assemble_v17 import fine_tone                         # noqa: E402

SEAT = 9
SRC_PATH = "faces_input/07_woman_redblonde_black.jpg"
VARIANTS = {"a": dict(blur=5, wscale=1.02, tscale=1.04),
            "b": dict(blur=6, wscale=1.04, tscale=1.06)}


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    base_final = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v31.jpg"))
    H, W = base_final.shape[:2]
    sx, sy = W / 1365, H / 768
    orig_s = cv2.resize(orig, (W, H), interpolation=cv2.INTER_AREA)
    src = cv2.imread(os.path.join(ROOT, SRC_PATH))
    spts = sf.landmarks(src)

    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    info = cfg["seats"][str(SEAT)]
    box = info["box"]; shift = info.get("shift") or [0, 0]
    sb = sbox(box)
    tpts_o = sf.landmarks(orig, box)
    tpts_cur = [(x * sx + shift[0] * sx, y * sy + shift[1] * sy) for x, y in tpts_o]
    tgp = sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy]) + np.array([shift[0] * sx, shift[1] * sy])
    M = pp_M(spts, tpts_cur)

    # pair-restore base (single ellipse over S9+S10, v22 pattern)
    base2 = base_final.copy()
    ell = np.zeros((H, W), np.uint8)
    cv2.ellipse(ell, (int(974 * sx), int(335 * sy)), (int(105 * sx), int(72 * sy)), 0, 0, 360, 255, -1)
    ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
    a = (ell.astype(float) / 255)[..., None]
    base2 = (orig_s * a + base2 * (1 - a)).astype(np.uint8)

    # S10 silhouette exclusion from current detection (region multi-face)
    faces = region_faces(base_final, sx, sy)
    cand10 = [f for f in faces if 950 < f[0][0] < 1010]
    assert cand10, "S10 region detection FAIL"
    mid10, ed10, pts10_ref = cand10[0]
    pts10 = [(x * sx, y * sy) for x, y in pts10_ref]
    mask10 = head_mask2(pts10, (H, W), 1.42, 1.28, 34)
    excl = (cv2.GaussianBlur(mask10, (0, 0), sigmaX=2.5).astype(np.float32) / 255.0)[..., None]
    print(f"S10 exclusion from region detection mid=({mid10[0]:.1f},{mid10[1]:.1f}) ed={ed10:.1f}")

    for name, prm in VARIANTS.items():
        cand_img, gmask = build_face2(base2, src, M, spts, tgp, **prm)
        alpha = (gmask.astype(np.float32) / 255.0)[..., None] * (1.0 - excl)
        out = np.clip(cand_img.astype(np.float32) * alpha + base_final.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
        out, zone_t = fine_tone(out, orig, cfg, SEAT, tpts_o, tpts_cur, sb, sx, sy)
        # restore S10 silhouette bit-exact from v31 (tone may have touched its edge)
        out = np.clip(base_final.astype(np.float32) * excl + out.astype(np.float32) * (1 - excl), 0, 255).astype(np.uint8)
        allowed = cv2.dilate((gmask > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0
        allowed |= zone_t
        allowed &= ~(mask10 > 0)
        # inside S10 silhouette only feather slivers may differ; count separately
        diff = np.abs(out.astype(int) - base_final.astype(int)).max(axis=2)
        in10 = (mask10 > 0) & ~cv2.dilate(mask10, np.ones((5, 5), np.uint8)).astype(bool) if False else (mask10 > 0)
        print(f"variant {name}: control vs v31 outside zones max={int(diff[~allowed].max())} "
              f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())} "
              f"px>15 inside S10mask={int((diff[in10] > 15).sum())}")
        p = os.path.join(ROOT, f"faces_output/tests/cand_v32_s9{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")
        faces2 = region_faces(out, sx, sy)
        near = [(round(m[0], 1), round(m[1], 1), round(e, 1)) for m, e, _ in faces2 if 900 < m[0] < 1030]
        print(f"variant {name} region faces S9/S10 zone: {near}")


if __name__ == "__main__":
    main()
