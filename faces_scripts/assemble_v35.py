"""Assemble castle v35 candidate: point-by-point redo of S11 (eleventh from left),
skill v3 stages 3/8. Current S11 = v22 graft (kept in v23): expression flattened
vs source at zoom (smile weaker). Candidates: plain gentle PP0 from crop 09 on
orig-restored zone of v33:
  A: wscale1.02/tscale1.04/blur5
  B: wscale1.04/tscale1.06/blur6 (v22 recipe — expect near-reproduction)
Transplanted through graft masks, then fine_tone to x1.15 (prev lap 1.27x).
Foreground fused fingers are a separate P1 workstream (not this script).
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v35.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf            # noqa: E402
from assemble_v19 import build_face2, pp_M   # noqa: E402
from assemble_v17 import fine_tone           # noqa: E402

SEAT = 11
SRC_PATH = "faces_input/09_man_grey_blue_adidas.jpg"
VARIANTS = {"a": dict(blur=5, wscale=1.02, tscale=1.04),
            "b": dict(blur=6, wscale=1.04, tscale=1.06)}


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    base_final = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v33.jpg"))
    H, W = base_final.shape[:2]
    sx, sy = W / 1365, H / 768
    orig_s = cv2.resize(orig, (W, H), interpolation=cv2.INTER_AREA)
    src = cv2.imread(os.path.join(ROOT, SRC_PATH))
    spts = sf.landmarks(src)

    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    box = cfg["seats"][str(SEAT)]["box"]
    sb = sbox(box)
    bx, by, bw, bh = sb
    tpts_o = sf.landmarks(orig, box)
    tpts_cur = [(x * sx, y * sy) for x, y in tpts_o]
    tgp = sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy])
    M = pp_M(spts, tpts_cur)

    base2 = base_final.copy()
    ell = np.zeros((H, W), np.uint8)
    cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
    ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
    a = (ell.astype(float) / 255)[..., None]
    base2 = (orig_s * a + base2 * (1 - a)).astype(np.uint8)

    for name, prm in VARIANTS.items():
        cand_img, gmask = build_face2(base2, src, M, spts, tgp, **prm)
        alpha = (gmask.astype(np.float32) / 255.0)[..., None]
        out = np.clip(cand_img.astype(np.float32) * alpha + base_final.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
        out, zone_t = fine_tone(out, orig, cfg, SEAT, tpts_o, tpts_cur, sb, sx, sy)
        allowed = cv2.dilate((gmask > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0
        allowed |= zone_t
        diff = np.abs(out.astype(int) - base_final.astype(int)).max(axis=2)
        print(f"variant {name}: control vs v33 outside zones max={int(diff[~allowed].max())} "
              f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")
        p = os.path.join(ROOT, f"faces_output/tests/cand_v35_s11{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    main()
