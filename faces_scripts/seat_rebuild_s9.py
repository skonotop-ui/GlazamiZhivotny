"""Seat S9 REBUILD on v40 base (candidate contour) (ninth from left, red-haired) from native 3070_best crop onto S8-seated base; overlap area not separated.

Adaptation of assemble_v24.py pattern (PP0 build_face2 + fine_tone):
restore S1 zone from orig18 over v39 -> base2, graft donor crop by iris-only
PP0, transplant candidate onto v39 through graft mask. No hair extensions,
no unocclusion, no generation. Candidate only; not shipped to final.
Run: PYTHONPATH=. /tmp/venv_seat/bin/python faces_scripts/seat_s7_3070.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf
from assemble_v19 import build_face2, pp_M
from assemble_v17 import fine_tone

SEAT = 9
SRC_PATH = "faces_output/tests/person_crops/person09_donor_3070best.jpg"
BASE_PATH = "faces_output/castle_table_complete_v40.jpg"
VARIANTS = {"a": dict(blur=5, wscale=1.02, tscale=1.04),
            "b": dict(blur=6, wscale=1.04, tscale=1.06)}

def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    vfin = cv2.imread(os.path.join(ROOT, BASE_PATH))
    H, W = vfin.shape[:2]
    sx, sy = W / 1365, H / 768
    orig_s = cv2.resize(orig, (W, H), interpolation=cv2.INTER_AREA)
    src = cv2.imread(os.path.join(ROOT, SRC_PATH))
    spts = sf.landmarks(src)
    if spts is None:
        print("ERROR: no donor landmarks in", SRC_PATH); return 1

    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    box = cfg["seats"][str(SEAT)]["box"]
    sb = sbox(box)
    bx, by, bw, bh = sb
    tpts_o = sf.landmarks(orig, box)
    if tpts_o is None:
        print("ERROR: no target landmarks S9"); return 1
    tpts_cur = [(x * sx, y * sy) for x, y in tpts_o]
    tgp = sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy])
    M = pp_M(spts, tpts_cur)
    print("PP0 M:", np.round(M, 3).tolist())

    base2 = vfin.copy()
    ell = np.zeros((H, W), np.uint8)
    cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
    ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
    a = (ell.astype(float) / 255)[..., None]
    base2 = (orig_s * a + base2 * (1 - a)).astype(np.uint8)

    for name, prm in VARIANTS.items():
        cand_img, gmask = build_face2(base2, src, M, spts, tgp, **prm)
        alpha = (gmask.astype(np.float32) / 255.0)[..., None]
        out = np.clip(cand_img.astype(np.float32) * alpha + vfin.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
        out, zone_t = fine_tone(out, orig, cfg, SEAT, tpts_o, tpts_cur, sb, sx, sy)
        allowed = cv2.dilate((gmask > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0
        allowed |= zone_t
        diff = np.abs(out.astype(int) - vfin.astype(int)).max(axis=2)
        print(f"variant {name}: control vs v39 outside zones max={int(diff[~allowed].max())} px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")
        p = os.path.join(ROOT, f"faces_output/tests/rebuild_s9{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
