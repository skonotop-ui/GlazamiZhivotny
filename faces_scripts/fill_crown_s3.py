"""Candidate C/D for S3 v26: crown part-line fills on candidate B (skill v3 stage 4).
The light part line lives ABOVE the graft oval (castle-original hair), so regrafts
alone cannot fix it. Both fills stay strictly in the hair zone above the oval top
(hairline); no ellipse/stamp crosses the forehead.
  C mirror: strands mirrored across the head centre inside a centre crown band
     (candidate's own hair, same light/scale), alpha 0.85, feather 2.5.
  D warp:   warped source-28 hair in a tapered crown band above the oval,
     gentle-luminance matched, alpha 0.9, feather 2.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/fill_crown_s3.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
import swap_faces as sf            # noqa: E402
from assemble_v19 import pp_M      # noqa: E402

SEAT = 3
SRC_PATH = "faces_input/sources/28_woman_seat3_closeup.png"
BASE_CAND = "faces_output/tests/cand_v26_s3b.jpg"


def save(img, name, ref, zone):
    diff = np.abs(img.astype(int) - ref.astype(int)).max(axis=2)
    print(f"{name}: outside zone max={int(diff[~zone].max())} changed px>15={int((diff > 15).sum())}")
    p = os.path.join(ROOT, f"faces_output/tests/{name}.jpg")
    cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    img = cv2.imread(os.path.join(ROOT, BASE_CAND))
    H, W = img.shape[:2]
    sx, sy = W / 1365, H / 768
    box = cfg["seats"][str(SEAT)]["box"]
    sb = [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]
    pts = sf.landmarks(img, sb)
    assert pts is not None, "S3 landmarks FAIL"
    ov = sf.oval_points(pts).reshape(-1, 2).astype(float)
    top_y = ov[:, 1].min(); cx = ov[:, 0].mean()
    faceW = float(np.ptp(ov[:, 0])); faceH = float(np.ptp(ov[:, 1]))
    print(f"S3 oval top_y={top_y:.1f} cx={cx:.1f} faceW={faceW:.1f} faceH={faceH:.1f}")
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # ---- C: mirror strands across centre inside centre crown band ----
    y1 = int(top_y - faceH * 0.30); y0 = int(top_y - 2)
    x_lo = int(cx - faceW * 0.18); x_hi = int(cx + faceW * 0.18)
    band = np.zeros((H, W), np.uint8)
    band[max(0, y1):y0, x_lo:x_hi] = 255
    mapx = (2 * cx - xx).astype(np.float32); mapy = yy.copy()
    mirrored = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = (cv2.GaussianBlur(band, (0, 0), sigmaX=2.5).astype(np.float32) / 255.0 * 0.85)[..., None]
    out_c = np.clip(mirrored.astype(np.float32) * a + img.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
    zone_c = cv2.dilate(band, np.ones((9, 9), np.uint8)) > 0
    save(out_c, "cand_v26_s3c", img, zone_c)

    # ---- D: warped source-28 hair in tapered crown band ----
    src = cv2.imread(os.path.join(ROOT, SRC_PATH))
    spts = sf.landmarks(src)
    tpts_o = sf.landmarks(orig, box)
    tpts_cur = [(x * sx, y * sy) for x, y in tpts_o]
    M = pp_M(spts, tpts_cur)
    warped = cv2.warpAffine(src.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    yb = int(top_y - 4); yt = int(top_y - faceH * 0.30)
    hwb = faceW * 0.30; hwt = faceW * 0.22
    poly = np.array([[cx - hwb, yb], [cx + hwb, yb], [cx + hwt, yt], [cx - hwt, yt]], np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    m = mask > 128
    sl = warped.astype(float).mean(axis=2); bl = img.astype(float).mean(axis=2)
    f = (bl[m].mean() / max(1e-6, sl[m].mean())) ** 0.3
    warped_g = np.clip(warped.astype(float) * f, 0, 255).astype(np.uint8)
    a2 = (cv2.GaussianBlur(mask, (0, 0), sigmaX=2).astype(np.float32) / 255.0 * 0.9)[..., None]
    out_d = np.clip(warped_g.astype(np.float32) * a2 + img.astype(np.float32) * (1 - a2), 0, 255).astype(np.uint8)
    zone_d = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    print(f"D band poly yb={yb} yt={yt} gentle f={f:.3f}")
    save(out_d, "cand_v26_s3d", img, zone_d)


if __name__ == "__main__":
    main()
