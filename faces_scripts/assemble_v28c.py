"""S5 fringe candidates E/F on v26: edge-only intervention (no zone rectangle —
candidates C/D failed on a visible top boundary and speckles).
  E scalloped edge: per column, raise the v26 band bottom in warped-source
     'gap' columns (short/no strand in warped-AREA segmentation) painting skin
     sampled just below the band; extend/darken strand-centre columns to the
     warped tip. Only a ~3px strip along the band bottom is touched.
  F softened edge: same strip blurred sigma1.2 (melted fringe).
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v28c.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
import swap_faces as sf          # noqa: E402
from assemble_v19 import pp_M    # noqa: E402

SEAT = 5
SRC_PATH = "faces_input/06_man_glasses_head.jpg"


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    v26 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v26.jpg"))
    H, W = v26.shape[:2]
    sx, sy = W / 1365, H / 768
    src = cv2.imread(os.path.join(ROOT, SRC_PATH))
    spts = sf.landmarks(src)
    box = cfg["seats"][str(SEAT)]["box"]
    tpts_o = sf.landmarks(orig, box)
    tpts_cur = [(x * sx, y * sy) for x, y in tpts_o]
    tgp = sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy])
    M = pp_M(spts, tpts_cur)
    warped = cv2.warpAffine(src.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)

    ov = tgp.astype(float)
    top_y = int(ov[:, 1].min())
    brow_top = int(min(tpts_cur[i][1] for i in (70, 105, 300, 336))) - 3
    x0 = int(ov[:, 0].min() + np.ptp(ov[:, 0]) * 0.05)
    x1 = int(ov[:, 0].max() - np.ptp(ov[:, 0]) * 0.05)
    y0 = top_y - 4
    lum_v = v26.astype(float).mean(axis=2)
    lum_w = warped.astype(float).mean(axis=2)
    skin_v = float(np.median(lum_v[brow_top + 1:brow_top + 4, x0:x1]))
    skin_w = float(np.median(lum_w[brow_top - 1:brow_top + 1, x0:x1]))
    thr_v, thr_w = skin_v * 0.80, skin_w * 0.72
    print(f"zone y[{y0}..{brow_top}] x[{x0}..{x1}] skin_v={skin_v:.0f} skin_w={skin_w:.0f}")

    def bottoms(lum, thr):
        out = {}
        for x in range(x0, x1 + 1):
            tip = None; gap = 0
            for y in range(y0, brow_top + 1):
                if lum[y, x] < thr:
                    tip = y; gap = 0
                else:
                    gap += 1
                    if tip is not None and gap > 1:
                        break
            out[x] = tip
        return out

    bot_v = bottoms(lum_v, thr_v)
    tip_w = bottoms(lum_w, thr_w)
    tips_list = [t for t in tip_w.values() if t is not None]
    tip_hi = float(np.percentile(tips_list, 75)) if tips_list else brow_top
    tip_lo = float(np.percentile(tips_list, 25)) if tips_list else y0

    patch = v26.copy()
    strip_rows = []
    for x in range(x0, x1 + 1):
        bv = bot_v.get(x); tw = tip_w.get(x)
        if bv is None:
            continue
        strip_rows.append(bv)
        # gap column: warped strand short/absent -> raise bottom with own skin
        if tw is None or tw <= tip_lo:
            raise_by = 3 if tw is None else 2
            new_bot = max(y0 + 2, bv - raise_by)
            skin_col = v26[min(bv + 3, H - 1), x].astype(float)
            for y in range(new_bot + 1, bv + 1):
                patch[y, x] = skin_col.astype(np.uint8)
        # strand centre: warped tip long -> extend/darken to warped tip
        elif tw >= tip_hi:
            ext = max(bv, min(tw, brow_top))
            hair_col = v26[max(y0, bv - 4), x].astype(float)
            for y in range(max(y0, bv - 3), ext + 1):
                patch[y, x] = (v26[y, x].astype(float) * 0.25 + hair_col * 0.75).astype(np.uint8)
    r_lo = int(min(strip_rows) - 4); r_hi = int(max(strip_rows) + 3)
    strip = np.zeros((H, W), np.uint8)
    strip[r_lo:r_hi, x0:x1 + 1] = 255
    a_e = (cv2.GaussianBlur(strip, (0, 0), sigmaX=1.2).astype(np.float32) / 255.0 * 0.95)[..., None]
    out_e = np.clip(patch.astype(np.float32) * a_e + v26.astype(np.float32) * (1 - a_e), 0, 255).astype(np.uint8)
    zone = cv2.dilate(strip, np.ones((7, 7), np.uint8)) > 0

    blurred = cv2.GaussianBlur(v26, (0, 0), sigmaX=1.2)
    out_f = np.clip(blurred.astype(np.float32) * a_e + v26.astype(np.float32) * (1 - a_e), 0, 255).astype(np.uint8)

    for out, name in [(out_e, "cand_v28_s5e"), (out_f, "cand_v28_s5f")]:
        diff = np.abs(out.astype(int) - v26.astype(int)).max(axis=2)
        print(f"{name}: outside max={int(diff[~zone].max())} changed px>15={int((diff > 15).sum())}")
        p = os.path.join(ROOT, f"faces_output/tests/{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")

    sb = [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]
    bx, by, bw, bh = sb
    def crop(im):
        pad = 8
        return cv2.resize(im[max(0, by - pad):by + bh + pad, max(0, bx - pad):bx + bw + pad],
                          (600, 600), interpolation=cv2.INTER_CUBIC)
    cells = []
    for im, lab in [(v26, "v26 S5"), (out_e, "E scalloped edge"), (out_f, "F softened edge")]:
        c = crop(im)
        cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cells.append(c)
    sp = os.path.join(ROOT, "faces_output/tests/v28_s5_zoom3.jpg")
    cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp)


if __name__ == "__main__":
    main()
