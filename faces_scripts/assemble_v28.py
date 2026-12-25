"""Assemble castle v28 candidate: S5 fringe-band fix (fifth from left, P1),
skill v3 stages 4/8. Diagnosis (tests/s5_diag.jpg): source 06 has SPARSE thin
strands hanging to just above the brows with skin gaps; at the 44px seat the
AREA warp + graft blur + fine soften melt them into a solid straight band.
Candidates on v26 base:
  A  fresh graft with CUBIC warp (strand separation), blur5, w1.15/t1.12 (v21
     geometry for the +16deg tilt), gentle luminance, transplant, NO tone melt.
  A2 A + fine_tone, then forehead zone restored from pre-tone A.
  B  forehead-zone composite only: warped-CUBIC source (gentle-lumed) over the
     v26 band zone (oval top..brows), alpha 0.9 feather 2. Face pixels below kept.
Control vs v26 outside zones; zoom sheet tests/v28_s5_zoom.jpg + seat sheets.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v28.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf                        # noqa: E402
from assemble_v19 import pp_M, scale_mask, gentle_lum  # noqa: E402
from assemble_v17 import fine_tone             # noqa: E402

SEAT = 5
SRC_PATH = "faces_input/06_man_glasses_head.jpg"


def build_face_cubic(base, src, M, spts, tgp, wscale=1.15, tscale=1.12, blur=5):
    h, w = base.shape[:2]
    sp = sf.oval_points(spts)
    wp = (M[:, :2] @ sp.reshape(-1, 2).astype(float).T).T + M[:, 2]
    warped = cv2.warpAffine(src.astype(np.float32), M, (w, h),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    mw = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mw, [wp.reshape(-1, 1, 2).astype(np.int32)], 255)
    mw = scale_mask(mw, wp, wscale, w, h)
    mtg = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mtg, [tgp.reshape(-1, 1, 2).astype(np.int32)], 255)
    mtg = scale_mask(mtg, tgp, tscale, w, h)
    mask = np.minimum(mw, mtg)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur, sigmaY=blur)
    w2 = gentle_lum(warped, base, mask)
    cx, cy = wp.mean(axis=0).astype(int)
    return cv2.seamlessClone(w2, base, mask, (cx, cy), cv2.NORMAL_CLONE), mask, warped


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    v26 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v26.jpg"))
    H, W = v26.shape[:2]
    sx, sy = W / 1345 if False else W / 1365, H / 768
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

    # orig-restored base zone
    base2 = v26.copy()
    ell = np.zeros((H, W), np.uint8)
    cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
    ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
    a = (ell.astype(float) / 255)[..., None]
    base2 = (orig_s * a + base2 * (1 - a)).astype(np.uint8)

    # forehead zone mask (oval top .. just above brows), from target points
    ov = tgp.astype(float)
    top_y = float(ov[:, 1].min())
    brow_top = float(min(tpts_cur[i][1] for i in (70, 105, 300, 336))) - 3
    x_lo = float(ov[:, 0].min() + np.ptp(ov[:, 0]) * 0.05)
    x_hi = float(ov[:, 0].max() - np.ptp(ov[:, 0]) * 0.05)
    zone_mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(zone_mask, (int(x_lo), int(top_y - 4)), (int(x_hi), int(brow_top)), 255, -1)
    zone_a = (cv2.GaussianBlur(zone_mask, (0, 0), sigmaX=2).astype(np.float32) / 255.0 * 0.9)[..., None]
    print(f"forehead zone y[{top_y-4:.0f}..{brow_top:.0f}] x[{x_lo:.0f}..{x_hi:.0f}]")

    def control(out, allowed, label):
        diff = np.abs(out.astype(int) - v26.astype(int)).max(axis=2)
        print(f"{label}: control vs v26 outside max={int(diff[~allowed].max())} "
              f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")

    def save(out, name):
        p = os.path.join(ROOT, f"faces_output/tests/{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")
        return out

    # ---- A: cubic graft, no tone melt ----
    cand_a, gmask, warped_c = build_face_cubic(base2, src, M, spts, tgp)
    alpha = (gmask.astype(np.float32) / 255.0)[..., None]
    out_a = np.clip(cand_a.astype(np.float32) * alpha + v26.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
    allowed_a = cv2.dilate((gmask > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0
    control(out_a, allowed_a, "A")
    save(out_a, "cand_v28_s5a")

    # ---- A2: A + fine_tone, forehead restored from A ----
    out_a2, zone_t = fine_tone(out_a.copy(), orig, cfg, SEAT, tpts_o, tpts_cur, sb, sx, sy)
    out_a2 = np.clip(out_a.astype(np.float32) * zone_a + out_a2.astype(np.float32) * (1 - zone_a), 0, 255).astype(np.uint8)
    control(out_a2, allowed_a | zone_t, "A2")
    save(out_a2, "cand_v28_s5a2")

    # ---- B: forehead-zone composite of warped-CUBIC source over v26 ----
    m = zone_mask > 128
    sl = warped_c.astype(float).mean(axis=2); bl = v26.astype(float).mean(axis=2)
    f = (bl[m].mean() / max(1e-6, sl[m].mean())) ** 0.3
    warped_g = np.clip(warped_c.astype(float) * f, 0, 255).astype(np.uint8)
    out_b = np.clip(warped_g.astype(np.float32) * zone_a + v26.astype(np.float32) * (1 - zone_a), 0, 255).astype(np.uint8)
    zone_b = cv2.dilate((zone_mask > 0).astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 0
    control(out_b, zone_b, f"B (gentle f={f:.3f})")
    save(out_b, "cand_v28_s5b")

    # ---- zoom sheet: v26 | A | A2 | B at seat x~10 ----
    def crop(big):
        pad = 8
        c = big[max(0, by - pad):by + bh + pad, max(0, bx - pad):bx + bw + pad]
        return cv2.resize(c, (600, 600), interpolation=cv2.INTER_CUBIC)
    cells = []
    for im, lab in [(v26, "v26 S5"), (out_a, "A cubic graft"), (out_a2, "A2 +tone+forehead"), (out_b, "B forehead zone")]:
        c = crop(im)
        cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cells.append(c)
    sp = os.path.join(ROOT, "faces_output/tests/v28_s5_zoom.jpg")
    cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp)


if __name__ == "__main__":
    main()
