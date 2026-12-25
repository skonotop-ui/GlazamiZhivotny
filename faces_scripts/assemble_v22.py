"""Assemble castle v22: point-by-point rebuild of ALL 12 faces on the v21
base (user request 2026-12-25: redo every face targeted, up to manual
hair work, from the highest-quality crops). Per seat: fresh PP0 graft on
the orig-restored zone with gentle luminance matching, seat-specific
hand work (tangent hair-top extensions S1/S3, side hair extensions
S4/S10, strand-cut mask S5, historical hair masks S8/S9, beard mask +
soften S12), transplant through the graft mask, then fine masked_tone
to x1.15 with the identity gate. S9/S10 grafted at their cfg slots
(+20/-13) in order, so the overlap is rebuilt, not layer-shifted.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v22.py
"""
import hashlib, json, os, sys, glob
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf          # noqa: E402
from assemble_v17 import fine_tone  # noqa: E402

SRC = {1: "faces_input/02_woman_blue_scarf.jpg",
       2: "faces_input/03_woman_dark_skin_pattern.jpg",
       3: "faces_input/sources/28_woman_seat3_closeup.png",
       4: "faces_input/05_blonde_curly_nike.jpg",
       5: "faces_input/06_man_glasses_head.jpg",
       6: "faces_input/12_man_bald_grey_hoodie.jpg",
       7: "faces_input/15_man_black_sweater.jpg",
       8: "faces_input/11_woman_curly_grey.jpg",
       9: "faces_input/07_woman_redblonde_black.jpg",
       10: "faces_input/08_blonde_long_blackcardigan.jpg",
       11: "faces_input/09_man_grey_blue_adidas.jpg",
       12: "faces_input/10_man_beard_green.jpg"}
PARAMS = {1: dict(top_tangent=True),
          3: dict(top_tangent=True),
          4: dict(side_ext=True),
          5: dict(top_cut=True, blur=8, wscale=1.06),
          8: dict(hairmask="faces_output/masks/hairmask_crop8.png"),
          9: dict(hairmask="faces_output/masks/hairmask_crop9.png"),
          10: dict(side_ext=True),
          12: dict(beardmask="faces_output/masks/beardmask_crop10.png", beard_soften=0.65)}


def pp_M(spts, tpts):
    si1, si2 = np.array(spts[468], float), np.array(spts[473], float)
    ti1, ti2 = np.array(tpts[468], float), np.array(tpts[473], float)
    smid = (si1 + si2) / 2; tmid = (ti1 + ti2) / 2
    scale = np.hypot(*(ti2 - ti1)) / np.hypot(*(si2 - si1))
    R = scale * np.eye(2)
    return np.hstack([R, (tmid - R @ smid).reshape(2, 1)])


def scale_mask(mask, pts, scale, w, h):
    if scale == 1.0:
        return mask
    cx, cy = pts.mean(axis=0)
    return cv2.warpAffine(mask, cv2.getRotationMatrix2D((int(cx), int(cy)), 0, scale), (w, h))


def gentle_lum(warped, base, mask):
    m = mask > 128
    if m.sum() < 100:
        return warped
    sl = warped.astype(float).mean(axis=2); bl = base.astype(float).mean(axis=2)
    f = (bl[m].mean() / max(1e-6, sl[m].mean())) ** 0.3
    return np.clip(warped.astype(float) * f, 0, 255).astype(np.uint8)


def _ellipse(mask, cx, cy, rx, ry):
    cv2.ellipse(mask, (int(cx), int(cy)), (max(1, int(rx)), max(1, int(ry))), 0, 0, 360, 255, -1)
    return mask


def build_face3(base, src, M, spts, tgp, wscale=1.04, tscale=1.06, blur=6,
                top_tangent=False, side_ext=False, top_cut=False):
    h, w = base.shape[:2]
    sp = sf.oval_points(spts)
    wp = (M[:, :2] @ sp.reshape(-1, 2).astype(float).T).T + M[:, 2]
    warped = cv2.warpAffine(src.astype(np.float32), M, (w, h),
                            flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    mw = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mw, [wp.reshape(-1, 1, 2).astype(np.int32)], 255)
    mw = scale_mask(mw, wp, wscale, w, h)
    mtg = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mtg, [tgp.reshape(-1, 1, 2).astype(np.int32)], 255)
    mtg = scale_mask(mtg, tgp, tscale, w, h)
    if top_tangent or side_ext:
        for pts_arr, mfac in [(wp, mw), (tgp, mtg)]:
            c = pts_arr.mean(axis=0)
            fw = np.ptp(pts_arr[:, 0]); fh = np.ptp(pts_arr[:, 1])
            if top_tangent:  # tangent ellipse above the hairline (no forehead overlap)
                _ellipse(mfac, c[0], pts_arr[:, 1].min() - fh * 0.20, fw * 0.55, fh * 0.18)
            if side_ext:     # side hair masses beside the face
                _ellipse(mfac, pts_arr[:, 0].min() - fw * 0.06, c[1] + fh * 0.10, fw * 0.30, fh * 0.48)
                _ellipse(mfac, pts_arr[:, 0].max() + fw * 0.06, c[1] + fh * 0.10, fw * 0.30, fh * 0.48)
    mask = np.minimum(mw, mtg)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur, sigmaY=blur)
    if top_cut:  # alpha -> 0 above a forehead cut line (excludes hanging strands)
        cy_w = wp.mean(axis=0)[1]; fh_w = np.ptp(wp[:, 1])
        cut_y = cy_w - fh_w * 0.30
        yy = np.arange(h, dtype=np.float32)[:, None]
        factor = np.clip((yy - cut_y) / 8.0 + 0.5, 0.0, 1.0)
        mask = (mask.astype(np.float32) * factor).astype(np.uint8)
    w2 = gentle_lum(warped, base, mask)
    cx, cy = wp.mean(axis=0).astype(int)
    return cv2.seamlessClone(w2, base, mask, (cx, cy), cv2.NORMAL_CLONE), mask


def apply_mask_region(out, src, M, mask_path, feather=3, alpha_scale=0.92, soften=0.0):
    H, W = out.shape[:2]
    m = cv2.imread(os.path.join(ROOT, mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        print("mask missing:", mask_path); return out, np.zeros((H, W), bool)
    if m.shape[:2] != src.shape[:2]:
        m = cv2.resize(m, (src.shape[1], src.shape[0]))
    wsrc = cv2.warpAffine(src.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    if soften > 0:
        bl = cv2.GaussianBlur(wsrc, (0, 0), sigmaX=soften)
        wsrc = np.clip(wsrc.astype(float) * 0.35 + bl.astype(float) * 0.65, 0, 255).astype(np.uint8)
    wm = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = (cv2.GaussianBlur(wm, (0, 0), sigmaX=feather).astype(np.float32) / 255.0 * alpha_scale)[..., None]
    out2 = np.clip(wsrc.astype(np.float32) * a + out.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
    return out2, wm > 0


def props(pts, label, sc=(1, 1)):
    if pts is None:
        print(label, "DETECT FAIL"); return
    P = [(p[0] / sc[0], p[1] / sc[1]) for p in pts]
    A = np.array(P[468], float); B = np.array(P[473], float)
    mid = (A + B) / 2; ed = np.linalg.norm(B - A)
    print(f"{label:14s} ed={ed:5.1f} irisMid=({mid[0]:6.1f},{mid[1]:6.1f}) "
          f"tilt={np.degrees(np.arctan2(B[1]-A[1], B[0]-A[0])):+5.1f}")


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    v21 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v21.jpg"))
    H, W = v21.shape[:2]
    sx, sy = W / 1365, H / 768
    orig_s = cv2.resize(orig, (W, H), interpolation=cv2.INTER_AREA)
    out = v21.copy()
    zones = []

    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    # restored base: orig scaled back into every seat zone (pair ellipse for S9/S10)
    base2 = out.copy()
    infos = {}
    for no in range(1, 13):
        cinfo = cfg["seats"][str(no)]
        box = cinfo["box"]; shift = cinfo.get("shift") or [0, 0]
        sb = sbox(box)
        infos[no] = dict(box=box, sb=sb, shift=shift, src=cv2.imread(os.path.join(ROOT, SRC[no])))
    pair_done = False
    for no in range(1, 13):
        box = infos[no]["box"]
        bx, by, bw, bh = infos[no]["sb"]
        tpts_o = sf.landmarks(orig, box)
        shx, shy = infos[no]["shift"]
        infos[no].update(tpts_o=tpts_o,
                         tpts_cur=[(x * sx + shx * sx, y * sy + shy * sy) for x, y in tpts_o],
                         tgp=sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy]) + np.array([shx * sx, shy * sy]))
        if no == 10:
            continue  # pair ellipse already restored at seat 9
        ell = np.zeros((H, W), np.uint8)
        if no == 9 and not pair_done:
            cxr, cyr = int(974 * sx), int(335 * sy)
            cv2.ellipse(ell, (cxr, cyr), (int(105 * sx), int(72 * sy)), 0, 0, 360, 255, -1)
            pair_done = True
        else:
            cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
        ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
        a = (ell.astype(float) / 255)[..., None]
        base2 = (orig_s * a + base2 * (1 - a)).astype(np.uint8)

    for no in range(1, 13):
        d = infos[no]; prm = PARAMS.get(no, {})
        spts = sf.landmarks(d["src"])
        M = pp_M(spts, d["tpts_cur"])
        cand_img, gmask = build_face3(base2, d["src"], M, spts, d["tgp"],
                                      wscale=prm.get("wscale", 1.04), tscale=prm.get("tscale", 1.06),
                                      blur=prm.get("blur", 6), top_tangent=prm.get("top_tangent", False),
                                      side_ext=prm.get("side_ext", False), top_cut=prm.get("top_cut", False))
        alpha = (gmask.astype(np.float32) / 255.0)[..., None]
        out = np.clip(cand_img.astype(np.float32) * alpha + out.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
        zones.append(cv2.dilate((gmask > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0)
        if "hairmask" in prm:
            out, zm = apply_mask_region(out, d["src"], M, prm["hairmask"], feather=3)
            zones.append(cv2.dilate(zm.astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0)
        if "beardmask" in prm:
            out, zm = apply_mask_region(out, d["src"], M, prm["beardmask"], feather=4, soften=prm.get("beard_soften", 0.0))
            zones.append(cv2.dilate(zm.astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0)
        out, zone_t = fine_tone(out, orig, cfg, no, d["tpts_o"], d["tpts_cur"], d["sb"], sx, sy)
        zones.append(zone_t)
        props(sf.landmarks(out, d["sb"]), f"v22 S{no}", (sx, sy))

    allowed = np.zeros((H, W), bool)
    for z in zones:
        allowed |= z
    diff = np.abs(out.astype(int) - v21.astype(int)).max(axis=2)
    print(f"control vs v21: outside zones max={int(diff[~allowed].max())} "
          f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")

    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v22.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print("saved", out_path, "md5", hashlib.md5(open(out_path, "rb").read()).hexdigest())

    # per-seat check sheets: src | v21 | v22
    def face_crop(img, pts, pad=0.18, sz=340):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
        x1 = min(img.shape[1], int(x1 + w * pad)); y1 = min(img.shape[0], int(y1 + h * pad))
        return cv2.resize(img[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)

    def seat_crop(img, box, sz=340):
        x, y, w, h = sbox(box)
        pad = int(max(w, h) * 0.45)
        c = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        return cv2.resize(c, (sz, sz), interpolation=cv2.INTER_CUBIC)

    for part, seats in [("s1s6", range(1, 7)), ("s7s12", range(7, 13))]:
        rows = []
        for no in seats:
            src = infos[no]["src"]
            row = np.hstack([face_crop(src, sf.landmarks(src)), seat_crop(v21, infos[no]["box"]), seat_crop(out, infos[no]["box"])])
            for i, l in enumerate([f"S{no} SOURCE", f"S{no} v21", f"S{no} v22"]):
                cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            rows.append(row)
        sp = os.path.join(ROOT, f"faces_output/tests/v22_check_{part}.jpg")
        cv2.imwrite(sp, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("saved", sp)


if __name__ == "__main__":
    main()
