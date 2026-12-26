"""Assemble castle v19: quality rebuild of the weakest seats in v18
(user: "faces don't look alike, poorly assembled", 2026-12-25).
- S2, S3, S5, S7: fresh PP0 grafts on orig-restored zones with GENTLE
  luminance matching (no per-channel std stretch -> no blown teeth /
  mottled skin), transplanted through the graft masks, then fine
  masked_tone (from assemble_v17) to the x1.15 target. S3's mask also
  covers the hair-top ellipse so the spring source hair replaces the
  pale part line of the original woman above the oval. S5 gets a wider
  warped oval and stronger feather (straight fringe cut in v18).
- S9/S10: overlap redone from v17 pixels with silhouette-polygon layer
  masks (oval scaled, bottom extended) and a shorter taper (12px), to
  remove the light warp patch at the top of S9's hair seen in v18.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v19.py
"""
import hashlib, json, os, sys, glob
import cv2, numpy as np, mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf          # noqa: E402
import masked_tone as mt         # noqa: E402
from assemble_v17 import fine_tone  # noqa: E402

GRAFT_SEATS = {2: "faces_input/03_woman_dark_skin_pattern.jpg",
               3: "faces_input/sources/28_woman_seat3_closeup.png",
               5: "faces_input/06_man_glasses_head.jpg",
               7: "faces_input/15_man_black_sweater.jpg"}
GRAFT_PARAMS = {2: dict(blur=5, wscale=1.02), 3: dict(blur=5, wscale=1.02),
                5: dict(blur=8, wscale=1.08), 7: dict(blur=6, wscale=1.02)}
REG = [855, 235, 235, 200]
TARGET_DX = 32.0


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


def build_face2(base, src, M, spts, tgp, wscale=1.02, tscale=1.04, blur=5, extra_top=False):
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
    if extra_top:
        for pts_arr, mfac in [(wp, mw), (tgp, mtg)]:
            c = pts_arr.mean(axis=0); fw = np.ptp(pts_arr[:, 0]); fh = np.ptp(pts_arr[:, 1])
            ell = np.zeros((h, w), np.uint8)
            cv2.ellipse(ell, (int(c[0]), int(pts_arr[:, 1].min() - fh * 0.26)),
                        (int(fw * 0.52), int(fh * 0.30)), 0, 0, 360, 255, -1)
            mfac[:] = np.maximum(mfac, ell)
    mask = np.minimum(mw, mtg)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur, sigmaY=blur)
    w2 = gentle_lum(warped, base, mask)
    cx, cy = wp.mean(axis=0).astype(int)
    return cv2.seamlessClone(w2, base, mask, (cx, cy), cv2.NORMAL_CLONE), mask


def region_faces(img, scx, scy):
    x, y, w, h = int(REG[0] * scx), int(REG[1] * scy), int(REG[2] * scx), int(REG[3] * scy)
    crop = cv2.resize(img[y:y + h, x:x + w], (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5,
                                         refine_landmarks=True, min_detection_confidence=0.3)
    res = fm.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    out = []
    if res.multi_face_landmarks:
        H3, W3 = crop.shape[:2]
        for lm in res.multi_face_landmarks:
            pts = [((p.x * W3 / 3 + x) / scx, (p.y * H3 / 3 + y) / scy) for p in lm.landmark]
            a = np.array(pts[468]); b = np.array(pts[473])
            out.append((((a + b) / 2), float(np.linalg.norm(b - a)), pts))
    out.sort(key=lambda t: t[0][0])
    return out


def head_poly_mask(pts_px, shape, sx_s, sy_s, bottom_ext):
    ov = sf.oval_points(pts_px).reshape(-1, 2).astype(float)
    c = ov.mean(axis=0); fh = np.ptp(ov[:, 1])
    p = c + (ov - c) * np.array([sx_s, sy_s])
    m = p[:, 1] > c[1] + 0.60 * fh * sy_s
    p[m, 1] += bottom_ext
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [p.reshape(-1, 1, 2).astype(np.int32)], 255)
    return mask


def shift_layer(img, mask_bin, dx, dy, taper=12):
    H, W = img.shape[:2]
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(mask_bin, M, (W, H), flags=cv2.INTER_NEAREST)
    dist = cv2.distanceTransform((shifted == 0).astype(np.uint8), cv2.DIST_L2, 5)
    wgt = np.clip(1.0 - dist / taper, 0.0, 1.0).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    warped_bg = cv2.remap(img, (xx - dx * wgt).astype(np.float32), (yy - dy * wgt).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    vacated = (mask_bin > 0) & (shifted == 0)
    filled = img.copy(); filled[vacated] = warped_bg[vacated]
    layer = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = (cv2.GaussianBlur(shifted, (0, 0), sigmaX=2.5).astype(np.float32) / 255.0)[..., None]
    out = np.clip(layer.astype(np.float32) * alpha + filled.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
    zone = (mask_bin > 0) | (shifted > 0) | (wgt > 0)
    return out, zone, shifted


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
    v18 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v18.jpg"))
    v17 = cv2.imread(os.path.join(ROOT, "faces_output/versions/castle_table_complete_v17.jpg"))
    H, W = v18.shape[:2]
    sx, sy = W / 1365, H / 768
    orig_s = cv2.resize(orig, (W, H), interpolation=cv2.INTER_AREA)
    out = v18.copy()
    zones = []

    # ---- S9/S10 overlap redone from v17 pixels (polygon masks, taper 12) ----
    faces = region_faces(v17, sx, sy)
    cand = [f for f in faces if 900 < f[0][0] < 1030]
    (mid9, _, pts9_ref), (mid10, _, pts10_ref) = cand[0], cand[1]
    reduce_ref = (mid10[0] - mid9[0]) - TARGET_DX
    dx9, dy9 = int(round(reduce_ref / 2 * sx)), int(round((321.5 - mid9[1]) * sy))
    dx10 = int(round(-reduce_ref / 2 * sx))
    # note: reduce_ref/2 in ref px; convert each half with sx
    dx9 = int(round((reduce_ref / 2) * sx)); dx10 = int(round((-reduce_ref / 2) * sx))
    print(f"S9/S10 redo: dx9={dx9} dy9={dy9} dx10={dx10}")
    pts9 = [(x * sx, y * sy) for x, y in pts9_ref]
    pts10 = [(x * sx, y * sy) for x, y in pts10_ref]
    mask9p = head_poly_mask(pts9, (H, W), 1.32, 1.22, 14)
    mask10p = head_poly_mask(pts10, (H, W), 1.45, 1.32, 34)
    tmp, zone9, m9s = shift_layer(v17, mask9p, dx9, dy9, taper=12)
    tmp, zone10, m10s = shift_layer(tmp, mask10p, dx10, 0, taper=12)
    zone910 = zone9 | zone10
    a_zone = (cv2.GaussianBlur((zone910.astype(np.uint8) * 255), (0, 0), sigmaX=3).astype(np.float32) / 255.0)[..., None]
    out = np.clip(tmp.astype(np.float32) * a_zone + out.astype(np.float32) * (1 - a_zone), 0, 255).astype(np.uint8)
    zones.append(cv2.dilate((zone910.astype(np.uint8) * 255), np.ones((15, 15), np.uint8)) > 0)
    e9s, e10s = m9s > 0, m10s > 0
    print(f"S9 visible fraction (poly): {1 - (e9s & e10s).sum() / e9s.sum():.2f}")

    # ---- fresh grafts S2, S3, S5, S7 ----
    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    base2 = out.copy()
    infos = {}
    for no, src_path in GRAFT_SEATS.items():
        box = cfg["seats"][str(no)]["box"]
        sb = sbox(box)
        bx, by, bw, bh = sb
        ell = np.zeros((H, W), np.uint8)
        cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
        ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
        a = (ell.astype(float) / 255)[..., None]
        base2 = (orig_s * a + base2 * (1 - a)).astype(np.uint8)
        tpts_o = sf.landmarks(orig, box)
        infos[no] = dict(box=box, sb=sb, tpts_o=tpts_o,
                         tpts_cur=[(x * sx, y * sy) for x, y in tpts_o],
                         tgp=sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy]),
                         src=cv2.imread(os.path.join(ROOT, src_path)))

    for no in GRAFT_SEATS:
        d = infos[no]
        spts = sf.landmarks(d["src"])
        prm = GRAFT_PARAMS[no]
        cand_img, gmask = build_face2(base2, d["src"], pp_M(spts, d["tpts_cur"]), spts, d["tgp"],
                                      wscale=prm["wscale"], blur=prm["blur"], extra_top=(no == 3))
        alpha = (gmask.astype(np.float32) / 255.0)[..., None]
        out = np.clip(cand_img.astype(np.float32) * alpha + out.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
        zones.append(cv2.dilate((gmask > 0).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0)
        out, zone_t = fine_tone(out, orig, cfg, no, d["tpts_o"], d["tpts_cur"], d["sb"], sx, sy)
        zones.append(zone_t)

    allowed = np.zeros((H, W), bool)
    for z in zones:
        allowed |= z
    diff = np.abs(out.astype(int) - v18.astype(int)).max(axis=2)
    print(f"control vs v18: outside zones max={int(diff[~allowed].max())} "
          f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")

    for no in [2, 3, 5, 7]:
        d = infos[no]
        props(sf.landmarks(v18, d["sb"]), f"v18 S{no}", (sx, sy))
        props(sf.landmarks(out, d["sb"]), f"v19 S{no}", (sx, sy))
        props(sf.landmarks(d["src"]), f"src S{no}")
    faces2 = region_faces(out, sx, sy)
    print("v19 region faces (ref):", [(round(m[0], 1), round(m[1], 1), round(e, 1)) for m, e, _ in faces2])

    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v19.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print("saved", out_path, "md5", hashlib.md5(open(out_path, "rb").read()).hexdigest())

    # sheet: rows S2,S3,S5,S7,S9,S10: src | v18 | v19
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

    src_map = {2: GRAFT_SEATS[2], 3: GRAFT_SEATS[3], 5: GRAFT_SEATS[5], 7: GRAFT_SEATS[7],
               9: "faces_input/07_woman_redblonde_black.jpg", 10: "faces_input/08_blonde_long_blackcardigan.jpg"}
    rows = []
    for no in [2, 3, 5, 7, 9, 10]:
        box = cfg["seats"][str(no)]["box"]
        src = cv2.imread(os.path.join(ROOT, src_map[no]))
        spts = sf.landmarks(src)
        row = np.hstack([face_crop(src, spts), seat_crop(v18, box), seat_crop(out, box)])
        for i, l in enumerate([f"S{no} SOURCE", f"S{no} v18", f"S{no} v19"]):
            cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        rows.append(row)
    sp = os.path.join(ROOT, "faces_output/tests/v19_faces_fix.jpg")
    cv2.imwrite(sp, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", sp)


if __name__ == "__main__":
    main()
