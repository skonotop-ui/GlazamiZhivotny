"""Assemble castle v18: restore the overlap of seats S9/S10 — the redhead
(S9) ends up half covered by the blonde (S10) as in the original event
photo, with her visible half recognizable. User request 2026-12-25.

Measured on v17 (region multi-face detection): S9 irisMid ref
(931.7,329.9), S10 (990.4,333.7), dx=58.7 — almost no overlap. Target
dx=32 (the v11-approved geometry; ~58% of the S9 head ellipse visible).
The reduction is split between the two heads (smaller crescents):
S9 layer +(13,-8)px, S10 layer -13px, each filled by a distance-tapered
warp of the current image (displacement decays to 0 over 18px outside
the shifted ellipse, so neighbours are barely touched), S9 first, then
the S10 layer composited over her. (Test builds: Telea fill smeared
skin into the crescent; inverse-shift copy sampled the neighbour head —
both rejected, see sheets in git history of this file's outputs.)
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v18.py
"""
import hashlib, os, sys
import cv2, numpy as np, mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import swap_faces as sf  # noqa: E402

REG = [855, 235, 235, 200]          # ref region seats 8..11
TARGET_DX = 32.0                    # ref px between S9/S10 irisMids (v11 geometry)
TAPER = 18                          # px over which the fill warp decays


def region_faces(img, scx, scy):
    """Multi-face detection on the S8..S11 region; returns [(irisMid_ref, ed_ref, pts_ref)]."""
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


def ellipse_mask(pts_px, shape, rx_scale, ry_scale, cy_off):
    ov = sf.oval_points(pts_px).reshape(-1, 2).astype(float)
    cx, cy = ov.mean(axis=0)
    fw = np.ptp(ov[:, 0]); fh = np.ptp(ov[:, 1])
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(cx), int(cy + fh * cy_off)),
                (int(fw * rx_scale), int(fh * ry_scale)), 0, 0, 360, 255, -1)
    return m


def shift_layer(img, mask_bin, dx, dy):
    """Translate the masked layer by (dx,dy); vacated strip filled by a
    distance-tapered warp of img. Returns (out, zone_bool)."""
    H, W = img.shape[:2]
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(mask_bin, M, (W, H), flags=cv2.INTER_NEAREST)
    dist = cv2.distanceTransform((shifted == 0).astype(np.uint8), cv2.DIST_L2, 5)
    wgt = np.clip(1.0 - dist / TAPER, 0.0, 1.0).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    map_x = (xx - dx * wgt).astype(np.float32)
    map_y = (yy - dy * wgt).astype(np.float32)
    warped_bg = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    vacated = (mask_bin > 0) & (shifted == 0)
    filled = img.copy()
    filled[vacated] = warped_bg[vacated]
    layer = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = (cv2.GaussianBlur(shifted, (0, 0), sigmaX=2.5).astype(np.float32) / 255.0)[..., None]
    out = np.clip(layer.astype(np.float32) * alpha + filled.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
    zone = (mask_bin > 0) | (shifted > 0) | (wgt > 0)
    return out, zone, shifted


def main():
    v17 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v17.jpg"))
    H, W = v17.shape[:2]
    sx, sy = W / 1365, H / 768

    faces = region_faces(v17, sx, sy)
    print("v17 region faces (ref):", [(round(m[0], 1), round(m[1], 1), round(e, 1)) for m, e, _ in faces])
    cand = [f for f in faces if 900 < f[0][0] < 1030]
    assert len(cand) >= 2, "S9/S10 not detected in v17"
    (mid9, ed9, pts9_ref), (mid10, ed10, pts10_ref) = cand[0], cand[1]
    cur_dx = mid10[0] - mid9[0]
    reduce_ref = cur_dx - TARGET_DX
    d9_ref = (reduce_ref / 2, 321.5 - mid9[1])     # S9 also rises to the v11 slot height
    d10_ref = (-reduce_ref / 2, 0.0)
    dx9, dy9 = int(round(d9_ref[0] * sx)), int(round(d9_ref[1] * sy))
    dx10 = int(round(d10_ref[0] * sx))
    print(f"current dx={cur_dx:.1f} -> target {TARGET_DX}: S9 shift px=({dx9},{dy9}), S10 shift px=({dx10},0)")

    pts9 = [(x * sx, y * sy) for x, y in pts9_ref]
    pts10 = [(x * sx, y * sy) for x, y in pts10_ref]
    mask9 = ellipse_mask(pts9, (H, W), 0.72, 0.80, 0.06)
    mask10 = ellipse_mask(pts10, (H, W), 0.80, 0.88, 0.10)

    out, zone9, mask9s = shift_layer(v17, mask9, dx9, dy9)
    out, zone10, mask10s = shift_layer(out, mask10, dx10, 0)

    allowed = cv2.dilate((zone9 | zone10).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
    diff = np.abs(out.astype(int) - v17.astype(int)).max(axis=2)
    print(f"control vs v17: outside zones max={int(diff[~allowed].max())} "
          f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")
    e9s, e10s = mask9s > 0, mask10s > 0
    print(f"S9 head-ellipse visible fraction: {1 - (e9s & e10s).sum() / e9s.sum():.2f}")

    faces2 = region_faces(out, sx, sy)
    print("v18 region faces (ref):", [(round(m[0], 1), round(m[1], 1), round(e, 1)) for m, e, _ in faces2])
    cand2 = [f for f in faces2 if 900 < f[0][0] < 1030]
    if len(cand2) >= 2:
        print(f"v18 dx={cand2[1][0][0] - cand2[0][0][0]:.1f} dy={cand2[1][0][1] - cand2[0][0][1]:.1f}")

    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v18.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print("saved", out_path, "md5", hashlib.md5(open(out_path, "rb").read()).hexdigest())

    orig = cv2.imread(os.path.join(ROOT, "faces_input/18_castle_banquet.jpg"))

    def ctx(img, scx, scy):
        x, y, w, h = int(865 * scx), int(248 * scy), int(205 * scx), int(162 * scy)
        return cv2.resize(img[y:y + h, x:x + w], (1000, 790), interpolation=cv2.INTER_CUBIC)

    sheet = np.hstack([ctx(orig, 1, 1), ctx(v17, sx, sy), ctx(out, sx, sy)])
    for i, l in enumerate(["castle ORIGINAL", "v17 before", "v18 overlap restored"]):
        cv2.putText(sheet, l, (i * 1000 + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(sheet, l, (i * 1000 + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    sp = os.path.join(ROOT, "faces_output/tests/s9s10_v17v18.jpg")
    cv2.imwrite(sp, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp)

    def face_crop(img, pts_ref, scx, scy, sz=460):
        P = [(x * scx, y * scy) for x, y in pts_ref]
        xs = [p[0] for p in P]; ys = [p[1] for p in P]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - w * 0.35)); y0 = max(0, int(y0 - h * 0.30))
        x1 = min(img.shape[1], int(x1 + w * 0.35)); y1 = min(img.shape[0], int(y1 + h * 0.35))
        return cv2.resize(img[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)

    pts9_new_ref = [(x + d9_ref[0], y + d9_ref[1]) for x, y in pts9_ref]
    src07 = cv2.imread(os.path.join(ROOT, "faces_input/07_woman_redblonde_black.jpg"))
    spts07 = sf.landmarks(src07)
    sheet2 = np.hstack([face_crop(v17, pts9_ref, sx, sy), face_crop(out, pts9_new_ref, sx, sy), face_crop(src07, spts07, 1, 1)])
    for i, l in enumerate(["v17 S9 redhead full", "v18 S9 half-covered", "crop07 source"]):
        cv2.putText(sheet2, l, (i * 460 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
        cv2.putText(sheet2, l, (i * 460 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
    sp2 = os.path.join(ROOT, "faces_output/tests/s9_v18_face.jpg")
    cv2.imwrite(sp2, sheet2, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp2)


if __name__ == "__main__":
    main()
