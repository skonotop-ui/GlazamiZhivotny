"""Assemble castle v21 (final selection): base v18 with
- S2/S5/S7 gentle-luminance fresh grafts (as in v20; S5 keeps the source
  head tilt, its straight fringe band is the source hair strands aliased
  at the 44px seat — present in every build, accepted as a seat limit),
- S9/S10 overlap redone from v17 pixels with SILHOUETTE polygon masks and
  inverse-shift crescent fill (no taper warp of the surrounding wall,
  which left a light patch above S9's hair in v18/v20),
- S3 unchanged from v18 (the v19 hair-top extension regressed it).
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v21.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf          # noqa: E402
from assemble_v19 import build_face2, region_faces, pp_M  # noqa: E402
from assemble_v20 import head_mask2  # noqa: E402
from assemble_v17 import fine_tone  # noqa: E402

GRAFTS = {2: ("faces_input/03_woman_dark_skin_pattern.jpg", dict(blur=5, wscale=1.02, tscale=1.04)),
          5: ("faces_input/06_man_glasses_head.jpg", dict(blur=10, wscale=1.15, tscale=1.12)),
          7: ("faces_input/15_man_black_sweater.jpg", dict(blur=6, wscale=1.02, tscale=1.04))}


def shift_fill(img, mask_bin, dx, dy):
    """Translate masked layer; vacated strip filled by inverse-shifted copy
    of img (samples at most |dx|,|dy| away). Returns (out, zone, shifted)."""
    H, W = img.shape[:2]
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(mask_bin, M, (W, H), flags=cv2.INTER_NEAREST)
    inv = cv2.warpAffine(img, np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32),
                         (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    vacated = (mask_bin > 0) & (shifted == 0)
    filled = img.copy(); filled[vacated] = inv[vacated]
    layer = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = (cv2.GaussianBlur(shifted, (0, 0), sigmaX=2.5).astype(np.float32) / 255.0)[..., None]
    out = np.clip(layer.astype(np.float32) * alpha + filled.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
    zone = (mask_bin > 0) | (shifted > 0)
    return out, zone, shifted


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

    # ---- S9/S10 overlap v3 from v17 pixels: polygon masks + inverse-shift fill ----
    faces = region_faces(v17, sx, sy)
    cand = [f for f in faces if 900 < f[0][0] < 1030]
    (mid9, _, pts9_ref), (mid10, _, pts10_ref) = cand[0], cand[1]
    reduce_ref = (mid10[0] - mid9[0]) - 32.0
    dx9, dy9 = int(round(reduce_ref / 2 * sx)), int(round((321.5 - mid9[1]) * sy))
    dx10 = int(round(-reduce_ref / 2 * sx))
    print(f"S9/S10 redo3: dx9={dx9} dy9={dy9} dx10={dx10}")
    pts9 = [(x * sx, y * sy) for x, y in pts9_ref]
    pts10 = [(x * sx, y * sy) for x, y in pts10_ref]
    mask9p = head_mask2(pts9, (H, W), 1.30, 1.18, 14)
    mask10p = head_mask2(pts10, (H, W), 1.42, 1.28, 34)
    tmp, zone9, m9s = shift_fill(v17, mask9p, dx9, dy9)
    tmp, zone10, m10s = shift_fill(tmp, mask10p, dx10, 0)
    zone910 = zone9 | zone10
    a_zone = (cv2.GaussianBlur((zone910.astype(np.uint8) * 255), (0, 0), sigmaX=3).astype(np.float32) / 255.0)[..., None]
    out = np.clip(tmp.astype(np.float32) * a_zone + out.astype(np.float32) * (1 - a_zone), 0, 255).astype(np.uint8)
    zones.append(cv2.dilate((zone910.astype(np.uint8) * 255), np.ones((15, 15), np.uint8)) > 0)
    e9s, e10s = m9s > 0, m10s > 0
    print(f"S9 visible fraction (poly2): {1 - (e9s & e10s).sum() / e9s.sum():.2f}")

    # ---- fresh grafts S2, S5, S7 (gentle luminance, as v20) ----
    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    base2 = out.copy()
    infos = {}
    for no, (src_path, _) in GRAFTS.items():
        box = cfg["seats"][str(no)]["box"]
        sb = sbox(box)
        bx, by, bw, bh = sb
        ell = np.zeros((H, W), np.uint8)
        cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
        ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
        a = (ell.astype(float) / 255)[..., None]
        base2 = (orig_s * a + base2 * (1 - a)).astype(np.uint8)
        tpts_o = sf.landmarks(orig, box)
        infos[no] = dict(sb=sb, tpts_o=tpts_o,
                         tpts_cur=[(x * sx, y * sy) for x, y in tpts_o],
                         tgp=sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy]),
                         src=cv2.imread(os.path.join(ROOT, src_path)))

    for no, (_, prm) in GRAFTS.items():
        d = infos[no]
        spts = sf.landmarks(d["src"])
        cand_img, gmask = build_face2(base2, d["src"], pp_M(spts, d["tpts_cur"]), spts, d["tgp"],
                                      wscale=prm["wscale"], tscale=prm["tscale"], blur=prm["blur"])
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
    faces2 = region_faces(out, sx, sy)
    print("v21 region faces (ref):", [(round(m[0], 1), round(m[1], 1), round(e, 1)) for m, e, _ in faces2])

    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v21.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print("saved", out_path, "md5", hashlib.md5(open(out_path, "rb").read()).hexdigest())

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

    src_map = {2: GRAFTS[2][0], 5: GRAFTS[5][0], 7: GRAFTS[7][0],
               9: "faces_input/07_woman_redblonde_black.jpg", 10: "faces_input/08_blonde_long_blackcardigan.jpg"}
    rows = []
    for no in [2, 5, 7, 9, 10]:
        box = cfg["seats"][str(no)]["box"]
        src = cv2.imread(os.path.join(ROOT, src_map[no]))
        row = np.hstack([face_crop(src, sf.landmarks(src)), seat_crop(v18, box), seat_crop(out, box)])
        for i, l in enumerate([f"S{no} SOURCE", f"S{no} v18", f"S{no} v21"]):
            cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        rows.append(row)
    sp = os.path.join(ROOT, "faces_output/tests/v21_faces_fix.jpg")
    cv2.imwrite(sp, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", sp)


if __name__ == "__main__":
    main()
