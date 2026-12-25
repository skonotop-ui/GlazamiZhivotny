"""Assemble castle v17: re-graft seats S1 and S2 in v16 (current final)
with PP0 grafts from crops 02/03 (user request 2026-12-25; the uploads
image_50b40e41.jpg / image_ff4b9047.jpg are byte-identical to 02/03).
Same recipe as v16: graft on orig-restored zones, transplant through the
exact graft masks, then fine masked_tone per seat to lapVar x1.15 of the
castle original with the identity gate (primitive grid as fallback).
Pixels outside the S1/S2 zones stay bit-exact v16.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v17.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf          # noqa: E402
import masked_tone as mt         # noqa: E402
from masked_tone import adjust_image  # noqa: E402

SEATS = {  # reference coords (1365x768)
    1: {"box": [98, 359, 89, 89], "src": "faces_input/02_woman_blue_scarf.jpg", "crop": "02"},
    2: {"box": [233, 343, 68, 68], "src": "faces_input/03_woman_dark_skin_pattern.jpg", "crop": "03"},
}


def pp_M(spts, tpts):
    si1, si2 = np.array(spts[468], float), np.array(spts[473], float)
    ti1, ti2 = np.array(tpts[468], float), np.array(tpts[473], float)
    smid = (si1 + si2) / 2
    tmid = (ti1 + ti2) / 2
    scale = np.hypot(*(ti2 - ti1)) / np.hypot(*(si2 - si1))
    R = scale * np.eye(2)
    return np.hstack([R, (tmid - R @ smid).reshape(2, 1)])


def scale_mask(mask, pts, scale, w, h):
    if scale == 1.0:
        return mask
    cx, cy = pts.mean(axis=0)
    return cv2.warpAffine(mask, cv2.getRotationMatrix2D((int(cx), int(cy)), 0, scale), (w, h))


def build_face(base, src, M, spts, tgp, wscale=1.02, tscale=1.04, blur=5):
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
    mask = np.minimum(mw, mtg)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur, sigmaY=blur)
    w2 = sf.color_match(warped, base, mask)
    cx, cy = wp.mean(axis=0).astype(int)
    return cv2.seamlessClone(w2, base, mask, (cx, cy), cv2.NORMAL_CLONE), mask


def props(pts, label, sc=(1, 1)):
    if pts is None:
        print(label, "DETECT FAIL")
        return None
    P = [(p[0] / sc[0], p[1] / sc[1]) for p in pts]
    A = np.array(P[468], float); B = np.array(P[473], float)
    mid = (A + B) / 2; ed = np.linalg.norm(B - A)
    def ear(idx):
        p = [np.array(P[i], float) for i in idx]
        return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]))
    print(f"{label:14s} ed={ed:5.1f} irisMid=({mid[0]:6.1f},{mid[1]:6.1f}) "
          f"EAR={ear([33,160,158,133,153,144]):.2f}/{ear([362,385,387,263,373,380]):.2f} "
          f"tilt={np.degrees(np.arctan2(B[1]-A[1], B[0]-A[0])):5.1f}")
    return mid


def fine_tone(out, orig, cfg, seat_no, tpts_o, tpts_cur, sbox_scaled, sx, sy):
    """Fine-grid masked_tone for one seat; returns (out, zone)."""
    meas_mask = mt.oval_mask(tpts_cur, out.shape[:2])
    apply_mask = mt.oval_mask(tpts_cur, out.shape[:2], scale=1.06, feather=3)
    lap_o = mt.lapvar(orig, mt.oval_mask(tpts_o, orig.shape[:2]))
    target = lap_o * 1.15
    cur = mt.lapvar(out, meas_mask)
    zone = cv2.dilate((apply_mask > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
    print(f"S{seat_no} tone: lapOrig={lap_o:.0f} lapBefore={cur:.0f} target={target:.0f}")
    if abs(cur - target) <= 0.12 * target:
        print(f"S{seat_no} tone: within band, skip")
        return out, zone
    if cur > target:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0, sigmaY=1.0)
        trials = [(f"soften a={a}", mt._blend(out, blur, apply_mask.astype(np.float32) / 255.0 * a),
                   mt.lapvar(mt._blend(out, blur, apply_mask.astype(np.float32) / 255.0 * a), meas_mask) <= target * 1.05)
                  for a in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80]]
    else:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2, sigmaY=1.2).astype(np.float32)
        base_f = out.astype(np.float32)
        trials = []
        for amt in [0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80]:
            sharp = np.clip(base_f + amt * (base_f - blur), 0, 255).astype(np.uint8)
            cand_t = mt._blend(out, sharp, apply_mask.astype(np.float32) / 255.0)
            trials.append((f"sharpen amt={amt}", cand_t, mt.lapvar(cand_t, meas_mask) >= target * 0.95))
    chosen = next((t for t in trials if t[2]), None)
    pre = mt.iris_metrics(sf.landmarks(out, sbox_scaled), sx, sy)
    io = mt.iris_metrics(tpts_o, 1.0, 1.0)
    gate_ok = pre is not None and io is not None and 0.75 <= pre[1] / io[1] <= 1.30
    if chosen is not None:
        how, cand_t, _ = chosen
        if gate_ok:
            post = mt.iris_metrics(sf.landmarks(cand_t, sbox_scaled), sx, sy)
            if post is not None:
                d_iris = float(np.linalg.norm(post[0] - pre[0]))
                d_eye = abs(post[1] / pre[1] - 1.0)
                print(f"S{seat_no} {how}: lapAfter={mt.lapvar(cand_t, meas_mask):.0f} "
                      f"gate dIris={d_iris:.2f}px dEye={d_eye:.3f}")
                if d_iris <= mt.GATE_IRIS_PX and d_eye <= mt.GATE_EYE_RATIO:
                    return cand_t, zone
            else:
                print(f"S{seat_no}: post landmarks FAIL")
        else:
            print(f"S{seat_no} {how}: lapAfter={mt.lapvar(cand_t, meas_mask):.0f} gate skipped (unreliable)")
            return cand_t, zone
    print(f"S{seat_no} fine tone not applied, primitive fallback:")
    out2, report, zone2 = adjust_image(out, orig, cfg, [str(seat_no)], target_ratio=1.15)
    for r in report:
        print(r)
    return out2, zone2


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    cur_final = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v16.jpg"))
    H, W = cur_final.shape[:2]
    sx, sy = W / 1365, H / 768
    orig_s = cv2.resize(orig, (W, H), interpolation=cv2.INTER_AREA)

    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    info = {}
    for no, s in SEATS.items():
        tpts_o = sf.landmarks(orig, s["box"])
        tpts_cur = [(x * sx, y * sy) for x, y in tpts_o]
        tgp = sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy])
        src = cv2.imread(os.path.join(ROOT, s["src"]))
        spts = sf.landmarks(src)
        info[no] = {"tpts_o": tpts_o, "tpts_cur": tpts_cur, "tgp": tgp,
                    "src": src, "spts": spts, "sbox": sbox(s["box"])}

    # restored base: orig scaled back into both seat zones (feathered ellipses)
    base = cur_final.copy()
    for no, s in SEATS.items():
        bx, by, bw, bh = info[no]["sbox"]
        ell = np.zeros((H, W), np.uint8)
        cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
        ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
        a = (ell.astype(float) / 255)[..., None]
        base = (orig_s * a + base * (1 - a)).astype(np.uint8)

    # graft both seats on the restored base, transplant through graft masks
    out = cur_final.copy()
    graft_masks = {}
    for no in SEATS:
        d = info[no]
        cand, gmask = build_face(base, d["src"], pp_M(d["spts"], d["tpts_cur"]), d["spts"], d["tgp"])
        graft_masks[no] = gmask
        alpha = (gmask.astype(np.float32) / 255.0)[..., None]
        out = np.clip(cand.astype(np.float32) * alpha + out.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)

    # per-seat fine tone to the scene target
    tone_zones = []
    for no in SEATS:
        d = info[no]
        out, zone = fine_tone(out, orig, cfg, no, d["tpts_o"], d["tpts_cur"], d["sbox"], sx, sy)
        tone_zones.append(zone)

    # control vs v16: outside graft and tone zones must be bit-exact
    allowed = np.zeros((H, W), bool)
    for no in SEATS:
        allowed |= cv2.dilate((graft_masks[no] > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
    for z in tone_zones:
        allowed |= z
    diff = np.abs(out.astype(int) - cur_final.astype(int)).max(axis=2)
    print(f"control vs v16: outside zones max={int(diff[~allowed].max())} "
          f"changed px>15={int((diff > 15).sum())} (all in S1/S2 zones: {bool((diff[~allowed] <= 0).all())})")

    for no in SEATS:
        d = info[no]
        props(sf.landmarks(cur_final, d["sbox"]), f"v16 S{no}", (sx, sy))
        props(sf.landmarks(out, d["sbox"]), f"v17 S{no}", (sx, sy))
        props(d["spts"], f"src crop{SEATS[no]['crop']}")

    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v17.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print("saved", out_path, "md5", hashlib.md5(open(out_path, "rb").read()).hexdigest())

    # sheets
    def face_crop(img, pts, pad=0.20, sz=460):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
        x1 = min(img.shape[1], int(x1 + w * pad)); y1 = min(img.shape[0], int(y1 + h * pad))
        return cv2.resize(img[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)

    def label(sheet, txt, i, sz):
        cv2.putText(sheet, txt, (i * sz + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
        cv2.putText(sheet, txt, (i * sz + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)

    panels, labs = [], []
    for no in SEATS:
        d = info[no]
        panels += [face_crop(cur_final, sf.landmarks(cur_final, d["sbox"])),
                   face_crop(out, sf.landmarks(out, d["sbox"])),
                   face_crop(d["src"], d["spts"])]
        labs += [f"v16 S{no}", f"v17 S{no} (PP0 graft)", f"crop{SEATS[no]['crop']} source"]
    sheet = np.hstack(panels)
    for i, l in enumerate(labs):
        label(sheet, l, i, 460)
    sp1 = os.path.join(ROOT, "faces_output/tests/s1s2_v16v17.jpg")
    cv2.imwrite(sp1, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp1)

    def left_ctx(img):
        x, y, w, h = [int(v) for v in (60 * sx, 270 * sy, 410 * sx, 290 * sy)]
        return cv2.resize(img[y:y + h, x:x + w], (820, 580), interpolation=cv2.INTER_CUBIC)

    sheet2 = np.hstack([left_ctx(cur_final), left_ctx(out)])
    label(sheet2, "v16 left part", 0, 820)
    label(sheet2, "v17 left part", 1, 820)
    sp2 = os.path.join(ROOT, "faces_output/tests/s1s2_v17_context.jpg")
    cv2.imwrite(sp2, sheet2, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp2)


if __name__ == "__main__":
    main()
