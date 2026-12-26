"""Assemble castle v16: replace seat S3 in v15 with the PP0 graft built
from the close-up source 28_woman_seat3_closeup.png (user request
2026-12-25), then bring S3 to the scene tone via masked_tone (seat 3
only, target x1.15 of castle original, identity gate).

The graft is built on the orig-restored S3 zone of v15 (same recipe as
the tested candidate /tmp/s3_cand28.jpg), then transplanted into v15
through the exact graft mask (warped oval x1.02 INTERSECT target oval
x1.04, blur 5) so pixels outside the graft are bit-exact v15.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v16.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf          # noqa: E402
import masked_tone as mt         # noqa: E402
from masked_tone import adjust_image  # noqa: E402

S3 = [323, 319, 60, 60]  # reference coords (1365x768)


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
    """PP0-style graft; returns (result, graft_mask uint8 blurred)."""
    h, w = base.shape[:2]
    sp = sf.oval_points(spts)
    wp = (M[:, :2] @ sp.reshape(-1, 2).astype(float).T).T + M[:, 2]
    warped = cv2.warpAffine(src.astype(np.float32), M, (w, h),
                            flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
    mw = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mw, [wp.reshape(-1, 1, 2).astype(np.int32)], 255)
    mw = scale_mask(mw, wp, wscale, w, h)
    mt = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mt, [tgp.reshape(-1, 1, 2).astype(np.int32)], 255)
    mt = scale_mask(mt, tgp, tscale, w, h)
    mask = np.minimum(mw, mt)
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
    print(f"{label:12s} ed={ed:5.1f} irisMid=({mid[0]:6.1f},{mid[1]:6.1f}) "
          f"EAR={ear([33,160,158,133,153,144]):.2f}/{ear([362,385,387,263,373,380]):.2f} "
          f"tilt={np.degrees(np.arctan2(B[1]-A[1], B[0]-A[0])):5.1f}")
    return mid


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    v15 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v15.jpg"))
    close28 = cv2.imread(os.path.join(ROOT, "faces_input/sources/28_woman_seat3_closeup.png"))
    H15, W15 = v15.shape[:2]
    sx, sy = W15 / 1365, H15 / 768

    def sbox():
        return [int(S3[0] * sx), int(S3[1] * sy), int(S3[2] * sx), int(S3[3] * sy)]

    tpts_o = sf.landmarks(orig, S3)
    tpts15 = [(x * sx, y * sy) for x, y in tpts_o]
    tgp = sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy])

    # restored base: orig scaled back into the S3 zone (feathered ellipse)
    base = v15.copy()
    orig15 = cv2.resize(orig, (W15, H15), interpolation=cv2.INTER_AREA)
    bx, by, bw, bh = sbox()
    ell = np.zeros((H15, W15), np.uint8)
    cv2.ellipse(ell, (bx + bw // 2, by + bh // 2), (bw // 2 + 22, bh // 2 + 26), 0, 0, 360, 255, -1)
    ell = cv2.GaussianBlur(ell, (0, 0), sigmaX=6)
    a = (ell.astype(float) / 255)[..., None]
    base = (orig15 * a + base * (1 - a)).astype(np.uint8)

    # graft from close-up 28 (identical build to the tested candidate)
    s28 = sf.landmarks(close28)
    cand, gmask = build_face(base, close28, pp_M(s28, tpts15), s28, tgp)
    tmp_cand = "/tmp/s3_cand28.jpg"
    if os.path.exists(tmp_cand):
        tc = cv2.imread(tmp_cand)
        m = gmask > 128
        print(f"rebuild vs /tmp candidate: mean|diff| in graft mask = "
              f"{np.abs(cand.astype(float) - tc.astype(float))[m].mean():.2f}")

    # transplant into v15 through the graft mask only
    alpha = (gmask.astype(np.float32) / 255.0)[..., None]
    out = np.clip(cand.astype(np.float32) * alpha + v15.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)

    # scene tone for S3 only, target x1.15 as in the v15 build. The primitive
    # grid (alpha>=0.3) undershot S3 to 0.79x in the test run (lap 647 -> 364),
    # so search finer alphas upward for the weakest blend reaching the band;
    # same identity gate as masked_tone, primitive as fallback.
    meas_mask = mt.oval_mask(tpts15, out.shape[:2])
    apply_mask = mt.oval_mask(tpts15, out.shape[:2], scale=1.06, feather=3)
    lap_o = mt.lapvar(orig, mt.oval_mask(tpts_o, orig.shape[:2]))
    target = lap_o * 1.15
    cur = mt.lapvar(out, meas_mask)
    zone_tone = cv2.dilate((apply_mask > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
    print(f"S3 tone: lapOrig={lap_o:.0f} lapBefore={cur:.0f} target={target:.0f}")
    if abs(cur - target) > 0.12 * target:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0, sigmaY=1.0)
        chosen = None
        for alpha in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80]:
            cand_t = mt._blend(out, blur, apply_mask.astype(np.float32) / 255.0 * alpha)
            if mt.lapvar(cand_t, meas_mask) <= target * 1.05:
                chosen = (cand_t, alpha)
                break
        pre = mt.iris_metrics(sf.landmarks(out, sbox()), sx, sy)
        io = mt.iris_metrics(tpts_o, 1.0, 1.0)
        gate_ok = pre is not None and io is not None and 0.75 <= pre[1] / io[1] <= 1.30
        applied = False
        if chosen is not None:
            cand_t, alpha = chosen
            if gate_ok:
                post = mt.iris_metrics(sf.landmarks(cand_t, sbox()), sx, sy)
                if post is not None:
                    d_iris = float(np.linalg.norm(post[0] - pre[0]))
                    d_eye = abs(post[1] / pre[1] - 1.0)
                    print(f"S3 fine soften a={alpha}: lapAfter={mt.lapvar(cand_t, meas_mask):.0f} "
                          f"gate dIris={d_iris:.2f}px dEye={d_eye:.3f}")
                    if d_iris <= mt.GATE_IRIS_PX and d_eye <= mt.GATE_EYE_RATIO:
                        out = cand_t
                        applied = True
                else:
                    print("S3 fine soften: post landmarks FAIL, fallback")
            else:
                out = cand_t
                applied = True
                print(f"S3 fine soften a={alpha}: lapAfter={mt.lapvar(cand_t, meas_mask):.0f} gate skipped")
        if not applied:
            print("S3 fine soften not applied, primitive fallback:")
            out, report, zone_tone = adjust_image(out, orig, cfg, ["3"], target_ratio=1.15)
            for r in report:
                print(r)

    # control: outside graft-union and tone zone, v16 must equal v15 bit-exactly
    allowed = cv2.dilate((gmask > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
    allowed |= zone_tone
    d = np.abs(out.astype(int) - v15.astype(int)).max(axis=2)
    print(f"control vs v15: outside zones max={int(d[~allowed].max())} "
          f"changed px={int((d > 15).sum())} (all inside S3 zones: {bool((d[~allowed] <= 0).all())})")

    p15 = sf.landmarks(v15, sbox())
    p16 = sf.landmarks(out, sbox())
    props(p15, "v15 S3", (sx, sy))
    props(p16, "v16 S3", (sx, sy))

    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v16.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print("saved", out_path, "md5", hashlib.md5(open(out_path, "rb").read()).hexdigest())

    # compare sheet
    def face_crop(img, pts, pad=0.20, sz=460):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
        x1 = min(img.shape[1], int(x1 + w * pad)); y1 = min(img.shape[0], int(y1 + h * pad))
        return cv2.resize(img[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)

    def ctx_panel(img, sz=460):
        x, y, w, h = [int(v) for v in (253 * sx, 259 * sy, 200 * sx, 200 * sy)]
        return cv2.resize(img[y:y + h, x:x + w], (sz, sz), interpolation=cv2.INTER_CUBIC)

    panels = [face_crop(v15, p15), face_crop(out, p16), face_crop(close28, s28), ctx_panel(out)]
    labs = ["v15 S3 before", "v16 S3 (close28 graft)", "close28 original", "v16 in scene"]
    sheet = np.hstack(panels)
    for i, l in enumerate(labs):
        cv2.putText(sheet, l, (i * 460 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
        cv2.putText(sheet, l, (i * 460 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
    sheet_path = os.path.join(ROOT, "faces_output/tests/s3_v15v16.jpg")
    cv2.imwrite(sheet_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sheet_path)


if __name__ == "__main__":
    main()
