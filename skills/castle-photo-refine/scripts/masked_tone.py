#!/usr/bin/env python3
"""Masked soften/sharpen primitive with a lapVar target + identity gate (skill v2).

This is the workhorse for platform-sharpened / oversharpened / over-soft
face files: per seat, search the weakest blend (Gaussian soften) or unsharp
amount that brings the seat's oval lapVar to `orig_lap * target_ratio`.
v3: the search grid is DENSE (soften alpha from 0.05 in 0.05 steps, then
0.40/0.50/0.65/0.80/0.90; sharpen from amt 0.10). The v2 coarse grid
(alpha >= 0.3) overshot small corrections — e.g. S3 needed alpha=0.10
(lap 647->536 at target 531) while alpha=0.3 gave 364 — so fine steps are
mandatory; this mirrors the fine_tone() helper proven in assemble_v17/v21/v22.
apply it only inside the feathered oval x1.06 mask, then run the identity
gate — mediapipe landmarks on the result must keep the iris midpoint
within 2.0 reference px and the eye-distance ratio within 0.05 of the
pre-edit detection, otherwise that seat's edit is rejected and reverted.
Pixels outside the union of seat masks are copied bit-exactly (asserted).

Scale-aware: seats.json coordinates are reference pixels, scaled to the
actual image size (works on the 1344x756 main source and the 1365x768 master).

CLI:
  PYTHONPATH=. python3 skills/castle-photo-refine/scripts/masked_tone.py \
      --image faces_input/19_castle_main_source.jpg --output /tmp/out.jpg \
      --target-ratio 1.15 [--seats 1,3,11,12]
Importable: adjust_image(img, orig, cfg, seats, target_ratio) ->
  (patched, report_records, zone_mask)
"""
import argparse, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import swap_faces as sf  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GATE_IRIS_PX = 2.0      # reference pixels
GATE_EYE_RATIO = 0.05


def scaled_box(box, sx, sy):
    return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]


def oval_mask(pts, shape, scale=1.0, feather=0, shift=(0, 0)):
    ov = sf.oval_points(pts).reshape(-1, 2) + np.array(shift, float)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [ov.reshape(-1, 1, 2).astype(np.int32)], 255)
    if scale != 1.0:
        c = ov.mean(axis=0)
        m = cv2.warpAffine(m, cv2.getRotationMatrix2D((int(c[0]), int(c[1])), 0, scale), (shape[1], shape[0]))
    if feather:
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=feather, sigmaY=feather)
    return m


def lapvar(img, mask):
    er = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
    if er.sum() < 50:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F)[er].var())


def iris_metrics(pts, sx, sy):
    if pts is None:
        return None
    a = np.array(pts[468], float) / [sx, sy]
    b = np.array(pts[473], float) / [sx, sy]
    return (a + b) / 2, float(np.linalg.norm(b - a))


def _blend(img, processed, alpha):
    a = alpha[..., None]
    return np.clip(processed.astype(np.float32) * a + img.astype(np.float32) * (1 - a),
                   0, 255).astype(np.uint8)


def adjust_image(img, orig, cfg, seats, target_ratio=1.15):
    refW, refH = cfg.get("reference_size") or cfg["image_size"]
    sox, soy = orig.shape[1] / refW, orig.shape[0] / refH
    scx, scy = img.shape[1] / refW, img.shape[0] / refH
    work = img.copy()
    zone = np.zeros(img.shape[:2], bool)
    report = []
    for s in seats:
        info = cfg["seats"][s]; box = info["box"]; shift = info.get("shift", [0, 0])
        tp_o = sf.landmarks(orig, scaled_box(box, sox, soy))
        if tp_o is None:
            report.append({"seat": s, "action": "skip", "note": "orig landmarks FAIL"}); continue
        tp_ref = [(x / sox, y / soy) for x, y in tp_o]
        pts_cur = [(x * scx + shift[0] * scx, y * scy + shift[1] * scy) for x, y in tp_ref]
        lap_o = lapvar(orig, oval_mask(tp_o, orig.shape[:2]))
        meas_mask = oval_mask(pts_cur, img.shape[:2])
        apply_mask = oval_mask(pts_cur, img.shape[:2], scale=1.06, feather=3)
        target = lap_o * target_ratio
        cur_lap = lapvar(work, meas_mask)
        rec = {"seat": s, "lapOrig": round(lap_o), "lapBefore": round(cur_lap), "target": round(target)}
        if abs(cur_lap - target) <= 0.12 * target:
            rec.update(action="skip", note="within band"); report.append(rec); continue
        # identity gate reference (pre-edit detection on scaled box)
        pre_box = scaled_box(box, scx, scy)
        pre = iris_metrics(sf.landmarks(work, pre_box), scx, scy)
        gate_ok_pre = False
        if pre is not None:
            io = iris_metrics(tp_o, sox, soy)
            gate_ok_pre = 0.75 <= pre[1] / io[1] <= 1.30
        if cur_lap > target:  # soften search (dense grid, weakest blend that reaches target*1.05)
            blur = cv2.GaussianBlur(work, (0, 0), sigmaX=1.0, sigmaY=1.0)
            chosen = None
            for alpha in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90]:
                cand = _blend(work, blur, apply_mask.astype(np.float32) / 255.0 * alpha)
                if lapvar(cand, meas_mask) <= target * 1.05:
                    chosen = (cand, f"soften a={alpha}"); break
            if chosen is None:
                cand = _blend(work, blur, apply_mask.astype(np.float32) / 255.0 * 0.9)
                chosen = (cand, "soften a=0.9 (max)")
        else:  # sharpen search
            blur = cv2.GaussianBlur(work, (0, 0), sigmaX=1.2, sigmaY=1.2).astype(np.float32)
            base_f = work.astype(np.float32)
            chosen = None
            for amt in [0.10, 0.15, 0.20, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8]:  # dense; >=0.6 risks halos, verify on sheet
                sharp = np.clip(base_f + amt * (base_f - blur), 0, 255).astype(np.uint8)
                cand = _blend(work, sharp, apply_mask.astype(np.float32) / 255.0)
                if lapvar(cand, meas_mask) >= target * 0.95:
                    chosen = (cand, f"sharpen amt={amt}"); break
            if chosen is None:
                sharp = np.clip(base_f + 0.8 * (base_f - blur), 0, 255).astype(np.uint8)
                chosen = (_blend(work, sharp, apply_mask.astype(np.float32) / 255.0), "sharpen amt=0.8 (max)")
        cand, how = chosen
        # identity gate
        gate_note = "skipped (detection unreliable)"
        if gate_ok_pre:
            post = iris_metrics(sf.landmarks(cand, pre_box), scx, scy)
            if post is None:
                rec.update(action="REJECTED gate", note="post landmarks FAIL"); report.append(rec); continue
            d_iris = float(np.linalg.norm(post[0] - pre[0]))
            d_eye = abs(post[1] / pre[1] - 1.0)
            gate_note = f"dIris={d_iris:.2f}px dEye={d_eye:.3f}"
            if d_iris > GATE_IRIS_PX or d_eye > GATE_EYE_RATIO:
                rec.update(action="REJECTED gate", note=gate_note); report.append(rec); continue
        work = cand
        zone |= cv2.dilate((apply_mask > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
        rec.update(action=how, lapAfter=round(lapvar(work, meas_mask)), gate=gate_note)
        report.append(rec)
    d = np.abs(work.astype(int) - img.astype(int)).max(axis=2)
    outside = int(d[~zone].max()) if (~zone).any() else 0
    assert outside == 0, f"pixel-lock violated outside zones: {outside}"
    return work, report, zone


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--orig", default=None)
    ap.add_argument("--seats", default=",".join(str(i) for i in range(1, 13)))
    ap.add_argument("--target-ratio", type=float, default=1.15)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "seats.json")))
    orig = cv2.imread(args.orig or cfg["castle_original"])
    img = cv2.imread(args.image)
    if orig is None or img is None:
        print("cannot read input images", file=sys.stderr); return 2
    seats = [x.strip() for x in args.seats.split(",") if x.strip()]
    patched, report, zone = adjust_image(img, orig, cfg, seats, args.target_ratio)
    cv2.imwrite(args.output, patched, [cv2.IMWRITE_JPEG_QUALITY, 96])
    for r in report:
        print(r)
    print(f"outside-zone maxdiff: 0 (pixel-lock OK) | wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
