#!/usr/bin/env python3
"""Trimmed per-seat face audit (skill v2): lapVar ratio + iris placement only.

Scale-aware: seats.json coordinates are in reference_size pixels and are
scaled to each image's actual size, so this works on any export of the
castle scene (e.g. the 1344x756 main source) as well as the 1365x768 master.
Numbers are normalized back to reference pixels for offsets.

Reported per seat (current vs castle original):
  lapOrig/lapCur/ratio  Laplacian variance in the face oval (eroded 7px);
                        the current-side oval follows the design position
                        (original landmarks scaled + seat shift for S9/S10),
                        not the possibly squeezed detection.
  iris offset           detected iris midpoint current-vs-original, in
                        reference pixels, and eye-distance ratio.
                        Flagged UNRELIABLE when the eye-distance ratio is
                        outside [0.75, 1.30] (S9 is occluded by S10 and
                        mediapipe squeezes/locks onto the wrong face) —
                        judge such seats visually.

Deliberately dropped (v1 baggage): cheek-neck sampling (probe hit fur
collars), source-lap context, seam-ring counts (meaningless on
platform-sharpened files; judge seams visually or by zone diffs).

Run from repo root:
  PYTHONPATH=. python3 skills/castle-photo-refine/scripts/audit_faces.py \
      --image faces_input/19_castle_main_source.jpg [--seats 7,8,11,12] [--json out.json]
"""
import argparse, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import swap_faces as sf  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def scaled_box(box, sx, sy):
    return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]


def oval_mask(pts, shape, scale=1.0, shift=(0, 0)):
    ov = sf.oval_points(pts).reshape(-1, 2) + np.array(shift, float)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [ov.reshape(-1, 1, 2).astype(np.int32)], 255)
    if scale != 1.0:
        c = ov.mean(axis=0)
        m = cv2.warpAffine(m, cv2.getRotationMatrix2D((int(c[0]), int(c[1])), 0, scale), (shape[1], shape[0]))
    return m


def lapvar(img, mask):
    er = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
    if er.sum() < 50:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F)[er].var())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--orig", default=None)
    ap.add_argument("--seats", default=",".join(str(i) for i in range(1, 13)))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "seats.json")))
    refW, refH = cfg.get("reference_size") or cfg["image_size"]
    orig = cv2.imread(args.orig or cfg["castle_original"])
    cur = cv2.imread(args.image)
    if orig is None or cur is None:
        print("cannot read input images", file=sys.stderr); return 2
    sox, soy = orig.shape[1] / refW, orig.shape[0] / refH
    scx, scy = cur.shape[1] / refW, cur.shape[0] / refH
    print(f"orig scale {sox:.3f}x{soy:.3f} | current scale {scx:.3f}x{scy:.3f} (ref {refW}x{refH})")
    print("seat | lapOrig lapCur ratio | irisOff(ref px) eyeRatio | detection")
    results = {}
    for s in [x.strip() for x in args.seats.split(",") if x.strip()]:
        info = cfg["seats"][s]; box = info["box"]; shift = info.get("shift", [0, 0])
        tp_o = sf.landmarks(orig, scaled_box(box, sox, soy))
        if tp_o is None:
            print(f"S{s} orig landmarks FAIL"); continue
        # bring orig landmarks to reference coords for a common frame
        tp_ref = [(x / sox, y / soy) for x, y in tp_o]
        lo = lapvar(orig, oval_mask(tp_o, orig.shape[:2]))
        pts_cur = [(x * scx + shift[0] * scx, y * scy + shift[1] * scy) for x, y in tp_ref]
        lc = lapvar(cur, oval_mask(pts_cur, cur.shape[:2]))
        pc = sf.landmarks(cur, scaled_box(box, scx, scy))
        if pc is not None:
            io_m = (np.array(tp_o[468]) + np.array(tp_o[473])) / 2 / np.array([sox, soy])
            ic_m = (np.array(pc[468]) + np.array(pc[473])) / 2 / np.array([scx, scy])
            off = ic_m - io_m
            er = float(np.linalg.norm(np.array(pc[473]) - np.array(pc[468])) / scx /
                       np.linalg.norm(np.array(tp_o[473]) - np.array(tp_o[468])) / sox)
            det = "OK" if 0.75 <= er <= 1.30 else "UNRELIABLE (occluded/squeezed — judge visually)"
            iris_s = f"({off[0]:+.1f},{off[1]:+.1f}) x{er:.2f} {det}"
        else:
            iris_s = "detect FAIL"; er = None; off = None
        print(f"S{s} | {lo:.0f} {lc:.0f} {lc/lo if lo else 0:.2f}x | {iris_s}")
        results[s] = {"lapOrig": lo, "lapCur": lc, "eyeRatio": er,
                      "irisOffRef": [float(off[0]), float(off[1])] if off is not None else None}
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1); print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
