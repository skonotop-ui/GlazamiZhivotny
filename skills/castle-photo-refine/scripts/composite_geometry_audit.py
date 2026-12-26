"""Compositing geometry/light audit per seat (diagnostics only).

Separates DESIGN geometry from degradation:
- head scale ratio (final/orig face width & height in px, from landmarks),
  tilt delta — a correct far-row seat KEEPS its designed scale even when the
  visible fraction drops (S9 case: lap fall must not be read as blur);
- collar light: mean luma of left vs right halves in the collar ROI below
  the chin (key-light direction). Sign flip or >25 grey-level mean shift vs
  orig = light mismatch flag.
Seats whose detector landmarks are unreliable (iris midpoint drift vs orig
>30 ref px, e.g. occluded S9) are marked UNRELIABLE_TERMINAL for this
composite: excluded from scoring, judged visually ONCE; a terminal label
does not start a re-measurement loop.

Run: PYTHONPATH=. python3 skills/castle-photo-refine/scripts/composite_geometry_audit.py \
    --image faces_output/castle_table_complete_v39.jpg [--json out.json]
"""
import argparse, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import swap_faces as sf  # noqa: E402
import identity_metrics as im  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
CFG = json.load(open(os.path.join(HERE, "scripts/seats.json")))
REFW, REFH = CFG.get("reference_size") or CFG["image_size"]


def scaled(box, im):
    sx, sy = im.shape[1] / REFW, im.shape[0] / REFH
    return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]


def fwfh(pts):
    ed = float(np.linalg.norm(np.array(pts[473]) - np.array(pts[468])))
    fw = float(np.linalg.norm(np.array(pts[234]) - np.array(pts[454])))
    fh = float(np.linalg.norm(np.array(pts[10]) - np.array(pts[152])))
    return fw, fh, ed


def collar_lr(img, pts):
    """Mean luma left/right halves of collar ROI below chin. None if degenerate."""
    chin = np.array(pts[152], float); top = np.array(pts[10], float)
    mid = (np.array(pts[468], float) + np.array(pts[473], float)) / 2
    fw = float(np.linalg.norm(np.array(pts[234]) - np.array(pts[454])))
    fh = float(np.linalg.norm(top - chin))
    x0, x1 = int(mid[0] - 0.45 * fw), int(mid[0] + 0.45 * fw)
    y0, y1 = int(chin[1]), int(chin[1] + 0.55 * fh)
    roi = img[max(0, y0):y1, max(0, x0):x1]
    if roi.size < 100 or roi.shape[1] < 4:
        return None
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(float)
    h = g.shape[1] // 2
    return round(float(g[:, :h].mean()), 1), round(float(g[:, h:].mean()), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    fin = cv2.imread(a.image)
    orig = cv2.imread(os.path.join(ROOT, "faces_input/18_castle_banquet.jpg"))
    sx_o, sy_o = orig.shape[1] / REFW, orig.shape[0] / REFH
    print("seat | fwRatio fhRatio (fin/orig) | tiltD | collarLR orig -> fin | flags")
    results = {}
    for s in range(1, 13):
        box = CFG["seats"][str(s)]["box"]
        po = sf.landmarks(orig, box)
        pf_raw = sf.landmarks(fin, scaled(box, fin))
        if po is None or pf_raw is None:
            print(f"S{s:>2} | DETECT FAIL"); results[str(s)] = {"detect": False}; continue
        sx, sy = fin.shape[1] / REFW, fin.shape[0] / REFH
        pf = [(p[0] / sx, p[1] / sy) for p in pf_raw]  # to ref px
        po_ref = [(p[0] / sx_o, p[1] / sy_o) for p in po]
        mid_o = (np.array(po_ref[468]) + np.array(po_ref[473])) / 2
        mid_f = (np.array(pf[468]) + np.array(pf[473])) / 2
        drift = float(np.linalg.norm(mid_f - mid_o))
        fwo0, fho0, _ = fwfh(po_ref); fwf0, fhf0, _ = fwfh(pf)
        if drift > 30 or not (0.65 < fwf0 / fwo0 < 1.4):
            print(f"S{s:>2} | UNRELIABLE_TERMINAL (iris drift {drift:.0f} refpx / fw squeeze {fwf0/fwo0:.2f}, occluded/sunk) — excluded from scoring; judge visually once, do not re-audit")
            results[str(s)] = {"detect": True, "unreliable": True, "iris_drift_refpx": round(drift, 1)}
            continue
        fwo, fho, _ = fwfh(po_ref); fwf, fhf, _ = fwfh(pf)
        pro, prf = im.props(po_ref), im.props(pf)
        co, cf = collar_lr(orig, po), collar_lr(fin, pf_raw)
        flags = []
        lr_o = (co[0] - co[1]) if co else None; lr_f = (cf[0] - cf[1]) if cf else None
        if lr_o is not None and lr_f is not None:
            if (lr_o > 3 and lr_f < -3) or (lr_o < -3 and lr_f > 3):
                flags.append("collar light direction FLIP")
            if abs(cf[0] - co[0]) > 25 or abs(cf[1] - co[1]) > 25:
                flags.append("collar mean shift >25")
        print(f"S{s:>2} | {fwf/fwo:.2f} {fhf/fho:.2f} | {prf['tilt']-pro['tilt']:+5.1f} | {co} -> {cf} | {', '.join(flags) if flags else '-'}")
        results[str(s)] = {"fw_ratio": round(fwf / fwo, 3), "fh_ratio": round(fhf / fho, 3),
                           "tilt_delta": round(prf["tilt"] - pro["tilt"], 1),
                           "collar_orig": co, "collar_fin": cf, "flags": flags}
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
        print("saved", a.json)


if __name__ == "__main__":
    main()
