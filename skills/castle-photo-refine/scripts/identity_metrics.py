#!/usr/bin/env python3
"""Identity-preservation metrics per seat: source crop vs final image (skill v3).

For every seat compares mediapipe landmarks of the graft source
(seats.json `graft_source`, falling back to `source`) against the
landscape-detected landmarks in the candidate image, in eye-distance
units:

  tiltDeg   iris-line angle (rotation preserved by PP0 grafts)
  EAR       eye aspect ratio, left/right (smile/squint/teeth-glare proxy)
  gaze      iris offset inside the eye opening, 0..1 across the eye
  noseY     nose tip depth below iris mid / eyeDist
  mouthY    mouth centre depth below iris mid / eyeDist
  faceW     cheek-to-cheek width / eyeDist
  faceH     forehead-top to chin / eyeDist

Flags (|delta| beyond threshold): tilt >5deg, EAR >0.08, gaze >0.12,
noseY/mouthY >0.10, faceW >0.15, faceH >0.20. Thresholds are calibrated
on the v23 audit (healthy seats sit well inside them; S5 noseY +0.10
and S4 tilt -2.4deg are the largest accepted deviations).

Caveats: S9 is occluded by S10 — mediapipe may lock onto S10 or squeeze;
treat S9 numbers as advisory and judge the sheet. Detection uses the
scaled seat box; for S9/S10 use region multi-face (scripts in
faces_scripts) when the box detection cross-locks.

Run from repo root:
  PYTHONPATH=. python3 skills/castle-photo-refine/scripts/identity_metrics.py \
      --image faces_output/castle_table_complete_v23.jpg [--seats 5,9] [--json out.json]
"""
import argparse, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import swap_faces as sf  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root (scripts are two levels below skills/<name>/)

WARN = {"tilt": 5.0, "ear": 0.08, "gaze": 0.12, "nose": 0.10, "mouth": 0.10, "fw": 0.15, "fh": 0.20}


def scaled_box(box, sx, sy):
    return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]


def props(pts):
    if pts is None:
        return None
    a = np.array(pts[468], float); b = np.array(pts[473], float)
    mid = (a + b) / 2; ed = np.linalg.norm(b - a)
    if ed < 1e-6:
        return None

    def ear(idx):
        p = [np.array(pts[i], float) for i in idx]
        return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) /
                     (2 * np.linalg.norm(p[0] - p[3])))

    def gaze_off(corners, iris):
        e0 = np.array(pts[corners[0]], float); e1 = np.array(pts[corners[3]], float)
        v = e1 - e0; L = np.linalg.norm(v)
        return float(np.dot(np.array(pts[iris], float) - e0, v) / (L * L)) if L > 0 else 0.0

    nose = np.array(pts[1], float)
    mouth = (np.array(pts[13], float) + np.array(pts[14], float)) / 2
    chin = np.array(pts[152], float); top = np.array(pts[10], float)
    fw = np.linalg.norm(np.array(pts[234], float) - np.array(pts[454], float))
    fh = np.linalg.norm(top - chin)
    return {"tilt": float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))),
            "earL": ear([33, 160, 158, 133, 153, 144]), "earR": ear([362, 385, 387, 263, 373, 380]),
            "gazeL": gaze_off([33, 160, 158, 133, 153, 144], 468),
            "gazeR": gaze_off([362, 385, 387, 263, 373, 380], 473),
            "nose": float((nose[1] - mid[1]) / ed), "mouth": float((mouth[1] - mid[1]) / ed),
            "fw": float(fw / ed), "fh": float(fh / ed)}


def deltas(ps, pt):
    return {"tilt": pt["tilt"] - ps["tilt"],
            "earL": pt["earL"] - ps["earL"], "earR": pt["earR"] - ps["earR"],
            "gazeL": pt["gazeL"] - ps["gazeL"], "gazeR": pt["gazeR"] - ps["gazeR"],
            "nose": pt["nose"] - ps["nose"], "mouth": pt["mouth"] - ps["mouth"],
            "fw": pt["fw"] - ps["fw"], "fh": pt["fh"] - ps["fh"]}


def flags_of(d):
    out = []
    if abs(d["tilt"]) > WARN["tilt"]:
        out.append(f"tilt {d['tilt']:+.1f}")
    for k, lab in [("earL", "EARL"), ("earR", "EARR")]:
        if abs(d[k]) > WARN["ear"]:
            out.append(f"{lab} {d[k]:+.2f}")
    for k, lab in [("gazeL", "gazeL"), ("gazeR", "gazeR")]:
        if abs(d[k]) > WARN["gaze"]:
            out.append(f"{lab} {d[k]:+.2f}")
    for k in ["nose", "mouth", "fw", "fh"]:
        if abs(d[k]) > WARN[k]:
            out.append(f"{k} {d[k]:+.2f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--seats", default=",".join(str(i) for i in range(1, 13)))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "scripts/seats.json")))
    refW, refH = cfg.get("reference_size") or cfg["image_size"]
    img = cv2.imread(args.image)
    if img is None:
        print(f"cannot read {args.image}", file=sys.stderr); return 2
    sx, sy = img.shape[1] / refW, img.shape[0] / refH
    print("seat | tilt src->fin | EAR src->fin | gaze src->fin | d nose/mouth/fw/fh | flags")
    results = {}
    for s in [x.strip() for x in args.seats.split(",") if x.strip()]:
        info = cfg["seats"][s]
        src_rel = info.get("graft_source") or ("faces_input/" + info["source"])
        src = cv2.imread(os.path.join(ROOT, src_rel))
        if src is None:
            print(f"S{s} SOURCE MISSING {src_rel}"); continue
        ps = props(sf.landmarks(src))
        box = scaled_box(info["box"], sx, sy)
        tpts_raw = sf.landmarks(img, box)
        tpts = [(p[0] / sx, p[1] / sy) for p in tpts_raw] if tpts_raw else None
        pt = props(tpts)
        if ps is None or pt is None:
            print(f"S{s} DETECT src={ps is not None} fin={pt is not None} ({src_rel})")
            results[s] = {"detect_src": ps is not None, "detect_fin": pt is not None}
            continue
        d = deltas(ps, pt)
        fl = flags_of(d)
        print(f"S{s:>2} | {ps['tilt']:+5.1f}->{pt['tilt']:+5.1f} | "
              f"{ps['earL']:.2f}/{ps['earR']:.2f}->{pt['earL']:.2f}/{pt['earR']:.2f} | "
              f"{ps['gazeL']:.2f}/{ps['gazeR']:.2f}->{pt['gazeL']:.2f}/{pt['gazeR']:.2f} | "
              f"{d['nose']:+.2f}/{d['mouth']:+.2f}/{d['fw']:+.2f}/{d['fh']:+.2f} | "
              f"{', '.join(fl) if fl else '-'}")
        results[s] = {"src": ps, "fin": pt, "delta": d, "flags": fl, "source_file": src_rel}
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1, default=float)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
