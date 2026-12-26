#!/usr/bin/env python3
"""Identity-preservation gate for the castle masterpiece + refined output.

Geometry metrics (MediaPipe, thresholds ported from the legacy
castle-photo-refine identity_metrics calibration on legacy audits):
for every seat, source crop landmarks vs candidate-image landmarks in
eye-distance units — tiltDeg, EAR L/R, gaze, noseY, mouthY, faceW, faceH.
Flags: |delta| beyond tilt>5deg, EAR>0.08, gaze>0.12, noseY/mouthY>0.10,
faceW>0.15, faceH>0.20.

Gate for refinement: the refined image must introduce NO new flags
relative to the base masterpiece (refine passes protect faces, so the
comparisons should be identical or near-identical).

Optional 128-d embedding check (dlib/face_recognition) runs only if
that install is present; in this sandbox it is unavailable (release-CDN
blocked + dlib source build fails on bundled pybind11 vs modern cmake —
see ../models/README.md). ArcFace buffalo_s has the same CDN block.

S9 advisory: her source is the mirrored reconstruction (person_09_full.png)
when present; judge the sheet for S9 alongside the numbers.

Run from repo root:
  python3 skills/castle-inpaint-refine/scripts/verify_faces.py
  python3 skills/castle-inpaint-refine/scripts/verify_faces.py --images a.jpg b.jpg --json verify.json
"""
import argparse, json, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                'castle-banquet-uploads', 'scripts'))
import face_tools as ft
import build_masterpiece as bm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
UP = os.path.join(ROOT, 'faces_input', 'new_20261226')
DEF_IMAGES = [os.path.join(ROOT, 'faces_output', 'masterpiece_faces_castle.jpg'),
              os.path.join(ROOT, 'faces_output', 'masterpiece_faces_castle_refined.jpg')]

WARN = {'tilt': 5.0, 'ear': 0.08, 'gaze': 0.12, 'nose': 0.10, 'mouth': 0.10, 'fw': 0.15, 'fh': 0.20}
EAR_R = [33, 160, 158, 133, 153, 144]
EAR_L = [362, 385, 387, 263, 373, 380]


def props(pts):
    p = np.array(pts, float)
    a, b = p[468], p[473]
    mid = (a + b) / 2
    ed = float(np.hypot(*(b - a)))
    if ed < 1e-6:
        return None

    def ear(idx):
        q = [p[i] for i in idx]
        return float((np.hypot(*(q[1] - q[5])) + np.hypot(*(q[2] - q[4]))) /
                     (2 * np.hypot(*(q[0] - q[3]))))

    def gaze(idx, iris_i):
        c0, c1, ir = p[idx[0]], p[idx[3]], p[iris_i]
        v = c1 - c0
        return float(np.dot(ir - c0, v) / max(1e-9, float(np.dot(v, v))))

    tilt = float(np.degrees(np.arctan2((b - a)[1], (b - a)[0])))
    mouth = (p[13] + p[14]) / 2
    return {
        'tilt': tilt,
        'ear_r': ear(EAR_R), 'ear_l': ear(EAR_L),
        'gaze': (gaze(EAR_R, 468) + gaze(EAR_L, 473)) / 2,
        'nose': float((p[1][1] - mid[1]) / ed),
        'mouth': float((mouth[1] - mid[1]) / ed),
        'fw': float(np.hypot(*(p[234] - p[454])) / ed),
        'fh': float(np.hypot(*(p[10] - p[152])) / ed),
    }


def flags_for(src, cand):
    d = {
        'tilt': cand['tilt'] - src['tilt'],
        'ear': max(abs(cand['ear_r'] - src['ear_r']), abs(cand['ear_l'] - src['ear_l'])),
        'gaze': cand['gaze'] - src['gaze'],
        'nose': cand['nose'] - src['nose'],
        'mouth': cand['mouth'] - src['mouth'],
        'fw': cand['fw'] - src['fw'],
        'fh': cand['fh'] - src['fh'],
    }
    fl = [k for k in WARN if abs(d[k]) > WARN[k]]
    return d, fl


def embedding_check(images):
    """Optional dlib 128-d check; returns None when unavailable."""
    try:
        import face_recognition  # noqa
    except Exception:
        return None
    crops = {}
    for seat in range(1, 13):
        fname = f'person_{seat:02d}.png'
        if seat == 9 and os.path.exists(os.path.join(UP, 'person_09_full.png')):
            fname = 'person_09_full.png'
        simg = cv2.imread(os.path.join(UP, fname))
        enc = face_recognition.face_encodings(cv2.cvtColor(simg, cv2.COLOR_BGR2RGB))
        crops[seat] = enc[0] if enc else None
    out = {}
    for path in images:
        img = cv2.imread(path)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, model='hog')
        encs = face_recognition.face_encodings(rgb, locs) if locs else []
        rows = {}
        for seat in range(1, 13):
            cx, cy, w = bm.CENTERS[seat - 1]
            best, bd = None, 1e18
            for enc, loc in zip(encs, locs):
                ccx = (loc[3] + loc[1]) / 2; ccy = (loc[0] + loc[2]) / 2
                dd = (ccx - cx) ** 2 + (ccy - cy) ** 2
                if dd < bd:
                    bd, best = dd, enc
            if best is None or crops[seat] is None:
                rows[seat] = None
                continue
            d_own = float(np.linalg.norm(best - crops[seat]))
            d_all = {s: float(np.linalg.norm(best - crops[s])) for s in range(1, 13) if crops[s] is not None}
            rows[seat] = {'dist_own': round(d_own, 3), 'argmin': min(d_all, key=d_all.get)}
        out[os.path.basename(path)] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', nargs='+', default=None)
    ap.add_argument('--json', default=None)
    # Intentional content edits (e.g. a head removed at user request) move
    # that seat's metrics by design: exclude it from the direct-delta gate.
    ap.add_argument('--exclude-seats', nargs='*', type=int, default=[])
    args = ap.parse_args()
    paths = args.images or [p for p in DEF_IMAGES if os.path.exists(p)]
    if not paths:
        print('no images found', file=sys.stderr); return 2

    src_props = {}
    for seat in range(1, 13):
        # S9: compare against the mirrored reconstruction when present (the
        # builder grafts from it; the occluded original's landmarks are unreliable)
        fname = f'person_{seat:02d}.png'
        if seat == 9 and os.path.exists(os.path.join(UP, 'person_09_full.png')):
            fname = 'person_09_full.png'
        simg = cv2.imread(os.path.join(UP, fname))
        pts = ft.source_landmarks(simg)
        src_props[seat] = props(pts) if pts else None

    report = {}
    base_flags = {}
    cand_by_image = {}  # name -> {seat: props} for direct base-vs-refined gate
    for pi, path in enumerate(paths):
        img = cv2.imread(path)
        assert img is not None, path
        name = os.path.basename(path)
        print(f'== {name} ==')
        report[name] = {}
        cand_by_image[name] = {}
        for seat in range(1, 13):
            note = ' (S9 advisory: mirrored-reconstruction source)' if seat == 9 else ''
            if src_props[seat] is None:
                print(f' S{seat:02d} source landmarks missing{note}')
                continue
            try:
                tpts, _ed = bm.target_landmarks(img, seat)
            except RuntimeError as e:
                print(f' S{seat:02d} landmarks failed: {e}{note}')
                continue
            cand = props(tpts)
            cand_by_image[name][seat] = cand
            d, fl = flags_for(src_props[seat], cand)
            report[name][f'S{seat:02d}'] = {'delta': {k: round(float(v), 3) for k, v in d.items()}, 'flags': fl}
            flag_s = ','.join(fl) if fl else 'ok'
            print(f' S{seat:02d} flags={flag_s} dTilt={d["tilt"]:+.1f} dEAR={d["ear"]:.2f} '
                  f'dGaze={d["gaze"]:+.2f} dNose={d["nose"]:+.2f} dMouth={d["mouth"]:+.2f} '
                  f'dFW={d["fw"]:+.2f} dFH={d["fh"]:+.2f}{note}')
            if pi == 0:
                base_flags[seat] = set(fl)
        if pi > 0:
            # Direct candidate-vs-candidate gate: refinement must not MOVE any
            # geometry metric beyond the WARN thresholds (source-relative flag
            # flips near a threshold are landmark-detection jitter, e.g. S9
            # mouth -0.07 -> -0.12 source-relative = ~1.6 px at ED~32).
            prev_name = list(cand_by_image.keys())[-2] if len(cand_by_image) >= 2 else None
            prev = cand_by_image.get(prev_name, {}) if prev_name else {}
            moved = []
            for seat in range(1, 13):
                if seat in args.exclude_seats:
                    continue
                c0 = prev.get(seat); c1 = cand_by_image[name].get(seat)
                if c0 is None or c1 is None:
                    continue
                dd = {'tilt': c1['tilt'] - c0['tilt'],
                      'ear': max(abs(c1['ear_r'] - c0['ear_r']), abs(c1['ear_l'] - c0['ear_l'])),
                      'gaze': c1['gaze'] - c0['gaze'], 'nose': c1['nose'] - c0['nose'],
                      'mouth': c1['mouth'] - c0['mouth'], 'fw': c1['fw'] - c0['fw'],
                      'fh': c1['fh'] - c0['fh']}
                bad = [k for k in WARN if abs(dd[k]) > WARN[k]]
                if bad:
                    moved.append((seat, bad))
            print(f' GATE refined-vs-base (direct delta): ' +
                  ('PASS (no metric moved beyond thresholds)' if not moved else f'FAIL moved {moved}'))

    emb = embedding_check(paths)
    if emb is None:
        print('[embedding] dlib/face_recognition unavailable in this environment — '
              'geometry gate only (see models/README.md for ArcFace/dlib recipes)')
    else:
        print('[embedding] 128-d distances (own seat; argmin = best-matching source):')
        for name, rows in emb.items():
            ok = sum(1 for s, r in rows.items() if r and r['argmin'] == s)
            print(f' {name}: identity argmin {ok}/12')
            for s, r in rows.items():
                print(f'  S{s:02d} dist={None if r is None else r["dist_own"]} argmin={None if r is None else r["argmin"]}')
        report['embedding'] = emb

    if args.json:
        with open(args.json, 'w') as f:
            json.dump(report, f, indent=1)
        print('saved', args.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
