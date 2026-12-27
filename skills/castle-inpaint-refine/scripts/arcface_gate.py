#!/usr/bin/env python3
"""ArcFace step-4 identity gate for FINAL hall faces (four-quadrant vs dlib).

Calibration (arcface_calibrate.py, run 20261227T054146Z_3092) produced a
cfg-bound threshold: 0.358 for cfg ('BGR', 'range255') embeddings
(genuine min .486 vs impostor max .231, separable_gap). This script
validates that threshold on the operative finals: per person, cosine of
(final slot face vs raw person_NN.png) under the calibrated cfg, plus
the dlib cosine on the SAME slot crop (replicated gate extraction),
reported as quadrants A/D against 0.358 / 0.85.

Extraction defect found by step-4 (2026-12-27): arcface_calibrate's
align112 uses source_landmarks (max_num_faces=1, no centre guidance);
on crowded final crops MediaPipe locks a NEIGHBOUR face (p02 crop:
iris 192px from slot centre -> cos -0.123; p10: 158px -> 0.010, while
dlib, which picks the rect nearest the slot centre, read .981/.952).
Finals are therefore extracted here with face_tools.mesh_roi
(iris-mid nearest the slot centre). Calibration crops are single-face
dominant, so the calibration itself is unaffected and is NOT rerun.

p09 stays NO_PAIR: her raw crop's mesh locks the occluding neighbour,
so no independent reference embedding exists (cos ~0 either way);
reported A-/D? informationally, never promoted.

Fail-closed ROI guardrail (audit 2026-12-27): nearest-to-centre is a
heuristic, not a guarantee — a partially visible neighbour can still
be the nearest detection. Every seat therefore logs the chosen face's
distance to the slot centre (px and in inter-eye-distance units) and
the second-nearest face's distance in the same ROI; candidates beyond
ROI_MAX_RATIO x eye_dist are LOW_CONF_ROI and a second face within
ROI_AMBIG_MARGIN x eye_dist of the best is AMBIGUOUS. Either verdict
overrides the quadrant (never silently A+) while the cosine is still
printed for inspection. Correct locks measured ratio 0.48-0.61;
observed neighbour locks were 158-192px ~ 2.2x eye_dist. Threshold
transfer through this extraction path was stress-tested separately
(finals-path impostors, 110 directed pairs: max 0.246, 0 crossings
of 0.358) — see defect-log.

Writes a JSON manifest per run (raw-manifest-every-run) and prints the
quadrant table (archive stdout separately, per archive policy).
"""
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                    '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'skills',
                                'castle-banquet-uploads', 'scripts'))
_spec = importlib.util.spec_from_file_location(
    'arcface_calibrate',
    os.path.join(ROOT, 'skills', 'castle-inpaint-refine', 'scripts',
                 'arcface_calibrate.py'))
cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cal)

import cv2
import numpy as np
import seat_receding_hall as srh

CFG = ('BGR', 'range255')          # calibrated cfg (run ...3092)
THR_ARC = 0.358                    # separable_gap midpoint .231...486
THR_DLIB = 0.85                    # operative dlib PASS threshold
NO_PAIR = {9}                      # raw reference invalid (occluded)
ROI_MAX_RATIO = 1.0                # dist > 1.0*eye_dist -> LOW_CONF_ROI
ROI_AMBIG_MARGIN = 0.5             # 2nd face within dist+0.5*eye -> AMBIGUOUS


def roi_verdict(dist, eye_dist, second_dist=None):
    """Fail-closed ROI acceptance: 'OK' | 'LOW_CONF_ROI' | 'AMBIGUOUS'."""
    if dist is None or eye_dist is None or eye_dist <= 0:
        return 'LOW_CONF_ROI'
    if dist > ROI_MAX_RATIO * eye_dist:
        return 'LOW_CONF_ROI'
    if second_dist is not None \
            and second_dist <= dist + ROI_AMBIG_MARGIN * eye_dist:
        return 'AMBIGUOUS'
    return 'OK'


def roi_candidates(img, cx, cy, box, pad=0.35, up=3):
    """All faces in the mesh_roi ROI as sorted (dist, eye_dist) list.

    Mirrors face_tools.mesh_roi geometry exactly (same ROI, same
    3x-upscaled multi-face mesh) so best/second distances describe
    the identical candidate set mesh_roi chose from."""
    H, W = img.shape[:2]
    half = box / 2 + box * pad
    x0 = max(0, int(cx - half)); y0 = max(0, int(cy - half))
    x1 = min(W, int(cx + half)); y1 = min(H, int(cy + half))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    big = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    r = cal.ft._fm_multi.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return []
    hb, bw = big.shape[:2]
    out = []
    for lm in r.multi_face_landmarks:
        if len(lm.landmark) < 474:
            continue
        a = np.array([lm.landmark[468].x * bw / up + x0,
                      lm.landmark[468].y * hb / up + y0], float)
        b = np.array([lm.landmark[473].x * bw / up + x0,
                      lm.landmark[473].y * hb / up + y0], float)
        mid = (a + b) / 2
        d = float(np.hypot(mid[0] - cx, mid[1] - cy))
        out.append((d, float(np.hypot(*(b - a)))))
    return sorted(out)


def align112_at(img, centre_xy, box):
    """5-point alignment locked to the face nearest centre_xy (mesh_roi).

    Returns (aligned_or_None, reason, roi_info) where roi_info is
    (dist, eye_dist, second_dist, verdict) for the chosen face."""
    pts, info = cal.ft.mesh_roi(img, centre_xy[0], centre_xy[1], box)
    if pts is None:
        return None, 'NO_MESH_ROI', None
    if len(pts) < 474:
        return None, 'NO_IRIS', None
    cands = roi_candidates(img, centre_xy[0], centre_xy[1], box)
    dist, eye_dist = info[0], info[3]
    second = cands[1][0] if len(cands) > 1 else None
    roi_info = (dist, eye_dist, second, roi_verdict(dist, eye_dist, second))
    irises = sorted([pts[468], pts[473]], key=lambda p: p[0])
    mouth = sorted([pts[61], pts[291]], key=lambda p: p[0])
    src = np.array([irises[0], irises[1], pts[1], mouth[0], mouth[1]],
                   np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, cal.TEMPLATE)
    if M is None:
        return None, 'BAD_AFFINE', roi_info
    return cv2.warpAffine(img, M, (112, 112)), 'OK', roi_info


def main():
    final_path = sys.argv[1] if len(sys.argv) > 1 else srh.OUT
    # provenance gate (same as calibration): refuse unpinned bytes
    sha = hashlib.sha256(open(cal.MODEL, 'rb').read()).hexdigest()
    size = os.path.getsize(cal.MODEL)
    if size != cal.EXPECT_SIZE or sha != cal.EXPECT_SHA:
        print(f'[arcgate] PROVENANCE FAIL size={size} sha={sha[:16]}... '
              '— aborting')
        return 2
    print('[arcgate] provenance OK (sha256 == publisher oid)')
    arc = cal.ArcFace()

    emb_dlib = None
    try:
        import identity_embeddings as ie
        emb_dlib = ie.Embedder()
    except Exception as e:
        ie = None
        print(f'[arcgate] dlib unavailable ({type(e).__name__}: {e}) — '
              'quadrants will read D?')

    final_img = cv2.imread(final_path)
    assert final_img is not None, final_path
    slotf = final_img.shape[1] / 1792.0
    print(f'[arcgate] final={final_path} shape={final_img.shape} '
          f'slotf={slotf} cfg={CFG} thr_arc={THR_ARC} thr_dlib={THR_DLIB}')

    rows = {}
    quads = {}
    for n in range(1, 13):
        sb = cv2.imread(os.path.join(cal.UP, f'person_{n:02d}.png'))
        raw_al, raw_why = cal.align112(sb)
        e_raw = (arc.embed_aligned(raw_al, CFG)
                 if raw_al is not None else None)
        s = next(x for x in srh.SLOTS if x[0] == n)
        _, _fcx, _fcy, _fh = s[0], s[1], s[2], s[3]
        fcx, fcy = int(_fcx * slotf), int(_fcy * slotf)
        half = int(_fh * slotf * 1.3)
        _x0, _y0 = max(0, fcx - half), max(0, fcy - half)
        crop = final_img[_y0:fcy + half, _x0:fcx + half]
        centre = (fcx - _x0, fcy - _y0)
        fin_al, fin_why, roi_info = align112_at(crop, centre,
                                                _fh * slotf)
        roi_dist, roi_eye, roi_second, verdict = roi_info \
            if roi_info else (None, None, None, 'LOW_CONF_ROI')
        a_cos = None
        if e_raw is not None and fin_al is not None:
            a_cos = cal.cos(e_raw, arc.embed_aligned(fin_al, CFG))

        d_cos = None
        if emb_dlib is not None and sb is not None and crop.size:
            ps = ie.mesh_full(sb)
            d_raw = emb_dlib.embed(sb, ie.iris_centre(ps))
            _fx = 3.0 if _fh * slotf < 120 else 1.0
            up = cv2.resize(crop, None, fx=_fx, fy=_fx,
                            interpolation=cv2.INTER_CUBIC)
            _ctr = (centre[0] * _fx, centre[1] * _fx)
            d_cos = ie.cos(d_raw, emb_dlib.embed(up, _ctr))

        if n in NO_PAIR:
            q = 'NO_PAIR'
        elif verdict != 'OK':
            q = verdict  # fail-closed: never A+ on a rejected ROI
        else:
            a_lab = 'A+' if (a_cos is not None and a_cos >= THR_ARC) \
                else ('A-' if a_cos is not None else 'A?')
            d_lab = 'D+' if (d_cos is not None and d_cos >= THR_DLIB) \
                else ('D-' if d_cos is not None else 'D?')
            q = a_lab + d_lab
        quads.setdefault(q, []).append(n)
        rows[n] = {'arc_cos': a_cos, 'dlib_cos': d_cos, 'quad': q,
                   'raw_align': raw_why, 'fin_align': fin_why,
                   'crop_shape': list(crop.shape),
                   'roi_dist': roi_dist, 'roi_eye_dist': roi_eye,
                   'roi_ratio': (roi_dist / roi_eye
                                 if roi_eye else None),
                   'roi_second_dist': roi_second, 'roi_verdict': verdict}
        print(f'p{n:02d} arc_final_vs_raw='
              f'{a_cos if a_cos is None else round(a_cos, 3)} '
              f'dlib_final_vs_raw='
              f'{d_cos if d_cos is None else round(d_cos, 3)} quad={q}'
              f' fin_align={fin_why} roi_dist='
              f'{roi_dist if roi_dist is None else round(roi_dist, 1)}px '
              f'eye={roi_eye if roi_eye is None else round(roi_eye, 1)}px '
              f'second={roi_second if roi_second is None else round(roi_second, 1)} '
              f'verdict={verdict}')
    print(f'[arcgate] quadrants={quads}')
    measurable = [n for n in range(1, 13) if n not in NO_PAIR]
    agree = quads.get('A+D+', [])
    print(f'[arcgate] agreement: A+D+ on {len(agree)}/{len(measurable)} '
          f'measurable seats; disagreements: '
          f'{ {k: v for k, v in quads.items() if k != "A+D+"} }')

    run_id = (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
              + f'_{os.getpid()}')
    manifest = {'run_id': run_id, 'final_path': final_path,
                'cfg': str(CFG), 'thr_arc': THR_ARC, 'thr_dlib': THR_DLIB,
                'model_sha256': sha, 'model_size': size,
                'model_info': arc.manifest_info,
                'rows': {str(k): v for k, v in rows.items()},
                'quadrants': quads,
                'note': 'finals extracted centre-guided (mesh_roi) with '
                        'fail-closed ROI guardrail (dist/eye_dist logged; '
                        'LOW_CONF_ROI > 1.0x eye, AMBIGUOUS if 2nd face '
                        'within dist+0.5*eye); p09 NO_PAIR (raw ref = '
                        'occluding neighbour)'}
    out = os.path.join(ROOT, 'faces_output',
                       f'arcface_gate_manifest_{run_id}.json')
    with open(out, 'w') as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(f'[arcgate] manifest -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
