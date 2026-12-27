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


def align112_at(img, centre_xy, box):
    """5-point alignment locked to the face nearest centre_xy (mesh_roi)."""
    pts, info = cal.ft.mesh_roi(img, centre_xy[0], centre_xy[1], box)
    if pts is None:
        return None, 'NO_MESH_ROI'
    if len(pts) < 474:
        return None, 'NO_IRIS'
    irises = sorted([pts[468], pts[473]], key=lambda p: p[0])
    mouth = sorted([pts[61], pts[291]], key=lambda p: p[0])
    src = np.array([irises[0], irises[1], pts[1], mouth[0], mouth[1]],
                   np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, cal.TEMPLATE)
    if M is None:
        return None, 'BAD_AFFINE'
    return cv2.warpAffine(img, M, (112, 112)), 'OK'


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
        fin_al, fin_why = align112_at(crop, centre, _fh * slotf)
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
        else:
            a_lab = 'A+' if (a_cos is not None and a_cos >= THR_ARC) \
                else ('A-' if a_cos is not None else 'A?')
            d_lab = 'D+' if (d_cos is not None and d_cos >= THR_DLIB) \
                else ('D-' if d_cos is not None else 'D?')
            q = a_lab + d_lab
        quads.setdefault(q, []).append(n)
        rows[n] = {'arc_cos': a_cos, 'dlib_cos': d_cos, 'quad': q,
                   'raw_align': raw_why, 'fin_align': fin_why,
                   'crop_shape': list(crop.shape)}
        print(f'p{n:02d} arc_final_vs_raw='
              f'{a_cos if a_cos is None else round(a_cos, 3)} '
              f'dlib_final_vs_raw='
              f'{d_cos if d_cos is None else round(d_cos, 3)} quad={q}'
              f' fin_align={fin_why}')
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
                'note': 'finals extracted centre-guided (mesh_roi); '
                        'p09 NO_PAIR (raw ref = occluding neighbour)'}
    out = os.path.join(ROOT, 'faces_output',
                       f'arcface_gate_manifest_{run_id}.json')
    with open(out, 'w') as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(f'[arcgate] manifest -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
