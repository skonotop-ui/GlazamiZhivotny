#!/usr/bin/env python3
"""P1 guarded candidate: p04 (slot 04) soft-alpha cutout via narrow-trimap PyMatting.

Baseline = production bust_cutout(4, side_dir=+1) on
faces_input/new_20261226/person_04_regen1500.jpg (binary selfie alpha,
ellipse-union restriction, fill_holes, MORPH_CLOSE k~35, erode3).

Candidate changes ONLY the alpha path; RGB pixels are never touched:
  raw MediaPipe soft selfie -> main component (on >0.5) -> ellipse-union
  restriction + fill_holes (same geometry as production) -> trimap from the
  restricted component (fg = erode5, dilated band = dilate11) ->
  estimate_alpha_knn -> soft union clip (Gaussian sigma 2 on the union edge).
  NO closing/erode binarization. Neighbour clips: none needed (gen bust for p04,
  same as production).

Modes:
  cutout   source-level metrics + alone-on-dark sheet (no seating)
  seat     control reseat + candidate reseat via seat_receding_hall.main()
           with an explicit cutout_impl dispatch (soft for n==4 only,
           production B.bust_cutout otherwise); seater constants,
           warp, table-edge clip and p04 guard unchanged. Outputs are
           seater-only (pre-polish chain) — promotion still requires the
           full chain rebuild + ArcFace gate (P2).
  compare  diff confinement + face-oval invariance + seated sheet

Run: PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 faces_output/crop_person03/p04_soft_candidate.py <mode>
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = os.path.join(ROOT, 'skills', 'castle-banquet-uploads', 'scripts')
sys.path.insert(0, SCRIPTS)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import face_tools as ft  # noqa: E402
import build_masterpiece as B  # noqa: E402


SRC = os.path.join(ROOT, 'faces_input', 'new_20261226', 'person_04_regen1500.jpg')
SIDE_DIR = 1  # SLOTS p04 entry (4, 598, 582, 78, 'L', 1)
OUTDIR = HERE
CANON = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg')
CONTROL_JPG = '/tmp/cropwork/p04_control_reseat.jpg'
CAND_JPG = os.path.join(OUTDIR, 'masterpiece_hall_p04soft_cand_v18.jpg')

_soft_cache = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ellipse_union(H, W, cx, cy, faceW, faceH, chin):
    """Same head+torso ellipse union as production bust_cutout for a pose/side bust."""
    ell_h = np.zeros((H, W), np.uint8)
    cv2.ellipse(ell_h, (int(cx), int(cy)), (int(1.35 * faceW), int(2.00 * faceH)), 0, 0, 360, 255, -1)
    torso_cy = chin + (H - chin) * 0.55
    ell_t = np.zeros((H, W), np.uint8)
    _tcx = int(cx + SIDE_DIR * 0.35 * faceW)
    cv2.ellipse(ell_t, (_tcx, int(torso_cy)), (int(1.65 * faceW), int((H - chin) * 0.65)), 0, 0, 360, 255, -1)
    return cv2.dilate(np.maximum(ell_h, ell_t), np.ones((15, 15), np.uint8))


def soft_alpha_full(im):
    """Return (alpha float32 full-size, info) for the candidate path. Cached per im id/size."""
    key = (im.shape, float(im[0, 0, 0]))
    if key in _soft_cache:
        return _soft_cache[key]
    from pymatting.alpha import estimate_alpha_knn
    H, W = im.shape[:2]
    pts = ft.source_landmarks(im)
    assert pts is not None
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    cx, cy = float(ov[:, 0].mean()), float(ov[:, 1].mean())
    faceW = float(ov[:, 0].max() - ov[:, 0].min())
    faceH = float(ov[:, 1].max() - ov[:, 1].min())
    chin = float(ov[:, 1].max())
    r = ft._selfie.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    soft = np.clip(np.asarray(r.segmentation_mask, dtype=np.float32), 0, 1)
    mbin = (soft > 0.5).astype(np.uint8) * 255
    comp = ft.component_containing(mbin, cx, cy)
    union = ellipse_union(H, W, cx, cy, faceW, faceH, chin)
    comp_r = comp.copy()
    comp_r[union == 0] = 0
    comp_r = ft.fill_holes(comp_r)
    ys, xs = np.where(comp_r > 0)
    pad = 40
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(W, int(xs.max()) + pad), min(H, int(ys.max()) + pad)
    crop = im[y0:y1, x0:x1]
    mc = comp_r[y0:y1, x0:x1]
    fg = cv2.erode(mc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dil = cv2.dilate(mc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    trimap = np.full(mc.shape, 0.5, np.float32)
    trimap[dil == 0] = 0.0
    trimap[fg > 0] = 1.0
    t0 = time.time()
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ac = np.clip(estimate_alpha_knn(rgb, trimap), 0, 1).astype(np.float32)
    ac[dil == 0] = 0.0
    ac[fg > 0] = 1.0
    knn_s = time.time() - t0
    alpha = np.zeros((H, W), np.float32)
    alpha[y0:y1, x0:x1] = ac
    union_soft = np.clip(cv2.GaussianBlur((union > 0).astype(np.float32), (0, 0), 2.0), 0, 1)
    alpha *= union_soft
    info = {
        'crop_box_xyxy': [int(x0), int(y0), int(x1), int(y1)],
        'trimap_fg': round(float(np.mean(trimap == 1)), 4),
        'trimap_unk': round(float(np.mean(trimap == 0.5)), 4),
        'trimap_bg': round(float(np.mean(trimap == 0)), 4),
        'knn_seconds': round(knn_s, 1),
        'soft_selfie_mean': round(float(soft.mean()), 4),
    }
    _soft_cache[key] = (alpha, info)
    return alpha, info


_binbounds_cache = {}


def binary_bounds(im):
    """(x0, y0, x1, y1) of the production binary cutout slice in full-size coords (cached)."""
    key = (im.shape, float(im[0, 0, 0]))
    if key not in _binbounds_cache:
        cut, _m = B.bust_cutout(4, SIDE_DIR)
        _min, _max, loc, _ = cv2.minMaxLoc(cv2.matchTemplate(im, cut, cv2.TM_SQDIFF))
        _binbounds_cache[key] = (int(loc[0]), int(loc[1]),
                                 int(loc[0]) + cut.shape[1], int(loc[1]) + cut.shape[0])
    return _binbounds_cache[key]


def soft_cutout(n, side_dir=0):
    assert n == 4 and side_dir == SIDE_DIR, (n, side_dir)
    im = cv2.imread(SRC)
    assert im is not None, SRC
    alpha, _info = soft_alpha_full(im)
    # Crop to the PRODUCTION binary bounds: identical RGB framing makes the
    # seater's source_landmarks(cut) and placement bit-identical to control
    # (measured: free alpha>0.05 bounds shifted the seated face by 1-2 px).
    # Soft alpha outside the binary bbox is a <=6px fringe and is clipped.
    x0, y0, x1, y1 = binary_bounds(im)
    cut = im[y0:y1, x0:x1].copy()
    m = np.round(np.clip(alpha[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
    return cut, m


def alpha_metrics(a, name):
    """ab2 definitions on a full-size float alpha in [0,1]."""
    m05 = (a > 0.5).astype(np.uint8)
    semi = float(np.mean((a > 0.05) & (a < 0.95)))
    dil15 = cv2.dilate(m05, np.ones((31, 31), np.uint8))
    dil3 = cv2.dilate(m05, np.ones((7, 7), np.uint8))
    outer = (dil15 > 0) & (dil3 == 0)
    ero15 = cv2.erode(m05, np.ones((31, 31), np.uint8))
    ero3 = cv2.erode(m05, np.ones((7, 7), np.uint8))
    inner = (ero3 > 0) & (ero15 == 0)
    out = {
        'name': name,
        'semi': round(semi, 4),
        'outer_halo': round(float(a[outer].mean()), 4),
        'inner_eaten': round(float(1 - a[inner].mean()), 4),
        'fg05': round(float(np.mean(a > 0.5)), 4),
    }
    print(f"{name}: semi={out['semi']:.4f} outer_halo={out['outer_halo']:.4f} "
          f"inner_eaten={out['inner_eaten']:.4f} fg05={out['fg05']:.4f}")
    return out


def binary_alpha_full(im):
    """Production bust_cutout(4,1) alpha placed back into full-size coords (exact slice match)."""
    cut, m = B.bust_cutout(4, SIDE_DIR)
    res = cv2.matchTemplate(im, cut, cv2.TM_SQDIFF)
    _, _, loc, _ = cv2.minMaxLoc(res)
    a = np.zeros(im.shape[:2], np.float32)
    x0, y0 = loc
    a[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m.astype(np.float32) / 255.0
    return a, cut.shape


def raw_soft_restricted(im, alpha_soft_comp):
    return alpha_soft_comp


def tile(t, title):
    s = np.full((34, t.shape[1], 3), 30, np.uint8)
    cv2.putText(s, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return np.vstack([s, t])


def mode_cutout():
    im = cv2.imread(SRC)
    assert im is not None, SRC
    a_bin, bin_shape = binary_alpha_full(im)
    a_soft, info = soft_alpha_full(im)
    # raw soft selfie restricted to the same component+union, for reference
    pts = ft.source_landmarks(im)
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    cx, cy = float(ov[:, 0].mean()), float(ov[:, 1].mean())
    r = ft._selfie.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    soft_raw = np.clip(np.asarray(r.segmentation_mask, dtype=np.float32), 0, 1)
    mbin = (soft_raw > 0.5).astype(np.uint8) * 255
    comp = ft.component_containing(mbin, cx, cy)
    union = ellipse_union(im.shape[0], im.shape[1], cx, cy,
                           float(ov[:, 0].max() - ov[:, 0].min()),
                           float(ov[:, 1].max() - ov[:, 1].min()), float(ov[:, 1].max()))
    a_raw = soft_raw.copy()
    a_raw[comp == 0] = 0
    a_raw[union == 0] = 0
    mets = [alpha_metrics(a_bin, 'binary production (control)'),
            alpha_metrics(a_raw, 'soft selfie raw (restricted)'),
            alpha_metrics(a_soft, 'SOFT+PyMatting narrow (candidate)')]
    soft_cut, _m = soft_cutout(4, SIDE_DIR)
    print('binary cutout shape', bin_shape, 'soft cutout shape', soft_cut.shape)
    print('trimap/crop info', info)
    # alone-on-dark sheet over the union bbox of the two alphas (>0.05)
    both = (a_bin > 0.05) | (a_soft > 0.05)
    ys, xs = np.where(both)
    pad = 20
    y0, y1 = max(0, int(ys.min()) - pad), min(im.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(im.shape[1], int(xs.max()) + pad)

    def comp(a):
        bg = np.full_like(im, 28)
        c = np.clip(im * a[:, :, None] + bg * (1 - a[:, :, None]), 0, 255).astype(np.uint8)
        return c[y0:y1, x0:x1]

    sheet = np.hstack([tile(comp(a_bin), 'BINARY production'),
                       tile(comp(a_raw), 'SOFT raw'),
                       tile(comp(a_soft), 'SOFT+PyMatting cand')])
    sheet_path = os.path.join(OUTDIR, 'p04_soft_vs_binary_sheet.png')
    cv2.imwrite(sheet_path, sheet)
    manifest = {
        'source': os.path.relpath(SRC, ROOT),
        'side_dir': SIDE_DIR,
        'info': info,
        'binary_cutout_shape': list(bin_shape),
        'soft_cutout_shape': list(soft_cut.shape),
        'metrics_full_frame': mets,
        'sheet': os.path.relpath(sheet_path, ROOT),
        'thresholds': {'outer_halo_max': 0.01, 'inner_eaten_max': 0.01},
        'pass_source_metrics': bool(mets[2]['outer_halo'] <= 0.01 and mets[2]['inner_eaten'] <= 0.01),
    }
    mpath = os.path.join(OUTDIR, 'p04_soft_cutout_manifest.json')
    with open(mpath, 'w') as f:
        json.dump(manifest, f, indent=2)
    print('saved', sheet_path)
    print('saved', mpath)
    print('PASS_SOURCE_METRICS', manifest['pass_source_metrics'])
    return manifest


def dispatch_soft_p04(n, side_dir=0):
    """Explicit cutout dispatch for the candidate seat: soft alpha for p04,
    production bust_cutout for every other slot. Passed as
    seat_receding_hall.main(cutout_impl=...) — no monkeypatching."""
    if n == 4:
        return soft_cutout(n, side_dir)
    return B.bust_cutout(n, side_dir)


def run_seat(out_path, use_soft):
    import seat_receding_hall as S
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    S.main(cutout_impl=dispatch_soft_p04 if use_soft else B.bust_cutout,
           out_path=out_path)
    return out_path


def mode_seat():
    print('[seat] CONTROL reseat (production bust_cutout, all slots)')
    run_seat(CONTROL_JPG, use_soft=False)
    print('[seat] CANDIDATE reseat (soft alpha for p04 only)')
    run_seat(CAND_JPG, use_soft=True)
    print('control sha256', sha256(CONTROL_JPG))
    print('candidate sha256', sha256(CAND_JPG))


def diff_stats(a_img, b_img, thr=3):
    d = np.abs(a_img.astype(int) - b_img.astype(int)).max(axis=2)
    mask = d > thr
    out = {'pct_gt_thr': round(float(mask.mean() * 100), 4), 'maxdiff': int(d.max())}
    if mask.any():
        ys, xs = np.where(mask)
        out['bbox_xyxy'] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return out, d


def mode_compare():
    canon = cv2.imread(CANON)
    ctrl = cv2.imread(CONTROL_JPG)
    cand = cv2.imread(CAND_JPG)
    assert canon is not None and ctrl is not None and cand is not None
    st_cc, _ = diff_stats(cand, ctrl)
    st_kc, d_kc = diff_stats(ctrl, canon, thr=8)
    print('candidate vs control(seater-only):', st_cc)
    print('control vs canon v16 (polish chain delta, thr8):', st_kc)
    # face-oval invariance inside slot04 face ellipse (centre 598,582; rx .42fh, ry .50fh; fh=78)
    yy, xx = np.mgrid[0:cand.shape[0], 0:cand.shape[1]]
    oval = ((xx - 598) / (0.42 * 78)) ** 2 + ((yy - 582) / (0.50 * 78)) ** 2 <= 1.0
    face_max = int(np.abs(cand.astype(int) - ctrl.astype(int))[oval].max())
    print('slot04 face-oval interior maxdiff cand-vs-control:', face_max)
    # seated sheet: slot04 zone from canon / control / candidate + diff mask
    zx0, zx1, zy0, zy1 = 440, 760, 420, 860

    def reg(im):
        return im[zy0:zy1, zx0:zx1]

    d = np.abs(cand.astype(int) - ctrl.astype(int)).max(axis=2)
    dmask = np.clip(d * 6, 0, 255).astype(np.uint8)
    dvis = cv2.cvtColor(dmask, cv2.COLOR_GRAY2BGR)[zy0:zy1, zx0:zx1]
    sheet = np.vstack([tile(reg(canon), 'canon v16'),
                       tile(reg(ctrl), 'CONTROL seater-only'),
                       tile(reg(cand), 'CANDIDATE soft'),
                       tile(dvis, 'diff x6')])
    sheet_path = os.path.join(OUTDIR, 'p04_seated_sheet.png')
    cv2.imwrite(sheet_path, sheet)
    bb = st_cc.get('bbox_xyxy')
    in_zone = bool(bb and bb[0] >= 430 and bb[1] >= 350 and bb[2] <= 770 and bb[3] <= 880)
    manifest = {
        'canon_v16_sha256': sha256(CANON),
        'control_reseat_sha256': sha256(CONTROL_JPG),
        'candidate_sha256': sha256(CAND_JPG),
        'candidate_vs_control_thr3': st_cc,
        'control_vs_canon_thr8': st_kc,
        'slot04_face_oval_maxdiff_cand_vs_control': face_max,
        'diff_bbox_inside_slot04_zone_x430-770_y350-880': in_zone,
        'sheet': os.path.relpath(sheet_path, ROOT),
        'note': 'candidate is seater-only (pre-polish); promotion requires full chain + ArcFace gate (P2, weights absent)',
    }
    mpath = os.path.join(OUTDIR, 'p04_soft_seated_manifest.json')
    with open(mpath, 'w') as f:
        json.dump(manifest, f, indent=2)
    print('saved', sheet_path)
    print('saved', mpath)
    print('DIFF_CONFINED_TO_SLOT04_ZONE', in_zone)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'cutout'
    # seat_receding_hall parses sys.argv[1] as OUT_SCALE: 'seat'/'compare' -> ValueError -> 1.0 (ok)
    if mode == 'cutout':
        mode_cutout()
    elif mode == 'seat':
        mode_seat()
    elif mode == 'compare':
        mode_compare()
    else:
        raise SystemExit(f'unknown mode {mode!r} (cutout|seat|compare)')
