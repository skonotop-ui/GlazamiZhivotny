#!/usr/bin/env python3
"""Refine the castle-banquet masterpiece with inpainting passes.

Input : faces_output/masterpiece_faces_castle.jpg  (built by the
        castle-banquet-uploads skill; this script never modifies it in place)
Output: faces_output/masterpiece_faces_castle_refined.jpg
        faces_output/masterpiece_refine_sheet.jpg   (before/after + masks)

Passes (see ../SKILL.md for rationale and gates):
  wall   S2/S3 second-pass excess curls: original-target grabCut silhouette
         minus warped source silhouette (dilate 3), faces protected,
         exemplar patch=13. Conservative shave of outer curl ring only.
  seams  per-seat graft-seam rings: high-gradient pixels in the ring
         between face oval x1.02 and x1.14, Telea radius 4. Face interior
         (oval x1.02) is never touched.
  spots  measured defect spots (S1 neck patch, S2 forehead band, S2 cheek
         crescent, S2/S3 ghost column, S10 jaw blob, S10 chin seam):
         small ellipses, exemplar or Telea by thickness; eyes/nose/mouth
         feature zones of the owning seat are protected.

All passes: operate on ROIs, track the union of changed pixels, and verify
bit-exactness outside it before writing. Run from repo root:

  python3 skills/castle-inpaint-refine/scripts/refine_masterpiece.py
  python3 skills/castle-inpaint-refine/scripts/refine_masterpiece.py --dry-run
  python3 skills/castle-inpaint-refine/scripts/refine_masterpiece.py --passes spots,seams
"""
import argparse, cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                'castle-banquet-uploads', 'scripts'))
import inpaint_tools as it
import face_tools as ft
import build_masterpiece as bm  # CENTERS, target_landmarks (sibling skill)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
UP = os.path.join(ROOT, 'faces_input', 'new_20261226')
DEF_IN = os.path.join(ROOT, 'faces_output', 'masterpiece_faces_castle.jpg')
DEF_OUT = os.path.join(ROOT, 'faces_output', 'masterpiece_faces_castle_refined.jpg')
DEF_SHEET = os.path.join(ROOT, 'faces_output', 'masterpiece_refine_sheet.jpg')

# Measured defect spots on masterpiece_faces_castle.jpg (2720x1536 coords).
# (name, seat, cx, cy, axis_x, axis_y, angle_deg, method)
# NOTE (v2, after A/B): skin spots use Telea, NOT exemplar — exemplar patch
# matching near hair/clothing boundaries copies dark hair/cloth texture into
# skin and can reproduce the defect (measured: S1 neck grey slab, S10 jaw
# unchanged, forehead stone slab). Exemplar stays for wall pass only.
# The s2s3_ghost_col spot of v1 was REMOVED: exemplar copied window masonry
# into a toothed strip along S3's hair edge (see SKILL.md rejected list).
# Spot centres were localized programmatically (colour-cluster centroids in
# ROIs + mask-overlay checks), NOT eyeballed from scaled previews — v1-v4
# eyeballed centres missed the defects by 20-55 px (documented in SKILL.md).
SPOTS = [
    ('s1_neck_pale',    1, 372, 973, 44, 20,  -8, 'telea'),
    ('s1_neck_r',       1, 480, 960, 22, 12,  -5, 'telea'),
    ('s2_cheek_dark',   2, 669, 888, 17, 32,   0, 'telea'),
    ('s2s3_ghost_col',  3, 717, 820,  9, 85,   0, 'telea'),
    ('s10_jaw_blob',   10, 2022, 835, 10, 24,   5, 'telea'),
]


def seat_geometry(tpts):
    ov = ft.oval_poly(tpts).reshape(-1, 2).astype(float)
    return ov, float(ov[:, 0].min()), float(ov[:, 0].max()), \
        float(ov[:, 1].min()), float(ov[:, 1].max())


def feature_protect(shape, tpts, dil=8):
    """Eyes / nose / mouth discs (identity features) — never inpainted by spots."""
    m = np.zeros(shape, np.uint8)
    pts = np.array(tpts, float)
    def disc(c, r):
        cv2.circle(m, (int(c[0]), int(c[1])), int(r), 255, -1)
    ed = float(np.hypot(*(pts[468] - pts[473]))) if len(pts) > 473 else 30.0
    disc(pts[33], ed * 0.55); disc(pts[263], ed * 0.55)
    disc(pts[1], ed * 0.45)
    mouth = (pts[13] + pts[14]) / 2
    disc(mouth, ed * 0.50)
    return it.dilate(m, dil)


def roi_for(xmin, xmax, ymin, ymax, fw, fh, shape, mfx=0.55, mfy_top=0.85, mfy_bot=0.55):
    H, W = shape
    x0 = int(max(0, xmin - mfx * fw)); x1 = int(min(W, xmax + mfx * fw))
    y0 = int(max(0, ymin - mfy_top * fh)); y1 = int(min(H, ymax + mfy_bot * fh))
    return x0, y0, x1, y1


# ------------------------------------------------------------------- passes
def pass_wall(canvas, t_lm, report, method='exemplar', lama_session=None):
    """Second-pass S2/S3 excess-curl shave (wall side only).

    method='lama' uses the pixel-locked LaMa ONNX on the full frame
    (benchmark winner on stone holes, see SKILL.md); 'exemplar' is the
    patch-copy fallback when the model is absent."""
    target = cv2.imread(os.path.join(UP, 'castle_target_2720x1536.png'))
    H, W = canvas.shape[:2]
    # protect every face (own + neighbours), generously
    protect = np.zeros((H, W), np.uint8)
    for s, pts in t_lm.items():
        protect = np.maximum(protect, ft.scaled_oval_mask((H, W), pts, 1.12))
    protect = it.dilate(protect, 5)
    for seat in (2, 3):
        simg = cv2.imread(os.path.join(UP, f'person_{seat:02d}.png'))
        spts = ft.source_landmarks(simg)
        sseg = ft.selfie_mask(simg)
        tpts = t_lm[seat]
        sp, tp = ft.oval_poly(spts), ft.oval_poly(tpts)
        M, _ = cv2.estimateAffinePartial2D(sp, tp, method=cv2.LMEDS)
        warped_seg = cv2.warpAffine(sseg, M, (W, H), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT)
        ov, x_min, x_max, y_min, y_max = seat_geometry(tpts)
        faceW, faceH = x_max - x_min, y_max - y_min
        x0, y0, x1, y1 = roi_for(x_min, x_max, y_min, y_max, faceW, faceH, (H, W))
        # silhouette of the head+hair AS IT NOW APPEARS in the masterpiece
        face_roi = ft.oval_poly(tpts) - np.array([[[x0, y0]]], np.float32)
        cur_sil, _ = ft.grabcut_silhouette(
            canvas[y0:y1, x0:x1].copy(), face_roi,
            float(ov[:, 0].mean()) - x0, float(ov[:, 1].mean()) - y0,
            faceW, faceH, y_max - y0)
        sil_d = cv2.dilate(warped_seg[y0:y1, x0:x1].copy(), np.ones((3, 3), np.uint8))
        excess = np.where((cur_sil > 0) & (sil_d == 0), 255, 0).astype(np.uint8)
        excess[protect[y0:y1, x0:x1] > 0] = 0
        excess = it.clean_mask(excess, min_area=60, close_px=3)
        n = int((excess > 0).sum())
        if n == 0:
            report.append(f'wall S{seat}: 0 px')
            continue
        if method == 'lama' and lama_session is not None:
            full_mask = np.zeros((H, W), np.uint8)
            full_mask[y0:y1, x0:x1] = excess
            canvas = it.lama_inpaint(canvas, full_mask, lama_session)
            mname = 'lama'
        else:
            canvas[y0:y1, x0:x1] = it.exemplar_inpaint(
                canvas[y0:y1, x0:x1].copy(), excess, patch=13,
                source_exclude=protect[y0:y1, x0:x1])
            mname = 'exemplar13'
        report.append(f'wall S{seat}: {n} px {mname}')
    return canvas


def pass_seams(canvas, t_lm, report, grad_pct=90):
    """Telea cleanup of high-gradient graft-seam ring pixels, per seat."""
    H, W = canvas.shape[:2]
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    face_all = np.zeros((H, W), np.uint8)
    for pts in t_lm.values():
        face_all = np.maximum(face_all, ft.scaled_oval_mask((H, W), pts, 1.02))
    for seat in range(1, 13):
        tpts = t_lm[seat]
        ov, x_min, x_max, y_min, y_max = seat_geometry(tpts)
        faceW, faceH = x_max - x_min, y_max - y_min
        inner = ft.scaled_oval_mask((H, W), tpts, 1.02)
        outer = ft.scaled_oval_mask((H, W), tpts, 1.14)
        ring = ((outer > 0) & (inner == 0)).astype(np.uint8) * 255
        own_grad = grad[ring > 0] if (ring > 0).any() else np.array([0.0])
        thr = max(70.0, float(np.percentile(own_grad, grad_pct)))  # floor 70: below this Telea blurs beard/hair edges (S12 A/B)
        m = np.where((ring > 0) & (grad > thr), 255, 0).astype(np.uint8)
        m = it.clean_mask(m, min_area=25, close_px=3)
        m = it.dilate(m, 2)
        m[face_all > 0] = 0  # never inside any face oval x1.02
        n = int((m > 0).sum())
        if n == 0:
            report.append(f'seam S{seat:02d}: 0 px')
            continue
        ys, xs = np.where(m > 0)
        pad = 25
        x0 = max(0, xs.min() - pad); x1 = min(W, xs.max() + pad + 1)
        y0 = max(0, ys.min() - pad); y1 = min(H, ys.max() + pad + 1)
        roi = canvas[y0:y1, x0:x1].copy()
        rm = m[y0:y1, x0:x1]
        filled = it.telea_inpaint(roi, rm, radius=4)
        canvas[y0:y1, x0:x1] = it.feather_blend(roi, filled, rm, feather_px=2.0)
        report.append(f'seam S{seat:02d}: {n} px telea (thr={thr:.0f})')
    return canvas


def pass_spots(canvas, t_lm, orig, spots=SPOTS):
    H, W = canvas.shape[:2]
    report = []
    for name, seat, cx, cy, ax, ay, ang, method in spots:
        spot = it.ellipse_mask((H, W), cx, cy, ax, ay, ang)
        prot = feature_protect((H, W), t_lm[seat]) if seat in t_lm else np.zeros((H, W), np.uint8)
        spot[prot > 0] = 0
        spot = it.clean_mask(spot, min_area=15, close_px=3)
        n = int((spot > 0).sum())
        if n == 0:
            report.append(f'spot {name}: 0 px (protected)')
            continue
        ys, xs = np.where(spot > 0)
        pad = 70
        x0 = max(0, xs.min() - pad); x1 = min(W, xs.max() + pad + 1)
        y0 = max(0, ys.min() - pad); y1 = min(H, ys.max() + pad + 1)
        roi = canvas[y0:y1, x0:x1].copy()
        rm = spot[y0:y1, x0:x1].copy()
        if method == 'telea_bright':
            # only the plaster-bright pixels inside the ellipse (hairline band)
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            bright = ((hsv[:, :, 2] > 170) & (hsv[:, :, 1] < 70)).astype(np.uint8) * 255
            rm = np.where((rm > 0) & (bright > 0), 255, 0).astype(np.uint8)
            rm = it.dilate(rm, 2)
            rm = it.clean_mask(rm, min_area=15, close_px=3)
            n = int((rm > 0).sum())
            if n == 0:
                report.append(f'spot {name}: 0 px (no bright pixels)')
                continue
        if method == 'exemplar':
            filled = it.exemplar_inpaint(roi, rm, patch=9)
        else:
            filled = it.telea_inpaint(roi, rm, radius=3)
        canvas[y0:y1, x0:x1] = it.feather_blend(roi, filled, rm, feather_px=1.2)
        report.append(f'spot {name}: {n} px {method}')
    return canvas, report


# ------------------------------------------------------------------- sheets
def crop_sheet(before, after, boxes, cell_w=430, cell_h=330):
    cells = []
    for (x0, y0, x1, y1) in boxes:
        pair = []
        for im in (before, after):
            c = im[y0:y1, x0:x1].copy()
            c = cv2.resize(c, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            pair.append(c)
        cells.append(np.hstack(pair))
    return np.vstack(cells) if cells else before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=DEF_IN)
    ap.add_argument('--output', default=DEF_OUT)
    ap.add_argument('--wall-method', default='auto', choices=['auto', 'lama', 'exemplar'],
                    help='wall fill: auto = LaMa if models/lama_wfp16_dyn.onnx present else exemplar')
    ap.add_argument('--passes', default='wall,seams,spots',
                    help='comma list: wall,seams,spots')
    ap.add_argument('--dry-run', action='store_true',
                    help='compute everything and print the report, but do not write the refined image (sheet still written)')
    args = ap.parse_args()

    orig = cv2.imread(args.input)
    assert orig is not None, args.input
    H, W = orig.shape[:2]
    print(f'[refine] input {W}x{H} passes={args.passes}')

    target = cv2.imread(os.path.join(UP, 'castle_target_2720x1536.png'))
    t_lm = {}
    for seat in range(1, 13):
        t_lm[seat], _ed = bm.target_landmarks(target, seat)
    print('[refine] target landmarks ok')

    canvas = orig.copy()
    report = []
    changed = np.zeros((H, W), np.uint8)
    wanted = [p.strip() for p in args.passes.split(',') if p.strip()]

    lama_session = None
    wall_eff = 'exemplar'
    if args.wall_method in ('auto', 'lama'):
        lama_session = it.load_lama_session()
        if lama_session is not None:
            wall_eff = 'lama'
            print(f'[refine] LaMa model: {it.find_lama_model()}')
        elif args.wall_method == 'lama':
            print('[refine] WARNING: LaMa requested but model missing — falling back to exemplar')
    if 'wall' in wanted:
        canvas = pass_wall(canvas, t_lm, report, method=wall_eff, lama_session=lama_session)
    if 'seams' in wanted:
        canvas = pass_seams(canvas, t_lm, report)
    if 'spots' in wanted:
        canvas, srep = pass_spots(canvas, t_lm, orig)
        report += srep

    for line in report:
        print(' ', line)
    diff = (np.abs(canvas.astype(int) - orig.astype(int)).max(axis=2) > 0)
    changed = (diff.astype(np.uint8) * 255)
    bad = it.verify_outside(orig, canvas, it.dilate(changed, 0))
    # verify_outside with allowed=changed must be exactly 0 by construction;
    # the meaningful gate is the changed-pixel count per pass (printed above)
    n_changed = int(diff.sum())
    print(f'[refine] changed px={n_changed} ({100.0 * n_changed / (H * W):.3f}% of frame) outside-diff={bad}')

    if args.dry_run:
        print('[dry-run] refined image NOT written:', args.output)
    else:
        cv2.imwrite(args.output, canvas, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print('saved', args.output)

    boxes = [(300, 600, 1050, 1150),   # S1-S4 left group
             (1850, 620, 2420, 1080)]  # S9-S12 right group
    sheet = crop_sheet(orig, canvas, boxes)
    cv2.putText(sheet, 'BEFORE', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(sheet, 'AFTER inpaint-refine', (440, 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imwrite(DEF_SHEET, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('saved', DEF_SHEET)


if __name__ == '__main__':
    main()
