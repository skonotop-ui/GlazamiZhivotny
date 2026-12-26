#!/usr/bin/env python3
"""Build the castle-banquet masterpiece photos from the uploaded files only.

Inputs (faces_input/new_20261226/, copies of the user's uploads):
  person_01..12.png                 -- the 12 people (seat N <- person_N)
  castle_target_2720x1536.png       -- castle photo with people at the table
  castle_empty_hall.jpg             -- original empty hall (no people)

Outputs:
  faces_output/masterpiece_faces_castle.jpg  -- faces+hair grafted onto the
                                                castle-PNG people (large faces)
  faces_output/masterpiece_hall_people.jpg   -- the 12 people seated in the
                                                empty hall (wide shot)

Method: see ../SKILL.md. Run from repo root:
  python3 skills/castle-banquet-uploads/scripts/build_masterpiece.py
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import face_tools as ft

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
UP = os.path.join(ROOT, 'faces_input', 'new_20261226')
OUT_FACES = os.path.join(ROOT, 'faces_output', 'masterpiece_faces_castle.jpg')
OUT_HALL = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_people.jpg')

BALD = {6, 7}
# Haar frontal-face centres measured on the uploaded castle PNG (x, y, w).
CENTERS = [(451, 884, 155), (634, 846, 140), (790, 798, 115), (936, 774, 124),
           (1049, 743, 105), (1304, 692, 95), (1540, 700, 100), (1790, 736, 90),
           (1886, 760, 90), (1966, 786, 115), (2115, 863, 134), (2359, 877, 159)]


def target_landmarks(img, seat):
    cx, cy, w = CENTERS[seat - 1]
    for mult, pad, up in [(1.15, 0.35, 3), (1.0, 0.25, 4), (1.3, 0.45, 3), (0.9, 0.2, 4)]:
        pts, best = ft.mesh_roi(img, cx, cy, w * mult, pad, up)
        if best and best[0] < max(35, w * 0.45):
            return pts, best[3]
    raise RuntimeError(f'seat {seat}: no landmarks near {(cx, cy)}')


def hair_from_seg(warped_seg, wov, tpts, seat, full=False):
    """Hair mask (full-frame uint8) from warped selfie segmentation minus face oval."""
    H, W = warped_seg.shape
    ov = ft.oval_poly(tpts).reshape(-1, 2)
    x_min, x_max = ov[:, 0].min(), ov[:, 0].max()
    y_min, y_max = ov[:, 1].min(), ov[:, 1].max()
    faceW, faceH = x_max - x_min, y_max - y_min
    cx, cy = ov[:, 0].mean(), ov[:, 1].mean()
    seg = warped_seg > 128
    # head ellipse restriction (kills halo / shoulders)
    ell = np.zeros((H, W), np.uint8)
    cv2.ellipse(ell, (int(cx), int(cy - 0.14 * faceH)),
                (int(0.67 * faceW), int(0.79 * faceH)), 0, 0, 360, 255, -1)
    seg &= ell > 0
    # subtract warped source face oval (dilated slightly)
    wmask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(wmask, [wov.reshape(-1, 1, 2).astype(np.int32)], 255)
    wmask = cv2.dilate(wmask, np.ones((5, 5), np.uint8))
    seg &= wmask == 0
    # below chin: only side hair, never source clothing/neck centre
    yy, xx = np.mgrid[0:H, 0:W]
    seg[(yy > y_max) & (np.abs(xx - cx) < 0.30 * faceW)] = False
    if seat in BALD:
        tmask = ft.scaled_oval_mask((H, W), tpts, 1.0)
        band = cv2.dilate(tmask, np.ones((15, 15), np.uint8)) > 0
        seg &= band
    if seat == 9 and not full:  # occluded crop: neighbour blonde on the right, keep left part only
        seg[:, int(cx + 0.35 * faceW):] = False
    hair = seg.astype(np.uint8) * 255
    return cv2.erode(hair, np.ones((3, 3), np.uint8))


def build_faces():
    target = cv2.imread(os.path.join(UP, 'castle_target_2720x1536.png'))
    H, W = target.shape[:2]
    print(f'[faces] target {W}x{H}')
    t_lm = {}
    for seat in range(1, 13):
        t_lm[seat], ed = target_landmarks(target, seat)
        print(f'[faces] S{seat:02d} target landmarks ED={ed:.1f}')
    canvas = target.copy()
    crops = {}
    # Mirrored reconstruction of the occluded person_09 (see reconstruct_mirror_face.py):
    # when present it replaces the sliver crop and the S9 left-only clips are lifted.
    full9_path = os.path.join(UP, 'person_09_full.png')
    full9 = os.path.exists(full9_path)
    if full9:
        print('[faces] S09: using mirrored reconstruction person_09_full.png')
    # Generative restored crop of person_03 (identity-verified geometry vs
    # the original upload; see castle-inpaint-refine defect-log 2026-12-26).
    full3_path = os.path.join(UP, 'person_03_restored_gen.png')
    full3 = os.path.exists(full3_path)
    if full3:
        print('[faces] S03: using generative restored crop person_03_restored_gen.png')
    for seat in [1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 11, 12]:
        if seat == 9 and full9:
            src_file = 'person_09_full.png'
        elif seat == 3 and full3:
            src_file = 'person_03_restored_gen.png'
        else:
            src_file = f'person_{seat:02d}.png'
        simg = cv2.imread(os.path.join(UP, src_file))
        spts = ft.source_landmarks(simg)
        assert spts is not None, f'person_{seat:02d} landmarks'
        sseg = ft.selfie_mask(simg)
        if (sseg > 0).mean() < 0.03:
            raise RuntimeError(f'person_{seat:02d} selfie mask empty')
        tpts = t_lm[seat]
        sp, tp = ft.oval_poly(spts), ft.oval_poly(tpts)
        M, _ = cv2.estimateAffinePartial2D(sp, tp, method=cv2.LMEDS)
        warped = cv2.warpAffine(simg, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        warped_seg = cv2.warpAffine(sseg, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wov = sp.reshape(-1, 2) @ M[:, :2].T + M[:, 2]
        wmask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(wmask, [wov.reshape(-1, 1, 2).astype(np.int32)], 255)
        ov = tp.reshape(-1, 2)
        c = (float(ov[:, 0].mean()), float(ov[:, 1].mean()))
        faceW = float(ov[:, 0].max() - ov[:, 0].min())
        faceH = float(ov[:, 1].max() - ov[:, 1].min())
        wmask = cv2.warpAffine(wmask, cv2.getRotationMatrix2D(c, 0, 1.03), (W, H))
        tmask = ft.scaled_oval_mask((H, W), tpts, 1.06)
        graft = np.minimum(wmask, tmask)
        if seat == 9 and not full9:
            graft[:, int(c[0] + 0.20 * faceW):] = 0
        graft_b = cv2.GaussianBlur(graft, (0, 0), max(3.0, faceW * 0.045))
        f = ft.luminance_factor(canvas, warped, graft)
        warped_t = np.clip(warped.astype(np.float32) * f, 0, 255).astype(np.uint8)

        # ROI around target oval for hair/excess work
        x_min, x_max = ov[:, 0].min(), ov[:, 0].max()
        y_min, y_max = ov[:, 1].min(), ov[:, 1].max()
        x0 = int(max(0, x_min - 0.55 * faceW)); x1 = int(min(W, x_max + 0.55 * faceW))
        y0 = int(max(0, y_min - 0.85 * faceH)); y1 = int(min(H, y_max + 0.55 * faceH))

        # remove target hair not covered by warped source silhouette
        face_roi = ft.oval_poly(tpts) - np.array([[[x0, y0]]], np.float32)
        tgt_sil, _tface = ft.grabcut_silhouette(
            canvas[y0:y1, x0:x1].copy(), face_roi,
            float(ov[:, 0].mean()) - x0, float(ov[:, 1].mean()) - y0,
            faceW, faceH, y_max - y0)
        src_sil = warped_seg[y0:y1, x0:x1].copy()
        sil_d = cv2.dilate(src_sil, np.ones((7, 7), np.uint8))
        excess = np.where((tgt_sil > 0) & (sil_d == 0), 255, 0).astype(np.uint8)
        for nb in (seat - 1, seat + 1):
            if nb in t_lm:
                nov = ft.oval_poly(t_lm[nb]).reshape(-1, 1, 2).astype(np.int32) - np.array([[[x0, y0]]], np.int32)
                nmask = np.zeros(excess.shape, np.uint8)
                cv2.fillPoly(nmask, [nov], 255)
                excess[cv2.dilate(nmask, np.ones((5, 5), np.uint8)) > 0] = 0
        if int((excess > 0).sum()) > 30:
            # exemplar (Criminisi) fill: texture-faithful on stone walls,
            # bit-exact outside the mask (see SKILL.md inpainting study)
            canvas[y0:y1, x0:x1] = ft.exemplar_inpaint(canvas[y0:y1, x0:x1].copy(), excess, patch=11)

        # hair composite
        hair = hair_from_seg(warped_seg, wov, tpts, seat, full=(seat == 9 and full9))
        hm = cv2.GaussianBlur(hair, (0, 0), max(2.0, faceW * 0.025)).astype(np.float32) / 255.0
        hm *= 0.55 if seat in BALD else 0.92
        roi = canvas[y0:y1, x0:x1].astype(np.float32)
        src_roi = warped_t[y0:y1, x0:x1].astype(np.float32)
        a = hm[y0:y1, x0:x1][:, :, None]
        canvas[y0:y1, x0:x1] = np.clip(roi * (1 - a) + src_roi * a, 0, 255).astype(np.uint8)

        # face graft
        canvas = cv2.seamlessClone(warped_t, canvas, graft_b, (int(c[0]), int(c[1])), cv2.NORMAL_CLONE)

        # quality gate: iris drift vs target
        cx_, cy_, w_ = CENTERS[seat - 1]
        _p, best = ft.mesh_roi(canvas, cx_, cy_, w_ * 1.15, 0.35, 3)
        drift = -1.0
        if best:
            a0, b0 = np.array(tpts[468]), np.array(tpts[473])
            drift = float(np.hypot(*(best[2] - (a0 + b0) / 2)))
        print(f'[faces] S{seat:02d} lumF={f:.3f} irisDrift={drift:.1f}px')
        pad = int(0.55 * faceW)
        crops[seat] = canvas[max(0, int(y_min) - pad):int(y_max) + int(pad * 1.6),
                             max(0, int(x_min) - pad):int(x_max) + pad].copy()
    cv2.imwrite(OUT_FACES, canvas, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print('saved', OUT_FACES)
    cells = []
    for seat in range(1, 13):
        c = cv2.resize(crops[seat], (220, 260), interpolation=cv2.INTER_AREA)
        cv2.putText(c, f'S{seat}<-p{seat:02d}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cells.append(c)
    sheet = np.zeros((260 * 3, 220 * 4, 3), np.uint8)
    for i, c in enumerate(cells):
        r, col = divmod(i, 4)
        sheet[r * 260:(r + 1) * 260, col * 220:(col + 1) * 220] = c
    sp = os.path.join(ROOT, 'faces_output', 'masterpiece_faces_sheet.jpg')
    cv2.imwrite(sp, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('saved', sp)


def bust_cutout(n):
    full9 = os.path.exists(os.path.join(UP, 'person_09_full.png'))
    gen9 = os.path.exists(os.path.join(UP, 'person_09_restored_gen.png'))
    # costumed generative bust (identity-checked vs the source crop)
    # takes precedence for the clean-hall seating; its plain background
    # has no neighbours, so the legacy neighbour clips are skipped and
    # the head ellipse is enlarged for tall headdresses (haube/kruseler)
    costumed = os.path.exists(os.path.join(UP, f'person_{n:02d}_costumed_gen.jpg'))
    if costumed:
        src = f'person_{n:02d}_costumed_gen.jpg'
    elif n == 9 and gen9:
        # generative completion of the occluded crop (identity-checked
        # vs the mirror reconstruction's visible-half proportions)
        src = 'person_09_restored_gen.png'
    elif n == 9 and full9:
        src = 'person_09_full.png'
    else:
        src = f'person_{n:02d}.png'
    im = cv2.imread(os.path.join(UP, src))
    H, W = im.shape[:2]
    pts = ft.source_landmarks(im)
    assert pts is not None, n
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    cx, cy = ov[:, 0].mean(), ov[:, 1].mean()
    faceW = ov[:, 0].max() - ov[:, 0].min(); faceH = ov[:, 1].max() - ov[:, 1].min()
    chin = ov[:, 1].max()
    m = ft.selfie_mask(im)
    m = ft.component_containing(m, cx, cy)
    # restrict to head+torso ellipse union (kills neighbours bleeding in)
    ell_h = np.zeros((H, W), np.uint8)
    exh, eyh = (1.15, 2.00) if costumed else (0.72, 0.78)
    cv2.ellipse(ell_h, (int(cx), int(cy)), (int(exh * faceW), int(eyh * faceH)), 0, 0, 360, 255, -1)
    torso_cy = chin + (H - chin) * 0.45
    ell_t = np.zeros((H, W), np.uint8)
    txf = 1.15 if costumed else (0.80 if (n == 9 and not full9) else 0.95)
    cv2.ellipse(ell_t, (int(cx), int(torso_cy)), (int(txf * faceW), int((H - chin) * 0.58)), 0, 0, 360, 255, -1)
    union = cv2.dilate(np.maximum(ell_h, ell_t), np.ones((15, 15), np.uint8))
    m[union == 0] = 0
    if costumed and n == 9:
        # selfie-seg drops the white kruseler horns against the pale
        # generated backdrop; add back bright near-white pixels inside
        # the head ellipse above the chin (headdress zone only)
        white = (im.min(axis=2) > 215) & (union > 0)
        white[int(chin):, :] = False
        m[white] = 255
    m = ft.fill_holes(m)
    ys, xs = np.where(m > 0)
    bx0, by0, bh = xs.min(), ys.min(), m.shape[0]
    if n == 3 and not costumed:  # neighbour cheek at left-bottom
        lim = int((ov[:, 0].min() - bx0) - 0.34 * faceW)
        m[:, :max(0, lim)] = 0
    if n == 10 and not costumed:  # neighbour forehead at bottom centre
        m[int(bh * 0.76):, :] = 0
    if n == 7 and not costumed:
        m[int(bh * 0.93):, :] = 0
    if n == 1 and not costumed:  # sleeve fragment, only below chin row
        fcx = ov[:, 0].mean() - bx0
        lim = int(fcx - 0.62 * faceW)
        chin_row = int(ov[:, 1].max() - by0)
        m[chin_row:, :max(0, lim)] = 0
    m = ft.fill_holes(m)
    k = max(9, int(min(m.shape) * 0.035) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    ys, xs = np.where(m > 0)
    return (im[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(),
            m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())


def line_y(p, q, x):
    (x1, y1), (x2, y2) = p, q
    return y1 + (y2 - y1) * (x - x1) / max(1e-6, (x2 - x1))


def build_hall():
    base = cv2.imread(os.path.join(UP, 'castle_empty_hall.jpg'))
    H, W = base.shape[:2]
    print(f'[hall] base {W}x{H}')
    figs = {}
    for n in range(1, 13):
        figs[n] = bust_cutout(n)
        print(f'[hall] p{n:02d} cut {figs[n][0].shape[1]}x{figs[n][0].shape[0]}')
    canvas = base.copy().astype(np.float32)
    P = lambda fx, fy: (fx * W, fy * H)
    far_a, far_b = P(0.10, 0.715), P(0.52, 0.66)
    near_a, near_b = P(0.00, 0.845), P(0.17, 0.795)
    shift = 0.037 * H
    far_a2 = (far_a[0], far_a[1] - shift); far_b2 = (far_b[0], far_b[1] - shift)
    seats = []  # (person, cx, clip_p, clip_q, height_frac_of_H, bottom_offset, depth_blur)
    back_t = np.linspace(0.16, 0.96, 6)   # p02 p04 p06 p08 p09 p12 (p09 back: occluded crop)
    back_persons = [2, 4, 6, 8, 9, 12]
    for k in range(5, -1, -1):
        t = back_t[k]
        cx = far_a[0] + t * (far_b[0] - far_a[0])
        hf = (0.120 + t * (0.0933 - 0.120)) * (1.0 + 0.04 * np.sin(k * 3.1))
        seats.append((back_persons[k], cx, far_a2, far_b2, hf, 0.24, 0.6))
    front_t = np.linspace(0.08, 0.88, 5)  # p03 p05 p07 p10 p11
    front_persons = [3, 5, 7, 10, 11]
    for k in range(4, -1, -1):
        t = front_t[k]
        cx = far_a[0] + t * (far_b[0] - far_a[0])
        hf = (0.157 + t * (0.117 - 0.157)) * (1.0 + 0.04 * np.sin(k * 2.3 + 1.0))
        seats.append((front_persons[k], cx, far_a, far_b, hf, 0.28, 0.3))
    seats.append((1, P(0.075, 0)[0], near_a, near_b, 0.203, 0.22, 0.0))

    for n, cx, lp, lq, hf, off, dblur in seats:
        cut, m = figs[n]
        h2 = int(round(hf * H))
        w2 = int(round(cut.shape[1] * h2 / cut.shape[0]))
        fig = cv2.resize(cut, (w2, h2), interpolation=cv2.INTER_AREA)
        if n == 9:
            dblur = 0.8  # occluded blurry crop: push back optically
        if dblur > 0:
            fig = cv2.GaussianBlur(fig, (0, 0), dblur)
        alpha = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4)
        clip_y = line_y(lp, lq, cx)
        y_bot = int(clip_y + off * h2)
        x0 = int(cx - w2 / 2); y0 = y_bot - h2
        rows = np.arange(h2)[:, None] + y0
        cols = np.arange(w2)[None, :] + x0
        ly = lp[1] + (lq[1] - lp[1]) * (cols - lp[0]) / max(1e-6, (lq[0] - lp[0]))
        alpha[rows > ly + 1.5] = 0
        xs0, xs1 = max(0, x0), min(W, x0 + w2); ys0, ys1 = max(0, y0), min(H, y0 + h2)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        fy0, fy1 = ys0 - y0, ys1 - y0; fx0, fx1 = xs0 - x0, xs1 - x0
        sel = alpha[fy0:fy1, fx0:fx1] > 0.5
        f = 1.0
        if sel.sum() > 100:
            figm = float(fig[fy0:fy1, fx0:fx1][sel].mean())
            basem = float(canvas[ys0:ys1, xs0:xs1][sel].mean())
            f = float(np.clip((basem / max(1.0, figm)) ** 0.25, 0.88, 1.06))
        figf = fig.astype(np.float32) * f
        figf[:, :, 0] *= 1.04; figf[:, :, 2] *= 0.95
        figf = np.clip(figf, 0, 255)
        sub_a = alpha[fy0:fy1, fx0:fx1]
        sh = cv2.GaussianBlur(sub_a, (0, 0), 5 * H / 600) * 0.20
        canvas[ys0:ys1, xs0:xs1] *= (1 - sh[:, :, None])
        a3 = sub_a[:, :, None]
        canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a3) + figf[fy0:fy1, fx0:fx1] * a3
        print(f'[hall] seat p{n:02d} cx={cx:.0f} h={h2} lumF={f:.3f}')
    cv2.imwrite(OUT_HALL, np.clip(canvas, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print('saved', OUT_HALL)


if __name__ == '__main__':
    build_faces()
    build_hall()
