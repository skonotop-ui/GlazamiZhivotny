#!/usr/bin/env python3
"""Bust cutouts for the hall seating (seat_receding_hall.py).

Only bust_cutout() remains from the original masterpiece builder.
The old-hall builders (build_faces/build_hall, the CENTERS seat map
of the deleted 2720px castle outputs, hair grafts) were removed
2026-12-26 as hindering dead code: they overwrote cleared outputs
and gated on coordinates of a scene that no longer ships. Git
history preserves them.

Source preference in bust_cutout: person_NN_costumed_gen.jpg
(identity-checked by identity_embeddings.py) >
person_09_restored_gen.png > person_NN.png.
The legacy neighbour clips are skipped for costumed busts (plain
generated backgrounds) and the head ellipse is enlarged for hair.

Run via seat_receding_hall.py from repo root.
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import face_tools as ft

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
UP = os.path.join(ROOT, 'faces_input', 'new_20261226')


def bust_cutout(n, side_dir=0, no_ellipse=False):  # side_dir: 0 frontal, +1/-1 side-profile gen
    gen9 = os.path.exists(os.path.join(UP, 'person_09_restored_gen.png'))
    # costumed generative bust (identity-checked vs the source crop)
    # takes precedence for the clean-hall seating; its plain background
    # has no neighbours, so the legacy neighbour clips are skipped and
    # the head ellipse is enlarged for own-hair volume (v2: no headdresses)
    costumed = os.path.exists(os.path.join(UP, f'person_{n:02d}_costumed_gen.jpg'))
    # v3 seated-pose bust (arms on table, chair back behind shoulders)
    seated = os.path.exists(os.path.join(UP, f'person_{n:02d}_seated_gen.jpg'))
    side = side_dir != 0 and os.path.exists(os.path.join(
        UP, f'person_{n:02d}_side_gen.jpg'))
    # v3 override (2026-12-27, user unfreeze): regenerated side bust
    # with head to camera + sharp face (p09: ArcFace cos vs restored
    # .880 vs v1 .676). Generic _v3 suffix preference, falls back.
    side_v3 = side_dir != 0 and os.path.exists(os.path.join(
        UP, f'person_{n:02d}_side_gen_v3.jpg'))
    # regen1500 override (2026-12-27, user prompt): side-seat busts
    # regenerated for clothing/hands only (face+hairstyle preserved,
    # ArcFace-probed vs raw+current before acceptance; see defect-log
    # and references/regen1500_prompt.md). Side seats only.
    regen1500 = side_dir != 0 and os.path.exists(os.path.join(
        UP, f'person_{n:02d}_regen1500.jpg'))
    # farregen override (2026-12-27, residuals pass): far-end busts
    # regenerated hands-only (raised goblet at chest height, within
    # the far-row EXT_OV 0.90 clip; ArcFace-probed vs raw+seated
    # before acceptance). Far seats only.
    farregen = side_dir == 0 and os.path.exists(os.path.join(
        UP, f'person_{n:02d}_farregen.jpg'))
    pose = seated or side or side_v3 or regen1500
    gen_bust = costumed or pose
    if regen1500:
        src = f'person_{n:02d}_regen1500.jpg'
    elif side_v3:
        src = f'person_{n:02d}_side_gen_v3.jpg'
    elif side:
        src = f'person_{n:02d}_side_gen.jpg'
    elif farregen:
        src = f'person_{n:02d}_farregen.jpg'
    elif seated:
        src = f'person_{n:02d}_seated_gen.jpg'
    elif costumed:
        src = f'person_{n:02d}_costumed_gen.jpg'
    elif n == 9 and gen9:
        # generative completion of the occluded crop (identity-checked
        # vs the mirror reconstruction's visible-half proportions)
        src = 'person_09_restored_gen.png'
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
    if n == 10 and not regen1500:
        # shoulder strap artifact (regen1500 busts have no strap;
        # guard added 2026-12-27: new fur-trimmed p10 bust has dark
        # fur in this band which must NOT be clone-patched) (audit 2026-12-27): the black
        # neckline-trim segment over her right shoulder reads as a
        # modern strap in the final (the trim's chest band is hidden
        # by hair/p11). Clone sleeve texture over near-black pixels
        # in the shoulder band below chin; diag-verified face-safe
        # (region starts at chin-0.15fh, clone offset +45y/+10x,
        # face/lips untouched in the alone-on-BG render).
        _y0 = max(0, int(chin - 0.15 * faceH)); _y1 = int(chin + 0.70 * faceH)
        _x0 = max(0, int(cx - 1.7 * faceW)); _x1 = int(cx + 0.3 * faceW)
        _reg = np.zeros((H, W), bool); _reg[_y0:_y1, _x0:_x1] = True
        _dark = (im.max(axis=2) < 75) & _reg
        _ys, _xs = np.where(_dark)
        im[_ys, _xs] = im[np.minimum(_ys + 45, H - 1),
                          np.minimum(_xs + 10, W - 1)]
    m = ft.selfie_mask(im)
    m = ft.component_containing(m, cx, cy)
    # restrict to head+torso ellipse union (kills neighbours bleeding in)
    ell_h = np.zeros((H, W), np.uint8)
    exh, eyh = (1.35, 2.00) if pose else (1.15, 2.00) if costumed else (0.72, 0.78)
    cv2.ellipse(ell_h, (int(cx), int(cy)), (int(exh * faceW), int(eyh * faceH)), 0, 0, 360, 255, -1)
    torso_cy = chin + (H - chin) * (0.55 if pose else 0.45)
    ell_t = np.zeros((H, W), np.uint8)
    txf = 1.65 if side else 1.5 if seated else 1.15 if costumed else (0.80 if n == 9 else 0.95)
    _tcx = int(cx + (side_dir * 0.35 * faceW if side else 0))
    cv2.ellipse(ell_t, (_tcx, int(torso_cy)), (int(txf * faceW), int((H - chin) * (0.65 if pose else 0.58))), 0, 0, 360, 255, -1)
    if no_ellipse:
        # v28 trial (user): alpha straight from segmentation, no
        # ellipse-union restriction (ellipse arcs slice shoulders
        # with straight segments). Caller VIEWs the alone cutout
        # before adopting.
        pass
    else:
        union = cv2.dilate(np.maximum(ell_h, ell_t), np.ones((15, 15), np.uint8))
        m[union == 0] = 0
    # (v2 costume pass: no headdresses - the p09 white-kruseler
    # add-back from v1 is removed; own hair restored in generation)
    m = ft.fill_holes(m)
    ys, xs = np.where(m > 0)
    bx0, by0, bh = xs.min(), ys.min(), m.shape[0]
    if n == 3 and not gen_bust:  # neighbour cheek at left-bottom
        lim = int((ov[:, 0].min() - bx0) - 0.34 * faceW)
        m[:, :max(0, lim)] = 0
    if n == 10 and not gen_bust:  # neighbour forehead at bottom centre
        m[int(bh * 0.76):, :] = 0
    if n == 7 and not gen_bust:
        m[int(bh * 0.93):, :] = 0
    if n == 1 and not gen_bust:  # sleeve fragment, only below chin row
        fcx = ov[:, 0].mean() - bx0
        lim = int(fcx - 0.62 * faceW)
        chin_row = int(ov[:, 1].max() - by0)
        m[chin_row:, :max(0, lim)] = 0
    m = ft.fill_holes(m)
    k = max(9, int(min(m.shape) * 0.035) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    if n == 9 and regen1500:  # neighbour bleed: generated bust's background guests (headwear woman left of head, man right at 688px bust) merge into the selfie component via the k~24 closing bridge; final trims AFTER closing, head rows only (gown below chin untouched; margin diag-verified on the alone cutout: guests gone, hair edge intact)
        lim_l = int(ov[:, 0].min() - 0.30 * faceW)
        lim_r = int(ov[:, 0].max() + 0.30 * faceW)
        chin_row = int(ov[:, 1].max())
        m[:chin_row, :max(0, lim_l)] = 0
        m[:chin_row, lim_r:] = 0
    ys, xs = np.where(m > 0)
    return (im[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(),
            m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())
