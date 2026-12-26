#!/usr/bin/env python3
"""Replace seat 2's whole head (hair + face + ears) from the uploaded crop.

The castle build kept the *target* seat person's platinum hair and warped
only the source face in, which left a pale hairline band, a dark root arc,
a fuzzy contour halo and a hard temple edge (see defect-log).  The user
asked for a complete head replacement from the best crop.

Source of truth: faces_input/new_20261226/person_02.png (560x680, the only
person_02 crop; byte-identical to the user-attached copy).  Deterministic
only — selfie segmentation (builder's face_tools), similarity warp by iris
line, luminance/warmth grade toward the scene-matched old graft, feathered
composite with a neck fade.  verify_outside gate: bit-exact outside the
allowed union or nothing is written.

Usage:
  python3 replace_s02_head.py [--input IMG] [--source IMG] [--output IMG]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "castle-banquet-uploads" / "scripts"))

import clean_face_mottle as cfm  # noqa: E402
import face_tools as ft  # noqa: E402
from inpaint_tools import exemplar_inpaint, lama_inpaint, load_lama_session, verify_outside  # noqa: E402


def mesh_full(img):
    import mediapipe as mp
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=True) as fm:
        r = fm.process(rgb)
    if not r.multi_face_landmarks:
        raise SystemExit("no face found in source crop")
    lm = r.multi_face_landmarks[0].landmark
    H, W = img.shape[:2]
    return np.array([[p.x * W, p.y * H] for p in lm])


def skin_median(img, pts):
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    faceW = float(ov[:, 0].max() - ov[:, 0].min())
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [ov.astype(np.int32).reshape(-1, 1, 2)], 255)
    k = max(3, int(faceW * 0.08) | 1)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    ed = float(np.hypot(*(np.array(pts[473]) - np.array(pts[468])))) or faceW * 0.25
    for i in cfm.FEAT_IDX:
        if i < len(pts):
            r_ = int(max(4, ed * 0.45)) if i in (468, 473) else int(max(3, ed * 0.26))
            cv2.circle(mask, (int(pts[i][0]), int(pts[i][1])), r_, 0, -1)
    vals = img[mask > 0].reshape(-1, 3)
    return np.median(vals, axis=0) if len(vals) else np.array([128.0] * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="faces_output/masterpiece_faces_castle_refined.jpg")
    ap.add_argument("--source", default="faces_input/new_20261226/person_02.png")
    ap.add_argument("--output", default="/tmp/s02_fullhead_candidate.jpg")
    ap.add_argument("--seat", type=int, default=2)
    args = ap.parse_args()

    castle = cv2.imread(args.input)
    src = cv2.imread(args.source)
    if castle is None or src is None:
        raise SystemExit("cannot read input/source")
    H, W = castle.shape[:2]

    spts = mesh_full(src)
    tpts = np.array(cfm.seat_landmarks(castle, args.seat), float)
    sov = np.array([spts[i] for i in ft.FACE_OVAL], float)
    scx, scy = sov.mean(axis=0)
    chin_y = float(spts[152][1])

    # --- head mask in source: subject component, head box, no background man
    comp = ft.component_containing(ft.selfie_mask(src), scx, scy)
    head = comp.copy()
    box = np.zeros_like(head)
    # resolution-independent geometry (fractions of the source face size;
    # tuned on the 560x680 crop, must also work for the restored gen crop)
    fW0 = float(sov[:, 0].max() - sov[:, 0].min())
    fH0 = float(sov[:, 1].max() - sov[:, 1].min())
    bx0 = int(sov[:, 0].min() - 0.31 * fW0); bx1 = int(sov[:, 0].max() + 0.13 * fW0)
    by0 = int(sov[:, 1].min() - 0.48 * fH0); by1 = int(chin_y + 0.31 * fH0)
    box[max(0, by0):by1, max(0, bx0):bx1] = 255
    head = np.where((head > 0) & (box > 0), 255, 0).astype(np.uint8)
    manzone = np.zeros_like(head)
    manzone[:int(sov[:, 1].min() + 0.06 * fH0), int(sov[:, 0].max() + 0.06 * fW0):] = 255
    excluded = int(((head > 0) & (manzone > 0)).sum())
    head = np.where((head > 0) & (manzone == 0), 255, 0).astype(np.uint8)
    head = ft.fill_holes(head)
    # re-apply box after hole filling (holes only inside silhouette anyway)
    head = np.where((head > 0) & (box > 0), 255, 0).astype(np.uint8)
    ys, xs = np.where(head > 0)
    print(f"[fullhead] head bbox x{xs.min()}-{xs.max()} y{ys.min()}-{ys.max()} "
          f"px={len(xs)} manzone_excluded={excluded}")

    # alpha: slight erosion kills seg fringe, neck fade at the bottom
    _ek = max(5, int(round(fW0 * 0.028)) | 1)
    a = cv2.erode(head, np.ones((_ek, _ek), np.uint8)).astype(np.float32) / 255.0
    a0 = a.copy()  # pre-cut alpha, restored for the ear island below
    fade = np.ones(src.shape[0], np.float32)
    y0, y1 = chin_y + 0.014 * fH0, chin_y + 0.056 * fH0
    fade[int(y0):int(y1)] = np.linspace(1, 0, max(1, int(y1) - int(y0)))
    fade[int(y1):] = 0.0
    a *= fade[:, None]
    # below the chin keep only neck width: source collar stripes and the
    # long side hair must not show over the castle dress
    faceW_s = float(sov[:, 0].max() - sov[:, 0].min())
    neck_cx = float(spts[152][0])
    band = np.ones(src.shape[:2], np.float32)
    band[:, :int(neck_cx - 0.22 * faceW_s)] = 0.0
    band[:, int(neck_cx + 0.22 * faceW_s):] = 0.0
    band = cv2.GaussianBlur(band, (0, 0), 3.0 * fW0 / 251.0)
    # beside-jaw zone (from chin-0.15*faceH down): wider band, so the source
    # collar beside the jaw is cut while jaw-side hair roots survive
    faceH_s = float(sov[:, 1].max() - sov[:, 1].min())
    band2 = np.ones(src.shape[:2], np.float32)
    band2[:, :int(neck_cx - 0.34 * faceW_s)] = 0.0
    band2[:, int(neck_cx + 0.34 * faceW_s):] = 0.0
    band2 = cv2.GaussianBlur(band2, (0, 0), 3.0 * fW0 / 251.0)
    side = np.zeros(src.shape[0], np.float32)
    side[int(chin_y - 0.15 * faceH_s):] = 1.0
    a *= (1 - side)[:, None] + side[:, None] * band2
    below = np.zeros(src.shape[0], np.float32)
    below[int(chin_y) + 2:] = 1.0
    a *= (1 - below)[:, None] + below[:, None] * band
    # beside-jaw cut: from chin-0.28*faceH down keep only +-0.30*faceW
    # (collar/shoulder beside the jaw must not transplant; ear restored below)
    band3 = np.ones(src.shape[:2], np.float32)
    band3[:, :int(neck_cx - 0.30 * faceW_s)] = 0.0
    band3[:, int(neck_cx + 0.30 * faceW_s):] = 0.0
    band3 = cv2.GaussianBlur(band3, (0, 0), 3.0 * fW0 / 251.0)
    jaw = np.zeros(src.shape[0], np.float32)
    jaw[int(chin_y - 0.28 * faceH_s):] = 1.0
    a *= (1 - jaw)[:, None] + jaw[:, None] * band3
    # bright collar/shirt pixels beside the jaw are subject-component too;
    # drop highlights in that box (black hair and ear skin are far darker)
    hsv_s = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
    bb_s, gg_s, rr_s = [src[:, :, i].astype(np.int16) for i in range(3)]
    bright = hsv_s[:, :, 2] > 165
    cool = (hsv_s[:, :, 2] > 110) & (bb_s >= rr_s - 10)  # white/blue collar stripes
    region = np.zeros(src.shape[:2], bool)
    region[int(chin_y - 0.30 * fH0):int(chin_y + 0.33 * fH0),
           max(0, bx0):int(neck_cx - 0.11 * fW0)] = True
    a[(bright | cool) & region] = 0.0
    # ear island: restore the (viewer-left) ear + earring cut by the jaw band
    _ear_fb = np.array([scx - 0.45 * fW0, chin_y - 0.26 * fH0])
    _ok = (sov[:, 0].min() - 0.35 * fW0 <= spts[234][0] <= scx
           and chin_y - 0.58 * fH0 <= spts[234][1] <= chin_y - 0.03 * fH0)
    ear_c = spts[234] if _ok else _ear_fb
    ear_c_src = ear_c
    ear = np.zeros(src.shape[:2], np.float32)
    cv2.ellipse(ear, (int(ear_c[0]), int(ear_c[1])),
                (max(8, int(round(0.167 * fW0))), max(8, int(round(0.160 * fH0)))),
                0, 0, 360, 1.0, -1)
    ear = cv2.GaussianBlur(ear, (0, 0), 3.0 * fW0 / 251.0)
    a = np.maximum(a, ear * a0)
    a = cv2.GaussianBlur(a, (0, 0), 1.6 * fW0 / 251.0)

    # --- similarity warp by iris line: source -> castle frame
    sL, sR = spts[468], spts[473]
    tL, tR = tpts[468], tpts[473]
    s_mid, t_mid = (sL + sR) / 2, (tL + tR) / 2
    scale = np.hypot(*(tR - tL)) / np.hypot(*(sR - sL))
    ang = np.arctan2(*(tR - tL)[::-1]) - np.arctan2(*(sR - sL)[::-1])
    ca, sa = np.cos(ang) * scale, np.sin(ang) * scale
    M = np.array([[ca, -sa, t_mid[0] - (ca * s_mid[0] - sa * s_mid[1])],
                  [sa, ca, t_mid[1] - (sa * s_mid[0] + ca * s_mid[1])]], np.float32)
    print(f"[fullhead] scale={scale:.3f} rot={np.degrees(ang):+.1f}deg")

    warped = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    wa = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    wa = cv2.GaussianBlur(wa, (0, 0), 1.0)

    # --- grade toward scene: luminance power from skin means + slight warmth
    s_skin = skin_median(src, spts)
    t_skin = skin_median(castle, tpts)
    lum = float(t_skin.mean() / max(1.0, s_skin.mean()))
    factor = float(np.clip(lum ** 0.35, 0.85, 1.22))
    gains = np.array([0.94, 1.00, 1.04], np.float32)  # BGR warmth
    graded = np.clip(warped.astype(np.float32) * (factor * gains), 0, 255)
    print(f"[fullhead] skin src={s_skin.round(0)} tgt={t_skin.round(0)} "
          f"lum={lum:.3f} factor={factor:.3f}")

    # --- de-fringe: semi-transparent wisps at the hair edge carry light
    # source-bg bleed and read as white hair (crown blob QA).  Pull fringe
    # luminance to the hair-interior field; solid interior and the
    # below-eye-line fringe (jaw/neck) untouched.
    gray_w = cv2.cvtColor(np.clip(graded, 0, 255).astype(np.uint8),
                          cv2.COLOR_BGR2GRAY).astype(np.float32)
    known_h = ((wa > 0.95) & (gray_w < 110)).astype(np.float32)
    num_h = cv2.GaussianBlur(gray_w * known_h, (0, 0), 10)
    den_h = cv2.GaussianBlur(known_h, (0, 0), 10)
    field_h = np.where(den_h > 0.05, num_h / np.maximum(den_h, 1e-6), 45.0)
    field_h = np.clip(field_h, 25.0, 85.0)
    fringe = ((wa > 0.04) & (wa < 0.92)).astype(np.float32)
    a_h = np.clip((gray_w - field_h - 10.0) / 40.0, 0, 1) * fringe
    a_h = np.clip(cv2.GaussianBlur(a_h, (0, 0), 1.5), 0, 1)
    a_h[wa >= 0.97] = 0.0
    a_h[int(t_mid[1]) + 10:, :] = 0.0
    ratio_h = np.clip((field_h + 6.0) / np.maximum(gray_w, 1.0), 0.15, 1.0)
    graded = np.clip(graded * (1 - a_h + a_h * ratio_h)[:, :, None], 0, 255)
    print(f"[fullhead] defringe px={int((a_h > 0.03).sum())}")

    # --- plate first: inpaint the WHOLE old-head ellipse (minus neighbour
    # protections) so LaMa context holds no platinum hair to continue
    # (ring-fill regrew it in v3/v4 QA).  New head composites over the plate.
    tov = np.array([tpts[i] for i in ft.FACE_OVAL], float)
    tfW = float(tov[:, 0].max() - tov[:, 0].min())
    tfH = float(tov[:, 1].max() - tov[:, 1].min())
    ec = (float(tov[:, 0].mean()), float(tov[:, 1].mean()) - 0.14 * tfH)
    zone = np.zeros((H, W), np.uint8)
    cv2.ellipse(zone, (int(ec[0]), int(ec[1])), (int(1.30 * tfW), int(1.48 * tfH)),
                0, 0, 360, 255, -1)
    y_limit = int(tov[:, 1].max() + 0.10 * tfH)
    zone[y_limit:, :] = 0  # plate stops at the chin: neck/dress stay original

    def oval_filled(seat):
        p = np.array(cfm.seat_landmarks(castle, seat), float)
        o = np.array([p[i] for i in ft.FACE_OVAL], float)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [o.astype(np.int32).reshape(-1, 1, 2)], 255)
        return m

    prot = np.zeros((H, W), np.uint8)
    if args.seat - 1 >= 1:
        prot = cv2.bitwise_or(prot, cv2.dilate(oval_filled(args.seat - 1), np.ones((13, 13), np.uint8)))
    if args.seat + 1 <= 12:
        prot = cv2.bitwise_or(prot, cv2.dilate(oval_filled(args.seat + 1), np.ones((7, 7), np.uint8)))
    if args.seat == 2:
        # S03's auburn hair core survives the S02 plate (v9 ruling)
        bb, gg, rr = [castle[:, :, i].astype(np.int16) for i in range(3)]
        reddish_c = (((rr - bb) > 45) & (rr > 90)).astype(np.uint8) * 255
        reddish_c[:, :660] = 0
        prot = cv2.bitwise_or(prot, cv2.erode(reddish_c, np.ones((9, 9), np.uint8)))
    oldhair = np.where((zone > 0) & (prot == 0), 255, 0).astype(np.uint8)
    oldhair = cv2.morphologyEx(oldhair, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    oldhair = np.where((oldhair > 0) & (prot == 0), 255, 0).astype(np.uint8)
    print(f"[fullhead] old platinum hair px={int((oldhair > 0).sum())}")
    base = castle
    if int((oldhair > 0).sum()) > 200:
        base = lama_inpaint(castle, oldhair, load_lama_session())
        base = np.where((oldhair > 0)[:, :, None], base, castle)

    # old curls lying on the dress below the plate: exemplar from the knit
    hsv_b = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
    curl = ((hsv_b[:, :, 2] > 120) & (hsv_b[:, :, 1] < 95)).astype(np.uint8) * 255
    cbox = np.zeros((H, W), np.uint8)
    _cx0 = int(round(tov[:, 0].min() - 0.40 * tfW)); _cx1 = int(round(tov[:, 0].max() + 0.68 * tfW))
    _cy0 = max(0, int(round(y_limit - 0.39 * tfH))); _cy1 = int(round(y_limit + 0.76 * tfH))
    cbox[_cy0:_cy1, _cx0:_cx1] = 255
    cover2 = cv2.dilate((wa > 0.03).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    curl = np.where((curl > 0) & (cbox > 0) & (cover2 == 0) & (prot == 0), 255, 0).astype(np.uint8)
    curl = cv2.morphologyEx(curl, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(curl, 8)
    keep_ids = [i for i in range(1, n2) if stats2[i, cv2.CC_STAT_AREA] >= 25]
    curl = np.where(np.isin(lab2, keep_ids), 255, 0).astype(np.uint8)
    print(f"[fullhead] dress curls px={int((curl > 0).sum())}")
    if int((curl > 0).sum()) > 150:
        rx0 = max(0, int(round(tov[:, 0].min() - 0.74 * tfW))); ry0 = _cy0
        rx1 = min(W, int(round(tov[:, 0].max() + 1.03 * tfW))); ry1 = min(H, _cy1 + 20)
        roi = base[ry0:ry1, rx0:rx1].copy()
        filled = exemplar_inpaint(roi, curl[ry0:ry1, rx0:rx1], patch=9, search_radius=140)
        m2 = curl[ry0:ry1, rx0:rx1] > 0
        sub = base[ry0:ry1, rx0:rx1]
        sub[m2] = filled[m2]
        base[ry0:ry1, rx0:rx1] = sub
        oldhair = cv2.bitwise_or(oldhair, curl)

    out = base.astype(np.float32) * (1 - wa[:, :, None]) + graded * wa[:, :, None]
    out = np.rint(np.clip(out, 0, 255)).astype(np.uint8)

    # --- hair-zone de-light: bright source-bg gaps inside flyaway clusters
    # (solid alpha; the crop's light background shows between strands) read
    # as white hair.  Pull every pixel in the hair zone (wa dilated 12px,
    # face oval + ear protected) that is brighter than the hair field down
    # to it.  Skin/ear/window-safe by construction of the zone.
    gray_o = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    known_o = ((wa > 0.95) & (gray_o < 110)).astype(np.float32)
    num_o = cv2.GaussianBlur(gray_o * known_o, (0, 0), 10)
    den_o = cv2.GaussianBlur(known_o, (0, 0), 10)
    field_o = np.where(den_o > 0.05, num_o / np.maximum(den_o, 1e-6), 45.0)
    field_o = np.clip(field_o, 25.0, 85.0)
    oval_t = np.array([tpts[i] for i in ft.FACE_OVAL], float)
    prot_skin = np.zeros((H, W), np.uint8)
    cv2.fillPoly(prot_skin, [oval_t.astype(np.int32).reshape(-1, 1, 2)], 255)
    prot_skin = cv2.dilate(prot_skin, np.ones((19, 19), np.uint8))
    ear_t = M[:, :2] @ ear_c_src + M[:, 2]  # ear centre actually used above
    ear_m = np.zeros((H, W), np.uint8)
    cv2.ellipse(ear_m, (int(ear_t[0]), int(ear_t[1])), (26, 34), 0, 0, 360, 255, -1)
    prot_skin = cv2.bitwise_or(prot_skin, cv2.dilate(ear_m, np.ones((11, 11), np.uint8)))
    hair_zone = cv2.dilate((wa > 0.5).astype(np.uint8) * 255, np.ones((51, 51), np.uint8))
    hair_zone = np.where((hair_zone > 0) & (prot_skin == 0), 255, 0).astype(np.uint8)
    a_o = np.clip((gray_o - field_o - 12.0) / 45.0, 0, 1) * (hair_zone > 0)
    a_o = np.clip(cv2.GaussianBlur(a_o, (0, 0), 2.0), 0, 1)
    a_o[prot_skin > 0] = 0.0
    ratio_o = np.clip((field_o + 6.0) / np.maximum(gray_o, 1.0), 0.15, 1.0)
    out = np.rint(np.clip(out.astype(np.float32)
                          * (1 - a_o + a_o * ratio_o)[:, :, None], 0, 255)).astype(np.uint8)
    print(f"[fullhead] hair-zone delight px={int((a_o > 0.03).sum())} ear_t={ear_t.round(0)}")

    allowed = cv2.dilate(((wa > 0.02) | (oldhair > 0) | (hair_zone > 0)).astype(np.uint8) * 255,
                         np.ones((31, 31), np.uint8))
    outside = verify_outside(castle, out, allowed)
    changed = int((np.abs(out.astype(int) - castle.astype(int)).max(axis=2) > 0).sum())
    print(f"[fullhead] changed_px={changed} outside_diff={outside}")
    if outside != 0:
        raise SystemExit("outside-mask pixels changed — refusing to write")
    if not cv2.imwrite(args.output, out, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise SystemExit(f"cannot write {args.output}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
