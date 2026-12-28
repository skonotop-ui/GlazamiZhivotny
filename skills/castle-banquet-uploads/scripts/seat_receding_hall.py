#!/usr/bin/env python3
"""Seat all 12 people along the receding castle table (classroom layout).

Adopted 2026-12-26 after user approval of the preview experiment
(commit e308994), replacing the frontal-row seat_clean_hall.py
(removed 2026-12-26; recoverable from git history): people sit along
a long table receding from the camera on castle_hall_clean_v7.jpg —
left row p01-p04, far-end row p05-p08, right row p09-p12 (4-4-4,
user-supplied reference seating; slots decompressed 2026-12-26 so no
neighbour covers a face — see SLOTS). Side seats use TURNED busts
(person_NN_side_gen.jpg: torso toward the table centre, head to
camera; bust_cutout fallbacks: seated_gen, costumed_gen, raw crop).
Far row p05-p08 keeps frontal seated gens.

Method (synced with code constants 2026-12-26): bust cutouts
(build_masterpiece.bust_cutout, side mode for side seats) placed by
face-oval centre scaled to the slot faceH; alpha Gaussian blur
sigma 1.4*OUT_SCALE + guided-filter snap; far-row alpha steepened
(halo suppression). Alpha clipped per seat by signed distance to
that seat's table-edge line (L/R/F segments, soft clip, EXT_OV*faceH
past the edge: p01 1.45, p04 1.35, other side seats 0.9, p12 1.2, far
default 0.90) so hands rest on the tabletop. p04 alpha additionally
erode+steepened (curly-hair halo fix, audit 2026-12-27). Gen tabletop strip below the
hands cut per side seat at chin+STRIP_CUT*faceH (measured hand
depths, see STRIP_CUT). Below-chin warp (faces untouched): vertical
compression 0.75; horizontal k=0.88 side seats (far 1.0) with WARP
overrides {1:(0.92,1.15), 12:(0.84,1.15)} (realism pass 2026-12-27:
heads read oversized vs compressed torsos; hand-depth taper x0.82
below 1.2fh keeps hands anatomical); shear toward the table
linear 0.30*depth capped 0.85*faceH, quadratic ease for p01/p12
capped 1.15*faceH. Residual gen strip darkened up to -38%. Far row:
figure-only blur sigma 0.40*OUT_SCALE with the face oval protected
sharp. Per-figure luminance grade toward local bg (exp 0.42, clip
[0.80,1.02]) + candle warmth (B x0.86, R x1.09); soft contact shadow
(0.24) at the table edge; unifying film grain sigma 3.0 (seed 7).
Composite order back-to-front (ORDER). Warp remap output is padded
on the overflow side(s) so sheared fingertips past the source bbox
are not amputated at the fig edge (audit 2026-12-27). Foreground
chair backs are drawn by this seater (_draw_chair,
chair_back_cutout.png) just before p02 and p11, slats faded below
tabletop level into the under-table shadow.

IMPORTANT: this output alone is NOT the shipped final. Always run
polish_tabletop.py, then polish_settings.py, on both scales after
any seater rebuild (see SKILL.md — skipping them silently drops
the polish layers).

Output: faces_output/masterpiece_hall_costumed.jpg (1x, 1792x1008),
masterpiece_hall_costumed_2x.jpg with arg 2 (3584x2016).
Run from repo root:
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 skills/castle-banquet-uploads/scripts/seat_receding_hall.py
  ... seat_receding_hall.py 2
Verify: identity_embeddings.py --side-gens (source gate; p02/p03/p09
flagged [CIRCULAR] restored-gen sources — add --raw-src for raw-crop
comparison) and --final-path faces_output/masterpiece_hall_costumed_2x.jpg
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_masterpiece as B
import face_tools as ft  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BG = os.path.join(ROOT, 'faces_input', 'clean_start',
                  'castle_hall_clean_v14.jpg')  # v14: v12 + antler-only smooth darken inside the six banner boxes (cloth untouched; the v13 cloth+antler binned pass posterized the fabric and was reverted, visual-priority pass 2026-12-27); v13: v12 + banner contrast pass (posterized, superseded by v14); v12: v11 + chandelier ring flames regenerated varied (panels P1/P2) + sconce flames deterministically varied (flip/scale/lean per instance); v11: v10 + R-wall antler panels regenerated (R1-R5); v10: v8 + back-wall banners regenerated (proper branching antlers, lion ghosts removed); v8: gold/black antlers + chains on v7
_arg = sys.argv[1].rstrip('x') if len(sys.argv) > 1 else '1'
try:
    OUT_SCALE = float(_arg)
except ValueError:  # imported by the identity verifier with its own argv
    OUT_SCALE = 1.0
OUT = os.path.join(ROOT, 'faces_output',
                   'masterpiece_hall_costumed.jpg' if OUT_SCALE == 1 else
                   f'masterpiece_hall_costumed_{OUT_SCALE:g}x.jpg')
BASE_W, BASE_H = 1792, 1008
_STAGE_DUMP = os.environ.get('SEATER_STAGE_DUMP')  # v29: env-gated stage dumps (native/placed alpha + after-insert canvas crop); no pixel effect when unset

# Table edge segments in 1792x1008 coords (measured on the 1280x720
# v3 generation, x1.4): L/R long edges, F far short edge. The table
# side of each line is where hands may rest (ext past the line).
LINES = {
    'L': ((173, 853), (700, 630)),
    'R': ((1678, 853), (1150, 630)),
    'F': ((700, 630), (1150, 630)),
}  # v24 user perspective table corners (1x of 3584x2016
# near (345,1706)/(3355,1706), far (1400,1260)/(2300,1260))
# slots: (person, face_cx, face_cy, target_faceH, edge, dir)
# dir: +1 left row (body faces right), -1 right row (faces left), 0 far end
# FG inward shift (+30px) REJECTED 2026-12-26: covered p02/p11 faces.
SLOTS = [  # v24 user perspective pass (2026-12-27): cx/fh from
    # measured head targets (3584x2016 -> 1x), fh = old*factor per
    # person (p01 x0.97, p02 x0.79, p03 x0.74, p04 x0.66, far x0.77,
    # p09 x0.76, p10/p11 x0.79, p12 x0.91); cy approx oval centre,
    # exact placement by EYE_Y below. Old slots in defect-log v23.
    (1, 343, 514, 138, 'L', 1), (2, 528, 520, 90, 'L', 1),
    (3, 620, 524, 70, 'L', 1), (4, 678, 525, 51, 'L', 1),
    (5, 813, 527, 53, 'F', 0),
    (6, 888, 527, 52, 'F', 0), (7, 963, 527, 52, 'F', 0),
    (8, 1038, 527, 53, 'F', 0),
    (9, 1138, 527, 59, 'R', -1), (10, 1252, 524, 74, 'R', -1),  # v24: user x spacing 115px@2x half-covers p09 face with p10 hair (VIEW) -> widened pair
    (11, 1323, 520, 90, 'R', -1), (12, 1508, 512, 129, 'R', -1),
]
EYE_Y = {1: 489, 2: 504, 3: 511, 4: 516, 5: 518, 6: 518, 7: 518,
         8: 518, 9: 516, 10: 511, 11: 504, 12: 489}  # 1x eye-line targets (user 3584x2016 /2); horizon y535
ORDER = [5, 6, 7, 8, 4, 9, 3, 10, 2, 11, 1, 12]  # back-to-front
FAR_NOELLIPSE = (5, 6, 7, 8)  # v29: segmentation alpha for the whole far row (ellipse union slices garments AND lets the frame-wide bottom strip through; frame-edge cuts are re-shaped by _far_frame_trim instead)
CHAIR_SEATS = {1: (2.5, -0.35, -0.35), 12: (2.5, -0.35, 0.35)}  # v30b pilot tuned: rail above shoulders wider than head (v30 pilot rail hid behind torso, slat fragments only)  # v30 pilot (user-authorized): whole-image chair backs behind FG end guests; (width_fh, top_offset_fh rel slot cy, centre_offset_fh outward)
# below-chin warp overrides (horiz compression k, shear cap in faceH).
# Side seats use TURNED busts (person_NN_side_gen.jpg, generated
# 2026-12-26 after the user lifted the no-new-crops ban: torso turned
# ~45deg toward the table centre, head to camera, dual-reference
# pose transfer, gate >=0.942, A/B-previewed in seat). Frontal seated
# gens remain as fallback inside bust_cutout if a side file is absent.
# Far row keeps frontal seated gens (in the original they face the
# camera across the table).
WARP = {1: (1.06, 1.15), 12: (0.98, 1.15)}  # FG pair; v6 strong pass 2026-12-27 from 0.92/0.84 (v5 widening pixel-measured real but below perception threshold at full frame; user: 'nothing changed')
TAPER = {1: 0.48, 12: 0.48}  # FG pair deep hand taper; v6 diag: global 0.35 cancels against raised k_w (kk_hand 0.689 vs v5 0.754 = -9% only), fingertips stayed on plate rim; 0.48 -> kk 0.55, retreat ~39px@1x
# v22 pilot (user 2026-12-27): p12's OWN generated tabletop is removed
# by alpha mask instead of v21 tone-matching (tone kept the board
# edges/perspective). Tableline at 878/1034 of the cut height measured
# on bust_cutout(12, side_dir=-1); protector = GrabCut hands+goblet
# in the lower band (see _p12_wood_keep). Pilot seat only until VIEW.
WOOD_MASK_TABLELINE = {1: 0.81, 2: 0.83, 3: 0.84, 4: 0.86, 5: 0.86,
                       6: 0.85, 7: 0.84, 8: 0.84, 9: 0.87, 10: 0.88,
                       11: 0.85, 12: 878 / 1034}  # fraction of cut height, measured per bust (v25 proto sheet)
STRIP_CUT = {1: 1.98, 2: 1.95, 3: 1.95, 4: 1.95, 9: 1.85, 10: 1.82, 11: 1.88, 12: 2.25}  # cut just below gen hands on each side seat (measured hand depths); far row unaffected; p12 1.78->1.95 (audit 2026-12-27: fist bottom sliced); v17 p12 1.95->2.25 so the strip-cut edge falls behind table/chair instead of diagonal across the fur at 2x
EXT_OV = {1: 1.45, 2: 0.9, 3: 0.9, 4: 1.35, 9: 0.9, 10: 0.9, 11: 0.9, 12: 1.75}  # per-person clip ext past edge (x faceH); far row default 0.90, side 0.30; p04 0.9->1.35 (audit 2026-12-27: fingertips clipped to a fist, natural fingertip dist ~1.14fh); v17 p12 1.2->1.75 so the natural fur contour, not the table-edge clip line, bounds the torso (straight diagonal cut at 2x)



CHAIR = None  # BGRA cutout, lazily loaded

def _draw_chair(canvas, cx1x, top1x, w1x):
    # chair backs behind side seats (drawn before all figures so
    # neighbours stay in front); positions in 1x coords
    global CHAIR
    if CHAIR is None:
        CHAIR = cv2.imread(os.path.join(ROOT, 'faces_input', 'clean_start',
                                         'chair_back_cutout.png'),
                           cv2.IMREAD_UNCHANGED)
        assert CHAIR is not None and CHAIR.shape[2] == 4
    H, W = canvas.shape[:2]
    w = int(round(w1x * OUT_SCALE))
    h = int(round(w * CHAIR.shape[0] / CHAIR.shape[1]))
    ch = cv2.resize(CHAIR, (w, h), interpolation=cv2.INTER_AREA)
    x0 = int(round(cx1x * OUT_SCALE)) - w // 2
    y0 = int(round(top1x * OUT_SCALE))
    xs0, xs1 = max(0, x0), min(W, x0 + w)
    ys0, ys1 = max(0, y0), min(H, y0 + h)
    if xs1 <= xs0 or ys1 <= ys0:
        return
    sub = ch[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0].astype(np.float32)
    a = (sub[:, :, 3] / 255.0)[:, :, None]
    # v17 deep pass (2026-12-27): solid dark panel behind the ladder
    # slats (row-span fill of the chair silhouette) — the open gaps
    # alone read as semi-transparent bars with the floor/wall showing
    # through beside the torsos (critique pass, confirmed at 2x).
    # Slats keep their brighter wood on top of the panel. Below the
    # tabletop (880 in 1x) panel+slats fade only to 0.55 (v19: the
    # 0.12 fade read as semi-transparent ghost slats at full frame;
    # the panel's bottom taper still avoids a hard rectangle edge).
    _fy = (np.arange(ys0, ys1, dtype=np.float32) / OUT_SCALE
           - 880.0) / 128.0
    _fade = 1.0 - 0.45 * np.clip(_fy, 0.0, 1.0) ** 2
    rgb = sub[:, :, :3] * 0.72
    rgb[:, :, 0] *= 0.88; rgb[:, :, 2] *= 1.06  # candle warmth
    _a0 = a[:, :, 0]
    _panel = np.zeros_like(_a0)
    for _r in np.where((_a0 > 0.25).any(axis=1))[0]:
        _xs = np.where(_a0[_r] > 0.25)[0]
        _panel[_r, _xs.min():_xs.max() + 1] = 1.0
    # v18: blur the panel silhouette and taper its bottom third away
    # — the hard row-span rectangle read as a flat block over the
    # floor at the frame corners (critique pass priority 4)
    _panel = cv2.GaussianBlur(_panel, (0, 0), 2.2 * OUT_SCALE)
    _ph = _panel.shape[0]
    _tap = np.clip((_ph - np.arange(_ph, dtype=np.float32))
                   / max(2.0, 0.35 * _ph), 0.0, 1.0)
    _panel = _panel * _tap[:, None]
    # v20 whole chairs: below the seat board only the two outer
    # posts (legs) stay solid; centre slats fade to 0.22 and the
    # panel to 0.30 so floor shows between the legs instead of a
    # picket-fence block (user full-frame review of v19)
    _sy = int(0.82 * _a0.shape[0])
    _sy1 = min(_a0.shape[0] - 1, _sy + int(0.07 * _a0.shape[0]))
    if _sy < _a0.shape[0]:
        _sxs = np.where(_a0[_sy] > 0.25)[0]
        if len(_sxs) > 10:
            _leg = np.zeros_like(_a0)
            _lw = max(6, int(0.10 * _a0.shape[1]))
            _leg[:, max(0, int(_sxs.min()) - 2):
                    int(_sxs.min()) + _lw] = 1.0
            _leg[:, int(_sxs.max()) - _lw:
                    min(_a0.shape[1], int(_sxs.max()) + 3)] = 1.0
            _below = np.arange(_a0.shape[0]) > _sy1
            _panel[_below] *= np.where(_leg[_below] > 0, 0.9, 0.30)
            a[_below] *= np.where(_leg[_below] > 0, 1.0, 0.22)[:, :, None]
    _pa = (_panel * _fade[:, None] * 0.97)[:, :, None]
    # panel colour from the slat wood itself (median where alpha~1):
    # per-pixel rgb in the gaps is the beige asset background, which
    # painted light stripes in the first v17 test
    _wood = (np.median(rgb[_a0 > 0.5], axis=0) * 0.55
             if (_a0 > 0.5).any()
             else np.array([18.0, 14.0, 10.0], np.float32))
    canvas[ys0:ys1, xs0:xs1] = (canvas[ys0:ys1, xs0:xs1] * (1 - _pa)
                                + _wood * _pa)
    a = a * _fade[:, None, None]
    canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a) + rgb * a
    # v19 seat plank: horizontal board at the back/seat junction
    # (mostly hidden behind busts/table; gives the end chairs a
    # seat edge instead of floating slats)
    _sy = int(0.82 * _a0.shape[0])
    if _sy < _a0.shape[0]:
        _sxs = np.where(_a0[_sy] > 0.25)[0]
        if len(_sxs) > 10:
            _sm = np.zeros_like(_a0)
            _sy1 = min(_a0.shape[0] - 1,
                       _sy + int(0.07 * _a0.shape[0]))
            cv2.rectangle(_sm, (int(_sxs.min()), _sy),
                          (int(_sxs.max()), _sy1), 1.0, -1)
            _sm = (cv2.GaussianBlur(_sm, (0, 0), 1.5 * OUT_SCALE)
                   * _fade[:, None] * 0.92)
            canvas[ys0:ys1, xs0:xs1] = (
                canvas[ys0:ys1, xs0:xs1] * (1 - _sm[:, :, None])
                + (_wood * 1.8)[None, None, :] * _sm[:, :, None])


def _p12_wood_keep(cut, m, ov):
    # v22 pilot protector for p12: GrabCut on the lower band with
    # measured hand/goblet ROIs and sure strokes; the dark goblet
    # foot is force-kept (GrabCut drops it). All seed geometry is in
    # faceH units relative to the face-oval centre, measured on
    # bust_cutout(12, side_dir=-1) — absolute crop pixels differ
    # between side_dir signs. Returns float mask at source-cut
    # resolution: 1 = keep (hands/goblet), 0 = gen wood.
    alpha = (m > 128).astype(np.uint8)
    cx = float(ov[:, 0].mean()); cy = float(ov[:, 1].mean())
    fh = float(ov[:, 1].max() - ov[:, 1].min())

    def P(dx, dy):
        return (int(round(cx + dx * fh)), int(round(cy + dy * fh)))

    def W(frac):
        return max(3, int(round(frac * fh)))
    y0 = P(0, 1.324)[1]
    crop = cut[y0:]
    mask = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)

    def rect(a, b, val):
        cv2.rectangle(mask, (a[0], a[1] - y0), (b[0], b[1] - y0),
                      val, -1)

    def stroke(a, b, w):
        cv2.line(mask, (a[0], a[1] - y0), (b[0], b[1] - y0),
                 cv2.GC_FGD, w)
    rect(P(-0.584, 1.429), P(0.014, 2.484), cv2.GC_PR_FGD)   # goblet
    rect(P(-0.989, 1.816), P(-0.039, 2.468), cv2.GC_PR_FGD)   # holding hand
    rect(P(0.102, 1.939), P(1.246, 2.484), cv2.GC_PR_FGD)    # flat hand
    mask[alpha[y0:] == 0] = cv2.GC_BGD
    rect(P(-3.0, 2.538), P(3.0, 2.782), cv2.GC_BGD)   # bare tabletop bottom
    rect(P(-0.056, 2.274), P(0.155, 2.661), cv2.GC_BGD)
    rect(P(1.193, 2.274), P(1.422, 2.661), cv2.GC_BGD)
    rect(P(-1.112, 2.309), P(-0.954, 2.661), cv2.GC_BGD)
    stroke(P(-0.284, 1.533), P(-0.284, 2.414), W(0.035))
    stroke(P(-0.443, 2.026), P(-0.231, 2.308), W(0.042))
    stroke(P(-0.689, 2.131), P(-0.267, 2.324), W(0.042))
    stroke(P(0.648, 2.095), P(0.718, 2.377), W(0.049))
    stroke(P(0.331, 2.236), P(1.036, 2.394), W(0.035))
    stroke(P(-0.478, 1.603), P(-0.126, 1.603), W(0.035))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(crop, mask, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                  1, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                          np.ones((5, 5), np.uint8))
    num, lab, stats, _c = cv2.connectedComponentsWithStats(fg, 8)
    keep = np.zeros_like(fg)
    for i in range(1, num):
        comp = (lab == i)
        if stats[i, cv2.CC_STAT_AREA] > 300 and \
                np.any(comp & (mask == cv2.GC_FGD)):
            keep[comp] = 1
    full = np.zeros_like(alpha)
    full[y0:] = keep
    cv2.rectangle(full, P(-0.344, 1.954), P(-0.189, 2.433), 1, -1)  # stem
    _fc = P(-0.267, 2.430)
    cv2.ellipse(full, _fc, (W(0.205), W(0.100)), 0, 0, 360, 1, -1)  # foot
    full = cv2.dilate(full, np.ones((11, 11), np.uint8))
    return full.astype(np.float32)


def _p07_wood_keep(cut, m, ov):
    # v26: p07 (cream fur) defeats skin/metal seeding (88% of the
    # crop classifies as skin). Manual protector: flat-hand polygon
    # measured on bust_cutout(7) (fh units rel. oval centre); the
    # raised goblet/hands sit above the tableline and need no seed.
    cx = float(ov[:, 0].mean()); cy = float(ov[:, 1].mean())
    fh = float(ov[:, 1].max() - ov[:, 1].min())
    poly = [(0.089, 3.247), (0.614, 3.105), (1.140, 3.166),
            (1.241, 3.489), (1.140, 3.747), (0.816, 3.808),
            (0.453, 3.768), (0.170, 3.646), (0.069, 3.545)]
    pts = np.array([(cx + dx * fh, cy + dy * fh) for dx, dy in poly],
                   np.int32)
    keep = np.zeros(cut.shape[:2], np.uint8)
    cv2.fillPoly(keep, [pts], 1)
    keep = cv2.dilate(keep, np.ones((11, 11), np.uint8))
    return keep.astype(np.float32)


def _auto_wood_keep(cut, m, ov):
    # v25: generic protector for non-p12 seats — GrabCut seeded by
    # skin/metal components in the lower band (hands/goblets),
    # prototyped on all 12 cutouts (diag v25_maskproto2_sheet).
    alpha = (m > 128).astype(np.uint8)
    fh = float(ov[:, 1].max() - ov[:, 1].min())
    chin = float(ov[:, 1].max())
    y0 = int(chin + 0.75 * fh)
    crop = cut[y0:]
    am = alpha[y0:]
    hsv = cv2.cvtColor(cut, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(cut, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)
    _H, S, V = cv2.split(hsv)
    skin = ((Y > 45) & (Cr >= 130) & (Cr <= 180) & (Cb >= 70) &
            (Cb <= 135) &
            ((Cr.astype(int) - Cb.astype(int)) >= 22)).astype(np.uint8)
    metal = ((S < 95) & (V > 55)).astype(np.uint8)
    sm = np.maximum(skin, metal)[y0:] * am
    sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)
    num, lab, stats, _c = cv2.connectedComponentsWithStats(sm, 8)
    fgseed = np.zeros_like(sm)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 250:
            fgseed[lab == i] = 1
            x, y, w, h = [int(v) for v in stats[i, :4]]
            cv2.rectangle(mask, (max(0, x - 15), max(0, y - 15)),
                          (min(mask.shape[1], x + w + 15),
                           min(mask.shape[0], y + h + 15)),
                          cv2.GC_PR_FGD, -1)
    mask[fgseed > 0] = cv2.GC_FGD
    mask[am == 0] = cv2.GC_BGD
    mask[int(crop.shape[0] * 0.94):, :] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                      1, 0).astype(np.uint8)
    except Exception:
        fg = fgseed.copy()
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num, lab, stats, _c = cv2.connectedComponentsWithStats(fg, 8)
    keep = np.zeros_like(fg)
    for i in range(1, num):
        comp = (lab == i)
        if stats[i, cv2.CC_STAT_AREA] >= 200 and \
                np.any(comp & (fgseed > 0)):
            keep[comp] = 1
    full = np.zeros_like(alpha)
    full[y0:] = keep
    full = cv2.dilate(full, np.ones((9, 9), np.uint8))
    return full.astype(np.float32)


def _far_frame_trim(cut, m, seed):
    # v29 (stage diagnosis in diag_resid/v20/v29/): far-row generated
    # busts fill their source frame, so segmentation alpha touches the
    # crop borders over long runs (measured native: p07 left edge x=0
    # for 363 rows; ellipse versions 13-22% of torso rows at borders).
    # bust_cutout returns a tight bbox, so those frame cuts become
    # ruler-vertical seams after placement (placed-alpha runs @2x:
    # p05 100/66, p06 75/127, p07 118, p08 108/110 rows at the border).
    # Ellipse restriction does not fix it (steep ellipse sides + the
    # same border runs).
    # v29 first attempt mirror-extended garment texels past the frame
    # and cut the contour inside the mirrored zone — VIEW showed the
    # mirrored sleeve as a ghost "butterfly" blob covering p06's cup
    # and hand (diag_resid/v20/v29/v29_final_2x_p67.jpg). v29b: inset
    # only. Border-touching rows are cut back into the garment by a
    # smooth irregular depth (max 0.05*cutW native px, ~9px @1x placed)
    # so the silhouette boundary vs the neighbour behind is wavy
    # garment edge, never the frame edge; keep-mask blurred vertically
    # (sigma 6 rows) blends segment ends into the natural contour.
    H, W = m.shape[:2]
    a = (m > 127)
    lt = np.where(a[:, 0])[0]
    rt = np.where(a[:, -1])[0]
    keep = np.ones((H, W), np.float32)
    rng = np.random.default_rng(seed * 7 + 1)
    maxd = max(10, int(round(0.05 * W)))
    for rows, side in ((lt, 'L'), (rt, 'R')):
        if not len(rows):
            continue
        noise = rng.normal(0, 1, H).astype(np.float32)
        noise = cv2.GaussianBlur(noise.reshape(-1, 1), (1, 0), 9)[:, 0]
        noise = noise / (np.abs(noise).max() + 1e-6)
        depth = maxd * np.clip(0.5 + 0.5 * noise, 0.10, 1.0)
        for r in rows:
            d = max(2, int(round(depth[r])))
            if side == 'L':
                keep[r, :d] = 0.0
            else:
                keep[r, W - d:] = 0.0
    keep = cv2.GaussianBlur(keep, (0, 0), sigmaX=2, sigmaY=6)
    m2 = np.clip(a.astype(np.float32) * keep * 255.0, 0, 255).astype(np.uint8)
    print(f'[receding] frame-trim seed={seed} maxd={maxd} Lrows={len(lt)} Rrows={len(rt)}')
    return cut, m2


BANNER_QUADS_1X = [  # v31e: median(R-B) plateaus on plate 1792x1008 (cloth cores), TL,TR,BR,BL
    [(634, 176), (724, 181), (726, 522), (632, 519)],    # back-left  cloth core x635-725 y190-525
    [(1142, 156), (1236, 161), (1238, 530), (1140, 527)],  # back-right cloth core x1180-1235
    [(1336, 126), (1418, 128), (1416, 475), (1334, 473)],  # right wall A
    [(1416, 60), (1516, 66), (1546, 468), (1412, 462)],    # right wall B
    [(1518, 28), (1630, 33), (1634, 473), (1516, 468)],    # right wall C
    [(1634, 24), (1766, 29), (1768, 473), (1632, 468)],    # right wall D
]


def _banner_emblem():
    # v31f: three black antlers HORIZONTAL, stacked vertically (user
    # arrangement). Beam arcs with an up-curled tip; four two-segment
    # tines fan diagonally (v31e read as tally marks: tines vertical).
    W, H = 420, 1400
    m = np.zeros((H, W), np.uint8)
    col = (16, 13, 10)
    for cyf in (0.28, 0.50, 0.72):
        cy = int(cyf * H)
        P0 = np.array([64.0, cy + 30]); P1 = np.array([205.0, cy - 34]); P2 = np.array([348.0, cy + 16])
        def B(f):
            return (1 - f) ** 2 * P0 + 2 * (1 - f) * f * P1 + f ** 2 * P2
        pts = [B(f) for f in np.linspace(0, 1, 25)]
        pts.append(P2 + np.array([12.0, -34.0]))  # up-curled tip
        pts = np.array(pts).astype(np.int32)
        cv2.polylines(m, [pts], False, 255, 24, cv2.LINE_AA)
        for f, d1, d2, w1, w2 in (
                (0.30, (-30, -78), (-16, -44), 13, 8),
                (0.50, (-16, -92), (-6, -40), 13, 8),
                (0.70, (0, -84), (10, -36), 12, 8),
                (0.86, (14, -58), (16, -22), 11, 7)):
            b = B(f)
            t1 = b + np.array(d1, float)
            t2 = t1 + np.array(d2, float)
            cv2.line(m, tuple(b.astype(int)), tuple(t1.astype(int)), 255, w1, cv2.LINE_AA)
            cv2.line(m, tuple(t1.astype(int)), tuple(t2.astype(int)), 255, w2, cv2.LINE_AA)
        b = B(0.14)  # brow spur at the base, pointing forward-down
        cv2.line(m, tuple(b.astype(int)), tuple((b + np.array([-28.0, 20.0])).astype(int)), 255, 12, cv2.LINE_AA)
    rgb = np.tile(np.array(col, np.float32), (H, W, 1))
    a = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 1.5)
    return np.dstack([rgb, a * 255]).astype(np.float32)

_EMBLEM = None


def _fix_banners(canvas):
    # v31d: erase old motifs with a soft row-median replacement over a
    # dilated, feathered clean mask (AA ghosts removed), then warp the
    # compact emblem into an inset quad, clipped to the cloth mask.
    global _EMBLEM
    if _EMBLEM is None:
        _EMBLEM = _banner_emblem()
    Hc, Wc = canvas.shape[:2]
    ek = max(3, int(round(3 * OUT_SCALE)) | 1)
    dk = max(3, int(round(11 * OUT_SCALE)) | 1)
    for q1x in BANNER_QUADS_1X:
        q = (np.array(q1x, np.float32) * OUT_SCALE)
        mask = np.zeros((Hc, Wc), np.uint8)
        cv2.fillPoly(mask, [q.astype(np.int32)], 1)
        mask = cv2.erode(mask, np.ones((ek, ek), np.uint8))
        cmask = cv2.dilate(mask, np.ones((dk, dk), np.uint8))
        ys, xs = np.where(cmask > 0)
        if len(xs) < 500:
            continue
        x0, x1 = max(0, xs.min()), min(Wc, xs.max() + 1)
        y0, y1 = max(0, ys.min()), min(Hc, ys.max() + 1)
        m = mask[y0:y1, x0:x1] > 0
        sub = canvas[y0:y1, x0:x1].copy()
        lum = sub.mean(axis=2)
        cleaned = sub.copy()
        for r in range(sub.shape[0]):
            rm = m[r]
            if rm.sum() < 8:
                continue
            med = np.median(lum[r][rm])
            bright = rm & (lum[r] >= med)
            if bright.sum() < 4:
                continue
            gold = np.median(sub[r][bright], axis=0)
            w = np.clip((med - 6 - lum[r]) / 12.0, 0, 1) * rm
            cleaned[r] = sub[r] * (1 - w[:, None]) + gold * w[:, None]
        cw = cv2.GaussianBlur((cmask[y0:y1, x0:x1] > 0).astype(np.float32),
                              (0, 0), 2 * OUT_SCALE)
        canvas[y0:y1, x0:x1] = cleaned * cw[:, :, None] + sub * (1 - cw[:, :, None])
        # emblem into inset quad
        cen = q.mean(axis=0)
        qin = cen + (q - cen) * np.array([0.88, 0.96], np.float32)
        src = np.array([[0, 0], [_EMBLEM.shape[1] - 1, 0],
                        [_EMBLEM.shape[1] - 1, _EMBLEM.shape[0] - 1],
                        [0, _EMBLEM.shape[0] - 1]], np.float32)
        dst = qin - np.array([x0, y0], np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        bw_, bh_ = x1 - x0, y1 - y0
        warp = cv2.warpPerspective(_EMBLEM, M, (bw_, bh_),
                                   flags=cv2.INTER_LINEAR,
                                   borderValue=(0, 0, 0, 0))
        mf = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2 * OUT_SCALE)
        ea = (warp[:, :, 3] / 255.0) * mf
        cur = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = warp[:, :, :3] * ea[:, :, None] + cur * (1 - ea[:, :, None])
    print('[receding] banners fixed:', len(BANNER_QUADS_1X))
    return canvas


def line_AB(key):
    (x1, y1), (x2, y2) = LINES[key]
    return (np.array([x1, y1], float) * OUT_SCALE,
            np.array([x2, y2], float) * OUT_SCALE)


def main():
    base = cv2.imread(BG)
    assert base is not None, BG
    base = cv2.resize(base, (int(BASE_W * OUT_SCALE),
                             int(BASE_H * OUT_SCALE)),
                      interpolation=cv2.INTER_LANCZOS4)
    H, W = base.shape[:2]
    print(f'[receding] bg {W}x{H}')
    canvas = base.copy().astype(np.float32)
    canvas = _fix_banners(canvas)  # v31: banner emblems on the plate cloth
    slotmap = {s[0]: s for s in SLOTS}
    figs = {}
    for n in range(1, 13):
        figs[n] = B.bust_cutout(n, side_dir=slotmap[n][5],
                                no_ellipse=(n in FAR_NOELLIPSE))  # v29: segmentation alpha far row + frame-edge re-cut below
        if n in FAR_NOELLIPSE:
            figs[n] = _far_frame_trim(figs[n][0], figs[n][1], seed=100 + n)
        print(f'[receding] p{n:02d} cut {figs[n][0].shape[1]}x{figs[n][0].shape[0]}')
    # chair backs for ALL side seats (hist pass 2026-12-27: mid seats
    # read as hovering torsos cut by the table edge; drawn before any
    # figure so neighbours placed later cover chair edges — faces and
    # torsos always in front of slats)
    for _s in SLOTS:
        _n, _cx, _cy, _fh, _ek, _dir = _s
        # v24: coded chairs REMOVED entirely (user: rails read as a
        # fence and showed through the table; torsos sit against the
        # hall). _draw_chair retained unused for possible revival.
        if False:
            # v18: FG pair chairs narrower and lower so the top rail
            # corner no longer protrudes past the p12/p01 shoulder
            _cw = 1.78 if _n in (1, 12) else 2.11
            _ct = 0.42 if _n in (1, 12) else 0.32
            _draw_chair(canvas, _cx + 0.11 * _fh * (1 if _cx >= 896 else -1),
                        _cy + _ct * _fh, _cw * _fh)
    # v26: erase the plate's own legs under the new contour (clone
    # adjacent floor over them) so only the new four legs show.
    # v29c: feathered translation-clone floor patch replaces the v26 hard
    # clone rectangles, the v29 Telea inpaint (pale smear) and the
    # v29b mirror donor (mirrored grout chevron + seam). Donor = same
    # rows translated 260px toward the outer side (clean floor tiles,
    # grout orientation preserved), alpha
    # feathered sigma 14px, per-channel gain matched on the feather
    # ring so no patch boundary survives. Zones = plate-leg erases.
    _fm = np.zeros(canvas.shape[:2], np.float32)
    _clone = canvas.copy()
    for (_lx0, _lx1, _mleft) in [(430, 560, True), (1255, 1345, False)]:
        _y0, _y1 = int(925 * OUT_SCALE), int(1008 * OUT_SCALE)
        _x0, _x1 = int(_lx0 * OUT_SCALE), int(_lx1 * OUT_SCALE)
        _w = _x1 - _x0
        _doff = int((-260 if _mleft else 260) * OUT_SCALE)
        _clone[_y0:_y1, _x0:_x1] = canvas[_y0:_y1,
                                          _x0 + _doff:_x1 + _doff]
        _fm[_y0:_y1, _x0:_x1] = 1.0
    _fb = cv2.GaussianBlur(_fm, (0, 0), 22 * OUT_SCALE)
    _ring = (_fb > 0.05) & (_fb < 0.95)
    if _ring.sum() > 100:
        _ratio = canvas[_ring].mean(axis=0) / np.maximum(
            _clone[_ring].mean(axis=0), 1.0)
        _clone = np.clip(_clone * np.clip(_ratio, 0.7, 1.4)[None, None, :],
                         0, 255)
    canvas = _clone * _fb[:, :, None] + canvas * (1 - _fb[:, :, None])
    # v24 (user perspective pass): ONE table contour whole width
    # at the measured corners (far y630 x700-1150, near y853
    # x173-1678), apron + corner legs, alpha 255 inside, 1.2px
    # feather. Texture = plate tabletop/apron/legs warped by the
    # plane homography plate-quad -> new-quad. No annex patches.
    # Drawn before figures; busts composite over it.
    # v30: whole-image chair backs (photo cutout asset, not coded
    # slats) behind the FG end guests p01/p12, who still float after
    # v29. Pasted BEFORE the table contour (table covers seat and
    # lower slats) and before all figures (torsos cover the centre).
    # Pilot seats CHAIR_SEATS only; extended only after VIEW.
    global CHAIR
    if CHAIR is None:
        CHAIR = cv2.imread(os.path.join(ROOT, 'faces_input', 'clean_start',
                                        'chair_back_cutout.png'),
                           cv2.IMREAD_UNCHANGED)
        assert CHAIR is not None and CHAIR.shape[2] == 4
    for _cn, (_cwfh, _topfh, _offfh) in CHAIR_SEATS.items():
        _s = slotmap[_cn]
        _ccx, _ccy, _cfh = _s[1] * OUT_SCALE, _s[2] * OUT_SCALE, _s[3] * OUT_SCALE
        _cw = int(round(_cwfh * _cfh))
        _chh = int(round(_cw * CHAIR.shape[0] / CHAIR.shape[1]))
        _cx0 = int(round(_ccx + _offfh * _cfh - _cw / 2))
        _cy0 = int(round(_ccy + _topfh * _cfh))
        # v31c (user): chair halo v3 — premultiplied division glowed
        # worse. Now: placed-scale inside-distance erosion; fringe and
        # edge texels (incl. the asset's light worn rim highlights,
        # alpha=255 but within 3px of the edge) take the nearest
        # interior texel colour; alpha ramps inside the silhouette.
        _ch = cv2.resize(CHAIR, (_cw, _chh), interpolation=cv2.INTER_AREA)
        _a0 = _ch[:, :, 3].astype(np.float32)
        _solid = _a0 > 200
        _dist_in = cv2.distanceTransform(_solid.astype(np.uint8),
                                         cv2.DIST_L2, 5)
        _interior = _solid & (_dist_in >= 10 * OUT_SCALE)
        _rgba = _ch[:, :, :3].astype(np.float32)
        if _interior.any():
            _d2, _lab2 = cv2.distanceTransformWithLabels(
                (~_interior).astype(np.uint8), cv2.DIST_L2, 5,
                labelType=cv2.DIST_LABEL_PIXEL)
            _ny2 = (_lab2 // _cw).astype(int)
            _nx2 = (_lab2 % _cw).astype(int)
            _src = _rgba.copy()
            _edgezone = _dist_in < 10 * OUT_SCALE
            _rgba[_edgezone] = _src[_ny2, _nx2][_edgezone]
            # v31f: nearest-texel mapping dashes along thin posts;
            # blur the mapped colour and darken toward the rim.
            _blur = cv2.GaussianBlur(_rgba, (0, 0), 2.0 * OUT_SCALE)
            _dark = 0.76 + 0.24 * np.clip(_dist_in / (10 * OUT_SCALE), 0, 1)
            _rgba[_edgezone] = (_blur * _dark[:, :, None])[_edgezone]
        _ca = np.clip((_dist_in - 3 * OUT_SCALE) / (6 * OUT_SCALE), 0, 1) * (_a0 > 30)
        _ca = cv2.GaussianBlur(_ca, (0, 0), 0.6 * OUT_SCALE)
        _xs0, _xs1 = max(0, _cx0), min(W, _cx0 + _cw)
        _ys0, _ys1 = max(0, _cy0), min(H, _cy0 + _chh)
        if _xs1 <= _xs0 or _ys1 <= _ys0:
            continue
        _sub = _rgba[_ys0 - _cy0:_ys1 - _cy0, _xs0 - _cx0:_xs1 - _cx0]
        _a3 = _ca[_ys0 - _cy0:_ys1 - _cy0, _xs0 - _cx0:_xs1 - _cx0][:, :, None]
        canvas[_ys0:_ys1, _xs0:_xs1] = (
            canvas[_ys0:_ys1, _xs0:_xs1] * (1 - _a3) +
            _sub[:, :, :3] * np.array([0.70, 0.78, 0.86], np.float32) * _a3)  # v31: darker to hall light + warmth (user: halo/darken)
        print(f'[receding] chair-back p{_cn:02d} {_cw}x{_chh} @({_cx0},{_cy0})')
    _tex = base.astype(np.float32).copy()
    _topq = np.array([[700, 630], [1150, 630], [1678, 853],
                      [173, 853]], np.float32) * OUT_SCALE
    _plateq = np.array([[715, 645], [1077, 645], [1377, 875],
                        [415, 875]], np.float32) * OUT_SCALE
    _M = cv2.getPerspectiveTransform(_plateq, _topq)
    _w = cv2.warpPerspective(base, _M, (W, H), borderValue=(0, 0, 0))
    _tm = np.zeros((H, W), np.float32)
    cv2.fillPoly(_tm, [_topq.astype(np.int32)], 1.0)
    _tex[_tm > 0] = _w[_tm > 0].astype(np.float32)
    # v25: lift seater tabletop tone toward the polished centre
    # (measured ratio on the overlap rect) so the single contour
    # does not seam against polish_tabletop's paste.
    _ptp = os.path.join(ROOT, 'faces_input', 'clean_start',
                        'polish_tabletop_source.jpg')
    _pt = cv2.imread(_ptp)
    if _pt is not None:
        _pt = cv2.resize(_pt, (W, H), interpolation=cv2.INTER_LANCZOS4)
        _rx0, _rx1 = int(700 * OUT_SCALE), int(1100 * OUT_SCALE)
        _ry0, _ry1 = int(720 * OUT_SCALE), int(850 * OUT_SCALE)
        _pm = _pt[_ry0:_ry1, _rx0:_rx1].reshape(-1, 3).mean(axis=0).astype(np.float32)
        _bm = base[_ry0:_ry1, _rx0:_rx1].reshape(-1, 3).mean(axis=0).astype(np.float32)
        _ratio = np.clip(_pm / np.maximum(_bm, 1.0), 0.85, 1.35)
        _tex[_tm > 0] = np.clip(_tex[_tm > 0] * _ratio[None, :], 0, 255)
    _apq = np.array([[173, 853], [1678, 853], [1678, 940],
                     [173, 940]], np.float32) * OUT_SCALE  # v26: covers plate apron bottom (935)
    _platea = np.array([[700, 885], [1100, 885], [1100, 935],
                        [700, 935]], np.float32) * OUT_SCALE  # centre apron strip (ends of plate apron quad sample floor)
    _Ma = cv2.getPerspectiveTransform(_platea, _apq)
    _wa = cv2.warpPerspective(base, _Ma, (W, H), borderValue=(0, 0, 0))
    _am = np.zeros((H, W), np.float32)
    cv2.fillPoly(_am, [_apq.astype(np.int32)], 1.0)
    _tex[_am > 0] = _wa[_am > 0].astype(np.float32)
    _legqs = []
    for _sq, _dq in [([[800, 885], [900, 885], [900, 935], [800, 935]],
                      [[210, 940], [300, 940], [300, 1008], [210, 1008]]),
                     ([[950, 885], [1050, 885], [1050, 935], [950, 935]],
                      [[620, 940], [710, 940], [710, 1008], [620, 1008]]),
                     ([[800, 885], [900, 885], [900, 935], [800, 935]],
                      [[1080, 940], [1170, 940], [1170, 1008], [1080, 1008]]),
                     ([[950, 885], [1050, 885], [1050, 935], [950, 935]],
                      [[1540, 940], [1630, 940], [1630, 1008], [1540, 1008]])]:  # v26 four legs, same contour
        _dq = np.array(_dq, np.float32) * OUT_SCALE
        _sq = np.array(_sq, np.float32) * OUT_SCALE
        _Ml = cv2.getPerspectiveTransform(_sq, _dq)
        _wl = cv2.warpPerspective(base, _Ml, (W, H), borderValue=(0, 0, 0))
        _lm = np.zeros((H, W), np.float32)
        cv2.fillPoly(_lm, [_dq.astype(np.int32)], 1.0)
        _tex[_lm > 0] = _wl[_lm > 0].astype(np.float32) * 0.85
        _legqs.append(_dq)
    _cmask = np.zeros((H, W), np.float32)
    for _q in [_topq, _apq] + _legqs:
        cv2.fillPoly(_cmask, [_q.astype(np.int32)], 1.0)
    _cmask = cv2.GaussianBlur(_cmask, (0, 0), 1.2 * OUT_SCALE)
    canvas = (canvas * (1 - _cmask[:, :, None]) +
              _tex * _cmask[:, :, None])
    # narrow contact shadows under p12 goblet foot + hands at the
    # v24 placement (1x coords, before figures composite over)
    for (_cx, _cy, _rx, _ry, _st) in [(1448, 822, 42, 10, 0.40),
                                     (1405, 794, 58, 12, 0.30),
                                     (1548, 802, 62, 12, 0.30)]:
        _sm = np.zeros((H, W), np.float32)
        cv2.ellipse(_sm, (int(_cx * OUT_SCALE), int(_cy * OUT_SCALE)),
                    (int(_rx * OUT_SCALE), int(_ry * OUT_SCALE)),
                    0, 0, 360, 1.0, -1)
        _sm = cv2.GaussianBlur(_sm, (0, 0), 4 * OUT_SCALE)
        canvas *= (1 - _st * _sm[:, :, None])
    _dump = os.environ.get('SEATER_TABLE_DUMP')
    if _dump:
        cv2.imwrite(_dump, np.clip(canvas, 0, 255).astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    _snap5 = None
    for n in ORDER:
        _, cx0, cy0, fh0, ekey, direction = slotmap[n]
        fcx, fcy = cx0 * OUT_SCALE, cy0 * OUT_SCALE
        faceH_t = fh0 * OUT_SCALE
        cut, m = figs[n]
        # v29: v27/v28 p06 native mask-margin REMOVED — uniform far-row
        # no-ellipse segmentation + _far_frame_trim supersedes it (the margin
        # expansion pushed p06's right alpha run at the crop border from
        # 41 to 148 native rows, worsening the vertical seam).
        if _STAGE_DUMP and n in (5, 6, 7, 8):
            os.makedirs(_STAGE_DUMP, exist_ok=True)
            cv2.imwrite(os.path.join(_STAGE_DUMP, f'native_alpha_p{n:02d}.png'), m)
        pts = ft.source_landmarks(cut)
        assert pts is not None, n
        ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
        fh_cut = float(ov[:, 1].max() - ov[:, 1].min())
        ocx = float(ov[:, 0].mean()); ocy = float(ov[:, 1].mean())
        chin = float(ov[:, 1].max())
        scale = faceH_t / fh_cut
        if n in EYE_Y:
            try:
                _eye_sy = float(np.mean([pts[468][1], pts[473][1]]))
            except Exception:
                _eye_sy = float(ov[:, 1].min() + 0.40 * fh_cut)
            fcy = EYE_Y[n] * OUT_SCALE - (_eye_sy - ocy) * scale
        h2 = int(round(cut.shape[0] * scale))
        w2 = int(round(cut.shape[1] * scale))
        fig = cv2.resize(cut, (w2, h2), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(m, (w2, h2),
                           interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        keep_w = None
        if n in WOOD_MASK_TABLELINE:
            _keeper = (_p12_wood_keep(cut, m, ov) if n == 12 else
                       _p07_wood_keep(cut, m, ov) if n == 7 else
                       _auto_wood_keep(cut, m, ov))
            keep_w = cv2.resize(_keeper, (w2, h2),
                                interpolation=cv2.INTER_LINEAR)
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4 * OUT_SCALE)
        alpha = ft.guided_alpha(fig, alpha,
                                r=max(2, int(round(6 * OUT_SCALE))), eps=2e-3)
        if n in (5, 6, 7, 8):
            # steepen far-row alpha: suppress cutout halo fringing
            # against the dark fireplace (audit defect 6)
            # v19: blur+re-steepen softens the straight vertical
            # neighbour-overlap seams (cream sleeve cut, flat dark
            # edge over the bald heads at full frame)
            alpha = np.clip(alpha * 1.3 - 0.15, 0.0, 1.0)
            alpha = cv2.GaussianBlur(
                alpha, (0, 0), max(1.0, faceH_t * 0.035))
            alpha = np.clip(alpha * 1.25 - 0.12, 0.0, 1.0)
        if n == 4:
            # p04 curly-hair halo (audit 2026-12-27): the far-row
            # steepen 1.3/-0.15 measured insufficient on the light
            # beige curl fringe against dark stone; erode the
            # semi-transparent fringe, then steepen harder (diag:
            # halo gone at 2x; kernel scaled down at 1x)
            _ek = 5 if OUT_SCALE >= 2 else 3
            _a = (alpha > 0.5).astype(np.float32)
            _a = cv2.erode(_a, np.ones((_ek, _ek), np.uint8))
            _a = cv2.GaussianBlur(_a, (0, 0), 1.2)
            alpha = np.minimum(alpha, np.clip(_a * 1.6 - 0.2, 0.0, 1.0))
            alpha = np.clip(alpha * 1.5 - 0.30, 0.0, 1.0)
        # below-chin warp: vertical compression 0.75; frontal seated
        # busts in side seats: horizontal stretch 1.02 (v6) + shear
        # toward the table (rate 0.30, cap 0.85*faceH) so hands land on
        # the tabletop; faces untouched
        chin_s = chin * scale; ocx_s = ocx * scale
        rows = np.arange(h2, dtype=np.float32)
        src_y = rows.copy()
        below = rows > chin_s
        src_y[below] = chin_s + (rows[below] - chin_s) / 0.75
        k_def, cap_def = (1.02, 0.85) if direction != 0 else (1.0, 0.0)  # v6 strong pass 2026-12-27: 0.88->1.02 (v5 +13% torso widening was pixel-real but imperceptible full-frame; hand taper deepened below to counteract lengthening at hands)
        k_w, cap_w = WARP.get(n, (k_def, cap_def))
        depth = np.clip(src_y - chin_s, 0, None)
        if direction != 0:
            if n in (1, 12):
                # FG pair: linear shear straightens the outer torso contour
                # into a ruler diagonal against open floor (artifact audit
                # 2026-12-26); quadratic ease keeps the upper-arm contour
                # on its natural curve, bending mainly at forearm depth.
                _t = np.clip(depth / (3.0 * faceH_t), 0.0, 1.0)
                shift = direction * cap_w * faceH_t * _t ** 2
            else:
                shift = direction * np.minimum(0.30 * depth, cap_w * faceH_t)
        else:
            shift = np.zeros(h2, np.float32)
        ramp = np.clip(depth / max(1.0, 0.35 * faceH_t), 0, 1)
        kk = (1.0 + (k_w - 1.0) * ramp)[:, None]
        if direction != 0:
            # hand-depth taper (realism pass 2026-12-27): side-gen
            # hands/forearms are foreground-oversized in the source
            # frame (p01 hand/face ~1.3 in source); compress rows
            # below 1.2fh by up to 35% (48% FG pair, see TAPER) so hands land near anatomical
            # length while shoulders keep the wider k_w above
            _hf = np.clip((depth - 1.2 * faceH_t) /
                          (0.5 * faceH_t), 0, 1)
            kk = kk * (1.0 - TAPER.get(n, 0.35) * _hf)[:, None]
        # warp output canvas must include content sheared past the
        # source bbox: shift toward the table pushes fingertips
        # beyond fig width w2, where remap silently amputated them
        # with a straight edge (p01 hand, audit 2026-12-27; the
        # EXT_OV clip and STRIP_CUT were innocent — maxdist 0.34fh
        # vs ext 1.45fh). Pad the output on the overflow side(s);
        # placement x0 below compensates pad_l.
        _xmin = ocx_s + (0.0 - ocx_s) * kk[:, 0] + shift
        _xmax = ocx_s + ((w2 - 1) - ocx_s) * kk[:, 0] + shift
        pad_l = max(0, int(np.ceil(-float(_xmin.min()))))
        pad_r = max(0, int(np.ceil(float(_xmax.max()) - (w2 - 1))))
        _cols = np.arange(-pad_l, w2 + pad_r,
                          dtype=np.float32)
        mapx = (ocx_s + (_cols[None, :] -
                         ocx_s - shift[:, None]) / kk).astype(np.float32)
        mapy = np.repeat(src_y[:, None], len(_cols),
                         axis=1).astype(np.float32)
        fig = cv2.remap(fig, mapx, mapy, cv2.INTER_LINEAR,
                        borderValue=(0, 0, 0))
        alpha = cv2.remap(alpha, mapx, mapy, cv2.INTER_LINEAR,
                          borderValue=0.0)
        if keep_w is not None:
            keep_w = cv2.remap(keep_w, mapx, mapy, cv2.INTER_LINEAR,
                               borderValue=0.0)
        w2 = fig.shape[1]  # padded warp canvas (see pad_l/pad_r)
        if n in (5, 6, 7, 8):
            # depth cue (naturalness pass 2026-12-26): figure-only blur
            # for the far row, face oval restored sharp (gate-proven)
            _prot = np.zeros((h2, w2), np.float32)
            cv2.fillPoly(_prot, [(ov * scale).astype(np.int32)], 1.0)
            _dil = max(3, int(round(faceH_t * 0.10))) | 1
            _prot = cv2.dilate(_prot, np.ones((_dil, _dil), np.uint8))
            _prot = cv2.GaussianBlur(_prot, (0, 0), max(1.2, faceH_t * 0.04))
            _blurred = cv2.GaussianBlur(fig, (0, 0), 0.40 * OUT_SCALE)
            fig = np.clip(_blurred * (1 - _prot[:, :, None]) +
                          fig.astype(np.float32) * _prot[:, :, None],
                          0, 255).astype(np.uint8)
        if n in STRIP_CUT:
            # cut the gen tabletop strip below the hands (FG pair/p11:
            # the strip would float off the table silhouette)
            _cut = chin_s + STRIP_CUT[n] * faceH_t
            # v17: p12 strip edge gets a wider 0.35fh ramp (the 0.15fh
            # ramp read as a straight diagonal cut through the fur)
            _rw = 0.35 if n == 12 else 0.15
            _soft = np.clip(0.5 + (_cut - rows) /
                            max(2.0, faceH_t * _rw), 0.0, 1.0)
            alpha = alpha * _soft[:, None].astype(np.float32)
        if n == 12:
            # v18: soften the fur silhouette itself — the straight
            # diagonal source contour against the wall read as a cut
            # (critique priority 5); face interior alpha stays 1
            _b = cv2.GaussianBlur(alpha, (0, 0),
                                  max(2.0, faceH_t * 0.10))
            alpha = alpha * np.clip(_b * 1.5, 0.0, 1.0)
        if keep_w is not None:
            # v22 pilot: delete p12's own tabletop below its source
            # tableline (mapped through the 0.75 below-chin warp);
            # hands/goblet keeper stays opaque, plate shows through
            _trow = int(round(chin_s + 0.75 *
                              (WOOD_MASK_TABLELINE[n] * h2 - chin_s)))
            _rem = np.zeros((h2, keep_w.shape[1]), np.float32)
            _rem[_trow:, :] = np.clip(1.0 - keep_w[_trow:, :], 0.0, 1.0)
            _rem = cv2.GaussianBlur(_rem, (0, 0),
                                    max(1.0, (0.06 if n in (5, 6, 7, 8)
                                              else 0.012) * faceH_t))  # v25: far torso mask edge feathered wider
            alpha = alpha * (1.0 - _rem)
            print(f'[receding] p{n:02d} wood-mask pilot row {_trow}')
        if direction != 0 and n not in WOOD_MASK_TABLELINE:
            # darken the remaining gen-tabletop strip toward the dark
            # hall-table tone (audit defects 1/3: light-oak patches)
            # v21: tone-match the strip to the plate wood measured
            # beside the seat at the same rows (v18 uniform 0.52
            # still left a foreign-tabletop rectangle around hands;
            # user probe review 2026-12-27 priority 1)
            _g = np.clip((rows - (chin_s + 1.35 * faceH_t)) /
                         (0.55 * faceH_t), 0.0, 1.0)
            _y0e = int(round(fcy - ocy * scale))
            _r0 = max(0, _y0e + int(chin_s + 1.50 * faceH_t))
            _r1 = min(H, _y0e + int(chin_s + 2.10 * faceH_t))
            _c0 = max(0, int(fcx - 1.2 * faceH_t))
            _c1 = min(W, int(fcx + 1.2 * faceH_t))
            _fr0 = int(chin_s + 1.50 * faceH_t)
            _fr1 = min(fig.shape[0], int(chin_s + 2.10 * faceH_t))
            _ratio = np.array([0.48, 0.48, 0.48], np.float32)
            if _r1 > _r0 and _c1 > _c0 and _fr1 > _fr0:
                _fm = alpha[_fr0:_fr1] > 0.5
                if _fm.sum() > 100:
                    _tgt = base[_r0:_r1, _c0:_c1].reshape(-1, 3).mean(axis=0).astype(np.float32)
                    _srcm = fig[_fr0:_fr1][_fm].reshape(-1, 3).mean(axis=0).astype(np.float32)
                    _ratio = np.clip(_tgt / np.maximum(_srcm, 1.0),
                                     0.45, 1.0)
            fig = np.clip(fig.astype(np.float32)
                          * (1.0 - _g[:, None, None]
                             * (1.0 - _ratio[None, None, :])),
                          0, 255).astype(np.uint8)
        x0 = int(round(fcx - ocx_s)) - pad_l; y0 = int(round(fcy - ocy * scale))
        # clip by signed distance to the seat's table-edge line
        A, Bp = line_AB(ekey)
        dvec = Bp - A; dvec = dvec / max(1e-6, np.linalg.norm(dvec))
        nvec = np.array([-dvec[1], dvec[0]])
        C = np.array([896.0, 1008.0]) * OUT_SCALE  # table centre-ish
        if np.dot(C - A, nvec) < 0:
            nvec = -nvec
        xs = (np.arange(w2) + x0).astype(np.float32)
        ys = (np.arange(h2) + y0).astype(np.float32)
        dist = ((xs[None, :] - A[0]) * nvec[0] +
                (ys[:, None] - A[1]) * nvec[1])
        ext = faceH_t * EXT_OV.get(n, 0.30 if direction != 0 else 1.18)  # far-row default 0.90->1.08->1.18 (2026-12-27 priority passes 3-4: farregen fingertips reach the table zone; diag-verified no truncation/spill at 1x; polish_tabletop top y710 still clears them)
        # v17 deep pass: FG pair gets a wider (0.30fh) table-edge fade
        # — the 0.10fh ramp left a straight diagonal cut through the
        # p12 fur against open wall/floor at 2x (critique pass)
        _sw = faceH_t * (0.30 if n in (1, 12) else 0.10)
        soft = np.clip(0.5 + (ext - dist) / max(2.0, _sw),
                       0.0, 1.0)
        alpha = alpha * soft.astype(np.float32)
        if direction != 0:
            # v17: outer contour falls into shadow toward the clip
            # line so the remaining fade reads as shading, not a cut
            _sh = np.clip((dist - (ext - 0.6 * faceH_t))
                          / max(2.0, 0.6 * faceH_t), 0.0, 1.0)
            fig = np.clip(fig.astype(np.float32)
                          * (1.0 - 0.45 * _sh[:, :, None]),
                          0, 255).astype(np.uint8)
        xs0, xs1 = max(0, x0), min(W, x0 + w2)
        ys0, ys1 = max(0, y0), min(H, y0 + h2)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        fy0, fy1 = ys0 - y0, ys1 - y0; fx0, fx1 = xs0 - x0, xs1 - x0
        sub_a = alpha[fy0:fy1, fx0:fx1]
        if n in FAR_NOELLIPSE:
            # v29c: placed-space frame-edge trim. Native-space trim is
            # partly undone downstream (guided_alpha + far-row steepen
            # re-extend alpha to the fig border wherever the border
            # texel is garment; measured placed border runs persisted:
            # p05 L 81 rows, p07 L 77 rows @2x). Cut border-touching
            # rows back here, in placed space, by a smooth meandering
            # depth (2.5..7px @1x, wavelength ~100+px @2x) so the seam
            # contour wanders instead of tracking the frame edge.
            _ph = sub_a.shape[0]
            _rngp = np.random.default_rng(700 + n)
            _nn = _rngp.normal(0, 1, _ph).astype(np.float32)
            _nn = cv2.GaussianBlur(_nn.reshape(-1, 1), (1, 0),
                                   10 * OUT_SCALE)[:, 0]
            _nn = _nn / (np.abs(_nn).max() + 1e-6)
            _dep = (2.5 + 4.5 * (0.5 + 0.5 * _nn)) * OUT_SCALE
            if n == 6:
                # v31 (user): p06's wider no-ellipse silhouette covers
                # p05's raised goblet hand and slices its crown (layer
                # diagnosis: p05's own layer intact in stage dumps;
                # v28 ellipse p06 left both visible). Carve p06's LEFT
                # contour deeper in two smooth bands (crown of p05,
                # hand/goblet of p05) so p05 shows through the bay.
                _cy1x = (y0 + np.arange(_ph)) / OUT_SCALE
                _extra = np.zeros(_ph, np.float32)
                for _by, _hw, _pk in [(500, 50, 18), (630, 60, 28)]:
                    _t = np.clip((_cy1x - _by) / _hw, -1, 1)
                    _extra += (_pk * OUT_SCALE) * (0.5 + 0.5 * np.cos(np.pi * _t)) * (np.abs(_t) < 1)
                _depL = _dep + _extra
            else:
                _depL = _dep
            _r_edge = (w2 - 1) - fx0
            if fx0 == 0:
                for _r in np.where(sub_a[:, 0] > 0.3)[0]:
                    sub_a[_r, :max(1, int(round(_depL[_r])))] = 0.0
            if 0 <= _r_edge < sub_a.shape[1]:
                for _r in np.where(sub_a[:, _r_edge] > 0.3)[0]:
                    _d = max(1, int(round(_dep[_r])))
                    sub_a[_r, max(0, _r_edge - _d + 1):_r_edge + 1] = 0.0
            sub_a = cv2.GaussianBlur(sub_a, (0, 0), 0.7 * OUT_SCALE)
        sel = sub_a > 0.5
        f = 1.0
        if sel.sum() > 100:
            figm = float(fig[fy0:fy1, fx0:fx1][sel].mean())
            basem = float(canvas[ys0:ys1, xs0:xs1][sel].mean())
            f = float(np.clip((basem / max(1.0, figm)) ** 0.42, 0.80, 1.02))
        figf = fig[fy0:fy1, fx0:fx1].astype(np.float32) * f
        figf[:, :, 0] *= 0.86; figf[:, :, 2] *= 1.09  # candlelight warmth
        figf = np.clip(figf, 0, 255)
        # soft contact shadow where the figure meets the table edge
        _dv = Bp - A; _len = max(1e-6, float(np.linalg.norm(_dv))); _dv = _dv / _len
        _t = float(np.clip(np.dot(np.array([fcx, fcy]) - A, _dv), 0.0, _len))
        _P = A + _dv * _t
        _R = int(faceH_t * 1.6) + 8
        _px0, _py0 = max(0, int(_P[0]) - _R), max(0, int(_P[1]) - _R)
        _px1, _py1 = min(W, int(_P[0]) + _R + 1), min(H, int(_P[1]) + _R + 1)
        if _px1 > _px0 and _py1 > _py0:
            _sm = np.zeros((_py1 - _py0, _px1 - _px0), np.float32)
            _ang = float(np.degrees(np.arctan2(_dv[1], _dv[0])))
            cv2.ellipse(_sm, (int(round(_P[0] - _px0)), int(round(_P[1] - _py0))),
                        (int(faceH_t * 1.15), max(3, int(faceH_t * 0.20))),
                        _ang, 0, 360, 1.0, -1)
            _sm = cv2.GaussianBlur(_sm, (0, 0), max(2.0, faceH_t * 0.16))
            canvas[_py0:_py1, _px0:_px1] *= (1 - 0.24 * _sm[:, :, None])
        # v26: far-row overlap contact shadow — darken the previous
        # seat along this seat's left alpha edge so the seam reads as
        # occlusion between people, not a vertical cut (p06/p07)
        if n in (5, 6, 7, 8):
            _bin = (sub_a > 0.5).astype(np.float32)
            _k = max(3, int(round(5 * OUT_SCALE)) | 1)
            _band = cv2.dilate(_bin, np.ones((_k, _k), np.uint8)) - _bin
            _band = np.clip(_band, 0, 1)
            _cols = np.arange(xs1 - xs0)[None, :]
            _band[:, _cols[0] >= int(fcx - xs0)] = 0.0
            _band = cv2.GaussianBlur(_band, (0, 0), 2.0 * OUT_SCALE)
            canvas[ys0:ys1, xs0:xs1] *= (1 - 0.38 * _band[:, :, None])
        a3 = sub_a[:, :, None]
        canvas[ys0:ys1, xs0:xs1] = (canvas[ys0:ys1, xs0:xs1] * (1 - a3) +
                                    figf * a3)
        print(f'[receding] p{n:02d} cx={fcx:.0f} lumF={f:.3f}')
        if n == 5:
            _snap5 = canvas.copy()  # v31d: p05 layer snapshot for hand/crown restore below
        if _STAGE_DUMP and n in (5, 6, 7, 8):
            cv2.imwrite(os.path.join(_STAGE_DUMP, f'placed_alpha_p{n:02d}.png'), (sub_a * 255).astype(np.uint8))
            _hx = int(faceH_t * 2.2); _cx0 = max(0, int(fcx) - _hx); _cx1 = min(W, int(fcx) + _hx)
            _cy0 = max(0, int(fcy - faceH_t * 0.8)); _cy1 = min(H, int(fcy + faceH_t * 3.4))
            cv2.imwrite(os.path.join(_STAGE_DUMP, f'after_insert_p{n:02d}.jpg'), np.clip(canvas[_cy0:_cy1, _cx0:_cx1], 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    # v20 table-over-busts apron redraw REVERTED after VIEW: pasting
    # the plate's apron/front over the bust bottoms also pasted the
    # plate's floor wedge outside the table tips under the end seats
    # (two VIEW iterations, both worse than the strip-darkened bust
    # bottoms). Bust bottoms keep the v18/v19 strip treatment.
    # v31d (user): p05's raised goblet hand and crown are covered /
    # sliced by p06's wider no-ellipse silhouette (layer diagnosis:
    # p05's own inserted layer intact). Restore the two measured
    # zones (hand/goblet ~(858,628), crown ~(838,500) @1x, from
    # v28-vs-v30 diff) from the post-p05 snapshot, feathered ellipses.
    if _snap5 is not None:
        for (_zx, _zy, _zrx, _zry) in [(858, 628, 42, 36), (838, 500, 34, 24)]:
            _zm = np.zeros(canvas.shape[:2], np.float32)
            cv2.ellipse(_zm, (int(_zx * OUT_SCALE), int(_zy * OUT_SCALE)),
                        (int(_zrx * OUT_SCALE), int(_zry * OUT_SCALE)),
                        0, 0, 360, 1.0, -1)
            _zm = cv2.GaussianBlur(_zm, (0, 0), 3 * OUT_SCALE)
            canvas = _snap5 * _zm[:, :, None] + canvas * (1 - _zm[:, :, None])
        print('[receding] p05 hand/crown zones restored from snapshot')
    # unifying film grain (naturalness: knits figures into the
    # photographic hall; gate impact measured after adoption)
    _rng = np.random.default_rng(7)
    canvas = np.clip(canvas + _rng.normal(0, 3.0, canvas.shape).astype(np.float32), 0, 255)
    cv2.imwrite(OUT, np.clip(canvas, 0, 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    print('saved', OUT)


if __name__ == '__main__':
    main()
