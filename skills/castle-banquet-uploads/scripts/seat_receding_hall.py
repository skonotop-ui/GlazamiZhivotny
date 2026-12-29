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
                  'castle_hall_clean_v12.jpg')  # v12: v11 + chandelier ring flames regenerated varied (panels P1/P2) + sconce flames deterministically varied (flip/scale/lean per instance); v11: v10 + R-wall antler panels regenerated (R1-R5); v10: v8 + back-wall banners regenerated (proper branching antlers, lion ghosts removed); v8: gold/black antlers + chains on v7
_arg = sys.argv[1].rstrip('x') if len(sys.argv) > 1 else '1'
try:
    OUT_SCALE = float(_arg)
except ValueError:  # imported by the identity verifier with its own argv
    OUT_SCALE = 1.0
OUT = os.path.join(ROOT, 'faces_output',
                   'masterpiece_hall_costumed.jpg' if OUT_SCALE == 1 else
                   f'masterpiece_hall_costumed_{OUT_SCALE:g}x.jpg')
BASE_W, BASE_H = 1792, 1008

# Table edge segments in 1792x1008 coords (measured on the 1280x720
# v3 generation, x1.4): L/R long edges, F far short edge. The table
# side of each line is where hands may rest (ext past the line).
LINES = {
    'L': ((415, 875), (715, 645)),
    'R': ((1377, 875), (1077, 645)),
    'F': ((715, 645), (1077, 645)),
}
# slots: (person, face_cx, face_cy, target_faceH, edge, dir)
# dir: +1 left row (body faces right), -1 right row (faces left), 0 far end
# FG inward shift (+30px) REJECTED 2026-12-26: covered p02/p11 faces.
SLOTS = [  # decompressed 2026-12-26 (user: chaos): side rows spread so no neighbour covers a face (p02 389, p04 598, p09 1194, p10 1307, p11 1382, p12 1544); see defect-log
    (1, 248, 552, 142, 'L', 1), (2, 389, 562, 114, 'L', 1),
    (3, 485, 574, 94, 'L', 1), (4, 598, 582, 78, 'L', 1),
    (5, 725, 556, 69, 'F', 0),
    (6, 838, 560, 67, 'F', 0), (7, 945, 560, 67, 'F', 0),
    (8, 1042, 556, 69, 'F', 0),
    (9, 1194, 582, 78, 'R', -1), (10, 1307, 574, 94, 'R', -1),
    (11, 1382, 562, 114, 'R', -1), (12, 1544, 552, 142, 'R', -1),
]
ORDER = [5, 6, 7, 8, 4, 9, 3, 10, 2, 11, 1, 12]  # back-to-front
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
STRIP_CUT = {1: 1.98, 2: 1.95, 3: 1.95, 4: 1.95, 9: 1.85, 10: 1.82, 11: 1.88, 12: 1.95}  # cut just below gen hands on each side seat (measured hand depths); far row unaffected; p12 1.78->1.95 (audit 2026-12-27: fist bottom sliced)
EXT_OV = {1: 1.45, 2: 0.9, 3: 0.9, 4: 1.35, 9: 0.9, 10: 0.9, 11: 0.9, 12: 1.2}  # per-person clip ext past edge (x faceH); far row default 0.90, side 0.30; p04 0.9->1.35 (audit 2026-12-27: fingertips clipped to a fist, natural fingertip dist ~1.14fh)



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
    # fade slats below tabletop level (880 in 1x) into the under-
    # table shadow: the cutout slats otherwise run to the frame
    # bottom as disconnected bars beside the table (audit
    # 2026-12-27); seat/back junction stays hidden behind busts
    _fy = (np.arange(ys0, ys1, dtype=np.float32) / OUT_SCALE
           - 880.0) / 128.0
    _fade = 1.0 - 0.85 * np.clip(_fy, 0.0, 1.0) ** 2
    a = a * _fade[:, None, None]
    rgb = sub[:, :, :3] * 0.72
    rgb[:, :, 0] *= 0.88; rgb[:, :, 2] *= 1.06  # candle warmth
    canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a) + rgb * a


def line_AB(key):
    (x1, y1), (x2, y2) = LINES[key]
    return (np.array([x1, y1], float) * OUT_SCALE,
            np.array([x2, y2], float) * OUT_SCALE)


def main(cutout_impl=None, out_path=None):  # explicit injection: cutout_impl=None -> production B.bust_cutout; out_path=None -> module OUT
    base = cv2.imread(BG)
    assert base is not None, BG
    base = cv2.resize(base, (int(BASE_W * OUT_SCALE),
                             int(BASE_H * OUT_SCALE)),
                      interpolation=cv2.INTER_LANCZOS4)
    H, W = base.shape[:2]
    print(f'[receding] bg {W}x{H}')
    canvas = base.copy().astype(np.float32)
    slotmap = {s[0]: s for s in SLOTS}
    figs = {}
    for n in range(1, 13):
        figs[n] = (cutout_impl or B.bust_cutout)(n, side_dir=slotmap[n][5])
        print(f'[receding] p{n:02d} cut {figs[n][0].shape[1]}x{figs[n][0].shape[0]}')
    # chair backs for ALL side seats (hist pass 2026-12-27: mid seats
    # read as hovering torsos cut by the table edge; drawn before any
    # figure so neighbours placed later cover chair edges — faces and
    # torsos always in front of slats)
    for _s in SLOTS:
        _n, _cx, _cy, _fh, _ek, _dir = _s
        if _dir != 0:
            _draw_chair(canvas, _cx + 0.11 * _fh * (1 if _cx >= 896 else -1),
                        _cy + 0.32 * _fh, 2.11 * _fh)
    for n in ORDER:
        _, cx0, cy0, fh0, ekey, direction = slotmap[n]
        fcx, fcy = cx0 * OUT_SCALE, cy0 * OUT_SCALE
        faceH_t = fh0 * OUT_SCALE
        cut, m = figs[n]
        pts = ft.source_landmarks(cut)
        assert pts is not None, n
        ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
        fh_cut = float(ov[:, 1].max() - ov[:, 1].min())
        ocx = float(ov[:, 0].mean()); ocy = float(ov[:, 1].mean())
        chin = float(ov[:, 1].max())
        scale = faceH_t / fh_cut
        h2 = int(round(cut.shape[0] * scale))
        w2 = int(round(cut.shape[1] * scale))
        fig = cv2.resize(cut, (w2, h2), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(m, (w2, h2),
                           interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4 * OUT_SCALE)
        alpha = ft.guided_alpha(fig, alpha,
                                r=max(2, int(round(6 * OUT_SCALE))), eps=2e-3)
        if n in (5, 6, 7, 8):
            # steepen far-row alpha: suppress cutout halo fringing
            # against the dark fireplace (audit defect 6)
            alpha = np.clip(alpha * 1.3 - 0.15, 0.0, 1.0)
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
            _soft = np.clip(0.5 + (_cut - rows) /
                            max(2.0, faceH_t * 0.15), 0.0, 1.0)
            alpha = alpha * _soft[:, None].astype(np.float32)
        if direction != 0:
            # darken the remaining gen-tabletop strip toward the dark
            # hall-table tone (audit defects 1/3: light-oak patches)
            _g = np.clip((rows - (chin_s + 1.50 * faceH_t)) /
                         (0.55 * faceH_t), 0.0, 1.0)
            fig = np.clip(fig.astype(np.float32) *
                          (1.0 - 0.38 * _g[:, None, None]), 0, 255).astype(np.uint8)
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
        soft = np.clip(0.5 + (ext - dist) / max(2.0, faceH_t * 0.10),
                       0.0, 1.0)
        alpha = alpha * soft.astype(np.float32)
        xs0, xs1 = max(0, x0), min(W, x0 + w2)
        ys0, ys1 = max(0, y0), min(H, y0 + h2)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        fy0, fy1 = ys0 - y0, ys1 - y0; fx0, fx1 = xs0 - x0, xs1 - x0
        sub_a = alpha[fy0:fy1, fx0:fx1]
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
        a3 = sub_a[:, :, None]
        canvas[ys0:ys1, xs0:xs1] = (canvas[ys0:ys1, xs0:xs1] * (1 - a3) +
                                    figf * a3)
        print(f'[receding] p{n:02d} cx={fcx:.0f} lumF={f:.3f}')
    # unifying film grain (naturalness: knits figures into the
    # photographic hall; gate impact measured after adoption)
    _rng = np.random.default_rng(7)
    canvas = np.clip(canvas + _rng.normal(0, 3.0, canvas.shape).astype(np.float32), 0, 255)
    cv2.imwrite(out_path or OUT, np.clip(canvas, 0, 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    print('saved', out_path or OUT)


if __name__ == '__main__':
    main()
