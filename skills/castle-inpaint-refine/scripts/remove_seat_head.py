#!/usr/bin/env python3
"""Remove seats' heads or whole seated figures, filled with wall.

User requests 2026-12-26: seat 2's head (replace with wall), then
seats 4 and 5 whole persons.

Head mode (--seat N, default): the head ellipse (1.22 x 1.42 of the
target face oval, cut at chin + 0.60*faceH so the dress neckline
survives) union a forced core ellipse (1.06 x 1.24) that guarantees
the whole head goes even where neighbour protections overlap it.
Protections: neighbour face ovals (tight inside the core), neighbour
dark-hair halos, and for seat 2 also the S03 auburn-hair core plus a
window-prefill pass.  Fill: LaMa; feathered blend zero outside the
dilated mask and on dilated protections.

Body mode (--body --seats N [M ...]): per seat, a GrabCut figure
silhouette in an ROI (oval + torso core as sure FG, neighbour ovals
and torso cores as sure BG, head ellipse + torso trapezoid as
probable FG) union a core trapezoid/ellipse safety shape, clipped
at the seat's table-contact line (TABLE_K * faceH below the chin).
Masks are unioned over the listed seats; protections come only from
neighbours outside the removal set.  One LaMa pass fills the union.

verify_outside gate: bit-exact outside the allowed union or nothing
is written.  NOTE: verify_faces.py will flag removed seats — pass
--exclude-seats there (intentional content removal, not drift).
--preview PATH writes a mask overlay and exits before inpainting.

Usage (from repo root):
  python3 skills/castle-inpaint-refine/scripts/remove_seat_head.py \
      [--seat 2 | --body --seats 4 5] [--input IMG] [--output IMG] [--preview PNG]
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
from inpaint_tools import lama_inpaint, load_lama_session, verify_outside  # noqa: E402

# table-contact depth below the chin, in face heights (probed on FINAL:
# S04 cream dress reaches the table edge at chin+3.8fH, S05 shirt at +3.55fH)
TABLE_K = {4: 3.8, 5: 3.55}
TABLE_K_DEFAULT = 3.6
# hem rise at the left end of the table-contact line (perspective slope)
HEM_K = {4: 0.55, 5: 0.25}


def oval_filled(img_shape, pts):
    H, W = img_shape[:2]
    o = np.array([pts[i] for i in ft.FACE_OVAL], float)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [o.astype(np.int32).reshape(-1, 1, 2)], 255)
    return m


def seat_geom(castle, seat, cache):
    if seat not in cache:
        tpts = np.array(cfm.seat_landmarks(castle, seat), float)
        tov = np.array([tpts[i] for i in ft.FACE_OVAL], float)
        cache[seat] = dict(
            tpts=tpts, tov=tov,
            tfW=float(tov[:, 0].max() - tov[:, 0].min()),
            tfH=float(tov[:, 1].max() - tov[:, 1].min()),
            chin=float(tpts[152][1]), neckx=float(tpts[152][0]),
            mcx=float(tov[:, 0].mean()), mcy=float(tov[:, 1].mean()))
    return cache[seat]


def body_mask_one(castle, seat, cache):
    H, W = castle.shape[:2]
    g = seat_geom(castle, seat, cache)
    tfW, tfH, chin, neckx = g['tfW'], g['tfH'], g['chin'], g['neckx']
    mcx, mcy = g['mcx'], g['mcy']
    table_y = int(chin + TABLE_K.get(seat, TABLE_K_DEFAULT) * tfH)

    # --- GrabCut silhouette in an ROI around the figure
    x0 = max(0, int(mcx - 2.3 * tfW)); x1 = min(W, int(mcx + 2.3 * tfW) + 1)
    y0 = max(0, int(mcy - 2.4 * tfH)); y1 = min(H, int(table_y + 0.35 * tfH) + 1)
    sub = castle[y0:y1, x0:x1].copy()
    gc = np.full(sub.shape[:2], cv2.GC_PR_BGD, np.uint8)

    def trap(top_hw, bot_hw, top_y, bot_y, cx):
        return np.array([[cx - top_hw, top_y], [cx + top_hw, top_y],
                         [cx + bot_hw, bot_y], [cx - bot_hw, bot_y]], float)

    # probable FG: head ellipse + torso trapezoid (generous; GrabCut decides edges)
    prfg = np.zeros(sub.shape[:2], np.uint8)
    cv2.ellipse(prfg, (int(mcx - x0), int(mcy - 0.16 * tfH - y0)),
                (int(1.38 * tfW), int(1.18 * tfH)), 0, 0, 360, 255, -1)
    tp = trap(0.75 * tfW, 1.55 * tfW, chin - 0.10 * tfH, table_y, neckx) - [x0, y0]
    cv2.fillPoly(prfg, [tp.astype(np.int32).reshape(-1, 1, 2)], 255)
    gc[prfg > 0] = cv2.GC_PR_FGD
    # sure BG: border + neighbour ovals/torso cores
    gc[:5, :] = gc[-5:, :] = cv2.GC_BGD
    gc[:, :5] = gc[:, -5:] = cv2.GC_BGD
    for nb in (seat - 1, seat + 1):
        if 1 <= nb <= 12:
            ng = seat_geom(castle, nb, cache)
            nov = np.array([ng['tpts'][i] for i in ft.FACE_OVAL], float) - [x0, y0]
            nm = np.zeros(sub.shape[:2], np.uint8)
            cv2.fillPoly(nm, [nov.astype(np.int32).reshape(-1, 1, 2)], 255)
            nm = cv2.dilate(nm, np.ones((9, 9), np.uint8))
            gc[nm > 0] = cv2.GC_BGD
            ntp = trap(0.38 * ng['tfW'], 0.38 * ng['tfW'], ng['chin'] - 0.05 * ng['tfH'],
                       ng['chin'] + 3.0 * ng['tfH'], ng['neckx']) - [x0, y0]
            nt = np.zeros(sub.shape[:2], np.uint8)
            cv2.fillPoly(nt, [ntp.astype(np.int32).reshape(-1, 1, 2)], 255)
            gc[nt > 0] = cv2.GC_BGD
    # sure FG: own oval + torso core rect
    ov = g['tov'] - [x0, y0]
    fm = np.zeros(sub.shape[:2], np.uint8)
    cv2.fillPoly(fm, [ov.astype(np.int32).reshape(-1, 1, 2)], 255)
    gc[fm > 0] = cv2.GC_FGD
    rect = np.zeros(sub.shape[:2], np.uint8)
    cv2.rectangle(rect, (int(neckx - 0.38 * tfW - x0), int(chin - 0.05 * tfH - y0)),
                  (int(neckx + 0.38 * tfW - x0), int(table_y - 0.12 * tfH - y0)), 255, -1)
    gc[rect > 0] = cv2.GC_FGD
    cv2.grabCut(sub, gc, None, None, None, 5, cv2.GC_INIT_WITH_MASK)
    sil = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    sil_full = np.zeros((H, W), np.uint8)
    sil_full[y0:y1, x0:x1] = sil

    # --- safety core: head ellipse + narrower torso trapezoid
    core = np.zeros((H, W), np.uint8)
    cv2.ellipse(core, (int(mcx), int(mcy - 0.16 * tfH)),
                (int(1.38 * tfW), int(1.18 * tfH)), 0, 0, 360, 255, -1)
    tp2 = trap(0.55 * tfW, 1.15 * tfW, chin - 0.10 * tfH, chin + 2.3 * tfH, neckx)
    cv2.fillPoly(core, [tp2.astype(np.int32).reshape(-1, 1, 2)], 255)

    m = cv2.bitwise_or(sil_full, core)
    m[int(table_y + 0.08 * tfH):, :] = 0
    # clip below the skirt-hem/table line: tabletop in front (plate,
    # goblets) stays original; GrabCut leaks cream colour onto the wood
    _hx0 = neckx - 1.35 * tfW; _hx1 = neckx + 1.35 * tfW
    _hy0 = table_y - HEM_K.get(seat, 0.4) * tfH
    for _x in range(W):
        _t = min(1.0, max(0.0, (_x - _hx0) / max(1.0, _hx1 - _hx0)))
        _lim = int(_hy0 + (table_y - _hy0) * _t) + 6
        m[_lim:, _x] = 0
    print(f"[body] seat {seat}: table_y={table_y} sil_px={int((sil_full > 0).sum())} "
          f"core_px={int((core > 0).sum())}")
    return m, core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="faces_output/masterpiece_faces_castle_refined.jpg")
    ap.add_argument("--output", default="/tmp/seat_headless_candidate.jpg")
    ap.add_argument("--seat", type=int, default=2)
    ap.add_argument("--body", action="store_true", help="remove whole figures (--seats)")
    ap.add_argument("--seats", nargs="+", type=int, default=None)
    ap.add_argument("--preview", default=None, help="write mask overlay PNG and exit")
    args = ap.parse_args()

    castle = cv2.imread(args.input)
    if castle is None:
        raise SystemExit(f"cannot read input {args.input}")
    H, W = castle.shape[:2]
    cache = {}
    sess = None

    if args.body:
        seats = args.seats or [args.seat]
        mask = np.zeros((H, W), np.uint8)
        core_u = np.zeros((H, W), np.uint8)
        for s in seats:
            _m, _c = body_mask_one(castle, s, cache)
            mask = cv2.bitwise_or(mask, _m)
            core_u = cv2.bitwise_or(core_u, _c)
        # grow over near hair wisps, then drop stray components that do
        # not touch any seat's safety core (GrabCut leaks at ROI edges)
        mask = cv2.dilate(mask, np.ones((41, 41), np.uint8))
        core_d = cv2.dilate(core_u, np.ones((31, 31), np.uint8))
        _n, _lab = cv2.connectedComponents(mask)
        _keep = [i for i in range(1, _n) if (_lab == i)[core_d > 0].any()]
        mask = np.where(np.isin(_lab, _keep), 255, 0).astype(np.uint8)
        gray = cv2.cvtColor(castle, cv2.COLOR_BGR2GRAY)
        prot = np.zeros((H, W), np.uint8)
        prot_tight = np.zeros((H, W), np.uint8)
        for s in seats:
            for nb in (s - 1, s + 1):
                if not (1 <= nb <= 12) or nb in seats:
                    continue
                nov = oval_filled(castle.shape, seat_geom(castle, nb, cache)['tpts'])
                prot = cv2.bitwise_or(prot, cv2.dilate(nov, np.ones((19, 19), np.uint8)))
                prot_tight = cv2.bitwise_or(prot_tight, cv2.dilate(nov, np.ones((9, 9), np.uint8)))
                halo = cv2.dilate(nov, np.ones((91, 91), np.uint8))
                prot = cv2.bitwise_or(prot, np.where((gray < 75) & (halo > 0), 255, 0).astype(np.uint8))
        mask = np.where((mask > 0) & (prot == 0), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = np.where((mask > 0) & (prot_tight == 0), 255, 0).astype(np.uint8)
        ctx = castle
        print(f"[body] seats {seats} union mask px={int((mask > 0).sum())}")
    else:
        seat = args.seat
        sess = load_lama_session()
        g = seat_geom(castle, seat, cache)
        tpts, tov = g['tpts'], g['tov']
        tfW, tfH, chin = g['tfW'], g['tfH'], g['chin']
        mcx, mcy = g['mcx'], g['mcy']
        ec = (mcx, mcy - 0.14 * tfH)
        zone = np.zeros((H, W), np.uint8)
        cv2.ellipse(zone, (int(ec[0]), int(ec[1])), (int(1.22 * tfW), int(1.42 * tfH)),
                    0, 0, 360, 255, -1)
        core = np.zeros((H, W), np.uint8)
        cv2.ellipse(core, (int(mcx), int(mcy - 0.08 * tfH)), (int(1.06 * tfW), int(1.24 * tfH)),
                    0, 0, 360, 255, -1)
        y_cut = int(chin + 0.60 * tfH)
        zone[y_cut:, :] = 0  # dress neckline and below stay original
        core[y_cut:, :] = 0

        gray = cv2.cvtColor(castle, cv2.COLOR_BGR2GRAY)
        prot = np.zeros((H, W), np.uint8)
        prot_tight = np.zeros((H, W), np.uint8)
        nb_ovals = {}
        if seat - 1 >= 1:
            nb_ovals[seat - 1] = oval_filled(castle.shape, seat_geom(castle, seat - 1, cache)['tpts'])
            prot = cv2.bitwise_or(prot, cv2.dilate(nb_ovals[seat - 1], np.ones((19, 19), np.uint8)))
            prot_tight = cv2.bitwise_or(prot_tight, cv2.dilate(nb_ovals[seat - 1], np.ones((9, 9), np.uint8)))
        if seat + 1 <= 12:
            nb_ovals[seat + 1] = oval_filled(castle.shape, seat_geom(castle, seat + 1, cache)['tpts'])
            prot = cv2.bitwise_or(prot, cv2.dilate(nb_ovals[seat + 1], np.ones((7, 7), np.uint8)))
            prot_tight = cv2.bitwise_or(prot_tight, cv2.dilate(nb_ovals[seat + 1], np.ones((5, 5), np.uint8)))
        # neighbour dark-hair halos: strands near a neighbour oval are hers,
        # not the removed head's (they merge invisibly into her hair mass)
        for nb, nov in nb_ovals.items():
            halo = cv2.dilate(nov, np.ones((61, 61), np.uint8))
            prot = cv2.bitwise_or(prot, np.where((gray < 75) & (halo > 0), 255, 0).astype(np.uint8))
        reddish_c = None
        if seat == 2:
            # S03's auburn hair core survives (same ruling as replace_s02_head.py)
            bb, gg, rr = [castle[:, :, i].astype(np.int16) for i in range(3)]
            reddish_c = (((rr - bb) > 45) & (rr > 90)).astype(np.uint8) * 255
            reddish_c[:, :660] = 0
            prot = cv2.bitwise_or(prot, cv2.erode(reddish_c, np.ones((9, 9), np.uint8)))

        mask = np.where((zone > 0) & (prot == 0), 255, 0).astype(np.uint8)
        mask = cv2.bitwise_or(mask, np.where((core > 0) & (prot_tight == 0), 255, 0).astype(np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = np.where((mask > 0) & (prot_tight == 0), 255, 0).astype(np.uint8)
        print(f"[headless] seat {seat} mask px={int((mask > 0).sum())} y_cut={y_cut}")

        ctx = castle
        if seat == 2 and reddish_c is not None:
            # Pass 1: continue the window behind/above the head so the main
            # fill does not end it in a brown slab (QA v1).  S03 auburn hair
            # (dilated) is excluded from the window rect.
            wx0 = max(0, int(round(mcx + 0.25 * tfW))); wx1 = int(round(mcx + 0.95 * tfW))
            wy0 = max(0, int(ec[1] - 1.42 * tfH)); wy1 = int(round(mcy + 0.05 * tfH))
            wrect = np.zeros((H, W), np.uint8)
            wrect[wy0:wy1, wx0:wx1] = 255
            wmask = np.where((wrect > 0) & (zone > 0) & (prot == 0)
                             & (cv2.dilate(reddish_c, np.ones((9, 9), np.uint8)) == 0),
                             255, 0).astype(np.uint8)
            if int((wmask > 0).sum()) > 500:
                filled_w = lama_inpaint(castle, wmask, sess)
                ctx = np.where((wmask > 0)[:, :, None], filled_w, castle)
                print(f"[headless] window prefill px={int((wmask > 0).sum())}")

    if args.preview:
        ov = castle.copy()
        ov[mask > 0] = (ov[mask > 0] * 0.35 + np.array([0, 0, 220]) * 0.65).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
        crop = ov[560:1320, 680:1420]
        crop = cv2.resize(crop, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(args.preview, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("preview saved", args.preview)
        return

    if sess is None:
        sess = load_lama_session()
    filled = lama_inpaint(ctx, mask, sess)
    fill = np.where((mask > 0)[:, :, None], filled, castle)
    if args.body:
        # Tone-match the fill to the wall band above the mask: LaMa
        # averaged neighbours' hoodie-grey/cream into a light haze slab
        # on the S04+S05 QA (fill gray 51 vs wall gray 35 above it).
        _ys, _xs = np.where(mask > 0)
        _top = int(_ys.min())
        _er = cv2.erode(mask, np.ones((51, 51), np.uint8))
        _eys, _exs = np.where(_er > 0)
        _cx0 = int(_exs.min() + 0.25 * (_exs.max() - _exs.min()))
        _cx1 = int(_exs.min() + 0.75 * (_exs.max() - _exs.min()))
        _ref = castle[max(0, _top - 70):max(1, _top - 5), _cx0:_cx1]
        _fsel = (_er > 0).copy()
        _fsel[_top + 320:, :] = False
        if _ref.size and int(_fsel.sum()) > 1000:
            _shift = np.clip(_ref.reshape(-1, 3).mean(axis=0)
                             - fill[_fsel].reshape(-1, 3).mean(axis=0), -32, 32)
            _wf = np.clip(cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 6.0) * 1.3, 0, 1)
            fill = np.clip(fill.astype(np.float32) + _shift[None, None, :] * _wf[:, :, None],
                           0, 255).astype(np.uint8)
            print(f"[body] fill tone shift {_shift.round(1)}")

    # feathered blend: pure fill inside, original outside the dilated
    # mask, zero weight on dilated neighbour protections
    w = np.clip(cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 5.0) * 1.5, 0, 1)
    prot_d = cv2.dilate(prot, np.ones((15, 15), np.uint8))
    w[(prot_d > 0) & (mask == 0)] = 0.0  # never resurrect masked head pixels
    out = np.rint(np.clip(castle.astype(np.float32) * (1 - w[:, :, None])
                          + fill.astype(np.float32) * w[:, :, None], 0, 255)).astype(np.uint8)

    allowed = cv2.dilate(mask, np.ones((31, 31), np.uint8))
    outside = verify_outside(castle, out, allowed)
    changed = int((np.abs(out.astype(int) - castle.astype(int)).max(axis=2) > 0).sum())
    print(f"[remove] changed_px={changed} outside_diff={outside}")
    if outside != 0:
        raise SystemExit("outside-mask pixels changed — refusing to write")
    if not cv2.imwrite(args.output, out, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise SystemExit(f"cannot write {args.output}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
