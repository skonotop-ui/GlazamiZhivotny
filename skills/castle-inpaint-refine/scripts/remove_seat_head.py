#!/usr/bin/env python3
"""Remove a seat's whole head (hair + face + ears + neck) and fill the
spot with wall background (user request 2026-12-26: seat 2).

Mask: the head ellipse (1.22 x 1.42 of the target face oval, cut at
chin + 0.60*faceH so the dress neckline survives) union a forced core
ellipse (1.06 x 1.24) that guarantees the whole head goes even where
neighbour protections overlap it (QA v1: the S03-protection left a
sliver of S02's cheek).  Protections: neighbour face ovals (seat-1
dilated 19, seat+1 dilated 7; tight 9/5 inside the core), neighbour
dark-hair halos (gray<75 within dilated neighbour ovals), and for
seat 2 the S03 auburn-hair core.  Fill: LaMa from surrounding context;
for seat 2 a first pass over the window rect above the head lets the
main pass continue the window instead of ending it in a brown slab
(QA v1).  A Gaussian-feathered blend (zero outside the dilated mask
and on dilated protections) kills the mask boundary.
verify_outside gate: bit-exact outside the allowed union or nothing
is written.  NOTE: verify_faces.py will flag the removed seat — pass
--exclude-seats <n> there (intentional content removal, not drift).

Usage (from repo root):
  python3 skills/castle-inpaint-refine/scripts/remove_seat_head.py \
      [--seat 2] [--input IMG] [--output IMG]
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


def oval_filled(img_shape, pts):
    H, W = img_shape[:2]
    o = np.array([pts[i] for i in ft.FACE_OVAL], float)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [o.astype(np.int32).reshape(-1, 1, 2)], 255)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="faces_output/masterpiece_faces_castle_refined.jpg")
    ap.add_argument("--output", default="/tmp/seat_headless_candidate.jpg")
    ap.add_argument("--seat", type=int, default=2)
    args = ap.parse_args()

    castle = cv2.imread(args.input)
    if castle is None:
        raise SystemExit(f"cannot read input {args.input}")
    H, W = castle.shape[:2]
    seat = args.seat
    sess = load_lama_session()

    tpts = np.array(cfm.seat_landmarks(castle, seat), float)
    tov = np.array([tpts[i] for i in ft.FACE_OVAL], float)
    tfW = float(tov[:, 0].max() - tov[:, 0].min())
    tfH = float(tov[:, 1].max() - tov[:, 1].min())
    chin = float(tpts[152][1])
    mcx, mcy = float(tov[:, 0].mean()), float(tov[:, 1].mean())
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
        nb_ovals[seat - 1] = oval_filled(castle.shape, np.array(cfm.seat_landmarks(castle, seat - 1), float))
        prot = cv2.bitwise_or(prot, cv2.dilate(nb_ovals[seat - 1], np.ones((19, 19), np.uint8)))
        prot_tight = cv2.bitwise_or(prot_tight, cv2.dilate(nb_ovals[seat - 1], np.ones((9, 9), np.uint8)))
    if seat + 1 <= 12:
        nb_ovals[seat + 1] = oval_filled(castle.shape, np.array(cfm.seat_landmarks(castle, seat + 1), float))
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

    filled = lama_inpaint(ctx, mask, sess)
    fill = np.where((mask > 0)[:, :, None], filled, castle)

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
    print(f"[headless] changed_px={changed} outside_diff={outside}")
    if outside != 0:
        raise SystemExit("outside-mask pixels changed — refusing to write")
    if not cv2.imwrite(args.output, out, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise SystemExit(f"cannot write {args.output}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
