#!/usr/bin/env python3
"""Reconstruct a whole face from its visible half by mirroring (person_09).

The red-haired woman's crop is occluded on one side by the blonde
neighbour, so the builder previously had to clip her graft to the
visible sliver. This tool cuts the visible part of her face+hair, mirrors
it across the measured midline axis, and glues a complete face — the
mirrored half is the same person, same features, so recognizability is
maximal for the information available (no invented detail: every output
pixel comes from the visible half of the same crop).

Method:
1. Rectify: rotate around the nose point so the measured midline axis
   (glabella->nose->mouth->chin, read off a labelled grid) is vertical.
2. Axis search: offset/tilt around the measured prior is optimized by
   seam cost (horizontal gradient discontinuity along the axis in the
   composited face band) + a small prior-distance penalty. Mesh
   landmarks are NOT trusted for the axis: on occluded crops they are
   biased toward the occluder (measured +10..+27 px on person_09).
3. Mirror the visible side across the axis; composite with a smoothstep
   weight across a narrow seam band on the axis (centre strip stays
   original), restricted to a head ellipse (face+hair) so mirrored
   background/neighbours never enter.
4. Rotate back. Canvas size/framing unchanged.

Defaults are measured for faces_input/new_20261226/person_09.png
(364x532, axis through nose (164,340), tilt -1.6 deg, visible side left).
Run from repo root:
  python3 skills/castle-banquet-uploads/scripts/reconstruct_mirror_face.py
Outputs person_09_full.png next to the input + prints the chosen axis.
"""
import argparse, cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def composite_rectified(rect, axis_x, seam_half=7.0, region_w=None):
    """Mirror rectified image across vertical axis_x; blend right side in.

    region_w (float 0..1, rectified frame) limits where mirrored pixels may
    appear (head region); the axis smoothstep keeps the centre strip original."""
    H, W = rect.shape[:2]
    M = np.array([[-1, 0, 2 * axis_x], [0, 1, 0]], np.float32)
    mirrored = cv2.warpAffine(rect, M, (W, H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    xx = np.arange(W, dtype=np.float32)[None, :]
    w = smoothstep((xx - (axis_x - seam_half)) / (2 * seam_half))
    w = np.repeat(w, H, axis=0).astype(np.float32)
    if region_w is not None:
        w *= region_w
    out = rect.astype(np.float32) * (1 - w[:, :, None]) + mirrored.astype(np.float32) * w[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def visible_face_silhouette(img, nose=(164, 340)):
    """grabCut silhouette of the visible face (skin), seeded left of the axis.

    Selfie segmentation merges all people in this crop into one blob, so a
    seeded grabCut is used: sure-FG ellipse on the visible cheek/forehead,
    sure-BG on the occluder side (x > nose_x+76) and the far-left neighbour."""
    H, W = img.shape[:2]
    cx, cy = int(nose[0] - 35), int(nose[1] - 30)
    gc = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    cv2.ellipse(gc, (cx, cy), (72, 118), 0, 0, 360, cv2.GC_PR_FGD, -1)
    cv2.ellipse(gc, (cx, cy), (52, 92), 0, 0, 360, cv2.GC_FGD, -1)
    gc[:, int(nose[0]) + 76:] = cv2.GC_BGD
    gc[:, :52] = cv2.GC_BGD
    gc[:6, :] = gc[-6:, :] = cv2.GC_BGD
    gc[:, :6] = gc[:, -6:] = cv2.GC_BGD
    cv2.grabCut(img, gc, None, None, None, 5, cv2.GC_INIT_WITH_MASK)
    sil = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return sil


def seam_cost(comp, axis_x, y0, y1):
    """Mean |horizontal step| across the seam columns in the face band."""
    ax = int(round(axis_x))
    band = comp[y0:y1, ax - 1:ax + 2].astype(np.float32)
    if band.size == 0:
        return 1e9
    return float(np.abs(band[:, 2] - band[:, 0]).mean())


def reconstruct(img, nose=(164, 340), tilt_deg=-1.6, search=True,
                face_rows=(270, 430), ellipse_c=(161, 325), ellipse_axes=(88, 128)):
    H, W = img.shape[:2]
    sil = visible_face_silhouette(img, nose)
    best = None
    cands = [(0.0, 0.0)]
    if search:
        cands = [(dx, dt) for dx in range(-12, 13, 2) for dt in range(-6, 7, 2)]
    for dx, dt in cands:
        th = np.radians(tilt_deg + dt)
        # rotate by -th around the (possibly offset) nose point => axis vertical
        M = cv2.getRotationMatrix2D((nose[0] + dx, nose[1]), -(tilt_deg + dt), 1.0)
        rect = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
        ax = nose[0] + dx
        # region: mirrored head silhouette (face sil mirrored) UNION a feathered
        # head ellipse for the hair crown; ellipse right edge keeps mirrored
        # sources inside her own head (src_x >= ~70, no far-left neighbour).
        rsil = cv2.warpAffine(sil, M, (W, H), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT)
        Mflip = np.array([[-1, 0, 2 * ax], [0, 1, 0]], np.float32)
        msil = cv2.warpAffine(rsil, Mflip, (W, H), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT)
        region = np.maximum(rsil, msil)
        ell = np.zeros((H, W), np.uint8)
        cv2.ellipse(ell, (int(ellipse_c[0] + dx), int(ellipse_c[1])),
                    ellipse_axes, 0, 0, 360, 255, -1)
        region_w = np.maximum(cv2.GaussianBlur(region, (0, 0), 2.5),
                              cv2.GaussianBlur(ell, (0, 0), 6.0)).astype(np.float32) / 255.0
        comp = composite_rectified(rect, ax, region_w=region_w)
        cost = seam_cost(comp, ax, face_rows[0], face_rows[1]) + 0.30 * abs(dx) + 0.30 * abs(dt)
        if best is None or cost < best[0]:
            best = (cost, dx, dt, comp, M, ax, ell)
    cost, dx, dt, comp, M, ax, ell = best
    # rotate back
    Minv = cv2.getRotationMatrix2D((nose[0] + dx, nose[1]), (tilt_deg + dt), 1.0)
    out = cv2.warpAffine(comp, Minv, (W, H), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
    info = {'axis_x_at_nose': nose[0] + dx, 'tilt_deg': tilt_deg + dt,
            'dx': dx, 'dtilt': dt, 'seam_cost': round(float(cost), 2),
            'nose': (nose[0] + dx, nose[1])}
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=None)
    ap.add_argument('--output', default=None)
    ap.add_argument('--nose-x', type=float, default=164)
    ap.add_argument('--nose-y', type=float, default=340)
    ap.add_argument('--tilt', type=float, default=-1.6,
                    help='midline angle from vertical, degrees (chin relative to top)')
    ap.add_argument('--no-search', action='store_true')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    up = os.path.join(root, 'faces_input', 'new_20261226')
    inp = args.input or os.path.join(up, 'person_09.png')
    outp = args.output or os.path.join(up, 'person_09_full.png')
    img = cv2.imread(inp)
    assert img is not None, inp
    out, info = reconstruct(img, nose=(args.nose_x, args.nose_y),
                            tilt_deg=args.tilt, search=not args.no_search)
    cv2.imwrite(outp, out)
    print(f'[mirror] input {inp} {img.shape} -> {outp}')
    print(f'[mirror] chosen axis: {info}')
    # debug overlay: axis line on output
    dbg = out.copy()
    nose = info['nose']
    th = np.radians(info['tilt_deg'])
    d = np.array([np.sin(th), np.cos(th)])
    top = np.array(nose, float) - d * 160
    bot = np.array(nose, float) + d * 160
    cv2.line(dbg, tuple(top.astype(int)), tuple(bot.astype(int)), (255, 0, 0), 2)
    dbg_path = outp.replace('.png', '_axis.jpg')
    cv2.imwrite(dbg_path, dbg, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'[mirror] axis overlay: {dbg_path}')


if __name__ == '__main__':
    main()
