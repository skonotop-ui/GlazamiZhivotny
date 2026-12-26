#!/usr/bin/env python3
"""EXPERIMENTAL receding-hall seating (classroom layout) - PENDING USER APPROVAL.

NOT part of the shipped pipeline: seat_clean_hall.py (frontal v2 hall)
remains the LOCKED final. This script seats the 12 busts along a long
table receding from the camera on castle_hall_clean_v3.jpg: left row
p01 near -> p05 far, far-end pair p06/p07, right row p08 far -> p12 near.
Side seats: below-chin horizontal compression 0.62 + shear toward the
table so hands land on the tabletop; gen tabletop-strip cutoff at
chin+2.0*faceH; alpha clipped by signed distance to the seat's table
edge line (L/R/F). Faces are never warped (placement only); the
identity verifier still uses the frontal SLOTS, so NO gate has been
run on this layout - adoption requires a slot-aware verifier plus
true 3/4 side-profile generations. Writes ONLY
faces_output/masterpiece_hall_receding_preview.jpg.
Run from repo root: python3 skills/castle-banquet-uploads/scripts/seat_receding_hall.py
"""
import cv2, numpy as np, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'skills/castle-banquet-uploads/scripts'))
import build_masterpiece as B
import face_tools as ft

BG = os.path.join(ROOT, 'faces_input/clean_start/castle_hall_clean_v3.jpg')
base = cv2.imread(BG)
base = cv2.resize(base, (1792, 1008), interpolation=cv2.INTER_LANCZOS4)
H, W = base.shape[:2]
S = 1792 / 1280.0
canvas = base.copy().astype(np.float32)

# edge lines in GEN coords -> scaled
LINES = {
    'L': ((375, 655), (565, 465)),   # left long edge, table side = SE
    'R': ((905, 655), (715, 465)),   # right long edge, table side = SW
    'F': ((565, 465), (715, 465)),   # far short edge, table side = S
}
def line_AB(key):
    (x1, y1), (x2, y2) = LINES[key]
    return np.array([x1 * S, y1 * S]), np.array([x2 * S, y2 * S])

# slots gen coords: (person, cx, cy, faceH, edge, dir) dir=+1 left row, -1 right, 0 far
SLOTS = [
    (1, 215, 372, 78, 'L', 1), (2, 305, 392, 70, 'L', 1), (3, 375, 405, 63, 'L', 1),
    (4, 430, 415, 57, 'L', 1), (5, 495, 418, 51, 'L', 1),
    (6, 600, 418, 48, 'F', 0), (7, 680, 418, 48, 'F', 0),
    (8, 785, 418, 51, 'R', -1), (9, 850, 415, 57, 'R', -1), (10, 905, 405, 63, 'R', -1),
    (11, 975, 392, 70, 'R', -1), (12, 1065, 372, 78, 'R', -1),
]
ORDER = [6, 7, 5, 8, 4, 9, 3, 10, 2, 11, 1, 12]
slotmap = {s[0]: s for s in SLOTS}
figs = {n: B.bust_cutout(n) for n in range(1, 13)}

for n in ORDER:
    _, cx0, cy0, fh0, ekey, direction = slotmap[n]
    fcx, fcy, faceH_t = cx0 * S, cy0 * S, fh0 * S
    cut, m = figs[n]
    pts = ft.source_landmarks(cut)
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    fh_cut = float(ov[:, 1].max() - ov[:, 1].min())
    ocx = float(ov[:, 0].mean()); ocy = float(ov[:, 1].mean())
    chin = float(ov[:, 1].max())
    scale = faceH_t / fh_cut
    h2 = int(round(cut.shape[0] * scale)); w2 = int(round(cut.shape[1] * scale))
    fig = cv2.resize(cut, (w2, h2), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4)
    alpha = ft.guided_alpha(fig, alpha, r=6, eps=2e-3)
    # below-chin warp: vertical compression 0.75; side seats: horizontal
    # compression 0.62 + shear toward table (hands land on tabletop)
    chin_s = chin * scale; ocx_s = ocx * scale
    rows = np.arange(h2, dtype=np.float32)
    src_y = rows.copy()
    below = rows > chin_s
    src_y[below] = chin_s + (rows[below] - chin_s) / 0.75
    k = 0.62 if direction != 0 else 1.0
    depth = np.clip(src_y - chin_s, 0, None)
    shift = direction * np.minimum(0.35 * depth, 1.0 * faceH_t) if direction != 0 else np.zeros(h2, np.float32)
    ramp = np.clip(depth / max(1.0, 0.35 * faceH_t), 0, 1)
    kk = (1.0 + (k - 1.0) * ramp)[:, None]
    sh = shift[:, None]
    mapx = (ocx_s + (np.arange(w2, dtype=np.float32)[None, :] - ocx_s - sh) / kk).astype(np.float32)
    mapy = np.repeat(src_y[:, None], w2, axis=1).astype(np.float32)
    if direction != 0 or True:
        fig = cv2.remap(fig, mapx, mapy, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        alpha = cv2.remap(alpha, mapx, mapy, cv2.INTER_LINEAR, borderValue=0.0)
    if direction != 0:
        # cut the gen tabletop strip below the hands (side seats: the
        # strip would float off the table silhouette over chair/floor)
        _cut = chin_s + 2.0 * faceH_t
        _soft = np.clip(0.5 + (_cut - rows) / max(2.0, faceH_t * 0.15), 0.0, 1.0)
        alpha = alpha * _soft[:, None].astype(np.float32)
    x0 = int(round(fcx - ocx_s)); y0 = int(round(fcy - ocy * scale))
    # clip by signed distance to edge line (table side positive)
    A, Bp = line_AB(ekey)
    dvec = Bp - A; dvec = dvec / max(1e-6, np.linalg.norm(dvec))
    nvec = np.array([-dvec[1], dvec[0]])
    # ensure normal points toward table centre (640,720 gen -> scaled)
    C = np.array([640 * S, 720 * S])
    if np.dot(C - A, nvec) < 0:
        nvec = -nvec
    xs = (np.arange(w2) + x0).astype(np.float32)
    ys = (np.arange(h2) + y0).astype(np.float32)
    dist = ((xs[None, :] - A[0]) * nvec[0] + (ys[:, None] - A[1]) * nvec[1])
    ext = faceH_t * (0.30 if direction != 0 else 0.45)
    soft = np.clip(0.5 + (ext - dist) / max(2.0, faceH_t * 0.10), 0.0, 1.0)
    alpha = alpha * soft.astype(np.float32)
    xs0, xs1 = max(0, x0), min(W, x0 + w2); ys0, ys1 = max(0, y0), min(H, y0 + h2)
    if xs1 <= xs0 or ys1 <= ys0:
        print('skip', n); continue
    fy0, fy1 = ys0 - y0, ys1 - y0; fx0, fx1 = xs0 - x0, xs1 - x0
    sub_a = alpha[fy0:fy1, fx0:fx1]
    figf = fig[fy0:fy1, fx0:fx1].astype(np.float32)
    figf[:, :, 0] *= 0.90; figf[:, :, 2] *= 1.07
    figf = np.clip(figf, 0, 255)
    a3 = sub_a[:, :, None]
    canvas[ys0:ys1, xs0:xs1] = canvas[ys0:ys1, xs0:xs1] * (1 - a3) + figf * a3
    print(f'p{n:02d} done')
OUT = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_receding_preview.jpg')
cv2.imwrite(OUT, np.clip(canvas, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
print('saved', OUT)
