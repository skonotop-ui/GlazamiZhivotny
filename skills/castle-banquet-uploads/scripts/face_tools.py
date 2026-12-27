#!/usr/bin/env python3
"""Standalone face/person tooling for the castle-banquet composites.

Everything here depends only on opencv / numpy / mediapipe — no repository
modules. Inputs are the user's uploaded files (see ../SKILL.md).

Quality gates baked in:
- tight-ROI MediaPipe mesh for small seats in the big castle PNG
- selfie-segmentation silhouettes for hair and bust cutouts (grabCut fallback)
- gentle scalar luminance only ((meanBase/meanSrc)**0.3, clipped), never std-stretch
- neighbour-face exclusion zones for excess-hair inpainting
"""
import cv2, numpy as np, mediapipe as mp

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

_fm1 = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                       refine_landmarks=True, min_detection_confidence=0.3)
_fm_multi = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=8,
                                            refine_landmarks=True, min_detection_confidence=0.25)
_fm_loose = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5,
                                            refine_landmarks=True, min_detection_confidence=0.1)
_selfie = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)


def landmarks_plain(img):
    r = _fm1.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return None
    H, W = img.shape[:2]
    return [(p.x * W, p.y * H) for p in r.multi_face_landmarks[0].landmark]


def source_landmarks(img):
    """Single-face landmarks; fallback: loose mesh on 2x upscale (occluded crops)."""
    pts = landmarks_plain(img)
    if pts is not None:
        return pts
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    r = _fm_loose.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return None
    H, W = big.shape[:2]
    return [(p.x * W / 2, p.y * H / 2) for p in r.multi_face_landmarks[0].landmark]


def roi_faces(img, cx, cy, box, pad=0.35, up=3):
    """ALL faces detected in the tight ROI around (cx,cy), sorted by
    iris-mid distance to (cx,cy). Returns [(dist, pts, iris_mid,
    eye_dist)]; detections with <474 landmarks (no irises) are skipped.
    SINGLE SOURCE OF TRUTH for ROI enumeration + winner selection:
    mesh_roi (winner) and fail-closed guardrails (candidate/second
    distances) must both consume this — never reimplement ROI geometry
    in callers (audit 2026-12-27: a mirrored copy in arcface_gate had
    its own <474 filter, a silent-divergence risk)."""
    H, W = img.shape[:2]
    half = box / 2 + box * pad
    x0 = max(0, int(cx - half)); y0 = max(0, int(cy - half))
    x1 = min(W, int(cx + half)); y1 = min(H, int(cy + half))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    big = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    r = _fm_multi.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return []
    hb, bw = big.shape[:2]
    out = []
    for lm in r.multi_face_landmarks:
        if len(lm.landmark) < 474:
            continue
        pts = [(p.x * bw / up + x0, p.y * hb / up + y0) for p in lm.landmark]
        a, b = np.array(pts[468]), np.array(pts[473])
        mid = (a + b) / 2
        d = float(np.hypot(mid[0] - cx, mid[1] - cy))
        out.append((d, pts, mid, float(np.hypot(*(b - a)))))
    return sorted(out, key=lambda t: t[0])


def mesh_roi(img, cx, cy, box, pad=0.35, up=3):
    """Landmarks of the face whose iris-mid is closest to (cx,cy) in a tight ROI.
    Returns (pts, (dist, pts, iris_mid, eye_dist)) or (None, None).
    Winner is roi_faces(...)[0] by construction (shared contract);
    ties keep detection order (stable sort = previous first-wins)."""
    faces = roi_faces(img, cx, cy, box, pad=pad, up=up)
    if not faces:
        return None, None
    best = faces[0]
    return best[1], best


def oval_poly(pts):
    return np.array([[pts[i] for i in FACE_OVAL]], dtype=np.float32)


def oval_points(pts):
    return np.array([pts[i] for i in FACE_OVAL], dtype=np.float64)


def scaled_oval_mask(shape, pts, scale):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [oval_poly(pts).reshape(-1, 1, 2).astype(np.int32)], 255)
    if scale != 1.0:
        ov = oval_poly(pts).reshape(-1, 2)
        c = (float(ov[:, 0].mean()), float(ov[:, 1].mean()))
        m = cv2.warpAffine(m, cv2.getRotationMatrix2D(c, 0, scale), (shape[1], shape[0]))
    return m


def selfie_mask(img):
    """Person segmentation mask (uint8 0/255) via MediaPipe selfie segmentation."""
    r = _selfie.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    m = (r.segmentation_mask > 0.5).astype(np.uint8) * 255
    return m


def component_containing(mask, cx, cy):
    """Keep only the connected component that contains (cx,cy) (nearest if empty)."""
    num, lab = cv2.connectedComponents(mask, 8)
    if num <= 1:
        return mask
    lbl = lab[int(round(cy)), int(round(cx))]
    if lbl == 0:
        ys, xs = np.where(lab > 0)
        if len(xs) == 0:
            return mask
        d = (xs - cx) ** 2 + (ys - cy) ** 2
        lbl = lab[ys[np.argmin(d)], xs[np.argmin(d)]]
    return np.where(lab == lbl, 255, 0).astype(np.uint8)


def fill_holes(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


def grabcut_silhouette(sub, face_roi_pts, cx_r, cy_r, faceW, faceH, y_max_r, grow=0.82):
    """grabCut head+hair silhouette inside an ROI. face_roi_pts in ROI coords.
    Returns (silhouette_uint8, face_mask_uint8)."""
    gc = np.full(sub.shape[:2], cv2.GC_PR_BGD, np.uint8)
    rc = (int(cx_r), int(cy_r - 0.16 * faceH))
    axes = (int(grow * faceW), int(0.76 * faceH))
    cv2.ellipse(gc, rc, (int(axes[0] * 1.35), int(axes[1] * 1.35)), 0, 0, 360, cv2.GC_BGD, -1)
    cv2.ellipse(gc, rc, axes, 0, 0, 360, cv2.GC_PR_FGD, -1)
    face = np.zeros(sub.shape[:2], np.uint8)
    cv2.fillPoly(face, [face_roi_pts.reshape(-1, 1, 2).astype(np.int32)], 255)
    gc[face > 0] = cv2.GC_FGD
    gc[:3, :] = gc[-3:, :] = cv2.GC_BGD
    gc[:, :3] = gc[:, -3:] = cv2.GC_BGD
    cv2.grabCut(sub, gc, None, None, None, 4, cv2.GC_INIT_WITH_MASK)
    fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    yy, _ = np.mgrid[0:fg.shape[0], 0:fg.shape[1]]
    fg[yy > y_max_r + 0.18 * faceH] = 0
    fg[face > 0] = 0
    return fg, face


def luminance_factor(canvas, warped, mask, lo=0.90, hi=1.08):
    """Gentle scalar luminance adaptation (skill stage: mean ratio **0.3)."""
    sel = mask > 128
    if sel.sum() < 50:
        return 1.0
    f = (float(canvas[sel].mean()) / max(1.0, float(warped[sel].mean()))) ** 0.3
    return float(np.clip(f, lo, hi))


def guided_alpha(img_bgr, alpha, r=6, eps=2e-3):
    """Edge-snapped alpha refinement (guided filter, He et al.).

    Refines a soft alpha matte (e.g. the seater's Gaussian-blurred
    selfie mask, sigma 1.4) so the matte edge follows the guide
    image's colour edges (hair/clothing boundaries) instead of
    bleeding a uniform halo. Pure cv2 box filters — no new deps,
    no contrib build needed. `alpha` is float32 in [0,1]; returns
    float32 in [0,1]. Scale `r` with output scale (r=6 at 1x bust
    resolution was benchmarked).

    Benchmark 2026-12-26 (bust_cutout crops vs plain gen
    backgrounds): p01 outer-ring bg-distance 64.9 -> 51.4, inner
    halo fraction 0.024 -> 0.013; p12 55.2 -> 51.4, halo 0.090 ->
    0.090. Visual A/B: tighter hair edge, no eating/bleed
    artefacts. Wired into seat_receding_hall.py 2026-12-26 (critical
    pass) right after the sigma-1.4 alpha blur, r=6*OUT_SCALE.
    """
    I = img_bgr.astype(np.float32) / 255.0
    p_ = alpha.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(I, -1, k, normalize=True)
    mean_p = cv2.boxFilter(p_, -1, k, normalize=True)
    corr_Ip = cv2.boxFilter(I * p_[..., None], -1, k, normalize=True)
    var_sum = np.zeros(p_.shape, np.float32)
    for c in range(3):
        corr_II = cv2.boxFilter(I[..., c] * I[..., c], -1, k, normalize=True)
        var_sum += corr_II - mean_I[..., c] ** 2
    cov_Ip = corr_Ip - mean_I * mean_p[..., None]
    a = cov_Ip / (var_sum[..., None] + eps)
    b = mean_p - (a * mean_I).sum(axis=2)
    mean_a = cv2.boxFilter(a, -1, k, normalize=True)
    mean_b = cv2.boxFilter(b, -1, k, normalize=True)
    q = (mean_a * I).sum(axis=2) + mean_b
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def exemplar_inpaint(img, mask, patch=11):
    """Criminisi-style exemplar inpainting (best-first patch copy).

    Fill order: priority P = C * D over the fill front, where C is the
    fraction of already-known pixels in the patch (confidence) and D is the
    isophote data term (strong edges meeting the front are filled first, so
    structure propagates before texture). Each selected patch is filled from
    the best-matching fully-known patch (masked SSD). Best on repetitive
    textures (stone walls, brick) where diffusion inpainting smears.
    Pixels outside `mask` are returned bit-exact.
    """
    img = img.copy()
    if (mask > 0).sum() == 0:
        return img
    half = patch // 2
    out = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_REPLICATE)
    known = cv2.copyMakeBorder((mask == 0).astype(np.uint8), half, half, half, half,
                               cv2.BORDER_CONSTANT, value=1)
    kern = np.ones((patch, patch), np.uint8)
    for _ in range(100000):
        if known.all():
            break
        front = (known == 0) & (cv2.dilate(known, np.ones((3, 3), np.uint8)) > 0)
        if not front.any():
            break
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        conf = cv2.boxFilter(known.astype(np.float32), -1, (patch, patch), normalize=True)
        data = cv2.boxFilter(grad, -1, (patch, patch), normalize=False)
        prio = np.where(front, conf * (1.0 + 0.005 * data), -1.0)
        py, px = np.unravel_index(int(np.argmax(prio)), prio.shape)
        y0, y1 = py - half, py + half + 1
        x0, x1 = px - half, px + half + 1
        tpl = out[y0:y1, x0:x1]
        tpl_mask = (known[y0:y1, x0:x1] * 255).astype(np.uint8)
        if (tpl_mask > 0).sum() < 5:
            out[py, px] = out[max(0, py - 1), px]
            known[py, px] = 1
            continue
        valid = cv2.erode(known, kern) > 0
        res = cv2.matchTemplate(out, tpl, cv2.TM_SQDIFF, mask=tpl_mask)
        rh, rw = res.shape
        res[~valid[half:half + rh, half:half + rw]] = np.inf
        minv, _maxv, minloc, _ = cv2.minMaxLoc(res)
        if not np.isfinite(minv):
            out[py, px] = out[max(0, py - 1), px]
            known[py, px] = 1
            continue
        sx, sy = minloc
        src = out[sy:sy + patch, sx:sx + patch]
        region = out[y0:y1, x0:x1]
        fill = known[y0:y1, x0:x1] == 0
        region[fill] = src[fill]
        out[y0:y1, x0:x1] = region
        known[y0:y1, x0:x1] = 1
    h0, w0 = img.shape[:2]
    return out[half:half + h0, half:half + w0].copy()
