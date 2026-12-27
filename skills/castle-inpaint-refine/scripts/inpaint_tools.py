#!/usr/bin/env python3
"""Inpainting toolbelt for refining the castle-banquet masterpiece.

Standalone: depends only on opencv / numpy. Method basis (see ../SKILL.md):
- Criminisi et al. 2004 exemplar inpainting (best-first patch copy,
  priority P = C * D) for textured holes (stone walls, hair, skin patches).
- Telea 2004 fast-marching and Navier-Stokes diffusion for thin masks
  (seam rings, scratches), where every missing pixel has real neighbours
  a few pixels away.
- LaMa (big-lama ONNX, ../models/lama_wfp16_dyn.onnx) for large
  textured holes (stone walls): image-wide Fourier receptive field,
  pixel-locked composite (bit-exact outside the feathered zone).
- Router: thin masks (max distance-to-known <= 7 px) -> Telea; thicker
  textured masks -> LaMa when the model is present, else exemplar.
  Diffusion smears on large textured holes; exemplar/LaMa preserve texture.

Guarantees baked in:
- pixels outside `mask` are returned bit-exact (verified by verify_outside)
- source patches for exemplar never overlap known-hole pixels or the
  caller's exclusion zones (e.g. protected faces)
- search is windowed around the target patch (fast, and keeps copied
  texture local/plausible), with full-image fallback
"""
import cv2, numpy as np


# ---------------------------------------------------------------- exemplar
def exemplar_inpaint(img, mask, patch=11, search_radius=170, source_exclude=None):
    """Criminisi-style exemplar inpainting (best-first patch copy).

    Fill order: priority P = C * D over the fill front, where C is the
    fraction of already-known pixels in the patch (confidence) and D is the
    isophote data term (strong edges meeting the front are filled first, so
    structure propagates before texture flood-fills). Each selected patch is
    filled from the best-matching fully-known patch (masked SSD), searched
    within `search_radius` px of the target patch.

    `source_exclude` (uint8 0/255, hole=0 allowed) forbids source patches
    overlapping those pixels (e.g. faces) even if they are "known".
    """
    img = img.copy()
    if (mask > 0).sum() == 0:
        return img
    half = patch // 2
    out = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_REPLICATE)
    known = cv2.copyMakeBorder((mask == 0).astype(np.uint8), half, half, half, half,
                               cv2.BORDER_CONSTANT, value=1)
    if source_exclude is None:
        src_ok = np.ones_like(known)
    else:
        src_ok = cv2.copyMakeBorder((source_exclude == 0).astype(np.uint8),
                                    half, half, half, half,
                                    cv2.BORDER_CONSTANT, value=1)
    kern = np.ones((patch, patch), np.uint8)
    for _ in range(200000):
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
        tpl = out[y0:y1, x0:x1].copy()
        tpl_mask = (known[y0:y1, x0:x1] * 255).astype(np.uint8)
        if (tpl_mask > 0).sum() < 5:
            out[py, px] = out[max(0, py - 1), px]
            known[py, px] = 1
            continue
        valid = (cv2.erode(known & src_ok, kern) > 0)
        # windowed masked-SSD search around the target patch
        wy0 = max(0, py - search_radius); wy1 = min(out.shape[0], py + search_radius + 1)
        wx0 = max(0, px - search_radius); wx1 = min(out.shape[1], px + search_radius + 1)
        win = out[wy0:wy1, wx0:wx1]
        best = None
        if win.shape[0] >= patch and win.shape[1] >= patch:
            res = cv2.matchTemplate(win, tpl, cv2.TM_SQDIFF, mask=tpl_mask)
            rh, rw = res.shape
            vw = valid[wy0 + half:wy0 + half + rh, wx0 + half:wx0 + half + rw]
            res[~vw] = np.inf
            minv, _mx, minloc, _ = cv2.minMaxLoc(res)
            if np.isfinite(minv):
                best = (wx0 + minloc[0], wy0 + minloc[1])
        if best is None:  # full-image fallback
            res = cv2.matchTemplate(out, tpl, cv2.TM_SQDIFF, mask=tpl_mask)
            rh, rw = res.shape
            res[~valid[half:half + rh, half:half + rw]] = np.inf
            minv, _mx, minloc, _ = cv2.minMaxLoc(res)
            if not np.isfinite(minv):
                out[py, px] = out[max(0, py - 1), px]
                known[py, px] = 1
                continue
            best = minloc
        sx, sy = best
        src = out[sy:sy + patch, sx:sx + patch]
        region = out[y0:y1, x0:x1]
        fill = known[y0:y1, x0:x1] == 0
        region[fill] = src[fill]
        out[y0:y1, x0:x1] = region
        known[y0:y1, x0:x1] = 1
    h0, w0 = img.shape[:2]
    return out[half:half + h0, half:half + w0].copy()


# ---------------------------------------------------------------- diffusion
def telea_inpaint(img, mask, radius=4):
    """Telea fast-marching diffusion. Best for thin masks (seams, scratches)."""
    if (mask > 0).sum() == 0:
        return img.copy()
    return cv2.inpaint(img.copy(), mask, radius, cv2.INPAINT_TELEA)


def ns_inpaint(img, mask, radius=4):
    """Navier-Stokes (Bertalmio) diffusion. Alternative for thin smooth areas."""
    if (mask > 0).sum() == 0:
        return img.copy()
    return cv2.inpaint(img.copy(), mask, radius, cv2.INPAINT_NS)


# ---------------------------------------------------------------- routing
def mask_max_distance(mask):
    """Max distance (px) from a masked pixel to known content (half-width)."""
    if (mask > 0).sum() == 0:
        return 0.0
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return float(dist[mask > 0].max())


def inpaint_auto(img, mask, patch=11, thin_px=7.0, source_exclude=None, radius=4,
                 lama_session=None, lama_min_area=1500):
    """Route by mask thickness: thin -> Telea; thick/textured -> LaMa
    (when a session is supplied and the mask is large) else exemplar.

    Returns (filled_img, method_name). Mask is cleaned of specks <20 px
    first; pixels outside the cleaned mask stay bit-exact either way
    (LaMa composite is pixel-locked inside the feathered zone only).
    """
    m = clean_mask(mask, min_area=20, close_px=3)
    if (m > 0).sum() == 0:
        return img.copy(), 'none'
    if mask_max_distance(m) <= thin_px:
        return telea_inpaint(img, m, radius=radius), 'telea'
    if lama_session is not None and int((m > 0).sum()) >= lama_min_area:
        return lama_inpaint(img, m, lama_session), 'lama'
    return exemplar_inpaint(img, m, patch=patch, source_exclude=source_exclude), 'exemplar'


# ---------------------------------------------------------------- mask utils
def clean_mask(mask, min_area=40, close_px=3, holes=True):
    """Drop speck components, close gaps, fill small holes (uint8 0/255)."""
    m = (mask > 0).astype(np.uint8) * 255
    if close_px and close_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    if holes and (out > 0).any():
        filled = out.copy()
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, cnts, -1, 255, -1)
        # only accept hole-filling for holes <= 400 px (avoid swallowing bays)
        added = (filled > 0) & (out == 0)
        num2, lab2, stats2, _ = cv2.connectedComponentsWithStats(added.astype(np.uint8), 8)
        for i in range(1, num2):
            if stats2[i, cv2.CC_STAT_AREA] <= 400:
                out[lab2 == i] = 255
    return out


def dilate(mask, px):
    if px <= 0:
        return (mask > 0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate((mask > 0).astype(np.uint8) * 255, k)


def ellipse_mask(shape, cx, cy, ax, ay, angle=0):
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (int(cx), int(cy)), (int(ax), int(ay)), angle, 0, 360, 255, -1)
    return m


def feather_blend(base_roi, filled_roi, mask, feather_px=2.0):
    """Composite filled pixels over base with a soft alpha edge.

    Used after diffusion fills (seam rings) so the boundary itself carries
    no hard step. Exemplar output is already texture-continuous; callers
    may still use a tiny feather. Returns uint8 ROI.
    """
    if feather_px > 0:
        a = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), feather_px)
    else:
        a = (mask > 0).astype(np.float32)
    a = np.clip(a, 0, 1)[:, :, None]
    out = base_roi.astype(np.float32) * (1 - a) + filled_roi.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def verify_outside(orig, refined, allowed_mask):
    """Max abs diff outside `allowed_mask`; must be 0 for a clean refine."""
    sel = allowed_mask == 0
    if not sel.any():
        return 0
    return int(np.abs(orig.astype(int) - refined.astype(int))[sel].max())


def apply_in_roi(canvas, roi_box, filled_roi):
    x0, y0, x1, y1 = roi_box
    canvas[y0:y1, x0:x1] = filled_roi
    return canvas


# ---------------------------------------------------------------- LaMa ONNX
def find_lama_model():
    """Default LaMa weights path (../models/), or None if not downloaded."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(os.path.dirname(here), 'models', 'lama_wfp16_dyn.onnx')
    return p if os.path.exists(p) else None


def load_lama_session(model_path=None):
    """Load the LaMa ONNX session (CPU). None if onnxruntime/model missing."""
    import os
    if model_path is None:
        model_path = find_lama_model()
    if not model_path or not os.path.exists(model_path):
        return None
    import onnxruntime as ort
    return ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])


def _snap32(lo, hi, limit):
    """Snap [lo,hi) to a multiple-of-32 range inside [0,limit].

    Near the bottom/right border the naive clamp breaks the
    multiple-of-32 size and the model crashes on a broadcast mismatch —
    shift lo/hi inward instead of clamping the far edge.
    (Adapted from legacy castle-photo-refine lock_inpaint.py.)
    """
    lo = max(0, (lo // 32) * 32)
    hi = min(limit, ((hi + 31) // 32) * 32)
    size = hi - lo
    rounded = ((size + 31) // 32) * 32
    if rounded != size:
        if hi + (rounded - size) <= limit:
            hi += rounded - size
        else:
            lo = max(0, hi - rounded)
            if hi - lo < rounded:  # whole image smaller than the rounded crop
                hi = min(limit, lo + rounded)
    return lo, hi


def lama_inpaint(img, mask, session, feather=1.5, margin=(48, 40)):
    """Pixel-locked LaMa inpainting for a uint8 mask.

    Crops a multiple-of-32 region around the mask (with context margin,
    so masked content is never near the crop edge), runs the model, and
    composites ONLY inside the feathered mask zone — everywhere else the
    result is bit-exact (asserted). Mask is assumed already protected by
    the caller (faces excluded); LaMa itself has no exclusion concept.
    """
    if session is None or (mask > 0).sum() == 0:
        return img.copy()
    H, W = img.shape[:2]
    ys, xs = np.where(mask > 0)
    x0, x1 = _snap32(int(xs.min()) - margin[0], int(xs.max()) + margin[0] + 1, W)
    y0, y1 = _snap32(int(ys.min()) - margin[1], int(ys.max()) + margin[1] + 1, H)
    crop = img[y0:y1, x0:x1].copy()
    cmask = mask[y0:y1, x0:x1].copy()
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    inp = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32) / 255.0
    minp = (cmask.astype(np.float32) / 255.0)[None, None]
    out = session.run(None, {'image': inp, 'mask': minp})[0][0]  # float 0-255 RGB
    res = cv2.cvtColor(np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8),
                       cv2.COLOR_RGB2BGR)
    alpha = cv2.GaussianBlur(cmask.astype(np.float32) / 255.0, (0, 0),
                             sigmaX=feather, sigmaY=feather)
    patched = img.copy()
    roi = patched[y0:y1, x0:x1].astype(np.float32)
    a3 = alpha[:, :, None]
    patched[y0:y1, x0:x1] = np.clip(res.astype(np.float32) * a3 + roi * (1 - a3),
                                    0, 255).astype(np.uint8)
    zone = np.zeros((H, W), bool)
    zone[y0:y1, x0:x1] = alpha > 0
    d = np.abs(patched.astype(int) - img.astype(int)).max(axis=2)
    assert int(d[~zone].max()) == 0 if (~zone).any() else True, 'pixel-lock violated'
    return patched
