"""Conservative Python photo enhancement: denoise -> optional upscale ->
gentle tone/colour -> mild unsharp. Classical processing only: it cannot
invent detail that was not in the pixels (AI upscalers/restorers hallucinate;
see ../references/limits.md). Sharpening is capped (amount<=0.5) — stronger
unsharp rings halos on edges, especially after upscaling.

Safety: refuses to overwrite the input file; EXIF orientation is applied;
output JPEG quality defaults to 95. Use --sheet to write a before|after
sheet and ALWAYS judge acceptance on the sheet, not on lapVar alone.

Modes:
  --auto                 pick denoise/sharpen from photo_report analysis
  explicit flags         --denoise H --upscale F --sharpen A --clahe C
                         --gamma G --saturate S (each optional, 0=off)

Examples (repo root):
  python3 skills/photo-quality-python/scripts/photo_enhance.py in.jpg --auto --out out.jpg --sheet sheet.jpg
  python3 skills/photo-quality-python/scripts/photo_enhance.py in.png --upscale 2 --sharpen 0.3 --out big.jpg
"""
import argparse, hashlib, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from photo_report import load_rgb, report


def denoise(img, h):
    if h <= 0:
        return img
    return cv2.fastNlMeansDenoisingColored(img, None, float(h), float(h), 7, 21)


def tone(img, clahe_clip, gamma, saturate):
    out = img
    if clahe_clip and clahe_clip > 0:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a_, b_ = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8)).apply(l)
        out = cv2.cvtColor(cv2.merge([l, a_, b_]), cv2.COLOR_LAB2BGR)
    if gamma and abs(gamma - 1.0) > 1e-6:
        lut = (np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255)).astype(np.uint8)
        out = cv2.LUT(out, lut)
    if saturate and abs(saturate - 1.0) > 1e-6:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturate, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_BGR2HSV)
    return out


def _face_boxes(fm, img):
    """Face boxes (x0,y0,x1,y1) in img coords via one FaceMesh run."""
    H, W = img.shape[:2]
    res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    boxes = []
    if res.multi_face_landmarks:
        for f in res.multi_face_landmarks:
            xs = np.array([l.x for l in f.landmark]) * W
            ys = np.array([l.y for l in f.landmark]) * H
            boxes.append((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
    return boxes


def detect_face_boxes(img):
    """Best-effort face boxes with escalating search: full frame -> 2x upscale
    -> overlapping tiles at 2x. Returns (boxes, mode) where mode records which
    stage found faces ('full'|'upscale2x'|'tiles'|'none') so a fallback is
    never silent about WHY (real absence vs too-small faces)."""
    import mediapipe as mp
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=12,
                                         min_detection_confidence=0.3)
    H, W = img.shape[:2]
    boxes = _face_boxes(fm, img)
    if boxes:
        return boxes, "full"
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    boxes = [(x0 / 2, y0 / 2, x1 / 2, y1 / 2) for (x0, y0, x1, y1) in _face_boxes(fm, big)]
    if boxes:
        return boxes, "upscale2x"
    # overlapping tiles (3x2 grid of 45%x60% tiles, each at 2x)
    tw, th = int(W * 0.45), int(H * 0.60)
    xs0 = [0, max(0, (W - tw) // 2), max(0, W - tw)]
    ys0 = [0, max(0, H - th)]
    found = []
    for ty in ys0:
        for tx in xs0:
            tile = img[ty:ty + th, tx:tx + tw]
            if tile.size == 0:
                continue
            t2 = cv2.resize(tile, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
            for (x0, y0, x1, y1) in _face_boxes(fm, t2):
                b = (tx + x0 / 2, ty + y0 / 2, tx + x1 / 2, ty + y1 / 2)
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if any(e[0] - 4 <= cx <= e[2] + 4 and e[1] - 4 <= cy <= e[3] + 4 for e in found):
                    continue  # duplicate of an already kept box
                found.append(b)
    return (found, "tiles") if found else ([], "none")


def protection_factor(img):
    """Per-pixel sharpen factor: soften unsharp in detected FACE ZONES
    (dilated face boxes, x0.35) and on the strongest edges (x0.6), where
    halos/texture-crunch show first. The raw YCrCb skin heuristic is reported
    as a diagnostic ONLY (skin_outside_face_pct): on warm scenes it
    false-positives on wood/walls and must never drive the mask. The factor
    map is blurred so mask borders cannot step. Returns (factor, stats)."""
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = [ycc[:, :, i] for i in range(3)]
    skin = ((Y >= 90) & (Y <= 225) & (Cr >= 130) & (Cr <= 178) & (Cb >= 72) & (Cb <= 132))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    strong = grad > np.percentile(grad, 95)
    factor = np.ones(img.shape[:2], np.float32)
    factor[strong] = 0.6
    H, W = img.shape[:2]
    face_mask = np.zeros((H, W), bool)
    boxes, mode = [], "none"
    try:
        boxes, mode = detect_face_boxes(img)
    except Exception:
        boxes, mode = [], "none"
    for (x0, y0, x1, y1) in boxes:
        pw, ph = 0.12 * (x1 - x0), 0.12 * (y1 - y0)
        xi0, xi1 = int(max(0, x0 - pw)), int(min(W, x1 + pw))
        yi0, yi1 = int(max(0, y0 - ph)), int(min(H, y1 + ph))
        face_mask[yi0:yi1, xi0:xi1] = True
    skin_raw = skin
    n_skin = float(skin_raw.sum())
    if face_mask.any():
        zone = cv2.dilate(face_mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        factor[zone] = np.minimum(factor[zone], 0.35)
        protected_pct = float(zone.mean() * 100)
    else:
        protected_pct = 0.0
    factor = np.clip(cv2.GaussianBlur(factor, (0, 0), 4.0), 0.3, 1.0)
    stats = {"faces_detected": len(boxes), "detection_mode": mode,
             "face_zone_protected_pct": round(protected_pct, 1),
             "skin_heuristic_pct_raw": round(float(skin_raw.mean() * 100), 1),
             "hi_contrast_edge_pct": round(float(strong.mean() * 100), 1),
             "face_box_pct": round(float(face_mask.mean() * 100), 2),
             "skin_outside_face_pct": round(float((skin_raw & ~face_mask).mean() * 100), 2),
             "skin_in_face_share_pct": round(float((skin_raw & face_mask).sum() / n_skin * 100), 1) if n_skin else 0.0}
    return factor, stats


def unsharp(img, amount, sigma=2.0, protect=True):
    if not amount or amount <= 0:
        return img, {}
    amount = min(float(amount), 0.5)  # hard cap: halos beyond this (project lesson)
    blur = cv2.GaussianBlur(img, (0, 0), float(sigma))
    delta = img.astype(np.float32) - blur.astype(np.float32)
    stats = {}
    if protect:
        factor, stats = protection_factor(img)
        amt = (amount * factor)[:, :, None]
    else:
        amt = amount
    return np.clip(img.astype(np.float32) + amt * delta, 0, 255).astype(np.uint8), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--denoise", type=float, default=None, help="NLM h (0=off); auto: from noise est")
    ap.add_argument("--upscale", type=float, default=1.0)
    ap.add_argument("--sharpen", type=float, default=None, help="unsharp amount 0..0.5 (capped)")
    ap.add_argument("--clahe", type=float, default=None, help="CLAHE clipLimit on L (0=off)")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--saturate", type=float, default=None)
    ap.add_argument("--sheet", default=None, help="write before|after sheet jpg (with run-metadata strip)")
    ap.add_argument("--no-protect", action="store_true", help="disable skin/edge sharpen protection")
    ap.add_argument("--report", default=None, help="write before/after metrics json")
    a = ap.parse_args()

    if os.path.abspath(a.out) == os.path.abspath(a.image):
        sys.exit("refusing to overwrite input file")

    img = load_rgb(a.image)
    before = report(img)

    denoise_h = a.denoise
    sharpen = a.sharpen
    gamma = a.gamma if a.gamma is not None else 1.0
    if a.auto and denoise_h is None:
        denoise_h = 12.0 if before["noise_sigma_est"] > 6 else (6.0 if before["noise_sigma_est"] > 3 else 0.0)
    denoise_h = 0.0 if denoise_h is None else denoise_h

    out = denoise(img, denoise_h)
    if a.auto:
        # choose sharpen AFTER denoise at native scale: noise inflates lapVar,
        # so the pre-denoise laplacian would under-sharpen
        mid_lap = report(out)["laplacian_var"]
        if sharpen is None:
            sharpen = 0.4 if mid_lap < 50 else (0.3 if mid_lap < 150 else (0.18 if mid_lap < 400 else 0.1))
        if a.gamma is None and (before["mean_luma"] < 110 or before["mean_luma"] > 165):
            g = float(np.log(0.45) / np.log(max(before["mean_luma"], 1) / 255.0))
            gamma = float(np.clip(g, 0.85, 1.2))
    sharpen = 0.0 if sharpen is None else sharpen
    if a.auto and before["canny_edge_pct"] > 8:
        # extreme edge density on a still image usually means JPEG blockiness,
        # not texture: unsharp would outline the 8x8 DCT grid
        sharpen = min(sharpen, 0.05)
        print("note: canny% > 8 (blockiness suspected) -> sharpen capped at 0.05 in auto mode")
    if a.upscale and a.upscale != 1.0:
        w, h = int(round(img.shape[1] * a.upscale)), int(round(img.shape[0] * a.upscale))
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)
    if a.auto and a.gamma is None and gamma != 1.0:
        # Rollback guard: gamma must not buy shadow relief with highlight
        # clipping in any channel. Simulate on the pre-tone image; halve the
        # gamma correction toward 1.0 (max 3 steps), then disable if needed.
        def _hi_clip(im):
            return {nm: float((im[:, :, i] >= 253).mean() * 100) for i, nm in enumerate(("B", "G", "R"))}
        base_hi = _hi_clip(out)
        for _ in range(3):
            trial = tone(out, None, gamma, None)
            hi = _hi_clip(trial)
            worst = max(hi[ch] - base_hi[ch] for ch in hi)
            if worst <= 0.10:
                break
            gamma = 1.0 + (gamma - 1.0) * 0.5
            print(f"note: gamma candidate would add {worst:+.2f}pp highlight clip -> gamma relaxed to {gamma:.3f}")
        if _hi_clip(tone(out, None, gamma, None)) and max(_hi_clip(tone(out, None, gamma, None))[ch] - base_hi[ch] for ch in base_hi) > 0.10:
            print(f"note: gamma still exceeds 0.10pp highlight-clip tolerance -> gamma disabled (1.0)")
            gamma = 1.0
    out = tone(out, a.clahe, gamma, a.saturate)
    out, protect_stats = unsharp(out, sharpen, sigma=max(1.5, 1.5 * (a.upscale or 1.0)), protect=not a.no_protect)

    ext = os.path.splitext(a.out)[1].lower()
    if ext in (".jpg", ".jpeg"):
        cv2.imwrite(a.out, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(a.out, out)
    after = report(out)
    print(f"denoise h={denoise_h} upscale={a.upscale} sharpen={sharpen} gamma={gamma:.3f} clahe={a.clahe} saturate={a.saturate}")
    print(f"before: lap={before['laplacian_var']} noise={before['noise_sigma_est']} luma={before['mean_luma']}")
    # lapVar is scale-dependent: also compare after-image resized back to input size
    comp = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    lap_comp = float(cv2.Laplacian(cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    print(f"after : lap={after['laplacian_var']} (at input size: {lap_comp:.1f}) noise={after['noise_sigma_est']} luma={after['mean_luma']} size={after['width']}x{after['height']}")
    print(f"clipBGR before={before['clip_by_channel_pct_B_G_R_lo_hi']} after={after['clip_by_channel_pct_B_G_R_lo_hi']}")
    print(f"canny% before={before['canny_edge_pct']} after={after['canny_edge_pct']} grad_p95={before['grad_p95']}")
    if protect_stats:
        print(f"sharpen protection: {protect_stats}")
    clip_warnings = []
    for ch in ("B", "G", "R"):
        lo_d = after["clip_by_channel_pct_B_G_R_lo_hi"][ch][0] - before["clip_by_channel_pct_B_G_R_lo_hi"][ch][0]
        hi_d = after["clip_by_channel_pct_B_G_R_lo_hi"][ch][1] - before["clip_by_channel_pct_B_G_R_lo_hi"][ch][1]
        if hi_d > 0.05:
            clip_warnings.append(f"{ch} highlight clip +{hi_d:.2f}pp")
        if lo_d > 1.0:
            clip_warnings.append(f"{ch} shadow clip +{lo_d:.2f}pp")
    print("clip warnings:", clip_warnings if clip_warnings else "none (no channel worsened beyond thresholds)")
    print("saved", a.out)

    if a.sheet:
        th = 720
        def thumb(im):
            s = th / im.shape[0]
            return cv2.resize(im, (int(im.shape[1] * s), th), interpolation=cv2.INTER_AREA)
        b_, a_ = thumb(img), thumb(out)
        H = th
        sheet = np.zeros((H, b_.shape[1] + a_.shape[1], 3), np.uint8)
        sheet[:, :b_.shape[1]] = b_
        sheet[:, b_.shape[1]:] = a_
        for x, t in [(8, "BEFORE"), (b_.shape[1] + 8, "AFTER")]:
            cv2.putText(sheet, t, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(sheet, t, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        # run-metadata strip: input identity/size, params, comparable lap pair
        in_md5 = hashlib.md5(open(a.image, "rb").read()).hexdigest()[:12]
        strip = np.zeros((136, sheet.shape[1], 3), np.uint8)
        lines = [
            f"in={os.path.basename(a.image)} md5={in_md5} {before['width']}x{before['height']}",
            f"denoise={denoise_h} upscale={a.upscale} sharpen={sharpen} gamma={gamma:.2f} clahe={a.clahe} saturate={a.saturate} protect={not a.no_protect} faces={protect_stats.get('faces_detected','?')}({protect_stats.get('detection_mode','?')})",
            f"lap before={before['laplacian_var']} after@inputsize={lap_comp:.1f} | noise {before['noise_sigma_est']}->{after['noise_sigma_est']} | canny% {before['canny_edge_pct']}->{after['canny_edge_pct']}",
            f"clipBGR before={before['clip_by_channel_pct_B_G_R_lo_hi']} after={after['clip_by_channel_pct_B_G_R_lo_hi']}",
        ]
        for i, ln in enumerate(lines):
            cv2.putText(strip, ln, (10, 24 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        sheet = np.vstack([sheet, strip])
        cv2.imwrite(a.sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved sheet", a.sheet)
    if a.report:
        json.dump({"params": {"denoise_h": denoise_h, "upscale": a.upscale, "sharpen": sharpen,
                               "gamma": gamma, "clahe": a.clahe, "saturate": a.saturate},
                   "before": before, "after": after, "protect": protect_stats, "clip_warnings": clip_warnings}, open(a.report, "w"), indent=1)
        print("saved report", a.report)


if __name__ == "__main__":
    main()
