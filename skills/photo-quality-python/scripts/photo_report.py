"""Photo quality report (analysis only, no edits).

Measures resolution, softness (Laplacian variance of luma), a rough noise
estimate (residual vs Gaussian blur in low-gradient areas), exposure
(mean luma, clipped black/white %), and colourfulness. Prints a table and
optionally writes JSON. Metrics ADVISE; they never prove quality alone
(a sharpened/hallucinated image scores high lapVar) — always pair with a
visual before|after sheet (photo_enhance.py --sheet).

Run from repo root:
  python3 skills/photo-quality-python/scripts/photo_report.py <image> [--json out.json]
"""
import argparse, json, os, sys
import cv2, numpy as np
from PIL import Image, ImageOps


def load_rgb(path):
    """Load with EXIF orientation applied (screenshots/phones often carry it)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def estimate_noise(gray):
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    flat = grad <= np.percentile(grad, 50)
    resid = (gray.astype(np.float64) - blur.astype(np.float64))[flat]
    return float(np.std(resid)) if resid.size else 0.0


def report(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    mean = float(g.mean())
    clip_lo = float((g <= 2).mean() * 100)
    clip_hi = float((g >= 253).mean() * 100)
    # Hasler-Suesstrunk colourfulness (BGR-> treat channels symmetrically)
    b, gr, r = [img[:, :, i].astype(np.float64) for i in range(3)]
    rg, yb = r - gr, 0.5 * (r + gr) - b
    colour = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    canny = cv2.Canny(g, 50, 150)
    clip_ch = {}
    for i, nm in enumerate(("B", "G", "R")):
        ch = img[:, :, i]
        clip_ch[nm] = [round(float((ch <= 2).mean() * 100), 2), round(float((ch >= 253).mean() * 100), 2)]
    return {
        "width": int(img.shape[1]), "height": int(img.shape[0]),
        "laplacian_var": round(lap, 1),
        "canny_edge_pct": round(float((canny > 0).mean() * 100), 3),
        "grad_p95": round(float(np.percentile(grad, 95)), 1),
        "clip_by_channel_pct_B_G_R_lo_hi": clip_ch,
        "noise_sigma_est": round(estimate_noise(g), 2),
        "mean_luma": round(mean, 1),
        "clip_black_pct": round(clip_lo, 2), "clip_white_pct": round(clip_hi, 2),
        "colourfulness": round(colour, 1),
        "verdict_hint": (
            "soft/noisy: denoise first, then mild sharpen"
            if lap < 80 else
            "reasonably sharp: at most gentle tone/sharpen"
            if lap < 400 else
            "sharp (check for halos/oversharpen on sheet)"
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    img = load_rgb(a.image)
    rep = report(img)
    print(f"image: {a.image}  {rep['width']}x{rep['height']}")
    for k, v in rep.items():
        if k not in ("width", "height"):
            print(f"  {k}: {v}")
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
        print("saved", a.json)


if __name__ == "__main__":
    main()
