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
import argparse, json, os, sys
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


def unsharp(img, amount, sigma=2.0):
    if not amount or amount <= 0:
        return img
    amount = min(float(amount), 0.5)  # hard cap: halos beyond this (project lesson)
    blur = cv2.GaussianBlur(img, (0, 0), float(sigma))
    return np.clip(img.astype(np.float32) + amount * (img.astype(np.float32) - blur.astype(np.float32)), 0, 255).astype(np.uint8)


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
    ap.add_argument("--sheet", default=None, help="write before|after sheet jpg")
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
    if a.upscale and a.upscale != 1.0:
        w, h = int(round(img.shape[1] * a.upscale)), int(round(img.shape[0] * a.upscale))
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)
    out = tone(out, a.clahe, gamma, a.saturate)
    out = unsharp(out, sharpen, sigma=max(1.5, 1.5 * (a.upscale or 1.0)))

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
        cv2.imwrite(a.sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved sheet", a.sheet)
    if a.report:
        json.dump({"params": {"denoise_h": denoise_h, "upscale": a.upscale, "sharpen": sharpen,
                               "gamma": gamma, "clahe": a.clahe, "saturate": a.saturate},
                   "before": before, "after": after}, open(a.report, "w"), indent=1)
        print("saved report", a.report)


if __name__ == "__main__":
    main()
