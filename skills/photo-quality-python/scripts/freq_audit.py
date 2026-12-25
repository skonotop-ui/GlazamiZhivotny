"""Frequency / blockiness / clipping audit (diagnostics only).

Separates what lapVar conflates:
- FFT band energies with CORRECT elliptical max-norm (r=1 at canvas Nyquist
  square boundary; compare same-canvas images or use --native-size to mark
  the source Nyquist at r=0.5 for a 2x upscale).
- JPEG/DCT blockiness: mean |gradient| on the 8px grid boundaries vs block
  interiors (ratio >>1 = grid artefacts, not texture).
- Per-channel clipping with HARD verdicts (hi>limit or lo>limit = FAIL),
  not advisory warnings.

Run from repo root:
  python3 skills/photo-quality-python/scripts/freq_audit.py <img> [--compare <img2>] [--json out.json]
"""
import argparse, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from photo_report import load_rgb


def bands(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    F = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    H, W = g.shape
    fy = np.fft.fftshift(np.fft.fftfreq(H) * 2)[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(W) * 2)[None, :]
    r = np.maximum(np.abs(fx), np.abs(fy))
    tot = F.sum()
    out = {}
    for lo, hi in [(0, .25), (.25, .5), (.5, .75), (.75, 1.01)]:
        out[f"{lo}-{hi}"] = round(float(F[(r >= lo) & (r < hi)].sum() / tot * 100), 4)
    out["above_0.5_pct"] = round(out["0.5-0.75"] + out["0.75-1.01"], 4)
    return out


def blockiness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = np.abs(np.diff(g, axis=1)); gy = np.abs(np.diff(g, axis=0))
    def grid_ratio(d, axis_len):
        b = np.mean([d[:, k] for k in range(7, d.shape[1], 8)]) if d.shape[1] > 8 else 0
        interior = np.mean([d[:, k] for k in range(d.shape[1]) if k % 8 != 7])
        return round(float(b / interior), 3) if interior > 0 else 0.0
    rx = round(float(np.mean([gx[:, k] for k in range(7, gx.shape[1], 8)]) /
                     np.mean([gx[:, k] for k in range(gx.shape[1]) if k % 8 != 7])), 3)
    ry = round(float(np.mean([gy[k, :] for k in range(7, gy.shape[0], 8)]) /
                     np.mean([gy[k, :] for k in range(gy.shape[0]) if k % 8 != 7])), 3)
    return {"grid_x_ratio": rx, "grid_y_ratio": ry,
            "verdict": "BLOCKY (grid>{:.2f})".format(max(rx, ry)) if max(rx, ry) > 1.35 else "ok"}


def clip(img, hi_limit=1.0, lo_limit=10.0):
    out, fails = {}, []
    for i, nm in enumerate(("B", "G", "R")):
        ch = img[:, :, i]
        lo = float((ch <= 2).mean() * 100); hi = float((ch >= 253).mean() * 100)
        out[nm] = [round(lo, 2), round(hi, 2)]
        if hi > hi_limit: fails.append(f"{nm} hi {hi:.2f}%>{hi_limit}%")
        if lo > lo_limit: fails.append(f"{nm} lo {lo:.2f}%>{lo_limit}%")
    out["verdict"] = "FAIL " + ", ".join(fails) if fails else "ok"
    return out


def audit(path):
    img = load_rgb(path)
    return {"file": os.path.basename(path), "size": [int(img.shape[1]), int(img.shape[0])],
            "fft_bands_pct": bands(img), "blockiness": blockiness(img), "clip_B_G_R": clip(img)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rep = {"main": audit(a.image)}
    print(json.dumps(rep["main"], indent=1))
    if a.compare:
        rep["compare"] = audit(a.compare)
        print("COMPARE:", json.dumps(rep["compare"], indent=1))
        b1, b2 = rep["main"]["fft_bands_pct"], rep["compare"]["fft_bands_pct"]
        print("band deltas (compare-main) pp:", {k: round(b2[k] - b1[k], 4) for k in b1})
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
        print("saved", a.json)


if __name__ == "__main__":
    main()
