"""Frequency / blockiness / clipping audit (diagnostics only).

Separates what lapVar conflates:
- FFT band energies with CORRECT elliptical max-norm (r=1 at canvas Nyquist
  square boundary; compare same-canvas images or use --native-size to mark
  the source Nyquist at r=0.5 for a 2x upscale).
- JPEG/DCT blockiness: mean |gradient| on the 8px grid boundaries vs block
  interiors (ratio >>1 = grid artefacts, not texture).
- Per-channel clipping, two verdicts kept separate:
  * scene budget (absolute): hi>1% or lo>10% = over budget for this scene;
  * DECISION gate (relative, needs --baseline <orig/input>): candidate clip
    worse than baseline by hi>0.10pp or lo>1.0pp = FAIL_DEGRADATION, else
    ok_vs_baseline. A dark scene over the absolute budget is NOT a fail by
    itself; only degradation vs the baseline decides. Without --baseline the
    decision is NO_BASELINE and nothing is passed/failed on clipping.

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


def clip(img, hi_limit=1.0, lo_limit=10.0, baseline=None, hi_delta=0.10, lo_delta=1.0):
    out, over = {}, []
    for i, nm in enumerate(("B", "G", "R")):
        ch = img[:, :, i]
        lo = float((ch <= 2).mean() * 100); hi = float((ch >= 253).mean() * 100)
        out[nm] = [round(lo, 2), round(hi, 2)]
        if hi > hi_limit: over.append(f"{nm} hi {hi:.2f}%>{hi_limit}%")
        if lo > lo_limit: over.append(f"{nm} lo {lo:.2f}%>{lo_limit}%")
    out["scene_verdict"] = ("OVER_SCENE_BUDGET " + ", ".join(over)) if over else "within scene budget"
    if baseline is None:
        out["decision_verdict"] = "NO_BASELINE (scene budget only; no pass/fail decision without --baseline)"
    else:
        out["baseline_deltas_pp_candidate_minus_base"] = {
            nm: [round(out[nm][0] - baseline[nm][0], 2), round(out[nm][1] - baseline[nm][1], 2)]
            for nm in ("B", "G", "R")}
        bad = []
        for nm in ("B", "G", "R"):
            dlo, dhi = out["baseline_deltas_pp_candidate_minus_base"][nm]
            if dhi > hi_delta: bad.append(f"{nm} hi +{dhi:.2f}pp>{hi_delta}pp")
            if dlo > lo_delta: bad.append(f"{nm} lo +{dlo:.2f}pp>{lo_delta}pp")
        out["decision_verdict"] = ("FAIL_DEGRADATION " + ", ".join(bad)) if bad else "ok_vs_baseline"
    return out


def audit(path, baseline_clip=None):
    img = load_rgb(path)
    return {"file": os.path.basename(path), "size": [int(img.shape[1]), int(img.shape[0])],
            "fft_bands_pct": bands(img), "blockiness": blockiness(img),
            "clip_B_G_R": clip(img, baseline=baseline_clip)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--baseline", default=None,
                    help="reference image (orig/input) for the relative clip DECISION gate")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    base_clip = clip(load_rgb(a.baseline)) if a.baseline else None
    rep = {"main": audit(a.image, baseline_clip=base_clip)}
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
