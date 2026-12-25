#!/usr/bin/env python3
"""Pixel-locked masked inpainting (LaMa ONNX) for the castle photo skill.

Pixels outside the feathered mask are copied bit-exactly from the input
(verified: outside-mask maxdiff == 0 before JPEG re-encode). The LaMa ONNX
model requires H,W multiples of 32; crops are snapped automatically
(context margins are included so masked content is never near the crop edge).

Job JSON format:
  {"feather": 1.5,
   "masks": [{"name": "...", "polygon": [[x,y], ...]}, ...]}
Polygon coordinates are full-image pixels.

CLI:
  python3 lock_inpaint.py --input in.jpg --job job.json \
      --model lama_wfp16_dyn.onnx --output out.jpg
Importable: inpaint_locked(img_bgr, polygons, session, feather=...) ->
  (patched_bgr, zone_mask_bool, info_dict)
"""
import argparse, json, sys, time
import cv2, numpy as np


def load_session(model_path):
    import onnxruntime as ort
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def _snap32(lo, hi, limit):
    """Snap [lo,hi) to a multiple-of-32 range inside [0,limit].

    Edge case: near the bottom/right border the naive clamp breaks the
    multiple-of-32 size (e.g. height 244 on a 756px image) and the model
    crashes on a broadcast mismatch — in that case shift lo/hi inward
    instead of clamping the far edge."""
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


def inpaint_locked(img, polygons, session, feather=1.5, margin=(48, 40)):
    H, W = img.shape[:2]
    pts = np.concatenate([np.array(p, float) for p in polygons])
    x0, x1 = _snap32(int(pts[:, 0].min()) - margin[0], int(pts[:, 0].max()) + margin[0] + 1, W)
    y0, y1 = _snap32(int(pts[:, 1].min()) - margin[1], int(pts[:, 1].max()) + margin[1] + 1, H)
    crop = img[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape[:2], np.uint8)
    for p in polygons:
        cv2.fillPoly(mask, [(np.array(p) - [x0, y0]).astype(np.int32)], 255)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    inp = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32) / 255.0
    minp = (mask.astype(np.float32) / 255.0)[None, None]
    t = time.time()
    out = session.run(None, {"image": inp, "mask": minp})[0][0]  # float 0-255 RGB
    elapsed = time.time() - t
    res = cv2.cvtColor(np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8),
                       cv2.COLOR_RGB2BGR)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0),
                             sigmaX=feather, sigmaY=feather)
    patched = img.copy()
    roi = patched[y0:y1, x0:x1].astype(np.float32)
    comp = res.astype(np.float32) * alpha[..., None] + roi * (1 - alpha[..., None])
    patched[y0:y1, x0:x1] = np.clip(comp, 0, 255).astype(np.uint8)
    # verification: outside the feathered zone the result must be identical
    zone = np.zeros((H, W), bool)
    zone[y0:y1, x0:x1] = alpha > 0
    d = np.abs(patched.astype(int) - img.astype(int)).max(axis=2)
    outside_max = int(d[~zone].max()) if (~zone).any() else 0
    assert outside_max == 0, f"pixel-lock violated: outside maxdiff={outside_max}"
    info = {"crop": [x0, y0, x1, y1], "seconds": round(elapsed, 1),
            "outside_mask_maxdiff": outside_max,
            "inside_mask_mean_diff": round(float(d[y0:y1, x0:x1][mask > 0].mean()), 1) if (mask > 0).any() else 0.0}
    return patched, zone, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--scale-to-image", action="store_true",
                    help="scale job polygons from job image_size to the actual image size")
    args = ap.parse_args()
    img = cv2.imread(args.input)
    if img is None:
        print(f"cannot read {args.input}", file=sys.stderr); return 2
    job = json.load(open(args.job))
    polygons = [m["polygon"] for m in job["masks"]]
    job_size = job.get("image_size")
    img_size = [img.shape[1], img.shape[0]]
    if job_size and list(job_size) != img_size:
        if not args.scale_to_image:
            print(f"job image_size {job_size} != input size {img_size}; refusing to apply "
                  f"mismatched masks. Re-run with --scale-to-image to scale polygons.",
                  file=sys.stderr)
            return 2
        sx, sy = img_size[0] / job_size[0], img_size[1] / job_size[1]
        polygons = [[[int(round(x * sx)), int(round(y * sy))] for x, y in p] for p in polygons]
        print(f"scaled polygons by ({sx:.4f}, {sy:.4f})")
    names = [m.get("name", "?") for m in job["masks"]]
    session = load_session(args.model)
    patched, zone, info = inpaint_locked(img, polygons, session,
                                         feather=float(job.get("feather", 1.5)))
    cv2.imwrite(args.output, patched, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"masks: {names}")
    print(f"crop x0={info['crop'][0]} y0={info['crop'][1]} x1={info['crop'][2]} y1={info['crop'][3]} "
          f"inference {info['seconds']}s")
    print(f"outside-mask maxdiff: {info['outside_mask_maxdiff']} (pixel-lock OK)")
    print(f"inside-mask mean diff: {info['inside_mask_mean_diff']}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
