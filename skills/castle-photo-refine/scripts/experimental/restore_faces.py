#!/usr/bin/env python3
"""EXPERIMENTAL (skill v2): GFPGAN face restoration — per-seat, test-first. Moved out of the main pipeline: weights were unavailable in-sandbox and identity-drift risk at 44-94px faces outweighs benefit until validated.

Aligns each seat's face by mediapipe iris centres + nose tip to the GFPGAN
512 template [[192,240],[319,240],[257,371]] (left eye, right eye, nose;
same template as the clibdev GFPGAN-onnxruntime demo), runs GFPGAN ONNX
(input RGB float normalized to [-1,1], output clipped to [-1,1]), inverse-
warps, and composites inside the face oval x1.06 with a feathered mask.
Pixels outside the oval feather are copied bit-exactly.

WARNING: GFPGAN can drift identity/expression and plasticize skin. This
stage is for soft faces only and every seat must be visually accepted
against its source portrait before assembly (see SKILL.md). Status
2026-12-25: implemented and unit-checked for alignment math, but NOT yet
validated end-to-end — the model weights are a GitHub release asset whose
CDN host was unreachable from the sandbox. Place the model (see
models/README.md) and validate on one seat before batch use.

CLI:
  PYTHONPATH=. python3 restore_faces.py --image in.jpg --seats 7,8 \
      --model models/gfpgan-v1.3.onnx --output out.jpg
"""
import argparse, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import swap_faces as sf  # noqa: E402

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")  # scripts/ dir (seats.json)
TEMPLATE = np.array([[192, 240], [319, 240], [257, 371]], np.float32)  # 512-space


def oval_mask(pts, shape, scale=1.06, feather=3):
    ov = sf.oval_points(pts).reshape(-1, 2)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [ov.reshape(-1, 1, 2).astype(np.int32)], 255)
    c = ov.mean(axis=0)
    m = cv2.warpAffine(m, cv2.getRotationMatrix2D((int(c[0]), int(c[1])), 0, scale), (shape[1], shape[0]))
    return cv2.GaussianBlur(m, (0, 0), sigmaX=feather, sigmaY=feather)


def restore_seat(img, box, session):
    """Restore one seat face in `img` (BGR). Returns (patched, ok, note)."""
    pts = sf.landmarks(img, box)
    if pts is None:
        return img, False, "landmarks FAIL"
    src = np.array([pts[468], pts[473], pts[1]], np.float32).reshape(-1, 1, 2)
    M, _ = cv2.estimateAffinePartial2D(src, TEMPLATE.reshape(-1, 1, 2))
    if M is None:
        return img, False, "affine FAIL"
    aligned = cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    inp = np.transpose(rgb, (2, 0, 1))[None]
    iname = session.get_inputs()[0].name
    out = session.run(None, {iname: inp})[0][0]
    out = np.clip(out, -1, 1)
    restored = cv2.cvtColor(((out.transpose(1, 2, 0) + 1) / 2 * 255).astype(np.uint8),
                            cv2.COLOR_RGB2BGR)
    Minv = cv2.invertAffineTransform(M)
    back = cv2.warpAffine(restored, Minv, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    alpha = (oval_mask(pts, img.shape[:2]).astype(np.float32) / 255.0)[..., None]
    patched = np.clip(back.astype(np.float32) * alpha +
                      img.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)
    return patched, True, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--seats", required=True, help="comma list, e.g. 7,8")
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if not os.path.exists(args.model):
        print(f"model not found: {args.model}\nSee models/README.md for download "
              f"instructions (gfpgan-v1.3.onnx).", file=sys.stderr)
        return 2
    import onnxruntime as ort
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    cfg = json.load(open(os.path.join(HERE, "seats.json")))
    img = cv2.imread(args.image)
    if img is None:
        print(f"cannot read {args.image}", file=sys.stderr); return 2
    for s in args.seats.split(","):
        s = s.strip()
        img, ok, note = restore_seat(img, cfg["seats"][s]["box"], session)
        print(f"S{s}: {note}")
        if not ok:
            return 2
    cv2.imwrite(args.output, img, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"wrote {args.output} (inspect per-seat vs source portraits before assembly!)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
