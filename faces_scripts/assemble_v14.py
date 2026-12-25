"""Assemble castle v14 from v13 via the castle-photo-refine skill:
pixel-locked LaMa inpainting of the centre-frame fused hands + twisted jug
handle (job: skills/castle-photo-refine/jobs/center_hands.json).
Pixels outside the feathered masks are bit-exact vs v13 (asserted in the
skill's inpaint_locked). Model: skills/castle-photo-refine/models/
lama_wfp16_dyn.onnx if present, else $LAMA_MODEL, else /tmp/lama_wfp16_dyn.onnx.
Run from repo root:  python3 faces_scripts/assemble_v14.py
"""
import json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
from lock_inpaint import load_session, inpaint_locked  # noqa: E402


def find_model():
    cands = [os.path.join(ROOT, "skills/castle-photo-refine/models/lama_wfp16_dyn.onnx"),
             os.environ.get("LAMA_MODEL", ""), "/tmp/lama_wfp16_dyn.onnx"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("lama_wfp16_dyn.onnx not found; see skills/castle-photo-refine/models/README.md")


def main():
    base = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v13.jpg"))
    job = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/jobs/center_hands.json")))
    session = load_session(find_model())
    patched, zone, info = inpaint_locked(
        base, [m["polygon"] for m in job["masks"]], session, feather=float(job.get("feather", 1.5)))
    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v14.jpg")
    cv2.imwrite(out_path, patched, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"inpaint: {info}")
    d = np.abs(patched.astype(int) - base.astype(int)).max(axis=2)
    print(f"v14 vs v13 outside zones: px>15={int((d[~zone] > 15).sum())} (pre-JPEG zone is exact)")
    # comparison sheet: centre strip
    def reg(im):
        return cv2.resize(im[315:460, 440:960], (1040, 290), interpolation=cv2.INTER_CUBIC)
    sheet = np.vstack([reg(base), reg(patched)])
    cv2.putText(sheet, "centre hands: v13(top) | v14 lama locked-inpaint(bottom)", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(ROOT, "faces_output/tests/castle_v13v14_center.jpg"),
                sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved v14 + sheet")


if __name__ == "__main__":
    main()
