"""Assemble castle v15 from the new main source (19_castle_main_source.jpg,
1344x756) via skill v2: (1) masked_tone de-sharpen of all 12 faces to
lapVar target x1.15 of castle original (identity gate per seat), then
(2) locked LaMa inpaint of foreground hands S12/S11 (job foreground_hands_19).
Run from repo root:  python3 faces_scripts/assemble_v15.py
"""
import json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
from masked_tone import adjust_image            # noqa: E402
from lock_inpaint import load_session, inpaint_locked  # noqa: E402


def find_model():
    cands = [os.path.join(ROOT, "skills/castle-photo-refine/models/lama_wfp16_dyn.onnx"),
             os.environ.get("LAMA_MODEL", ""), "/tmp/lama_wfp16_dyn.onnx"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("lama_wfp16_dyn.onnx not found; see skills/castle-photo-refine/models/README.md")


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    base = cv2.imread(os.path.join(ROOT, "faces_input/19_castle_main_source.jpg"))
    patched, report, zone_tone = adjust_image(base, orig, cfg,
                                              [str(i) for i in range(1, 13)], target_ratio=1.15)
    for r in report:
        print(r)
    job = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/jobs/foreground_hands_19.json")))
    assert job.get("image_size") == [base.shape[1], base.shape[0]], "job/image size mismatch"
    session = load_session(find_model())
    patched, zone_hands, info = inpaint_locked(patched, [m["polygon"] for m in job["masks"]], session,
                                               feather=float(job.get("feather", 1.5)))
    print(f"hands inpaint: {info}")
    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v15.jpg")
    cv2.imwrite(out_path, patched, [cv2.IMWRITE_JPEG_QUALITY, 96])
    zone = zone_tone | zone_hands
    d = np.abs(patched.astype(int) - base.astype(int)).max(axis=2)
    print(f"v15 vs main19 outside fix zones: px>15={int((d[~zone] > 15).sum())} max={int(d[~zone].max())}")
    def reg(im, x, y, w, h, sz=380):
        return cv2.resize(im[y:y+h, x:x+w], (sz, sz), interpolation=cv2.INTER_CUBIC)
    sx, sy = base.shape[1] / 1365, base.shape[0] / 768
    def reg_ref(im, box):
        x, y, w, h = [int(v) for v in (box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy)]
        return cv2.resize(im[max(0,y-10):y+h+10, max(0,x-10):x+w+10], (380, 380), interpolation=cv2.INTER_CUBIC)
    sheet = np.vstack([
        np.hstack([reg_ref(base, [1163,355,94,94]), reg_ref(patched, [1163,355,94,94])]),
        np.hstack([reg(base, 920, 540, 424, 216, 760), reg(patched, 920, 540, 424, 216, 760)])])
    cv2.putText(sheet, "S12 face: main19 | v15    hands fg: main19 | v15", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(ROOT, "faces_output/tests/castle_v15_from19.jpg"),
                sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved v15 + sheet")


if __name__ == "__main__":
    main()
