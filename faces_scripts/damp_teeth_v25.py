"""Candidate C for S2 v25: local teeth damp on candidate B (skill v3 stage 4).
Ellipse over the visible teeth (landmarks 61/291 corners, 13/14 inner lips),
multiply x0.86, feather sigma2. Candidates A/B (fresh gentle regrafts) did not
beat v24 visually and A worsened EARR/gazeR; B reproduces v24 S2 pixels, so
damping B is the minimal teeth intervention. Promotion only if sheet wins.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/damp_teeth_v25.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import swap_faces as sf  # noqa: E402

SEAT = 2
FACTOR = 0.86


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    img = cv2.imread(os.path.join(ROOT, "faces_output/tests/cand_v25_s2b.jpg"))
    H, W = img.shape[:2]
    sx, sy = W / 1365, H / 768
    box = cfg["seats"][str(SEAT)]["box"]
    sb = [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]
    pts = sf.landmarks(img, sb)
    assert pts is not None, "S2 landmarks FAIL"
    c61 = np.array(pts[61], float); c291 = np.array(pts[291], float)
    p13 = np.array(pts[13], float); p14 = np.array(pts[14], float)
    cx = (c61[0] + c291[0]) / 2
    cy = p13[1] * 0.65 + p14[1] * 0.35
    rx = max(2, int(np.linalg.norm(c291 - c61) * 0.34))
    ry = max(2, int(np.linalg.norm(p14 - p13) * 0.85))
    ell = np.zeros((H, W), np.uint8)
    cv2.ellipse(ell, (int(cx), int(cy)), (rx, ry), 0, 0, 360, 255, -1)
    a = (cv2.GaussianBlur(ell, (0, 0), sigmaX=2).astype(np.float32) / 255.0)[..., None]
    out = np.clip(img.astype(np.float32) * (1 - a + a * FACTOR), 0, 255).astype(np.uint8)
    zone = cv2.dilate(ell, np.ones((9, 9), np.uint8)) > 0
    diff = np.abs(out.astype(int) - img.astype(int)).max(axis=2)
    print(f"teeth ellipse c=({int(cx)},{int(cy)}) r=({rx},{ry}) factor={FACTOR}: "
          f"outside zone max={int(diff[~zone].max())} changed px>15={int((diff > 15).sum())}")
    p = os.path.join(ROOT, "faces_output/tests/cand_v25_s2c.jpg")
    cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    main()
