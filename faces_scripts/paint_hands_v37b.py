"""S12 hands candidate C: subtle short crease ticks only (A/B rejected —
full-width dark bars read as stripes). Stroke-alpha method: 1px strokes,
shadow colour skin x0.75 sampled per hand, alpha 0.6, short notches at the
fingertips following orig18 separations. No background blur (stroke mask only).
Left hand: 3 short horizontal ticks at finger tips (left edge).
Right hand: 3 short vertical ticks at fingertips (bottom edge).
Run from repo root:  PYTHONPATH=. python3 faces_scripts/paint_hands_v37b.py
"""
import hashlib, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TICKS_LEFT = [[(1104, 667), (1114, 668)],
              [(1103, 676), (1113, 677)],
              [(1106, 685), (1116, 686)]]
TICKS_RIGHT = [[(1079, 644), (1078, 653)],
               [(1089, 643), (1088, 652)],
               [(1098, 644), (1099, 651)]]
BOX_LEFT = (1092, 650, 1158, 700)
BOX_RIGHT = (1055, 618, 1105, 660)


def main():
    img = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v33.jpg"))
    H, W = img.shape[:2]
    out = img.copy()
    allowed = np.zeros((H, W), bool)
    for box, ticks in [(BOX_LEFT, TICKS_LEFT), (BOX_RIGHT, TICKS_RIGHT)]:
        x0, y0, x1, y1 = box
        patch = img[y0:y1, x0:x1].astype(float)
        skin = np.median(patch.reshape(-1, 3), axis=0)
        shadow = tuple(float(c) for c in np.clip(skin * 0.75, 0, 255))
        smask = np.zeros((H, W), np.uint8)
        for line in ticks:
            cv2.polylines(smask, [np.array(line, np.int32)], False, 255, 1, cv2.LINE_AA)
        a = (cv2.GaussianBlur(smask, (0, 0), sigmaX=0.6).astype(np.float32) / 255.0 * 0.6)[..., None]
        col = np.array(shadow, np.float32)
        out = np.clip(out.astype(np.float32) * (1 - a) + col * a, 0, 255).astype(np.uint8)
        allowed |= cv2.dilate(smask, np.ones((7, 7), np.uint8)) > 0
    diff = np.abs(out.astype(int) - img.astype(int)).max(axis=2)
    print(f"hands C: control vs v33 outside zones max={int(diff[~allowed].max())} "
          f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")
    p = os.path.join(ROOT, "faces_output/tests/cand_v37_handsC.jpg")
    cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")

    def crop(im, box, zoom):
        x0, y0, x1, y1 = box
        return cv2.resize(im[y0:y1, x0:x1], ((x1 - x0) * zoom, (y1 - y0) * zoom),
                          interpolation=cv2.INTER_CUBIC)
    for tag, box, zm in [("left", BOX_LEFT, 6), ("right", BOX_RIGHT, 8)]:
        cells = []
        for im, lab in [(img, "v33"), (out, "C subtle ticks")]:
            c = crop(im, box, zm)
            cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cells.append(c)
        sp = os.path.join(ROOT, f"faces_output/tests/v37_handsC_{tag}.jpg")
        cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", sp)


if __name__ == "__main__":
    main()
