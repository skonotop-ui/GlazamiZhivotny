"""Assemble castle v23: per-seat selection after the v22 wholesale rebuild.
v22 (all 12 seats fresh-grafted with hair work) regressed S1 (gloomy
tangent-top shading), S3 (ghost band, again), S5 (top-cut blotch),
S8/S9 (historical hair masks: halo / straw texture), S10 (side-ext
edge), S12 (beard mask too white/wide). Kept from v22: S2, S4 (side
curls), S6, S7, S11 — transplanted into the v21 base through seat
ellipses. Everything else stays bit-exact v21.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v23.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import swap_faces as sf  # noqa: E402

KEEP_V22 = {2: (16, 20), 4: (26, 30), 6: (16, 20), 7: (16, 20), 11: (16, 20)}  # ellipse growth px (ref-ish, scaled below)
SRC = {2: "faces_input/03_woman_dark_skin_pattern.jpg", 4: "faces_input/05_blonde_curly_nike.jpg",
       6: "faces_input/12_man_bald_grey_hoodie.jpg", 7: "faces_input/15_man_black_sweater.jpg",
       11: "faces_input/09_man_grey_blue_adidas.jpg"}


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    v21 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v21.jpg"))
    v22 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v22.jpg"))
    H, W = v21.shape[:2]
    sx, sy = W / 1365, H / 768
    out = v21.copy()
    allowed = np.zeros((H, W), bool)

    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    for no, (gx, gy) in KEEP_V22.items():
        box = cfg["seats"][str(no)]["box"]
        bx, by, bw, bh = sbox(box)
        ell = np.zeros((H, W), np.uint8)
        cv2.ellipse(ell, (bx + bw // 2, by + bh // 2),
                    (bw // 2 + int(gx * sx), bh // 2 + int(gy * sy)), 0, 0, 360, 255, -1)
        a = (cv2.GaussianBlur(ell, (0, 0), sigmaX=5).astype(np.float32) / 255.0)[..., None]
        out = np.clip(v22.astype(np.float32) * a + out.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
        allowed |= cv2.dilate(ell, np.ones((15, 15), np.uint8)) > 0
        print(f"S{no}: transplanted v22 zone")

    diff = np.abs(out.astype(int) - v21.astype(int)).max(axis=2)
    print(f"control vs v21: outside zones max={int(diff[~allowed].max())} "
          f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")

    out_path = os.path.join(ROOT, "faces_output/castle_table_complete_v23.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print("saved", out_path, "md5", hashlib.md5(open(out_path, "rb").read()).hexdigest())

    def face_crop(img, pts, pad=0.18, sz=340):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
        x1 = min(img.shape[1], int(x1 + w * pad)); y1 = min(img.shape[0], int(y1 + h * pad))
        return cv2.resize(img[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)

    def seat_crop(img, box, sz=340):
        x, y, w, h = sbox(box)
        pad = int(max(w, h) * 0.45)
        c = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        return cv2.resize(c, (sz, sz), interpolation=cv2.INTER_CUBIC)

    rows = []
    for no in [2, 4, 6, 7, 11]:
        box = cfg["seats"][str(no)]["box"]
        src = cv2.imread(os.path.join(ROOT, SRC[no]))
        row = np.hstack([face_crop(src, sf.landmarks(src)), seat_crop(v21, box), seat_crop(out, box)])
        for i, l in enumerate([f"S{no} SOURCE", f"S{no} v21", f"S{no} v23"]):
            cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(row, l, (i * 340 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        rows.append(row)
    sp = os.path.join(ROOT, "faces_output/tests/v23_check.jpg")
    cv2.imwrite(sp, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", sp)


if __name__ == "__main__":
    main()
