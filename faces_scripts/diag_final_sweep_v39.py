"""Final integrity sweep of v39 (diagnostics only, NO edits).

Per seat: ORIG18 seat | SOURCE donor face | V39 seat (scaled seats.json boxes,
340px cells), two sheets of 6 seats -> faces_output/final_sweep_v39_{a,b}.jpg.
Also prints: per-seat changed pixels >15 (orig18 resized -> v39), and the
v39-vs-v37 regression control outside the S9 sink zone (must be ~0).
Run: PYTHONPATH=. python3 faces_scripts/diag_final_sweep_v39.py
"""
import json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import swap_faces as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
REFW, REFH = CFG.get("reference_size") or CFG["image_size"]
SZ = 340


def sbox(box, im):
    sx, sy = im.shape[1] / REFW, im.shape[0] / REFH
    return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]


def seat_crop(im, box):
    x, y, w, h = sbox(box, im)
    pad = int(max(w, h) * 0.45)
    c = im[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    return cv2.resize(c, (SZ, SZ), interpolation=cv2.INTER_CUBIC)


def face_crop(im, pts, pad=0.18):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
    x1 = min(im.shape[1], int(x1 + w * pad)); y1 = min(im.shape[0], int(y1 + h * pad))
    return cv2.resize(im[y0:y1, x0:x1], (SZ, SZ), interpolation=cv2.INTER_CUBIC)


def label(cell, txt):
    cv2.putText(cell, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(cell, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return cell


def main():
    fin = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v39.jpg"))
    prev = cv2.imread(os.path.join(ROOT, "faces_output/versions/castle_table_complete_v37.jpg"))
    orig = cv2.imread(os.path.join(ROOT, "faces_input/18_castle_banquet.jpg"))
    orig_r = cv2.resize(orig, (fin.shape[1], fin.shape[0]), interpolation=cv2.INTER_AREA)
    diff_o = np.abs(fin.astype(int) - orig_r.astype(int)).max(axis=2)
    rows = {1: [], 2: []}
    print("seat | changed px>15 orig18->v39 in seat box (pad0.45)")
    for s in range(1, 13):
        info = CFG["seats"][str(s)]
        box = info["box"]
        x, y, w, h = sbox(box, fin)
        pad = int(max(w, h) * 0.45)
        zone = diff_o[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        print(f"S{s:>2} | {int((zone > 15).sum())}")
        src_rel = info.get("graft_source") or ("faces_input/" + info["source"])
        src = cv2.imread(os.path.join(ROOT, src_rel))
        spts = sf.landmarks(src) if src is not None else None
        cells = [seat_crop(orig, box), face_crop(src, spts) if spts else np.zeros((SZ, SZ, 3), np.uint8),
                 seat_crop(fin, box)]
        cells = [label(cells[0], f"S{s} ORIG18"), label(cells[1], f"S{s} SOURCE"), label(cells[2], f"S{s} V39")]
        rows[1 if s <= 6 else 2].append(np.hstack(cells))
    for half, part in [(1, "a"), (2, "b")]:
        sheet = np.vstack(rows[half])
        out = os.path.join(ROOT, f"faces_output/final_sweep_v39_{part}.jpg")
        cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", out, sheet.shape)
    # regression control: v39 vs v37 outside S9 sink zone (dilated)
    d = np.abs(fin.astype(int) - prev.astype(int)).max(axis=2)
    zmask = np.zeros(d.shape[:2], np.uint8)
    cv2.rectangle(zmask, (815, 240), (1075, 545), 255, -1)
    allowed = cv2.dilate(zmask, np.ones((21, 21), np.uint8)) > 0
    print(f"control v39-vs-v37 outside S9 zone: max={int(d[~allowed].max())} px>15={int((d[~allowed] > 15).sum())}; inside changed={int((d[allowed] > 15).sum())}")


if __name__ == "__main__":
    main()
