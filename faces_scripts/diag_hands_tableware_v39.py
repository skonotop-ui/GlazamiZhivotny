"""Spot-check (diagnostics only, NO edits) of hands + tableware on v39.

Zones in current px (1344x756), located on tests/bottom_band_v39.jpg:
  S1 hands clasped, S2 hands/cuffs, S11 hand + S12 right hand,
  S12 both hands, centre-table hands, foreground tableware, mid tableware.
Each zone: v39 | orig18 (resized) side by side; per-zone Laplacian
variance and Canny edge density for v39 vs orig18. Also regression control:
v39 vs v37 (archived) changed pixels >15 outside the S9 sink zone must be 0
in hands/tableware zones (v39 = v37 + S9 shift only).
Outputs: tests/hands_diag_sheet.jpg, tests/table_diag_sheet.jpg (+metrics print).
Run from repo root:  PYTHONPATH=. python3 faces_scripts/diag_hands_tableware_v39.py
"""
import os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "faces_output/tests")

ZONES = {
    "HAND_S1": (185, 610, 300, 710),
    "HAND_S2": (225, 520, 330, 610),
    "HAND_S11_S12R": (985, 530, 1095, 650),
    "HAND_S12": (1040, 600, 1185, 720),
    "CENTER_HANDS": (560, 500, 900, 660),
    "TABLE_FRONT": (300, 600, 960, 756),
    "TABLE_MID": (420, 430, 860, 620),
}
S9_ZONE = (815, 240, 1075, 545)  # v38/v39 sink area, dilated in control


def metrics(img, box):
    x0, y0, x1, y1 = box
    c = img[y0:y1, x0:x1]
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    can = cv2.Canny(g, 50, 150)
    edge = float((can > 0).mean())
    return lap, edge


def cell(img, box, label, W=520):
    x0, y0, x1, y1 = box
    c = img[y0:y1, x0:x1]
    h = max(60, int(c.shape[0] * W / c.shape[1]))
    c = cv2.resize(c, (W, h), interpolation=cv2.INTER_CUBIC)
    cv2.putText(c, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
    cv2.putText(c, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
    return c


def sheet(rows, path):
    out_rows = []
    for cells in rows:
        h = max(c.shape[0] for c in cells)
        row = np.zeros((h, sum(c.shape[1] for c in cells), 3), np.uint8)
        x = 0
        for c in cells:
            row[:c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1]
        out_rows.append(row)
    W = max(r.shape[1] for r in out_rows)
    canvas = np.zeros((sum(r.shape[0] for r in out_rows), W, 3), np.uint8)
    y = 0
    for r in out_rows:
        canvas[y:y + r.shape[0], :r.shape[1]] = r
        y += r.shape[0]
    cv2.imwrite(path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", path, canvas.shape)


def main():
    fin = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v39.jpg"))
    prev = cv2.imread(os.path.join(ROOT, "faces_output/versions/castle_table_complete_v37.jpg"))
    orig = cv2.resize(cv2.imread(os.path.join(ROOT, "faces_input/18_castle_banquet.jpg")),
                      (fin.shape[1], fin.shape[0]), interpolation=cv2.INTER_AREA)
    print(f"{'zone':>16} {'lap v39':>9} {'lap orig':>9} {'ratio':>6} | {'canny v39':>9} {'canny orig':>10} | diff>15 in zone")
    hand_rows, table_rows = [], []
    diff = np.abs(fin.astype(int) - prev.astype(int)).max(axis=2)
    for name, box in ZONES.items():
        lv, ev = metrics(fin, box)
        lo, eo = metrics(orig, box)
        x0, y0, x1, y1 = box
        dz = int((diff[y0:y1, x0:x1] > 15).sum())
        print(f"{name:>16} {lv:9.0f} {lo:9.0f} {lv/lo if lo else 0:6.2f} | {ev:9.4f} {eo:10.4f} | {dz}")
        row = [cell(fin, box, f"{name} v39"), cell(orig, box, f"{name} orig18")]
        (table_rows if name.startswith("TABLE") else hand_rows).append(row)
    sheet(hand_rows, os.path.join(TESTS, "hands_diag_sheet.jpg"))
    sheet(table_rows, os.path.join(TESTS, "table_diag_sheet.jpg"))
    # control: outside S9 sink zone (dilated), v39 vs v37 must be ~unchanged
    H, W = diff.shape[:2]
    zmask = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = S9_ZONE
    cv2.rectangle(zmask, (x0, y0), (x1, y1), 255, -1)
    allowed = cv2.dilate(zmask, np.ones((21, 21), np.uint8)) > 0
    print(f"control v39-vs-v37 outside S9 zone: max={int(diff[~allowed].max())} "
          f"px>15={int((diff[~allowed] > 15).sum())} (JPEG noise expected small)")


if __name__ == "__main__":
    main()
