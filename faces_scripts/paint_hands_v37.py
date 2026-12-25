"""Assemble castle v37 candidate: P1 foreground hands S12 (manual finger
creases painted on the LaMa-softened masses, guided by orig18 finger layout
at the same pixels; grid sheets tests/hands_grid_s12left.jpg,
hands_grid_s12right2.jpg). S11 hand is a tiny sliver — not paintable, skipped.
  A: crease shadows only (2px strokes, shadow colour sampled from the hand,
     layer blurred sigma0.8, masked feather sigma2, strength 0.92)
  B: A + knuckle highlight dashes
Stroke coordinates in current-image px (1344x756), read off the grid sheets:
S12 left hand fingers point left across the table edge; S12 right hand
fingers point down on the lap.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/paint_hands_v37.py
"""
import hashlib, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CREASES_LEFT = [[(1103, 667), (1116, 668), (1130, 669)],
                [(1102, 676), (1117, 677), (1132, 678)],
                [(1105, 685), (1119, 686), (1132, 687)],
                [(1109, 691), (1123, 694), (1138, 693)]]
CREASES_RIGHT = [[(1078, 638), (1076, 652)],
                 [(1088, 636), (1087, 653)],
                 [(1098, 638), (1099, 650)],
                 [(1068, 634), (1065, 649)]]
HIGHLIGHTS = [[(1122, 662), (1131, 663)], [(1123, 671), (1132, 672)],
              [(1124, 680), (1133, 681)], [(1071, 633), (1080, 632)],
              [(1081, 631), (1090, 630)]]
BOX_LEFT = (1092, 650, 1158, 700)    # x0,y0,x1,y1 current px
BOX_RIGHT = (1055, 618, 1105, 660)


def hand_colours(img, box):
    x0, y0, x1, y1 = box
    patch = img[y0:y1, x0:x1].astype(float)
    lum = patch.mean(axis=2)
    skin = np.median(patch.reshape(-1, 3), axis=0)
    shadow = np.clip(skin * 0.58, 0, 255)
    light = np.clip(skin * 1.13, 0, 255)
    return shadow, light


def paint(img, highlights=False):
    layer = img.copy()
    for box, creases in [(BOX_LEFT, CREASES_LEFT), (BOX_RIGHT, CREASES_RIGHT)]:
        shadow, light = hand_colours(img, box)
        for line in creases:
            cv2.polylines(layer, [np.array(line, np.int32)], False,
                          tuple(float(c) for c in shadow), 2, cv2.LINE_AA)
        if highlights:
            for line in HIGHLIGHTS:
                if (BOX_LEFT[0] <= line[0][0] <= BOX_LEFT[2]) == (box is BOX_LEFT):
                    cv2.polylines(layer, [np.array(line, np.int32)], False,
                                  tuple(float(c) for c in light), 2, cv2.LINE_AA)
    blurred = cv2.GaussianBlur(layer, (0, 0), sigmaX=0.8)
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for (x0, y0, x1, y1) in (BOX_LEFT, BOX_RIGHT):
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    a = (cv2.GaussianBlur(mask, (0, 0), sigmaX=2).astype(np.float32) / 255.0 * 0.92)[..., None]
    out = np.clip(blurred.astype(np.float32) * a + img.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
    allowed = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    return out, allowed


def main():
    img = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v33.jpg"))
    outs = {}
    for name, hl in [("a", False), ("b", True)]:
        out, allowed = paint(img, hl)
        diff = np.abs(out.astype(int) - img.astype(int)).max(axis=2)
        print(f"hands {name}: control vs v33 outside zones max={int(diff[~allowed].max())} "
              f"px>15 outside={int((diff[~allowed] > 15).sum())} changed px>15={int((diff > 15).sum())}")
        p = os.path.join(ROOT, f"faces_output/tests/cand_v37_hands{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")
        outs[name] = out

    def crop(im, box, zoom=6):
        x0, y0, x1, y1 = box
        return cv2.resize(im[y0:y1, x0:x1], ((x1 - x0) * zoom, (y1 - y0) * zoom),
                          interpolation=cv2.INTER_CUBIC)
    for tag, box in [("left", BOX_LEFT), ("right", BOX_RIGHT)]:
        cells = []
        for im, lab in [(img, "v33"), (outs["a"], "A creases"), (outs["b"], "B +knuckles")]:
            c = crop(im, box, 6 if tag == "left" else 8)
            cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cells.append(c)
        sp = os.path.join(ROOT, f"faces_output/tests/v37_hands_{tag}.jpg")
        cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", sp)


if __name__ == "__main__":
    main()
