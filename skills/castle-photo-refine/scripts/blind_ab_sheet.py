"""Blind A/B sheet for a seat crop: LEFT/RIGHT order randomized (seeded),
labels are X/Y only; the mapping lives in a separate key JSON that must be
opened only AFTER the pick is recorded. Exists so visual revision cannot be
anchored by expected winner. Key/sheet go to faces_output/tests/ (gitignored)
unless --key/--out say otherwise.

Run from repo root:
  PYTHONPATH=. python3 skills/castle-photo-refine/scripts/blind_ab_sheet.py \
      --a faces_output/castle_table_complete_v39.jpg \
      --b faces_output/versions/castle_table_complete_v37.jpg \
      --seat 9 --out faces_output/tests/blind_s9.jpg --key faces_output/tests/blind_s9_key.json
"""
import argparse, hashlib, json, os, random, secrets, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import swap_faces as sf  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--seat", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: fresh random (sealed in key)"); ap.add_argument("--sz", type=int, default=480)
    a = ap.parse_args()
    if a.seed is None: a.seed = secrets.randbelow(2**31 - 1)
    cfg = json.load(open(os.path.join(HERE, "scripts/seats.json")))
    box = cfg["seats"][str(a.seat)]["box"]
    imgs = {}
    for tag, path in [("a", a.a), ("b", a.b)]:
        im = cv2.imread(path)
        refW, refH = cfg.get("reference_size") or cfg["image_size"]
        sx, sy = im.shape[1] / refW, im.shape[0] / refH
        x, y, w, h = [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]
        pad = int(max(w, h) * 0.45)
        c = im[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        imgs[tag] = cv2.resize(c, (a.sz, a.sz), interpolation=cv2.INTER_CUBIC)
    order = ["a", "b"]
    random.Random(a.seed).shuffle(order)
    labels = {"X": order[0], "Y": order[1]}
    cells = []
    for lab in ("X", "Y"):
        c = imgs[labels[lab]].copy()
        cv2.putText(c, lab, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
        cv2.putText(c, lab, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        cells.append(c)
    sheet = np.hstack(cells)
    strip = np.zeros((40, sheet.shape[1], 3), np.uint8)
    cv2.putText(strip, f"BLIND seat S{a.seat}  pick X or Y BEFORE opening key", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    sheet = np.vstack([sheet, strip])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    key = {"seat": a.seat, "seed": a.seed, "mapping_XY": labels,
           "files": {"a": {"path": a.a, "md5": md5(a.a)}, "b": {"path": a.b, "md5": md5(a.b)}},
           "instruction": "Record pick (X/Y) first, then reveal mapping here."}
    json.dump(key, open(a.key, "w"), indent=1)
    print(f"saved blind sheet {a.out} (mapping sealed in {a.key}; pick X/Y before opening it)")


if __name__ == "__main__":
    main()
