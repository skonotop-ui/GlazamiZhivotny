#!/usr/bin/env python3
"""Standard per-seat check sheets for the castle photo (skill v3).

Generates the review sheets that empirical workflow proved mandatory
before accepting any seat edit — metrics alone let regressions through
(v19-v22). Modes:

  triplets (default when --prev given): rows SOURCE | PREV | NEW per seat,
      source crop from seats.json graft_source, seat crops from the scaled
      seat box with 0.45*max(w,h) context pad. This is the accept/reject
      sheet: NEW must beat PREV against SOURCE, seat by seat.
  src-new (--prev omitted): rows SOURCE | NEW.
  context: three large panels LEFT (seats 1-4) / CENTER (5-8) / RIGHT
      (9-12) of --new only, for seam/tone integration checks at full
      scene scale. Fixed reference boxes; --seats ignored.

All crops are resized to --sz px with INTER_CUBIC (zoom ~x3-4 of an
actual seat) and labelled. Write sheets to faces_output/tests/.

Run from repo root:
  PYTHONPATH=. python3 skills/castle-photo-refine/scripts/check_sheets.py \
      --new faces_output/castle_table_complete_v24.jpg \
      --prev faces_output/castle_table_complete_v23.jpg \
      --seats 2,4,6,7,11 --out faces_output/tests/v24_check.jpg
  PYTHONPATH=. python3 skills/castle-photo-refine/scripts/check_sheets.py \
      --new faces_output/castle_table_complete_v24.jpg --mode context \
      --out faces_output/tests/v24_context.jpg
"""
import argparse, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import swap_faces as sf  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root (scripts are two levels below skills/<name>/)
CONTEXT_BOXES = [("LEFT seats1-4", [80, 240, 360, 360]),
                 ("CENTER seats5-8", [500, 220, 360, 360]),
                 ("RIGHT seats9-12", [900, 240, 420, 420])]


def label(row, texts, cell):
    for i, l in enumerate(texts):
        cv2.putText(row, l, (i * cell + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(row, l, (i * cell + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", required=True)
    ap.add_argument("--prev", default=None)
    ap.add_argument("--seats", default=",".join(str(i) for i in range(1, 13)))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["seats", "context"], default="seats")
    ap.add_argument("--sz", type=int, default=340)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "scripts/seats.json")))
    refW, refH = cfg.get("reference_size") or cfg["image_size"]
    new = cv2.imread(args.new)
    prev = cv2.imread(args.prev) if args.prev else None
    if new is None or (args.prev and prev is None):
        print("cannot read input image(s)", file=sys.stderr); return 2
    sx, sy = new.shape[1] / refW, new.shape[0] / refH
    sz = args.sz

    def sbox(box):
        return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]

    def seat_crop(im, box):
        x, y, w, h = sbox(box)
        pad = int(max(w, h) * 0.45)
        c = im[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        return cv2.resize(c, (sz, sz), interpolation=cv2.INTER_CUBIC)

    def face_crop(im, pts, pad=0.18):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
        x1 = min(im.shape[1], int(x1 + w * pad)); y1 = min(im.shape[0], int(y1 + h * pad))
        return cv2.resize(im[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)

    if args.mode == "context":
        panels = []
        for name, box in CONTEXT_BOXES:
            x, y, w, h = sbox(box)
            panels.append(cv2.resize(new[y:y + h, x:x + w], (800, 800), interpolation=cv2.INTER_CUBIC))
        sheet = np.hstack(panels)
        label(sheet, [b[0] for b in CONTEXT_BOXES], 800)
    else:
        rows = []
        for s in [x.strip() for x in args.seats.split(",") if x.strip()]:
            info = cfg["seats"][s]
            src_rel = info.get("graft_source") or ("faces_input/" + info["source"])
            src = cv2.imread(os.path.join(ROOT, src_rel))
            if src is None:
                print(f"S{s} SOURCE MISSING {src_rel}"); continue
            spts = sf.landmarks(src)
            if spts is None:
                print(f"S{s} source landmarks FAIL"); continue
            cells = [face_crop(src, spts)]
            labels = [f"S{s} SOURCE"]
            if prev is not None:
                cells.append(seat_crop(prev, info["box"])); labels.append(f"S{s} PREV")
            cells.append(seat_crop(new, info["box"])); labels.append(f"S{s} NEW")
            row = np.hstack(cells)
            label(row, labels, sz)
            rows.append(row)
        if not rows:
            print("no sheets generated", file=sys.stderr); return 2
        sheet = np.vstack(rows)
    cv2.imwrite(args.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"saved {args.out} ({sheet.shape[1]}x{sheet.shape[0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
