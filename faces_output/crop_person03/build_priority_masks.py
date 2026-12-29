#!/usr/bin/env python3
"""Priority-package mask builder (user-supplied snippet, adapted).

Generates full-frame rectangle masks from normalized (x0,y0,x1,y1) boxes
for the masterpiece hall finals. Boxes (audit 1798488243957.png package):
  mask_slot04_color_seam     (0.305, 0.355, 0.445, 0.675)
  mask_cluster_08_09_10      (0.585, 0.405, 0.785, 0.765)
  mask_slot10_hand_seam      (0.665, 0.565, 0.760, 0.760)
  mask_slot05_06_07_dedup    (0.385, 0.355, 0.640, 0.585)

Usage (repo root):
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    faces_output/crop_person03/build_priority_masks.py \
    faces_output/masterpiece_hall_costumed.jpg masks_out
Also writes boxes.json (pixel boxes as (x,y,w,h)) into the output dir.
"""
import json
import os
import sys

from PIL import Image, ImageDraw

MASKS = {
    "mask_slot04_color_seam": (0.305, 0.355, 0.445, 0.675),
    "mask_cluster_08_09_10": (0.585, 0.405, 0.785, 0.765),
    "mask_slot10_hand_seam": (0.665, 0.565, 0.760, 0.760),
    "mask_slot05_06_07_dedup": (0.385, 0.355, 0.640, 0.585),
}


def build_masks(img_path: str, out_dir: str = "masks_out") -> dict[str, tuple[int, int, int, int]]:
    im = Image.open(img_path)
    W, H = im.size
    os.makedirs(out_dir, exist_ok=True)
    boxes = {}
    for name, (x0, y0, x1, y1) in MASKS.items():
        px0, py0 = int(round(x0 * W)), int(round(y0 * H))
        px1, py1 = int(round(x1 * W)), int(round(y1 * H))
        boxes[name] = (px0, py0, px1 - px0, py1 - py0)

        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).rectangle([px0, py0, px1, py1], fill=255)
        mask.save(f"{out_dir}/{name}.png")
    with open(os.path.join(out_dir, "boxes.json"), "w") as f:
        json.dump(boxes, f, indent=2)
    return boxes


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "faces_output/masterpiece_hall_costumed.jpg"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "masks_out"
    boxes = build_masks(img_path, out_dir)
    for name, b in boxes.items():
        print(name, b)
    print("saved ->", out_dir)
