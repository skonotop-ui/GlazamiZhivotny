#!/usr/bin/env python3
"""Prepare p04 kruseler inpaint package for OWNER-side diffusion run.

Tile (canon v23 2x-native, dims multiple of 64) + hard mask of the veil
silhouette (v24d geometry: outer+dome minus face opening, dilated 6px@1x
for generation context, face opening re-subtracted with 4px margin, oval
lock zone force-zeroed) + overlay preview + ref crop + params README.
Zip: inpaint_pkg_p04.zip (gitignored). Owner renders, returns PNG tile;
we composite with oval lock + gates here.
"""
import hashlib
import os
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CANON2_SHA = 'db210c21c40fc0a04dea3b6d0104d5481f438e0aff46f9c114f18cbc9b2e4b18'
CANON2 = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')
PKG = os.path.join(HERE, 'inpaint_pkg_p04')
TILE1X = (488, 428, 712, 716)          # -> 448x576 at 2x (multiples of 64)
SLOT4 = (598, 582, 78)
FRONT = [(float(x), float(537 + ((x - 598) / 66.0) ** 2 * 19 + np.sin((x - 532) / 7.0 * np.pi) * 2.2))
         for x in np.arange(532, 665, 7)]
OUTER = FRONT + [(670, 560), (664, 605), (656, 642), (632, 650), (598, 656), (560, 650),
                 (534, 652), (526, 600), (522, 560)]
DOME = FRONT + [(664, 556), (668, 528), (654, 506), (628, 492), (596, 486), (562, 494),
                (536, 508), (524, 532)]
OPENING = [(545, 550), (570, 543), (598, 541), (626, 543), (651, 550),
           (646, 600), (640, 646), (598, 652), (556, 646), (550, 600)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def poly_mask(shape, pts1x, scale, ox, oy, val=255):
    m = np.zeros(shape, np.uint8)
    pts = np.array([[int((x - ox) * scale), int((y - oy) * scale)] for x, y in pts1x], np.int32)
    cv2.fillPoly(m, [pts], val)
    return m


def dilate(m, px1x, scale):
    k = int(round(px1x * scale)) * 2 + 1
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def main():
    assert sha256(CANON2) == CANON2_SHA, 'canon v23 2x sha mismatch'
    os.makedirs(PKG, exist_ok=True)
    canon = cv2.imread(CANON2)
    scale = 2
    ox, oy = TILE1X[0], TILE1X[1]
    x0, y0, x1, y1 = [int(v * scale) for v in TILE1X]
    tile = canon[y0:y1, x0:x1]
    assert tile.shape[1] % 64 == 0 and tile.shape[0] % 64 == 0, tile.shape
    shape = tile.shape[:2]
    sil = poly_mask(shape, OUTER, scale, ox, oy) | poly_mask(shape, DOME, scale, ox, oy)
    opening = poly_mask(shape, OPENING, scale, ox, oy)
    sil[opening > 0] = 0
    mask = dilate(sil, 6, scale)
    mask[dilate(opening, 4, scale) > 0] = 0
    # hard oval lock zone: p04 oval at/below y>=568 (1x) force-zeroed in tile coords
    cx, cy, fh = (SLOT4[0] - ox) * scale, (SLOT4[1] - oy) * scale, SLOT4[2] * scale
    oval = np.zeros(shape, np.uint8)
    cv2.ellipse(oval, (cx, cy), (int(fh * 0.52), int(fh * 0.66)), 0, 0, 360, 255, -1)
    lock = (oval > 0) & (np.arange(shape[0])[:, None] >= (568 - oy) * scale)
    assert int(((mask > 0) & lock).sum()) == 0
    mask[lock] = 0
    # clean speckled fringe from dilation over thin strips (neighbour hair/fur)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask[lock] = 0
    cv2.imwrite(os.path.join(PKG, 'tile_2x.png'), tile)
    cv2.imwrite(os.path.join(PKG, 'mask.png'), mask)
    ov = tile.copy()
    ov[mask > 0] = (0.5 * ov[mask > 0] + np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(os.path.join(PKG, 'preview_overlay.png'), ov)
    ref = cv2.imread(os.path.join(HERE, 'p5_p04_refcell.png'))
    cv2.imwrite(os.path.join(PKG, 'ref_p04_kruseler.png'), ref)
    print(f'[pkg] tile {tile.shape} mask_px={int((mask>0).sum())} saved to {PKG}')
    readme = """P04 KRUSELER INPAINT PACKAGE (canon v23, slot p04 (598,582) fh78)
Files: tile_2x.png (448x576, 2x-native), mask.png (white=inpaint area,
hard mask, face opening excluded +4px margin, oval lock zone zeroed),
preview_overlay.png (mask in red), ref_p04_kruseler.png (texture ref).
Return: generated tile as PNG (lossless), same 448x576 size preferred;
if you generated at 2x (896x1152), return that — we downscale here.

PROMPTS
SDXL positive: white linen kruseler veil with scalloped lace edge draped
over blonde hair, soft cloth folds, slightly translucent linen, 15th
century German headdress, warm candlelight, stone castle wall, photorealistic
fabric texture, detailed weave
SDXL negative: face, eyes, skin, nose, mouth, helmet, metal, plastic,
cartoon, illustration, text, watermark, deformed, extra limbs
FLUX Fill positive: A 15th century white linen kruseler veil with a
scalloped edge draped over the woman's blonde hair, soft natural cloth
folds, translucent linen weave, warm candlelight in a castle hall,
photorealistic fabric texture

SETTINGS — SDXL inpaint (Tier A1/B):
  upscale tile+mask x2 (Lanczos) to 896x1152 in the graph, or run native
  448x576 (softer). steps 28, CFG 6.5, sampler DPM++ 2M Karras,
  denoise 0.75, seed 12345, mask blur 4px (UI-side), inpaint area: whole tile.
SETTINGS — FLUX.1-Fill-dev (Tier A2):
  native 448x576 (multiple of 16 ok) or x2 896x1152; steps 24-30,
  guidance 3.5, denoise/strength 1.0 (mask-conditioned Fill), seed 12345.
ComfyUI graph (either): LoadImage(tile) + LoadImage(mask) ->
VAEEncodeForInpaint(pixels=16 for FLUX / subtract_mask for SDXL) ->
KSampler -> VAEDecode -> SaveImage(png). Load the returned PNG back here;
we composite with oval lock assert + gates (slot_audit + ArcFace).
"""
    with open(os.path.join(PKG, 'README_PARAMS.txt'), 'w') as f:
        f.write(readme)
    zpath = os.path.join(HERE, 'inpaint_pkg_p04.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(PKG)):
            z.write(os.path.join(PKG, fn), f'inpaint_pkg_p04/{fn}')
    print(f'[pkg] zip: {zpath} sha256={sha256(zpath)}')


if __name__ == '__main__':
    main()
