#!/usr/bin/env python3
"""Prepare p09 (kruseler) + p03 (haube) inpaint packages for owner-side render.
Same protocol as p04 package: 2x tile (dims mult of 64) + hard mask
(outer+dome minus face opening, dilated 6px context, opening +4px margin,
oval lock zone force-zeroed asserted, morph-open cleanup) + preview +
ref crop + README_PARAMS. Zips gitignored. Owner renders all tiles in one
GPU session, returns PNGs; we composite with oval lock + gates here.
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
SCALE = 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def front_pts(cx, x0, x1, y_center, halfw, rise, scallop=2.0):
    pts = []
    for x in np.arange(x0, x1 + 1, 7):
        y = y_center + ((x - cx) / halfw) ** 2 * rise + np.sin((x - x0) / 7.0 * np.pi) * scallop
        pts.append((float(x), float(y)))
    return pts


CONFIGS = [
    dict(slot=9, name='p09', tile1x=(1082, 428, 1306, 716), centre=(1194, 582), fh=78, lock_y=562,
         front=front_pts(1194, 1138, 1250, 512, 56, 14, 2.0),
         outer_extra=[(1264, 556), (1260, 602), (1252, 644), (1228, 650), (1194, 654),
                      (1160, 650), (1136, 644), (1128, 602), (1126, 552)],
         dome_arc=[(1250, 528), (1246, 500), (1222, 482), (1194, 474), (1166, 482), (1142, 500),
                   (1130, 528)],
         opening=[(1146, 524), (1170, 518), (1194, 516), (1218, 518), (1242, 524),
                  (1240, 596), (1232, 648), (1194, 654), (1156, 648), (1148, 596)],
         pos_sdxl='white linen kruseler veil with scalloped lace edge draped over a red bob '
                  'haircut, soft cloth folds, slightly translucent linen, 15th century German '
                  'headdress, warm candlelight, stone castle wall, photorealistic fabric texture',
         pos_flux="A 15th century white linen kruseler veil with a scalloped edge draped over "
                  "a woman's red bob haircut, soft natural folds, translucent linen weave, "
                  "warm candlelight, photorealistic",
         neighbours=[(1307, 574, 94)],
         caveat='NOTE: a foreground blonde hair strand (neighbour slot) crosses the lower-right '
                'of the tile; the veil should pass BEHIND that strand. If your generator paints '
                'over it, tell us — we restore the strand from canon at composite.'),
    dict(slot=3, name='p03', tile1x=(357, 412, 613, 732), centre=(485, 574), fh=94, lock_y=550,
         front=front_pts(485, 430, 540, 500, 55, 16, 2.2),
         outer_extra=[(576, 548), (570, 605), (558, 650), (530, 662), (485, 668),
                      (440, 662), (412, 650), (400, 605), (394, 548)],
         dome_arc=[(540, 520), (548, 492), (528, 462), (500, 446), (470, 442), (442, 456),
                   (422, 480), (404, 512)],
         opening=[(436, 520), (464, 514), (485, 512), (506, 514), (534, 520),
                  (532, 596), (524, 662), (485, 668), (446, 662), (438, 596)],
         pos_sdxl='stiff white linen haube headdress, 15th century German burgher womans '
                  'structured headdress with wide side wings framing the face, wrapped cloth '
                  'folds, matte linen texture, warm candlelight, stone castle wall, photorealistic',
         pos_flux="A 15th century German woman wearing a stiff white linen haube headdress "
                  "with structured side wings framing her face, wrapped cloth folds, matte "
                  "linen texture, warm candlelight, photorealistic",
         neighbours=[(389, 562, 114), (598, 582, 78)],
         caveat='NOTE: neighbour face ovals (p02 left, p04 right) are carved out of the mask '
                'by occlusion — the haube wing passes BEHIND them; keep generation inside the '
                'mask, do not paint over adjacent faces.'),
]
NEG = ('face, eyes, skin, nose, mouth, helmet, metal, plastic, cartoon, illustration, '
       'text, watermark, deformed')


def poly_mask(shape, pts1x, ox, oy, val=255):
    m = np.zeros(shape, np.uint8)
    pts = np.array([[int((x - ox) * SCALE), int((y - oy) * SCALE)] for x, y in pts1x], np.int32)
    cv2.fillPoly(m, [pts], val)
    return m


def dilate(m, px1x):
    k = int(round(px1x * SCALE)) * 2 + 1
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def build(cfg, canon):
    name = cfg['name']
    pkg = os.path.join(HERE, f'inpaint_pkg_{name}')
    os.makedirs(pkg, exist_ok=True)
    ox, oy = cfg['tile1x'][0], cfg['tile1x'][1]
    x0, y0, x1, y1 = [int(v * SCALE) for v in cfg['tile1x']]
    tile = canon[y0:y1, x0:x1]
    assert tile.shape[1] % 64 == 0 and tile.shape[0] % 64 == 0, (name, tile.shape)
    shape = tile.shape[:2]
    outer = cfg['front'] + cfg['outer_extra']
    dome = cfg['front'] + cfg['dome_arc']
    sil = poly_mask(shape, outer, ox, oy) | poly_mask(shape, dome, ox, oy)
    opening = poly_mask(shape, cfg['opening'], ox, oy)
    sil[opening > 0] = 0
    mask = dilate(sil, 6)
    mask[dilate(opening, 4) > 0] = 0
    cx, cy = (cfg['centre'][0] - ox) * SCALE, (cfg['centre'][1] - oy) * SCALE
    fh = cfg['fh'] * SCALE
    oval = np.zeros(shape, np.uint8)
    cv2.ellipse(oval, (cx, cy), (int(fh * 0.52), int(fh * 0.66)), 0, 0, 360, 255, -1)
    lock = (oval > 0) & (np.arange(shape[0])[:, None] >= (cfg['lock_y'] - oy) * SCALE)
    assert int(((mask > 0) & lock).sum()) == 0, name
    mask[lock] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask[lock] = 0
    # neighbour occlusion: carve neighbour face ovals (+6px) out of the mask
    for (ncx, ncy, nfh) in cfg.get('neighbours', []):
        nov = np.zeros(shape, np.uint8)
        cv2.ellipse(nov, ((ncx - ox) * SCALE, (ncy - oy) * SCALE),
                    (int(nfh * SCALE * 0.52), int(nfh * SCALE * 0.66)), 0, 0, 360, 255, -1)
        mask[dilate(nov, 6) > 0] = 0
    cv2.imwrite(os.path.join(pkg, 'tile_2x.png'), tile)
    cv2.imwrite(os.path.join(pkg, 'mask.png'), mask)
    ov = tile.copy()
    ov[mask > 0] = (0.5 * ov[mask > 0] + np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(os.path.join(pkg, 'preview_overlay.png'), ov)
    ref = cv2.imread(os.path.join(HERE, f'p5_{name}_refcell.png'))
    cv2.imwrite(os.path.join(pkg, f'ref_{name}.png'), ref)
    readme = f"""{name.upper()} HEADWEAR INPAINT PACKAGE (canon v23, slot {name} centre {cfg['centre']} fh{cfg['fh']})
Files: tile_2x.png ({tile.shape[1]}x{tile.shape[0]}, 2x-native), mask.png (white=inpaint area,
hard mask, face opening excluded +4px margin, oval lock zone y<{cfg['lock_y']} protected),
preview_overlay.png (mask in red), ref_{name}.png (texture/structure reference).
Return: generated tile as PNG (lossless), same size preferred; x2 renders also fine (we downscale).
{cfg['caveat']}

PROMPTS
SDXL positive: {cfg['pos_sdxl']}
SDXL negative: {NEG}
FLUX Fill positive: {cfg['pos_flux']}

SETTINGS — SDXL inpaint: upscale tile+mask x2 (Lanczos) to {tile.shape[1]*2}x{tile.shape[0]*2}
in-graph or native; steps 28, CFG 6.5, DPM++ 2M Karras, denoise 0.75, seed 12345, mask blur 4px.
SETTINGS — FLUX.1-Fill-dev: native or x2; steps 24-30, guidance 3.5, strength 1.0 (mask Fill), seed 12345.
ComfyUI: LoadImage(tile)+LoadImage(mask) -> VAEEncodeForInpaint -> KSampler -> VAEDecode -> SaveImage PNG.
We composite with oval lock assert + escape checks + slot_audit/ArcFace gates on return.
"""
    with open(os.path.join(pkg, 'README_PARAMS.txt'), 'w') as f:
        f.write(readme)
    zpath = os.path.join(HERE, f'inpaint_pkg_{name}.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(pkg)):
            z.write(os.path.join(pkg, fn), f'inpaint_pkg_{name}/{fn}')
    print(f'[pkg-{name}] tile {tile.shape} mask_px={int((mask>0).sum())} zip sha256={sha256(zpath)}')
    return zpath


def main():
    assert sha256(CANON2) == CANON2_SHA, 'canon v23 2x sha mismatch'
    canon = cv2.imread(CANON2)
    for cfg in CONFIGS:
        build(cfg, canon)
    print('[pkg] p09+p03 DONE')


if __name__ == '__main__':
    main()
