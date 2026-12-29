#!/usr/bin/env python3
"""P3 read-only crop audit of promoted canon v19 (2x source).

Cuts native zones (1x coords, x2 from the 2x final) into labelled sheets
for visual defect freeze: FG chargers, far-center plate/banner zone,
p10 zone, window bands, far-row torsos/hands, and all 12 slot torsos
(also serves P5 costume-mapping gender/appearance sanity check).
Tiles are downscaled for viewing — this freezes defects at ZONE level;
fine defects need follow-up 100% crops at 2x (listed in the audit report).
Read-only on canon: asserts promoted v19 sha256, writes only sheets +
p3_crop_manifest.json into this directory (gitignored images).
Coordinates in manifest/labels are 1x (1792x1008) unless suffixed 2x.
"""
import hashlib
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'skills', 'castle-banquet-uploads', 'scripts'))
import seat_receding_hall as srh  # noqa: E402

assert len(srh.SLOTS) == 12, f'slot_count={len(srh.SLOTS)} != 12'

SRC2X = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')
EXPECT_SHA2X = 'ee9491534c25cf1ad83a0e8dc0a57b7841078cee578aa5ca448351c276a36495'
sha = hashlib.sha256(open(SRC2X, 'rb').read()).hexdigest()
assert sha == EXPECT_SHA2X, f'promoted canon 2x sha mismatch: {sha}'
img = cv2.imread(SRC2X)
assert img is not None and img.shape[1] == 3584 and img.shape[0] == 2016, None if img is None else img.shape
print(f'[p3-audit] source={SRC2X} sha256={sha} shape={img.shape}')

ZONES = {
    'FG_LEFT_CHARGER': (250, 660, 610, 1008),
    'FG_RIGHT_CHARGER': (1170, 660, 1550, 1008),
    'PLATE_CENTER_WALL': (640, 0, 1160, 430),
    'P10_ZONE': (1130, 390, 1480, 800),
    'WINDOWS_LEFT': (0, 0, 640, 380),
    'WINDOWS_CENTER': (640, 0, 1160, 380),
    'WINDOWS_RIGHT': (1160, 0, 1792, 380),
}


def slot_torso_box(s):
    n, cx, cy, fh = s[0], s[1], s[2], s[3]
    x0 = max(0, int(round(cx - 1.25 * fh))); x1 = min(1792, int(round(cx + 1.25 * fh)))
    y0 = max(0, int(round(cy - 1.05 * fh))); y1 = min(1008, int(round(cy + 2.7 * fh)))
    return (x0, y0, x1, y1)


def crop1x(box):
    x0, y0, x1, y1 = box
    return img[y0 * 2:y1 * 2, x0 * 2:x1 * 2].copy()


def tile(crop, title, width):
    h, w = crop.shape[:2]
    scale = width / w
    nh = max(1, int(round(h * scale)))
    r = cv2.resize(crop, (width, nh), interpolation=cv2.INTER_AREA)
    strip = np.full((36, width, 3), 30, np.uint8)
    cv2.putText(strip, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    return np.vstack([strip, r])


def grid2x2(tiles):
    w = tiles[0].shape[1]
    rows = []
    for r in (0, 1):
        a, b = tiles[2 * r], tiles[2 * r + 1]
        h = max(a.shape[0], b.shape[0])
        pa = np.vstack([a, np.zeros((h - a.shape[0], w, 3), np.uint8)])
        pb = np.vstack([b, np.zeros((h - b.shape[0], w, 3), np.uint8)])
        rows.append(np.hstack([pa, pb]))
    return np.vstack(rows)


def labeled(crop, title):
    x0, y0, x1, y1 = title[1]
    return tile(crop, f'{title[0]} 1x[{x0},{y0},{x1},{y1}]', 760)


sheets = {}
fg_tiles = [labeled(crop1x(ZONES[k]), (k, ZONES[k])) for k in
            ('FG_LEFT_CHARGER', 'FG_RIGHT_CHARGER', 'PLATE_CENTER_WALL', 'P10_ZONE')]
sheets['p3_sheet_fg_plate_p10.png'] = grid2x2(fg_tiles)

far_tiles = []
for s in srh.SLOTS:
    if s[0] in (5, 6, 7, 8):
        b = slot_torso_box(s)
        far_tiles.append(labeled(crop1x(b), (f'FAR_TORSO_p{s[0]:02d}_HANDS', b)))
sheets['p3_sheet_far_hands.png'] = grid2x2(far_tiles)

win_tiles = []
for k in ('WINDOWS_LEFT', 'WINDOWS_CENTER', 'WINDOWS_RIGHT'):
    b = ZONES[k]
    win_tiles.append(tile(crop1x(b), f'{k} 1x[{b[0]},{b[1]},{b[2]},{b[3]}]', 1100))
sheets['p3_sheet_windows.png'] = np.vstack(win_tiles)

# 12 slot torsos: 4 cols x 3 rows, letterboxed tiles 430x660
slot_tiles = []
for s in srh.SLOTS:
    b = slot_torso_box(s)
    c = crop1x(b)
    h, w = c.shape[:2]
    scale = min(422 / w, 612 / h)
    r = cv2.resize(c, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((660, 430, 3), np.uint8)
    canvas[0:36, :] = (30, 30, 30)
    cv2.putText(canvas, f'p{s[0]:02d} torso 1x[{b[0]},{b[1]},{b[2]},{b[3]}]', (6, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
    y = 40 + (612 - r.shape[0]) // 2
    canvas[y:y + r.shape[0], (430 - r.shape[1]) // 2:(430 - r.shape[1]) // 2 + r.shape[1]] = r
    slot_tiles.append(canvas)
rows = [np.hstack(slot_tiles[i:i + 4]) for i in (0, 4, 8)]
sheets['p3_sheet_slot_torsos.png'] = np.vstack(rows)

manifest = {
    'source_2x': os.path.relpath(SRC2X, ROOT),
    'source_sha256': sha,
    'slot_count': len(srh.SLOTS),
    'coords': '1x in 1792x1008; 2x = x2',
    'zones_1x': {k: list(v) for k, v in ZONES.items()},
    'slot_torso_boxes_1x': {f'p{s[0]:02d}': list(slot_torso_box(s)) for s in srh.SLOTS},
    'sheets': [],
    'note': 'viewing tiles downscaled from 2x native crops; zone-level freeze only, '
            'fine defects need 100% 2x follow-up crops',
}
for name, sheet in sheets.items():
    path = os.path.join(HERE, name)
    assert cv2.imwrite(path, sheet), path
    manifest['sheets'].append({'file': name, 'shape': list(sheet.shape)})
    print(f'[p3-audit] saved {name} shape={sheet.shape}')
with open(os.path.join(HERE, 'p3_crop_manifest.json'), 'w') as f:
    json.dump(manifest, f, indent=1)
print('[p3-audit] DONE manifest p3_crop_manifest.json')
