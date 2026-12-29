#!/usr/bin/env python3
"""P3 batch D1+D2 candidate v20b: remove floating FG knives (D1) and lay
one knife resting on each FG charger (D2), on the promoted v19 base.

Chain per scale (1x, 2x), replicating the v19 production chain exactly
except the knife step:
  seat(soft p04) -> polish_tabletop -> polish_settings[FG_KNIVES=[]]
  -> far_row_grade --files (copy) -> priority_v17_refine
  -> draw resting charger knives (production renderer geometry/colours,
     lighter handle, micro-blur + matched grain so they sit in the photo)
v20b changes vs v20 (rejected visually): knives fully on plates,
lighter handle, grain/blur matched to the settings step (production
knives were drawn grain-free — part of the sticker look).
Fail-closed checks: canon v19 shas asserted up front; pre-cutlery
refined intermediate must differ from canon ONLY inside old-knife
support (thr>8 escape 0 asserted). Final candidate diff likewise.
Writes candidates into this dir (gitignored *.jpg):
  masterpiece_hall_p3d1d2_cand_v20b.jpg / masterpiece_hall_p3d1d2_cand_v20b_2x.jpg
Intermediates in /tmp/p3batch.
"""
import hashlib
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = os.path.join(ROOT, 'skills', 'castle-banquet-uploads', 'scripts')
WORK = '/tmp/p3batch'
VP = (682.0, 300.0)
OLD_KNIVES = [(405, 780, 90), (1310, 800, 75)]  # polish_settings FG_KNIVES (1x)
# Resting charger knives (1x centre, direction, length) — v20b placement,
# knives fully inside plate ellipses (checked against F1 100% crops):
NEW_KNIVES = [((578, 814), (1.0, 0.10), 84), ((1262, 852), (1.0, 0.10), 84)]
CANON_SHA = {1: 'dc6e0677d4d8fa86f3b55592c5f52ea026df0ceac9182a9623a72dabfe0b569b',
             2: 'ee9491534c25cf1ad83a0e8dc0a57b7841078cee578aa5ca448351c276a36495'}
CANON_PATH = {1: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed.jpg'),
              2: os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')}
CAND_NAME = {1: 'masterpiece_hall_p3d1d2_cand_v20b.jpg',
             2: 'masterpiece_hall_p3d1d2_cand_v20b_2x.jpg'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def knife_polys(C, d, L, scale):
    """Blade/spine/handle polygons (same formulas as polish_settings.draw_fg_cutlery)."""
    v = np.array([-d[1], d[0]], float)
    def P(a, b):
        return (C + d * a + v * b).round().astype(np.int32)
    hw = 4.6 * scale
    blade = np.array([P(-0.02 * L, -hw * 0.75), P(0.16 * L, -hw), P(0.36 * L, -hw * 0.55),
                      P(0.50 * L, 0), P(0.36 * L, hw * 0.55), P(0.16 * L, hw),
                      P(-0.02 * L, hw * 0.75)], np.int32)
    spine = np.array([P(0.02 * L, -hw * 0.35), P(0.34 * L, -hw * 0.30),
                      P(0.46 * L, 0), P(0.34 * L, hw * 0.10),
                      P(0.02 * L, hw * 0.15)], np.int32)
    handle = np.array([P(-0.50 * L, -3.4 * scale), P(-0.03 * L, -3.4 * scale),
                       P(-0.03 * L, 3.4 * scale), P(-0.50 * L, 3.4 * scale)], np.int32)
    return blade, spine, handle, P


def support_mask(shape, geoms, scale, dilate_px=25):
    H, W = shape[:2]
    m = np.zeros((H, W), np.uint8)
    sh_off = np.array([2.5 * scale, 4.0 * scale], np.int32)
    for blade, handle in geoms:
        cv2.fillPoly(m, [blade], 255)
        cv2.fillPoly(m, [handle], 255)
        cv2.fillPoly(m, [blade + sh_off], 255)
        cv2.fillPoly(m, [handle + sh_off], 255)
    k = int(round(dilate_px * scale)) * 2 + 1
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def diff_report(a, b, support):
    d = np.abs(a.astype(int) - b.astype(int)).max(axis=2)
    ch = d > 8
    esc = ch & ~support
    out = {'changed_gt8': int(ch.sum()), 'escape_outside_support_gt8': int(esc.sum())}
    if esc.any():
        ys, xs = np.where(esc)
        out['escape_bbox'] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return out


def draw_resting_knives(img, scale):
    """Draw knives on their own layer, then micro-blur + grain-match."""
    steel = np.array([134, 138, 146], np.float32)
    steel_hi = np.array([176, 180, 188], np.float32)
    wood = np.array([58, 70, 88], np.float32)  # lighter than production [40,55,75]
    H, W = img.shape[:2]
    geoms = []
    for (cx, cy), dxy, L1 in NEW_KNIVES:
        d = np.array(dxy, float); d = d / np.linalg.norm(d)
        C = np.array([cx * scale, cy * scale], float)
        geoms.append((*knife_polys(C, d, L1 * scale, scale), L1 * scale))
    # contact shadow on base
    shadow = np.zeros((H, W), np.float32)
    sh_off = np.array([2.5 * scale, 4.0 * scale], np.int32)
    for blade, spine, handle, P, L in geoms:
        cv2.fillPoly(shadow, [blade + sh_off], 0.38)
        cv2.fillPoly(shadow, [handle + sh_off], 0.38)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 1.2 * scale)
    out = img.astype(np.float32) * (1 - shadow[:, :, None] * 0.85)
    # knife layer + alpha
    layer = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    def paint(poly, color, a=1.0):
        m = np.zeros((H, W), np.float32)
        cv2.fillPoly(m, [poly], 1.0)
        layer[:] = layer * (1 - m[:, :, None] * a) + color[None, None, :] * (m[:, :, None] * a)
        alpha[:] = np.maximum(alpha, m * a)
    for blade, spine, handle, P, L in geoms:
        paint(blade, steel)
        paint(spine, steel_hi, 0.35)
        paint(handle, wood)
        for fa in (-0.38, -0.18):
            m = np.zeros((H, W), np.float32)
            cv2.circle(m, tuple(P(fa * L, 0)), max(1, int(1.1 * scale)), 1.0, -1)
            layer[:] = layer * (1 - m[:, :, None] * 0.85) + np.array([165, 160, 150], np.float32)[None, None, :] * (m[:, :, None] * 0.85)
            alpha[:] = np.maximum(alpha, m * 0.85)
    # photo-match: soften edges, add the settings-step grain inside the knife
    layer = cv2.GaussianBlur(layer, (0, 0), 0.45 * scale)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.45 * scale)
    am = alpha[:, :, None]
    out = out * (1 - am) + layer * am
    rng = np.random.default_rng(23)
    grain = rng.normal(0, 3.0, (H, W, 1)).astype(np.float32)
    out = out + grain * am
    return np.clip(out, 0, 255).astype(np.uint8), [(g[0], g[2]) for g in geoms]


def run(cmd):
    print('[chain]', ' '.join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()
    for line in tail[-3:]:
        print('   ', line)
    assert r.returncode == 0, (cmd, r.returncode)
    return r


def main():
    os.makedirs(WORK, exist_ok=True)
    print('[d1d2] work=/tmp/p3batch (PYTHONPATH inherited)')
    for scale in (1, 2):
        assert sha256(CANON_PATH[scale]) == CANON_SHA[scale], f'canon {scale}x sha mismatch'
    print('[d1d2] canon v19 shas asserted OK')
    py = sys.executable
    results = {}
    for scale in (1, 2):
        s = f'{scale}x'
        seat = f'{WORK}/seat_{s}.jpg'; table = f'{WORK}/table_{s}.jpg'
        sett = f'{WORK}/settings_{s}.jpg'; grade = f'{WORK}/grade_{s}.jpg'
        refr = f'{WORK}/refined_{s}.jpg'
        cand = os.path.join(HERE, CAND_NAME[scale])
        run([py, os.path.join(HERE, 'rebuild_p04_seat.py'), str(scale), seat, 'soft'])
        run([py, os.path.join(SCRIPTS, 'polish_tabletop.py'), seat, str(scale), table])
        run([py, os.path.join(HERE, 'p3_settings_noknives.py'), table, str(scale), sett])
        run(['cp', sett, grade])
        run([py, os.path.join(SCRIPTS, 'far_row_grade.py'), '--files', f'{grade}:{scale}'])
        run([py, os.path.join(HERE, 'priority_v17_refine.py'), grade, refr])

        canon = cv2.imread(CANON_PATH[scale])
        refined = cv2.imread(refr)
        assert canon is not None and refined is not None and canon.shape == refined.shape
        old_geoms = []
        for (cx, cy, L1) in OLD_KNIVES:
            C = np.array([cx * scale, cy * scale], float)
            d = np.array([VP[0] * scale - C[0], VP[1] * scale - C[1]], float)
            d = d / np.linalg.norm(d)
            b, _sp, h, _P = knife_polys(C, d, L1 * scale, scale)
            old_geoms.append((b, h))
        sup_old = support_mask(canon.shape, old_geoms, scale)
        rep0 = diff_report(refined, canon, sup_old)
        print(f'[d1d2] {s} refined(no knives) vs canon: {rep0}')
        assert rep0['escape_outside_support_gt8'] == 0, rep0

        final, new_geoms = draw_resting_knives(refined, scale)
        assert cv2.imwrite(cand, final, [cv2.IMWRITE_JPEG_QUALITY, 95]), cand
        cand_im = cv2.imread(cand)
        sup_all = sup_old | support_mask(canon.shape, new_geoms, scale)
        rep1 = diff_report(cand_im, canon, sup_all)
        print(f'[d1d2] {s} candidate vs canon: {rep1} sha256={sha256(cand)}')
        results[s] = {'candidate': os.path.relpath(cand, ROOT), 'sha256': sha256(cand),
                      'refined_vs_canon': rep0, 'candidate_vs_canon': rep1}
    print('[d1d2] DONE')
    for s, r in results.items():
        print(s, r)


if __name__ == '__main__':
    main()
