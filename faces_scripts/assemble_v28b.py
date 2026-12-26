"""S5 fringe fix candidates C/D on v26 (skill v3 stage 4 manual strand work).
Diagnosis: source 06 has sparse strands with skin gaps; AREA+blur+soften melted
them into a solid band. Candidates A/A2/B (cubic warp) rejected: CUBIC ringing
dots, band unchanged. New candidates:
  C manual strands: heal the band in the forehead zone with the seat's own
     below-band forehead skin (per column), then draw 1px strand strokes whose
     columns/tip lengths come from the warped-AREA hair segmentation
     (data-driven strand pattern, not an ellipse/cut). Feather sigma1.5.
  D forehead-zone composite of warped-AREA source (gentle-lumed), same zone
     geometry as B but AREA instead of CUBIC (no ringing speckles).
Run from repo root:  PYTHONPATH=. python3 faces_scripts/assemble_v28b.py
"""
import hashlib, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills", "castle-photo-refine", "scripts"))
import swap_faces as sf          # noqa: E402
from assemble_v19 import pp_M    # noqa: E402

SEAT = 5
SRC_PATH = "faces_input/06_man_glasses_head.jpg"


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    orig = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    v26 = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v26.jpg"))
    H, W = v26.shape[:2]
    sx, sy = W / 1365, H / 768
    src = cv2.imread(os.path.join(ROOT, SRC_PATH))
    spts = sf.landmarks(src)
    box = cfg["seats"][str(SEAT)]["box"]
    tpts_o = sf.landmarks(orig, box)
    tpts_cur = [(x * sx, y * sy) for x, y in tpts_o]
    tgp = sf.oval_points(tpts_o).reshape(-1, 2) * np.array([sx, sy])
    M = pp_M(spts, tpts_cur)
    warped = cv2.warpAffine(src.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)

    ov = tgp.astype(float)
    top_y = int(ov[:, 1].min())
    brow_top = int(min(tpts_cur[i][1] for i in (70, 105, 300, 336))) - 3
    x0 = int(ov[:, 0].min() + np.ptp(ov[:, 0]) * 0.05)
    x1 = int(ov[:, 0].max() - np.ptp(ov[:, 0]) * 0.05)
    y0 = top_y - 4
    print(f"zone y[{y0}..{brow_top}] x[{x0}..{x1}]")

    zone_mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(zone_mask, (x0, y0), (x1, brow_top), 255, -1)
    zone_a = (cv2.GaussianBlur(zone_mask, (0, 0), sigmaX=2).astype(np.float32) / 255.0 * 0.9)[..., None]

    def save(out, name, ref_zone):
        diff = np.abs(out.astype(int) - v26.astype(int)).max(axis=2)
        print(f"{name}: control vs v26 outside max={int(diff[~ref_zone].max())} "
              f"px>15 outside={int((diff[~ref_zone] > 15).sum())} changed px>15={int((diff > 15).sum())}")
        p = os.path.join(ROOT, f"faces_output/tests/{name}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 96])
        print(f"saved {p} md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()}")
        return out

    # gentle factor for warped inside zone vs v26
    m = zone_mask > 128
    sl = warped.astype(float).mean(axis=2); bl = v26.astype(float).mean(axis=2)
    f = (bl[m].mean() / max(1e-6, sl[m].mean())) ** 0.3
    warped_g = np.clip(warped.astype(float) * f, 0, 255).astype(np.uint8)
    print(f"gentle f={f:.3f}")

    # ---- D: AREA forehead zone composite ----
    out_d = np.clip(warped_g.astype(np.float32) * zone_a + v26.astype(np.float32) * (1 - zone_a), 0, 255).astype(np.uint8)
    zone_d = cv2.dilate(zone_mask, np.ones((9, 9), np.uint8)) > 0
    save(out_d, "cand_v28_s5d", zone_d)

    # ---- C: heal band, then draw strands from warped-AREA segmentation ----
    lum_w = warped_g.astype(float).mean(axis=2)
    lum_v = v26.astype(float).mean(axis=2)
    skin_est_w = float(np.median(lum_w[brow_top - 1:brow_top + 1, x0:x1]))
    thr_w = skin_est_w * 0.72
    patch = v26.copy()
    # heal: per column replace dark band pixels by skin sampled below the band
    for x in range(x0, x1 + 1):
        skin_row = min(brow_top + 3, H - 1)
        skin_col = v26[skin_row, x].astype(float)
        for y in range(y0, brow_top + 1):
            if lum_v[y, x] < skin_est_w * 0.80:  # band hair pixel
                patch[y, x] = skin_col.astype(np.uint8)
    patch = cv2.GaussianBlur(patch, (0, 0), sigmaX=0.6)
    # strand columns & tips from warped segmentation (contiguous hair from top)
    tips = {}
    for x in range(x0, x1 + 1):
        tip = None
        gap = 0
        for y in range(y0, brow_top + 1):
            if lum_w[y, x] < thr_w:
                tip = y; gap = 0
            else:
                gap += 1
                if tip is not None and gap > 1:
                    break
        if tip is not None and tip > y0 + 1:
            tips[x] = tip
    # group contiguous columns; draw centre column of each group (width1) or two (width>=3)
    xs = sorted(tips)
    groups = []
    for x in xs:
        if groups and x - groups[-1][-1] <= 1:
            groups[-1].append(x)
        else:
            groups.append([x])
    strand_layer = patch.copy()
    for g in groups:
        cols = [g[len(g) // 2]] if len(g) < 3 else [g[0] + 1, g[-1] - 1] if len(g) > 3 else g[:2]
        for x in cols:
            tip = tips[x]
            col = warped_g[(y0 + tip) // 2, x].astype(float)
            for y in range(y0, tip + 1):
                strand_layer[y, x] = (patch[y, x].astype(float) * 0.15 + col * 0.85).astype(np.uint8)
    zone_a_c = (cv2.GaussianBlur(zone_mask, (0, 0), sigmaX=1.5).astype(np.float32) / 255.0 * 0.95)[..., None]
    out_c = np.clip(strand_layer.astype(np.float32) * zone_a_c + v26.astype(np.float32) * (1 - zone_a_c), 0, 255).astype(np.uint8)
    print(f"C strands: {len(groups)} groups, {sum(len(g) for g in groups)} hair cols of {x1-x0+1}")
    save(out_c, "cand_v28_s5c", zone_d)

    # zoom sheet v26 | C | D
    sb = [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]
    bx, by, bw, bh = sb
    def crop(im):
        pad = 8
        return cv2.resize(im[max(0, by - pad):by + bh + pad, max(0, bx - pad):bx + bw + pad],
                          (600, 600), interpolation=cv2.INTER_CUBIC)
    cells = []
    for im, lab in [(v26, "v26 S5"), (out_c, "C manual strands"), (out_d, "D AREA zone")]:
        c = crop(im)
        cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(c, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cells.append(c)
    sp = os.path.join(ROOT, "faces_output/tests/v28_s5_zoom2.jpg")
    cv2.imwrite(sp, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp)


if __name__ == "__main__":
    main()
