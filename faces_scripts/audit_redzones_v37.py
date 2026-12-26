"""Independent red-zone audit of castle v37 (no image changes).

Checks the zones flagged after the per-seat redo:
 1. S9/S10 overlap geometry across versions (region multi-face detection):
    iris midpoints, eyeDist, true dx/dy in reference px — v32 is the flawed
    reference (slot graft), v37 must match the v31/v33 true geometry.
 2. Graft-oval seam suspicion per seat: gradient energy sampled on the
    detected face-oval boundary ring (median / p90 / fraction of strong-edge
    pixels). A continuous high-energy ring would indicate a visible graft
    seam; natural hairline/side edges light up only locally. Advisory only.
 3. Inner-vs-outer ring median colour step at the oval (advisory; outer ring
    mixes hair/background so interpret with the sheets).
 4. Regression diff v37 vs v33: changed pixels >15 must stay inside the two
    S12 hand boxes (v37 = v33 + hand ticks only).
Sheets written to faces_output/tests/:
  audit37_oval_seams.jpg   12 seats, detected oval + strong boundary pixels
  audit37_pair_s9s10.jpg   orig18 | v32(flawed) | v37 with detected mids
  audit37_hairlines.jpg    crown strips of all seats
  audit37_center.jpg       table centre + S12 hands, v37 vs orig18
  audit37_diff_v37v33.jpg  full-frame diff >15 highlighted
Run from repo root:  PYTHONPATH=. python3 faces_scripts/audit_redzones_v37.py
"""
import json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills/castle-photo-refine/scripts"))
import swap_faces as sf            # noqa: E402
from assemble_v19 import region_faces  # noqa: E402

TESTS = os.path.join(ROOT, "faces_output/tests")
REF_W, REF_H = 1365, 768


def scaled_box(box, sx, sy):
    return [int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)]


def region_pair(img, sx, sy):
    """S9/S10 detections from region multi-face, ref coords."""
    faces = region_faces(img, sx, sy)
    s9 = [f for f in faces if 895 < f[0][0] < 962]
    s10 = [f for f in faces if 962 < f[0][0] < 1015]
    def fmt(t):
        return None if t is None else {"mid": [round(float(t[0][0]), 1), round(float(t[0][1]), 1)],
                                       "ed": round(float(t[1]), 1)}
    a = fmt(s9[0]) if s9 else None
    b = fmt(s10[0]) if s10 else None
    dx = round(b["mid"][0] - a["mid"][0], 1) if a and b else None
    dy = round(b["mid"][1] - a["mid"][1], 1) if a and b else None
    return a, b, dx, dy, faces


def draw_cross(im, pt, color=(0, 255, 0)):
    x, y = int(pt[0]), int(pt[1])
    cv2.drawMarker(im, (x, y), color, cv2.MARKER_CROSS, 18, 2)


def label(im, text, y=34, scale=1.0):
    cv2.putText(im, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(im, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), 2)


def main():
    cfg = json.load(open(os.path.join(ROOT, "skills/castle-photo-refine/scripts/seats.json")))
    cur = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v37.jpg"))
    H, W = cur.shape[:2]
    sx, sy = W / REF_W, H / REF_H
    orig_src = cv2.imread(os.path.join(ROOT, cfg["castle_original"]))
    orig = cv2.resize(orig_src, (W, H), interpolation=cv2.INTER_AREA)
    report = {}

    # ---- 1. S9/S10 geometry across versions -------------------------------
    print("== S9/S10 geometry (ref px): mid / eyeDist / dx,dy S10-S9 ==")
    geom = {}
    pair_pts_px = {}
    versions = {
        "orig18": (orig_src, 1.0, 1.0),
        "v31": ("faces_output/versions/castle_table_complete_v31.jpg", sx, sy),
        "v32_FLawed": ("faces_output/versions/castle_table_complete_v32.jpg", sx, sy),
        "v33": ("faces_output/versions/castle_table_complete_v33.jpg", sx, sy),
        "v37_current": ("faces_output/castle_table_complete_v37.jpg", sx, sy),
    }
    for name, (src, gx, gy) in versions.items():
        img = src if isinstance(src, np.ndarray) else cv2.imread(os.path.join(ROOT, src))
        if img is None:
            print(f"{name}: MISSING"); continue
        a, b, dx, dy, faces = region_pair(img, gx, gy)
        geom[name] = {"S9": a, "S10": b, "dx": dx, "dy": dy}
        print(f"{name:>12}: S9={a} S10={b} dx={dx} dy={dy}")
        if name in ("orig18", "v32_FLawed", "v37_current"):
            pair_pts_px[name] = (a, b)
    report["pair_geometry_refpx"] = geom

    # ---- detections on v37 for seams/sheets -------------------------------
    _, _, _, _, faces37 = region_pair(cur, sx, sy)
    s9f = [f for f in faces37 if 895 < f[0][0] < 962]
    s10f = [f for f in faces37 if 962 < f[0][0] < 1015]
    region_pts = {}
    if s9f:
        region_pts[9] = [(x * sx, y * sy) for x, y in s9f[0][2]]
    if s10f:
        region_pts[10] = [(x * sx, y * sy) for x, y in s10f[0][2]]

    gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    seats_report = {}
    seams_cells = []
    hair_cells = []
    for s in range(1, 13):
        info = cfg["seats"][str(s)]
        box = scaled_box(info["box"], sx, sy)
        pts = region_pts.get(s) or sf.landmarks(cur, box)
        bx, by, bw, bh = box
        if pts is None:
            print(f"S{s}: landmark FAIL")
            seats_report[str(s)] = {"detect": "FAIL"}
            continue
        ov = sf.oval_points(pts).reshape(-1, 2)
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [ov.reshape(-1, 1, 2).astype(np.int32)], 255)
        k3 = np.ones((3, 3), np.uint8)
        dil = cv2.dilate(mask, k3, iterations=2)
        ero = cv2.erode(mask, k3, iterations=2)
        ring = (dil > 0) & (ero == 0)
        gvals = grad[ring]
        inner = (mask > 0) & (ero == 0)
        outer = (dil > 0) & (mask == 0)
        def med(m):
            return np.median(cur[m].reshape(-1, 3), axis=0) if m.sum() else np.zeros(3)
        step = float(np.abs(med(inner) - med(outer)).mean())
        frac80 = float((gvals > 80).mean()) if gvals.size else 0.0
        seats_report[str(s)] = {
            "ring_grad_median": round(float(np.median(gvals)), 1),
            "ring_grad_p90": round(float(np.percentile(gvals, 90)), 1),
            "frac_gt80": round(frac80, 3),
            "ring_colour_step": round(step, 1),
        }
        print(f"S{s:>2}: ringGrad med={np.median(gvals):6.1f} p90={np.percentile(gvals, 90):6.1f} "
              f"frac>80={frac80:.2f} colourStep={step:.1f}")

        # seam cell: expanded crop, oval + strong boundary pixels
        cx, cy = bx + bw / 2, by + bh / 2
        half = int(max(bw, bh) * 0.95)
        x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
        x1, y1 = min(W, int(cx + half)), min(H, int(cy + half))
        crop = cur[y0:y1, x0:x1].copy()
        cell = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC)
        zx, zy = 300 / crop.shape[1], 300 / crop.shape[0]
        ov_c = ((ov - np.array([x0, y0])) * np.array([zx, zy])).reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(cell, [ov_c], True, (255, 255, 0), 1)
        ys, xs = np.nonzero(ring & (grad > 80))
        for yy, xx in zip(ys, xs):
            if x0 <= xx < x1 and y0 <= yy < y1:
                cv2.circle(cell, (int((xx - x0) * zx), int((yy - y0) * zy)), 1, (0, 0, 255), -1)
        label(cell, f"S{s} oval cyan, red=strong edge", 22, 0.55)
        seams_cells.append(cell)

        # hairline cell: crown strip
        hx0, hy0 = max(0, int(bx - 0.15 * bw)), max(0, int(by - 0.30 * bh))
        hx1, hy1 = min(W, int(bx + 1.15 * bw)), min(H, int(by + 0.65 * bh))
        hcrop = cur[hy0:hy1, hx0:hx1]
        hcell = cv2.resize(hcrop, (300, 170), interpolation=cv2.INTER_CUBIC)
        label(hcell, f"S{s} crown", 22, 0.55)
        hair_cells.append(hcell)
    report["seats"] = seats_report

    def grid(cells, cols, path):
        rows = int(np.ceil(len(cells) / cols))
        ch, cw = cells[0].shape[:2]
        canvas = np.zeros((rows * ch, cols * cw, 3), np.uint8)
        for i, c in enumerate(cells):
            r, cc = divmod(i, cols)
            canvas[r * ch:(r + 1) * ch, cc * cw:(cc + 1) * cw] = c
        cv2.imwrite(os.path.join(TESTS, path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", path)

    grid(seams_cells, 4, "audit37_oval_seams.jpg")
    grid(hair_cells, 4, "audit37_hairlines.jpg")

    # ---- 2. pair sheet -----------------------------------------------------
    px0, py0, px1, py1 = 895, 250, 1075, 445
    panels = []
    for name, img in [("orig18", orig),
                      ("v32 FLAWED slot", cv2.imread(os.path.join(ROOT, versions["v32_FLawed"][0]))),
                      ("v37 current", cur)]:
        c = cv2.resize(img[py0:py1, px0:px1], (540, 585), interpolation=cv2.INTER_CUBIC)
        zx, zy = 540 / (px1 - px0), 585 / (py1 - py0)
        key = {"orig18": "orig18", "v32 FLAWED slot": "v32_FLawed", "v37 current": "v37_current"}[name]
        a, b = pair_pts_px.get(key, (None, None))
        txt = name
        if a and b:
            for t in (a, b):
                mx = (t["mid"][0] * sx - px0) * zx
                my = (t["mid"][1] * sy - py0) * zy
                draw_cross(c, (mx, my))
            ax = (a["mid"][0] * sx - px0) * zx; ay = (a["mid"][1] * sy - py0) * zy
            bx_ = (b["mid"][0] * sx - px0) * zx; by_ = (b["mid"][1] * sy - py0) * zy
            cv2.line(c, (int(ax), int(ay)), (int(bx_), int(by_)), (255, 255, 0), 1)
            txt += f" dx={geom[key]['dx']} S9ed={a['ed']} S10ed={b['ed']}"
        label(c, txt, 30, 0.8)
        panels.append(c)
    sp = os.path.join(TESTS, "audit37_pair_s9s10.jpg")
    cv2.imwrite(sp, np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved audit37_pair_s9s10.jpg")

    # ---- 3. centre + hands sheet ------------------------------------------
    def panel(img, box, txt, wpx=640):
        x0, y0, x1, y1 = box
        c = cv2.resize(img[y0:y1, x0:x1], (wpx, int(wpx * (y1 - y0) / (x1 - x0))),
                       interpolation=cv2.INTER_CUBIC)
        label(c, txt, 30, 0.85)
        return c
    centre = (560, 480, 990, 720)
    hands = (1010, 480, 1180, 720)
    top = np.hstack([panel(cur, centre, "v37 centre table/hands"),
                     panel(orig, centre, "orig18 same")])
    bot = np.hstack([panel(cur, hands, "v37 S12 hands fg"),
                     panel(orig, hands, "orig18 S12 hands")])
    wmax = max(top.shape[1], bot.shape[1])
    canvas = np.zeros((top.shape[0] + bot.shape[0], wmax, 3), np.uint8)
    canvas[:top.shape[0], :top.shape[1]] = top
    canvas[top.shape[0]:, :bot.shape[1]] = bot
    cv2.imwrite(os.path.join(TESTS, "audit37_center.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved audit37_center.jpg")

    # ---- 4. regression diff v37 vs v33 ------------------------------------
    prev = cv2.imread(os.path.join(ROOT, "faces_output/versions/castle_table_complete_v33.jpg"))
    diff = np.abs(cur.astype(int) - prev.astype(int)).max(axis=2)
    handmask = np.zeros((H, W), np.uint8)
    for (x0, y0, x1, y1) in [(1092, 650, 1158, 700), (1055, 618, 1105, 660)]:
        cv2.rectangle(handmask, (x0, y0), (x1, y1), 255, -1)
    allowed = cv2.dilate(handmask, np.ones((15, 15), np.uint8)) > 0
    out_n = int(((diff > 15) & ~allowed).sum())
    in_n = int(((diff > 15) & allowed).sum())
    print(f"diff v37-vs-v33: px>15 inside hand zones={in_n}, outside={out_n}, "
          f"max outside={int(diff[~allowed].max())}")
    report["diff_v37_v33"] = {"inside_hands_px_gt15": in_n, "outside_px_gt15": out_n,
                              "max_outside": int(diff[~allowed].max())}
    dimg = (cur.astype(np.float32) * 0.35).astype(np.uint8)
    dimg[diff > 15] = (0, 0, 255)
    label(dimg, "v37 vs v33 diff>15 (hands only expected)", 40, 1.1)
    cv2.imwrite(os.path.join(TESTS, "audit37_diff_v37v33.jpg"), dimg, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved audit37_diff_v37v33.jpg")

    json.dump(report, open(os.path.join(TESTS, "audit37_redzones.json"), "w"), indent=1)
    print("saved audit37_redzones.json")


if __name__ == "__main__":
    main()
