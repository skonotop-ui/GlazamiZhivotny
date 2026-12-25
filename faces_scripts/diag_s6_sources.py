"""S6 donor diagnostics (path 2, NO grafting): sources 12/14/16 (+23 ref).

External crops 3417.jpg / 3417_2.jpg are absent from the repo, so first
diagnose what exists: measure geometry (eyeDist, tilt, EAR, gaze, nose/
mouth/fw/fh via identity_metrics.props) and sharpness for each candidate
donor, compare against (a) the castle-original S6 seat landmarks (`18_`)
and (b) the current v39 final seat pixels. Sheet: face crops of every
donor + orig seat + v39 seat. Decision rule (pre-registered): a donor only
advances to graft candidates if visually the same person as the current
donor (crop 12, hoodie man — the orig castle seat figure is a different
individual, user correction 2026-12-25) AND tilt within ~5deg of target
(pose-geometry fit vs orig) AND EAR/gaze deltas within identity thresholds AND
sharpness at seat scale not worse than crop 12.
Run from repo root:  PYTHONPATH=. python3 faces_scripts/diag_s6_sources.py
"""
import json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "faces_scripts"))
sys.path.insert(0, os.path.join(ROOT, "skills/castle-photo-refine/scripts"))
import swap_faces as sf            # noqa: E402
import identity_metrics as im      # noqa: E402

TESTS = os.path.join(ROOT, "faces_output/tests")
SOURCES = {
    "12_current": "faces_input/12_man_bald_grey_hoodie.jpg",
    "14_hoodie_src": "faces_input/sources/14_bald_grey_hoodie_source.jpg",
    "16_rl_src": "faces_input/sources/16_bald_rl_source.jpg",
    "23_black_direct_REJECTED": "faces_input/sources/23_bald_man_black_direct.jpg",
}
BOX_REF = [602, 265, 45, 45]


def lap_face(img, pts, size=None):
    ov = sf.oval_points(pts)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [ov.reshape(-1, 1, 2).astype(np.int32)], 255)
    er = cv2.erode(m, np.ones((7, 7), np.uint8)) > 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if size:
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1, y0, y1 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
        gray = cv2.resize(gray[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(cv2.Laplacian(gray, cv2.CV_64F)[er].var()) if er.sum() > 50 else 0.0


def face_crop(img, pts, sz=300, pad=0.30):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    x0 = max(0, int(x0 - w * pad)); y0 = max(0, int(y0 - h * pad))
    x1 = min(img.shape[1], int(x1 + w * pad)); y1 = min(img.shape[0], int(y1 + h * pad))
    return cv2.resize(img[y0:y1, x0:x1], (sz, sz), interpolation=cv2.INTER_CUBIC)


def seat_crop(img, box, sz=300):
    x, y, w, h = box
    pad = int(max(w, h) * 0.55)
    c = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    return cv2.resize(c, (sz, sz), interpolation=cv2.INTER_CUBIC)


def sbox(sx, sy):
    return [int(BOX_REF[0] * sx), int(BOX_REF[1] * sy), int(BOX_REF[2] * sx), int(BOX_REF[3] * sy)]


def main():
    orig = cv2.imread(os.path.join(ROOT, "faces_input/18_castle_banquet.jpg"))
    fin = cv2.imread(os.path.join(ROOT, "faces_output/castle_table_complete_v39.jpg"))
    osx, osy = orig.shape[1] / 1365, orig.shape[0] / 768
    fsx, fsy = fin.shape[1] / 1365, fin.shape[0] / 768
    pts_o = sf.landmarks(orig, BOX_REF)
    pts_f_raw = sf.landmarks(fin, sbox(fsx, fsy))
    pts_f = [(p[0] / fsx, p[1] / fsy) for p in pts_f_raw] if pts_f_raw else None
    po, pf = im.props(pts_o), im.props(pts_f)
    ed_o = float(np.linalg.norm(np.array(pts_o[473]) - np.array(pts_o[468])))
    print(f"TARGET orig18 S6: ed={ed_o:.1f} refpx tilt={po['tilt']:+.1f} EAR={po['earL']:.2f}/{po['earR']:.2f} "
          f"gaze={po['gazeL']:.2f}/{po['gazeR']:.2f}")
    print(f"CURRENT v39 S6:   tilt={pf['tilt']:+.1f} EAR={pf['earL']:.2f}/{pf['earR']:.2f} "
          f"gaze={pf['gazeL']:.2f}/{pf['gazeR']:.2f}")
    print(f"{'donor':>24} {'edPx':>7} {'tilt':>6} {'EAR':>11} {'gaze':>11} {'lapNat':>8} {'lap128':>8} | flags vs orig target")
    report = {"orig_target": po, "orig_ed_refpx": ed_o, "v39_current": pf, "donors": {}}
    cells = []
    for name, rel in SOURCES.items():
        img = cv2.imread(os.path.join(ROOT, rel))
        pts = sf.landmarks(img)
        p = im.props(pts)
        ed = float(np.linalg.norm(np.array(pts[473]) - np.array(pts[468])))
        d = im.deltas(p, po)
        fl = im.flags_of(d)
        ln, l128 = lap_face(img, pts), lap_face(img, pts, size=128)
        print(f"{name:>24} {ed:7.1f} {p['tilt']:+6.1f} {p['earL']:.2f}/{p['earR']:.2f}   "
              f"{p['gazeL']:.2f}/{p['gazeR']:.2f}   {ln:8.0f} {l128:8.1f} | {', '.join(fl) if fl else '-'}")
        report["donors"][name] = {"file": rel, "ed_px": ed, "props": p,
                                  "delta_vs_orig": d, "flags_vs_orig": fl,
                                  "lap_native": ln, "lap_128": l128}
        c = face_crop(img, pts)
        cv2.putText(c, f"{name} ed{ed:.0f} t{p['tilt']:+.0f}", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
        cv2.putText(c, f"{name} ed{ed:.0f} t{p['tilt']:+.0f}", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
        cells.append(c)
    for im_, lab in [(orig, "orig18 S6 seat"), (fin, "v39 S6 seat (PREV)")]:
        box = BOX_REF if im_ is orig else sbox(fsx, fsy)
        c = seat_crop(im_, box)
        cv2.putText(c, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
        cv2.putText(c, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
        cells.append(c)
    sheet = np.hstack(cells)
    sp = os.path.join(TESTS, "s6_sources_diag.jpg")
    cv2.imwrite(sp, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", sp)
    json.dump(report, open(os.path.join(TESTS, "s6_diag_metrics.json"), "w"), indent=1, default=float)
    print("saved tests/s6_diag_metrics.json")


if __name__ == "__main__":
    main()
