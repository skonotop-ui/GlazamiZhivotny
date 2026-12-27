#!/usr/bin/env python3
"""One-factor A/B preview: far-row (p05-p08) skin-exposure normalization.

MEASURED defect (2026-12-26): eroded face-oval median luminance in the
current 2x final: p05=147, p06=96, p07=100, p08=87 (peer spread 1.69x).
The seater's per-figure grade uses whole-figure luminance (dark
costumes bias it), so p05's pale face stays studio-bright vs peers.
Fireplace-hood ratios are NOT used: hood medians are 10..46 (dark
carving), making skin/hood ratios unstable (2.1..9.3).

Test (single factor, preview only — canon untouched):
  per-figure exposure factor f_n = clip(peer_median/oval_n, 0.68, 1.0)
  applied ONLY inside a feathered head ellipse of each far figure
  (RGB scaled by f_n; no warmth shift, no face regeneration, no
  global grade, torso and background untouched).

Pre-registered acceptance:
  PRIMARY (skin overexposure): post oval-median spread max/min <= 1.20
  GUARDRAIL fireplace: hood-rect contrast (p90-p10) change <= 5%
  GUARDRAIL identity: identity_embeddings --final-path on the candidate
    must not drop p05-p08 final_emb by more than 0.005 vs current final.

Run from repo root:
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \\
    skills/castle-banquet-uploads/scripts/fargrade_ab.py
Writes /tmp/fargrade_candidate_2x.jpg and
faces_output/preview_fargrade_AB.jpg (side-by-side far-row band).
"""
import cv2, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import face_tools as ft
import seat_receding_hall as srh

ROOT = srh.ROOT
FINAL = os.path.join(ROOT, 'faces_output', 'masterpiece_hall_costumed_2x.jpg')
CAND = '/tmp/fargrade_candidate_2x.jpg'
AB = os.path.join(ROOT, 'faces_output', 'preview_fargrade_AB.jpg')
S = 2.0
FAR = [s for s in srh.SLOTS if s[0] in (5, 6, 7, 8)]


def oval_median(img, cx, cy, F):
    r = int(1.35 * F)
    crop = img[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]
    big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    pts = ft.source_landmarks(big)
    if pts is None:
        return None
    ov = np.array([pts[i] for i in ft.FACE_OVAL], float)
    mask = np.zeros(big.shape[:2], np.uint8)
    cv2.fillPoly(mask, [ov.astype(np.int32)], 1)
    k = max(3, int(0.10 * F * 3)) | 1
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.median(gray[mask > 0]))


def hood_contrast(gray, cx, cy, F):
    surr = gray[int(cy - 1.15 * F):int(cy - 0.62 * F),
                int(cx - 0.85 * F):int(cx + 0.85 * F)]
    return float(np.percentile(surr, 90) - np.percentile(surr, 10))


def main():
    img = cv2.imread(FINAL)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    med = {}
    for (n, cx0, cy0, fh0, _e, _d) in FAR:
        med[n] = oval_median(img, cx0 * S, cy0 * S, fh0 * S)
    target = float(np.median(list(med.values())))
    factors = {n: float(np.clip(target / med[n], 0.68, 1.0)) for n in med}
    print('[fargrade] oval medians:', {n: round(v, 1) for n, v in med.items()})
    print(f'[fargrade] peer target={target:.1f} factors=',
          {n: round(f, 3) for n, f in factors.items()})

    cand = img.astype(np.float32).copy()
    for (n, cx0, cy0, fh0, _e, _d) in FAR:
        cx, cy, F = cx0 * S, cy0 * S, fh0 * S
        f = factors[n]
        if f >= 0.999:
            continue
        m = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (int(0.72 * F), int(0.62 * F)),
                    0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 14)
        cand = cand * (1 - m[:, :, None] * (1 - f))
    cand = np.clip(cand, 0, 255).astype(np.uint8)
    cv2.imwrite(CAND, cand, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print('[fargrade] candidate ->', CAND)

    gray2 = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY).astype(np.float32)
    post = {}
    for (n, cx0, cy0, fh0, _e, _d) in FAR:
        cx, cy, F = cx0 * S, cy0 * S, fh0 * S
        post[n] = oval_median(cand, cx, cy, F)
        h0, h1 = hood_contrast(gray, cx, cy, F), hood_contrast(gray2, cx, cy, F)
        print(f'[fargrade] p{n:02d} oval {med[n]:.0f} -> {post[n]:.0f} '
              f'(f={factors[n]:.3f}) hoodContrast {h0:.1f} -> {h1:.1f} '
              f'({100 * (h1 - h0) / max(h0, 1e-6):+.1f}%)')
    spread0 = max(med.values()) / min(med.values())
    spread1 = max(post.values()) / min(post.values())
    print(f'[fargrade] PRIMARY skin spread: {spread0:.2f} -> {spread1:.2f} '
          f'(accept <=1.20: {"PASS" if spread1 <= 1.20 else "FAIL"})')

    # A/B far-row band, current top / candidate bottom
    y0, y1, x0, x1 = 760, 1420, 1250, 2350
    band0 = cv2.resize(img[y0:y1, x0:x1], (1100, 660),
                       interpolation=cv2.INTER_AREA)
    band1 = cv2.resize(cand[y0:y1, x0:x1], (1100, 660),
                       interpolation=cv2.INTER_AREA)
    for band, txt in ((band0, 'CURRENT final (canon)'),
                      (band1, 'CANDIDATE far-row skin grade ONLY (preview)')):
        cv2.rectangle(band, (0, 0), (1100, 44), (0, 0, 0), -1)
        cv2.putText(band, txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2)
    ab = np.vstack([band0, band1])
    cv2.imwrite(AB, ab, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('[fargrade] A/B ->', AB)


if __name__ == '__main__':
    main()
