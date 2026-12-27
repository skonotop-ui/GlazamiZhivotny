#!/usr/bin/env python3
"""ArcFace (LResNet100E-IR-int8) calibration harness — verifier upgrade.

Status of the two architectural blockers (2026-12-26 audit cycle):
  1. NETWORK: model weights fetch is blocked in this sandbox
     (cdn-lfs/objects HTTP 000; github.com itself is reachable).
     One-command fetch exists in models/README.md (UNBLOCK #1).
  2. CALIBRATION: this script closes it as a ready-to-run protocol.
     When the weights land (models/arcfaceresnet100-11-int8.onnx,
     gitignored), ONE run produces a defensible threshold. Until then
     the script verifies the pair manifest and reports BLOCKED.

Provenance gate (non-negotiable, see models/README.md): the model file
must have sha256 == publisher oid and exact size, else abort. Hobby
mirrors are not accepted.

Protocol (integration contract from models/README.md):
  - 5-point alignment from MediaPipe landmarks (iris centres, nose
    tip, mouth corners) via similarity transform to the standard
    112x112 ArcFace template.
  - PREPROCESSING PROBE: channel order (RGB/BGR) and scaling
    ((x-127.5)/127.5, (x-127.5)/128, or [0,1]) are the two invariants
    that opset/shape metadata cannot guarantee. With weights present
    the harness measures genuine-pair cosine separation under each
    candidate configuration on the first genuine pairs and adopts the
    best, printing the full probe table into the manifest. (--no-probe
    forces the --norm configuration.) NOTE: the probe path has not yet
    been exercised against real weights (none in sandbox) — the first
    real run MUST inspect the probe table before trusting stats.
  - GENUINE pairs: RAW person_NN.png -> operative generation
    (side_gen for side seats, seated_gen for far row) for the 11
    persons whose raw crop meshes (p02/p03 raw pairs are legitimate:
    dlib --raw-src verified .979/.953). p09 is EXCLUDED: her raw crop
    is occluded/blurry and fails meshing (MESH_FAIL) — calibrating on
    her restored generation would be circular (audit 2026-12-26).
  - IMPOSTOR pairs: all cross-person raw_i vs gen_j (i != j): 110
    directed (by image role) comparisons over C(11,2)=55 unique
    identity pairs. Directed pairs are NOT duplicates —
    (raw_i, gen_j) and (raw_j, gen_i) involve different image sets —
    but they are also NOT independent trials (comparisons cluster by
    identity). The manifest therefore reports both units (comparisons
    and unique identity pairs), per-person coverage, and SYMMETRY of
    coverage: genuine/impostor statistics are computed ONLY on the
    symmetric subset (persons with BOTH raw and gen embeds). Persons
    present on one side only are listed as raw_only/gen_only and
    excluded from stats, so a one-sided NO_EMBED cannot shift Youden J.
  - Output: genuine/impostor cosine distributions and a suggested
    threshold (midpoint of the separation gap, or best Youden J).
    ArcFace cosines are NOT comparable to dlib cosines — the dlib
    0.85 gate stays until this calibration passes.

Step-4 disagreement rule (pre-registered 2026-12-26, user-approved):
final-face agreement vs dlib is reported as a four-quadrant table
(both PASS / both FAIL / ArcFace PASS + dlib FAIL / ArcFace FAIL +
dlib PASS). Neither embedding is ground truth (dlib is weak at
67-75px far faces; ArcFace calibration domain is raw/gen, not
composited finals). Disagreement cases are arbitrated by HUMAN visual
review (source vs final side-by-side, recorded in defect-log). Until
review clears a case in writing, the CONSERVATIVE verdict governs:
any FAIL blocks adoption of that seat. both-FAIL is a hard reject BY
DEFAULT, with one narrow audited exception valve (amended 2026-12-26):
if both embeddings fail plausibly from geometry/domain shift at
67-75px (detector crop error, extreme light) while human
recognizability at 100% is intact, a corrected-crop re-embed plus a
written diagnosis in defect-log may record an EXCEPTION for that
seat. The record MUST enumerate >=2 concrete anatomical anchors
(feature + location, e.g. ear shape, mole/scar position, nose-profile
asymmetry) matched at 100% crop, plus the corrected-crop re-embed
cosines. A bare "looks alike" is explicitly insufficient — at
67-75px confidence self-suggests (audit 2026-12-26). Without that recorded audit the reject stands — the valve is
documentation-gated, never an automatic pass. Review order on first
real run: ArcFacePASS+dlibFAIL first (expected weak-gate noise in the
far row; validates ArcFace sensitivity where dlib is blind). A CLUSTER
of ArcFaceFAIL+dlibPASS is a calibration stop-signal (probe/norm/
domain suspect) investigated globally before per-case review.

Run from repo root:
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \\
    skills/castle-inpaint-refine/scripts/arcface_calibrate.py [--norm 128] [--no-probe]
Exit codes: 0 calibrated; 2 BLOCKED (model missing/mismatched);
3 NO_GENUINE_PAIRS (symmetric subset empty) / PROBE_NO_SIGNAL;
4 SMALL_CORE (threshold withheld: symmetric core too small).
"""
import argparse, hashlib, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'skills',
                                'castle-banquet-uploads', 'scripts'))
import face_tools as ft  # noqa: E402

MODEL = os.path.join(ROOT, 'skills', 'castle-inpaint-refine', 'models',
                     'arcfaceresnet100-11-int8.onnx')
EXPECT_SHA = ('c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936')
EXPECT_SIZE = 65764892
UP = os.path.join(ROOT, 'faces_input', 'new_20261226')
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.6963],
                     [56.0252, 71.7366], [41.5493, 92.3655],
                     [70.7299, 92.3655]], np.float32)
SIDE = {1, 2, 3, 4, 9, 10, 11, 12}
CONFIGS = [('RGB', 127.5, False), ('BGR', 127.5, False),
           ('RGB', 128.0, False), ('RGB', None, True)]  # last: [0,1]


def gen_path(n):
    kind = 'side_gen' if n in SIDE else 'seated_gen'
    return os.path.join(UP, f'person_{n:02d}_{kind}.jpg')


def align112(img):
    """5-point similarity alignment to the 112x112 ArcFace template."""
    pts = ft.source_landmarks(img)
    if pts is None or len(pts) < 474:
        return None
    irises = sorted([pts[468], pts[473]], key=lambda p: p[0])
    mouth = sorted([pts[61], pts[291]], key=lambda p: p[0])
    src = np.array([irises[0], irises[1], pts[1], mouth[0], mouth[1]],
                   np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, TEMPLATE)
    if M is None:
        return None
    return cv2.warpAffine(img, M, (112, 112))


def cos(a, b):
    return float(a @ b)


class ArcFace:
    def __init__(self):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name
        # Manifest: record opset + IO tensors so "same sha256" is tied
        # to the exact runtime contract assumed here (input NCHW 112).
        try:
            import onnx
            proto = onnx.load(MODEL, load_external_data=False)
            opsets = {o.domain or 'ai.onnx': o.version
                      for o in proto.opset_import}
            print(f'[arc](calibrate) model manifest opsets={opsets}')
        except Exception as e:
            print(f'[arc](calibrate) model manifest opset unavailable ({e})')
        for io in self.sess.get_inputs():
            print(f'[arc](calibrate) model manifest input {io.name} '
                  f'shape={io.shape} type={io.type}')
            if 112 not in [d for d in io.shape if isinstance(d, int)]:
                print('[arc](calibrate) WARNING input shape has no 112 '
                      'dimension — alignment/template mismatch, stop')
        for oo in self.sess.get_outputs():
            print(f'[arc](calibrate) model manifest output {oo.name} '
                  f'shape={oo.shape} type={oo.type}')

    def embed_aligned(self, face_bgr, cfg):
        order, norm, unit = cfg
        img = (cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
               if order == 'RGB' else face_bgr)
        if unit:
            x = img.astype(np.float32) / 255.0
        else:
            x = (img.astype(np.float32) - 127.5) / norm
        x = np.transpose(x, (2, 0, 1))[None]
        e = self.sess.run(None, {self.inp: x})[0][0].astype(np.float64)
        return e / (np.linalg.norm(e) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--norm', type=float, default=127.5,
                    choices=[127.5, 128.0],
                    help='scaling divisor when --no-probe (channel order RGB)')
    ap.add_argument('--no-probe', action='store_true',
                    help='skip preprocessing probe; use --norm config')
    args = ap.parse_args()

    persons = [n for n in range(1, 13) if n != 9]  # p09: NO_PAIR (see docstring)
    print('[arc](calibrate) p09 excluded: raw crop occluded, MESH_FAIL '
          '(circular if calibrated on her restored gen)')
    _u = len(persons) * (len(persons) - 1) // 2
    print(f'[arc](calibrate) genuine pairs (raw->operative gen): '
          f'{len(persons)} persons; impostor: {_u} unique identity pairs '
          f'= {len(persons) * (len(persons) - 1)} directed comparisons')

    if not os.path.exists(MODEL):
        print(f'[arc](calibrate) BLOCKED: model missing at {MODEL}')
        print('[arc](calibrate) fetch per models/README.md UNBLOCK #1, '
              f'then sha256 must equal {EXPECT_SHA[:16]}... '
              f'({EXPECT_SIZE} bytes)')
        return 2
    size = os.path.getsize(MODEL)
    sha = hashlib.sha256(open(MODEL, 'rb').read()).hexdigest()
    if size != EXPECT_SIZE or sha != EXPECT_SHA:
        print(f'[arc](calibrate) PROVENANCE FAIL size={size} sha={sha[:16]}... '
              f'(expected {EXPECT_SIZE} / {EXPECT_SHA[:16]}...) — aborting')
        return 2
    print('[arc](calibrate) provenance OK (sha256 == publisher oid)')

    arc = ArcFace()

    # Align once per image; embeddings/probe reuse aligned faces.
    aligned_raw, aligned_gen = {}, {}
    for n in range(1, 13):
        for store, p in ((aligned_raw, os.path.join(UP, f'person_{n:02d}.png')),
                         (aligned_gen, gen_path(n))):
            img = cv2.imread(p)
            store[n] = align112(img) if img is not None else None
            if store[n] is None:
                print(f'[arc](calibrate) p{n:02d} NO_ALIGN {os.path.basename(p)}')

    # Preprocessing probe: choose (channel order, scaling) by measured
    # genuine separation on the first genuine pairs — never assumed.
    probe_persons = [n for n in persons
                     if aligned_raw[n] is not None
                     and aligned_gen[n] is not None]
    if args.no_probe or not probe_persons:
        cfg = ('RGB', args.norm, False)
        print(f'[arc](calibrate) preprocessing forced: {cfg}')
    else:
        scored = []
        for cand in CONFIGS:
            vals = [cos(arc.embed_aligned(aligned_raw[n], cand),
                        arc.embed_aligned(aligned_gen[n], cand))
                    for n in probe_persons]
            scored.append((float(np.mean(vals)), cand, vals))
            print(f'[arc](calibrate) probe cfg={cand} genuine_mean='
                  f'{scored[-1][0]:.3f} vals={[round(v, 3) for v in vals]}')
        scored.sort(reverse=True)
        cfg = scored[0][1]
        margin = scored[0][0] - (scored[1][0] if len(scored) > 1 else 0.0)
        print(f'[arc](calibrate) preprocessing CHOSEN by probe: {cfg} '
              f'(inspect this table on first real-weights run)')
        if scored[0][0] < 0.35:
            print('[arc](calibrate) PROBE_NO_SIGNAL: best genuine mean '
                  f'{scored[0][0]:.3f} < 0.35 — weights/template/'
                  'preprocessing mismatch suspect; aborting before stats. '
                  'This gate is mandatory, not advisory.')
            return 3
        if margin < 0.02:
            print(f'[arc](calibrate) PROBE_AMBIGUOUS: margin={margin:.3f} '
                  '< 0.02 — best config may be a scale coincidence on '
                  'this pair set; human confirmation required before '
                  'trusting the threshold (proceeding with best).')

    emb_raw = {n: (arc.embed_aligned(a, cfg) if a is not None else None)
               for n, a in aligned_raw.items()}
    emb_gen = {n: (arc.embed_aligned(a, cfg) if a is not None else None)
               for n, a in aligned_gen.items()}
    for n in range(1, 13):
        if emb_raw[n] is None:
            print(f'[arc](calibrate) p{n:02d} NO_EMBED raw')
        if emb_gen[n] is None:
            print(f'[arc](calibrate) p{n:02d} NO_EMBED gen')

    # Symmetry manifest: stats ONLY on persons with BOTH embeds.
    raw_ok = [n for n in persons if emb_raw[n] is not None]
    gen_ok = [n for n in persons if emb_gen[n] is not None]
    have = [n for n in persons if emb_raw[n] is not None
            and emb_gen[n] is not None]
    raw_only = sorted(set(raw_ok) - set(have))
    gen_only = sorted(set(gen_ok) - set(have))
    uniq = len(have) * (len(have) - 1) // 2
    per = {n: 2 * (len(have) - 1) for n in have}
    print(f'[arc](calibrate) symmetry manifest: raw_present={raw_ok} '
          f'gen_present={gen_ok} symmetric_subset={have} '
          f'raw_only={raw_only} gen_only={gen_only} '
          f'symmetric={not raw_only and not gen_only}')
    dropped = [n for n in persons if n not in have]
    if dropped:
        reasons = []
        for n in dropped:
            rs = []
            if aligned_raw[n] is None: rs.append('NO_ALIGN_RAW')
            if aligned_gen[n] is None: rs.append('NO_ALIGN_GEN')
            if aligned_raw[n] is not None and emb_raw[n] is None: rs.append('NO_EMBED_RAW')
            if aligned_gen[n] is not None and emb_gen[n] is None: rs.append('NO_EMBED_GEN')
            reasons.append(f'p{n:02d}:{"+".join(rs) or "?"}')
        print(f'[arc](calibrate) dropped_from_core: {reasons} '
              f'(kept {len(have)}/{len(persons)})')
    else:
        print(f'[arc](calibrate) dropped_from_core: none '
              f'(kept {len(have)}/{len(persons)})')
    print(f'[arc](calibrate) unique_identity_pairs={uniq} '
          f'directed_comparisons={len(have) * (len(have) - 1)} '
          f'per_person_impostor_counts={per} (comparisons cluster by '
          f'identity — not independent trials)')
    print(f'[arc](calibrate) symmetric_core n={len(have)}/{len(persons)} '
          f'(threshold stability depends on this absolute size)')
    if not have:
        print('[arc](calibrate) NO_GENUINE_PAIRS: symmetric subset empty — '
              'inspect NO_ALIGN/NO_EMBED above before any threshold talk')
        return 3

    genuine = [cos(emb_raw[n], emb_gen[n]) for n in have]
    impostor = [cos(emb_raw[i], emb_gen[j]) for i in have for j in have
                if i != j]
    g = np.array(genuine); im = np.array(impostor)
    print(f'[arc](calibrate) cfg={cfg} genuine n={len(g)} '
          f'min={g.min():.3f} mean={g.mean():.3f} | impostor n={len(im)} '
          f'max={im.max():.3f} mean={im.mean():.3f}')
    if len(im):
        gp5, gp25, gmed = np.percentile(g, [5, 25, 50])
        ip75, ip95 = np.percentile(im, [75, 95])
        print(f'[arc](calibrate) distributions: genuine p5={gp5:.3f} '
              f'p25={gp25:.3f} median={gmed:.3f} | impostor p75={ip75:.3f} '
              f'p95={ip95:.3f} max={im.max():.3f} | tail overlap: '
              f'impostor>=genuine_min {int((im >= g.min()).sum())}/{len(im)}, '
              f'genuine<=impostor_max {int((g <= im.max()).sum())}/{len(g)} '
              '(inspect tails before any threshold — first artifact)')
    else:
        print('[arc](calibrate) distributions n/a (no impostor pairs)')
    if len(have) <= 6:
        print(f'[arc](calibrate) SMALL_CORE: symmetric core n={len(have)} '
              '<= 6 — Youden/threshold on this core is noise-dominated; '
              f'threshold WITHHELD (dropped_from_core={dropped}; stats '
              'above are indicative only)')
        return 4
    if g.min() > im.max():
        thr = 0.5 * (g.min() + im.max())
        print(f'[arc](calibrate) SEPARABLE: suggested threshold = {thr:.3f} '
              f'(gap {im.max():.3f}..{g.min():.3f}, FAR=FRR=0 on calibration set)')
    else:
        grid = np.linspace(-1, 1, 401)
        best = max(grid, key=lambda t: (g >= t).mean() + (im < t).mean())
        print(f'[arc](calibrate) OVERLAP: best Youden threshold = {best:.3f} '
              f'FRR={(g < best).mean():.3f} FAR={(im >= best).mean():.3f} — '
              'inspect probe table / norm before trusting this threshold')
    print('[arc](calibrate) keep dlib gate until step-4 quadrant agreement '
          'on final faces is reviewed (cosines not comparable)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
