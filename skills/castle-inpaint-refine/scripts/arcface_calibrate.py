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
    but the manifest reports BOTH units (comparisons and unique
    identity pairs, plus per-person coverage) so NO_EMBED dropouts
    cannot silently unbalance ROC/Youden statistics.
  - Output: genuine/impostor cosine distributions and a suggested
    threshold (midpoint of the separation gap, or best Youden J).
    ArcFace cosines are NOT comparable to dlib cosines — the dlib
    0.85 gate stays until this calibration passes.

Preprocessing norm is flagged (--norm 127.5 default | 128): if the
genuine distribution does not separate from impostors, try the other
norm before doubting the model.

Run from repo root:
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \\
    skills/castle-inpaint-refine/scripts/arcface_calibrate.py [--norm 128]
Exit codes: 0 calibrated; 2 BLOCKED (model missing/mismatched).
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
SIDE = {1, 2, 3, 4, 9, 10, 11, 12}  # seats using side_gen busts


def gen_path(n):
    kind = 'side_gen' if n in SIDE else 'seated_gen'
    return os.path.join(UP, f'person_{n:02d}_{kind}.jpg')


def align112(img):
    """5-point similarity alignment to the 112x112 ArcFace template."""
    pts = ft.source_landmarks(img)
    if pts is None or len(pts) < 474:
        return None
    def P(i):
        return pts[i]
    irises = sorted([P(468), P(473)], key=lambda p: p[0])   # image-left first
    mouth = sorted([P(61), P(291)], key=lambda p: p[0])
    src = np.array([irises[0], irises[1], P(1), mouth[0], mouth[1]],
                   np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, TEMPLATE)
    if M is None:
        return None
    return cv2.warpAffine(img, M, (112, 112))


class ArcFace:
    def __init__(self, norm):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name
        self.norm = norm
        # Manifest: record opset + IO tensors so "same sha256" is tied
        # to the exact runtime contract this calibration assumes
        # (input NCHW 112x112). Mismatch = stop and reconcile --norm.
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
            shp = [d for d in io.shape if isinstance(d, int)]
            if 112 not in shp:
                print('[arc](calibrate) WARNING input shape has no 112 '
                      'dimension — alignment/template mismatch, stop')
        for oo in self.sess.get_outputs():
            print(f'[arc](calibrate) model manifest output {oo.name} '
                  f'shape={oo.shape} type={oo.type}')

    def embed(self, img_bgr):
        face = align112(img_bgr)
        if face is None:
            return None
        rgb = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)  # warp keeps BGR; model wants RGB
        x = (rgb.astype(np.float32) - 127.5) / self.norm
        x = np.transpose(x, (2, 0, 1))[None]
        e = self.sess.run(None, {self.inp: x})[0][0].astype(np.float64)
        return e / (np.linalg.norm(e) + 1e-12)


def cos(a, b):
    return float(a @ b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--norm', type=float, default=127.5,
                    choices=[127.5, 128.0])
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

    arc = ArcFace(args.norm)
    emb_raw, emb_gen = {}, {}
    for n in range(1, 13):
        rp = os.path.join(UP, f'person_{n:02d}.png')
        gp = gen_path(n)
        for store, p in ((emb_raw, rp), (emb_gen, gp)):
            img = cv2.imread(p)
            e = arc.embed(img) if img is not None else None
            store[n] = e
            if e is None:
                print(f'[arc](calibrate) p{n:02d} NO_EMBED {os.path.basename(p)}')

    genuine = [cos(emb_raw[n], emb_gen[n]) for n in persons
               if emb_raw[n] is not None and emb_gen[n] is not None]
    impostor = [cos(emb_raw[i], emb_gen[j]) for i in persons for j in persons
                if i != j and emb_raw[i] is not None and emb_gen[j] is not None]
    g = np.array(genuine); im = np.array(impostor)
    have = [n for n in persons
            if emb_raw[n] is not None and emb_gen[n] is not None]
    uniq = len(have) * (len(have) - 1) // 2
    per = {n: sum(1 for j in have if j != n) * 2 for n in have}
    print(f'[arc](calibrate) manifest: persons_with_both_embeds={have} '
          f'unique_identity_pairs={uniq} directed_comparisons={len(im)} '
          f'per_person_impostor_counts={per}')
    if len(have) < len(persons):
        print('[arc](calibrate) WARNING manifest imbalance: dropped '
              f'{sorted(set(persons) - set(have))} — ROC/Youden are '
              'computed on the covered subset only; do not generalize')
    print(f'[arc](calibrate) norm={args.norm} genuine n={len(g)} '
          f'min={g.min():.3f} mean={g.mean():.3f} | impostor n={len(im)} '
          f'max={im.max():.3f} mean={im.mean():.3f}')
    if g.min() > im.max():
        thr = 0.5 * (g.min() + im.max())
        print(f'[arc](calibrate) SEPARABLE: suggested threshold = {thr:.3f} '
              f'(gap {im.max():.3f}..{g.min():.3f}, FAR=FRR=0 on calibration set)')
    else:
        grid = np.linspace(-1, 1, 401)
        best = max(grid, key=lambda t: (g >= t).mean() + (im < t).mean())
        print(f'[arc](calibrate) OVERLAP: best Youden threshold = {best:.3f} '
              f'FRR={(g < best).mean():.3f} FAR={(im >= best).mean():.3f} — '
              f'if separation is poor, retry with --norm {128.0 if args.norm == 127.5 else 127.5}')
    print('[arc](calibrate) keep dlib gate until this calibration is '
          're-run on the shipped final faces (cosines not comparable)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
