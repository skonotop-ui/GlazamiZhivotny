#!/usr/bin/env python3
"""ArcFace calibration harness (Route B model: w600k_mbf MobileFaceNet, pinned 2026-12-28) — verifier upgrade.

Status of the two architectural blockers (2026-12-26 audit cycle):
  1. NETWORK: model weights fetch is blocked in this sandbox
     (cdn-lfs/objects HTTP 000; github.com itself is reachable).
  2. CALIBRATION: CLOSED for Route B on 2026-12-28 (owner-delegated
     decision): the pinned model is models/w600k_mbf.onnx (buffalo_s
     MobileFaceNet, gitignored, already landed + probe-validated).
     ONE run produces a defensible threshold. Historical Route A
     (exact arcfaceresnet100-11-int8.onnx) remains an alternative only
     if the owner supplies that file: restoring it requires reverting
     the MODEL/EXPECT pins below AND recalibrating; its 0.358 /
     ('BGR', 'range255') numbers are NOT comparable to Route B.

Provenance gate (non-negotiable): the model file must have
sha256 == pinned EXPECT_SHA and exact EXPECT_SIZE, else abort.
For Route B that sha is the content address shared by 6 public
repos carrying this exact file (WEIGHTS_SEARCH_2026-12-28.txt),
not a single publisher oid; different bytes are still refused.

Protocol (integration contract from models/README.md):
  - Alignment manifest FIRST (even in BLOCKED mode): every source/gen
    file is classified FILE_MISSING / FILE_UNREADABLE / NO_MESH /
    NO_IRIS / BAD_AFFINE / OK, so a dropped person is never silently
    merged into a generic failure. 5-point similarity alignment from
    MediaPipe landmarks (iris centres, nose tip, mouth corners) to
    the standard 112x112 ArcFace template.
  - PREPROCESSING PROBE: channel order (RGB/BGR) and scaling
    ((x-127.5)/127.5, (x-127.5)/128, or [0,1]) are the two invariants
    that opset/shape metadata cannot guarantee. With weights present
    the harness measures genuine-pair cosine separation under each
    candidate configuration on ALL genuine pairs, selects by Youden J
    (genuine/impostor separation), tie-break sep_margin =
    genuine_min - impostor_p95, and adopts it, never by genuine level
    alone (a collapsed space inflates genuine cosines). Best J < 0.5
    aborts with PROBE_NO_SIGNAL before any stats. (--no-probe forces
    the --scaling configuration, channel RGB.) NOTE: the probe path first exercised
    on real Route B weights 2026-12-28 (recal_probe_w600k.py, then
    this harness); its probe table was inspected before trusting stats.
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
    present on one side only are listed as raw_only/gen_only, and every
    dropped person is listed in dropped_from_core with its reason.
  - Output: genuine/impostor cosine distributions (percentiles +
    tail-overlap counts, printed BEFORE any threshold), then a
    suggested threshold (midpoint of the separation gap, or best
    Youden J). ArcFace cosines are NOT comparable to dlib cosines —
    the dlib 0.85 gate stays until this calibration passes.
  - THRESHOLD DETERMINISM (pre-registered 2026-12-26): the harness
    NEVER applies manual numeric adjustment over Youden J. With
    nonzero tail overlap the computed threshold is labelled
    PROVISIONAL and seats in the overlap zone stay blocked. Any
    deviation requires a defect-log record AND validation on an
    independent second sample (step-4 final faces — a different
    domain, not the calibration images). Tuning on the same 11 pairs
    that produced the threshold is overfitting, not calibration.

Step-4 disagreement rule (pre-registered 2026-12-26, user-approved):
final-face agreement vs dlib is reported as a four-quadrant table
(both PASS / both FAIL / ArcFace PASS + dlib FAIL / ArcFace FAIL +
dlib PASS). Neither embedding is ground truth (dlib is weak at
67-75px far faces; ArcFace calibration domain is raw/gen, not
composited finals). Disagreement cases are arbitrated by HUMAN visual
review (source vs final side-by-side, recorded in defect-log). Until
review clears a case in writing, the CONSERVATIVE verdict governs:
any FAIL blocks adoption of that seat. both-FAIL is a hard reject BY
DEFAULT, with one narrow audited exception valve: if both embeddings
fail plausibly from geometry/domain shift at 67-75px (detector crop
error, extreme light) while human recognizability at 100% is intact,
a corrected-crop re-embed plus a written diagnosis in defect-log may
record an EXCEPTION for that seat. The record MUST enumerate >=2
concrete anatomical anchors (feature + location, e.g. ear shape,
mole/scar position, nose-profile asymmetry) matched at 100% crop,
plus the corrected-crop re-embed cosines; a bare "looks alike" is
explicitly insufficient (self-suggestion risk at 67-75px). The
corrected crop MUST be a geometric recrop/realign of the same source
pixels; if it derives from any generative restoration (the
restored_gen pipeline), the valve is unavailable for that seat —
that would re-enter the circularity this protocol exists to break.
Without the recorded audit the reject stands. Review order on first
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
import argparse, hashlib, os, platform, sys
from datetime import datetime, timezone
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'skills',
                                'castle-banquet-uploads', 'scripts'))
import face_tools as ft  # noqa: E402

# Route B pins (owner-delegated decision 2026-12-28): buffalo_s
# MobileFaceNet w600k_mbf (opset 11, 512-d). EXPECT_SHA is the content
# address shared by 6 public repos carrying this exact file (see
# faces_output/crop_person03/WEIGHTS_SEARCH_2026-12-28.txt), NOT the
# historical Route A publisher oid for arcfaceresnet100-11-int8.
# cfg/thresholds calibrated for the Route A model are NOT comparable.
MODEL = os.path.join(ROOT, 'skills', 'castle-inpaint-refine', 'models',
                     'w600k_mbf.onnx')
EXPECT_SHA = ('9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f')
EXPECT_SIZE = 13616099
# Target runtime contract (pinned; sha256 already pins the exact bytes,
# this guards the interpretation): ai.onnx opset 11, float32 NCHW input
# with a 112 dimension. Mismatch aborts before any embedding is computed.
EXPECT_OPSET = 11
EXPECT_INPUT_TYPE = 'tensor(float)'
UP = os.path.join(ROOT, 'faces_input', 'new_20261226')
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.6963],
                     [56.0252, 71.7366], [41.5493, 92.3655],
                     [70.7299, 92.3655]], np.float32)
SIDE = {1, 2, 3, 4, 9, 10, 11, 12}
# cfg = (channel_order, scaling). Route A int8 graph: 'range255' feeds raw [0,255] floats:
# the published graph bakes (x-127.5)/127.5 in as its first Sub/Mul
# (scalars 127.5, 1/128 => QuantizeLinear scale 1/128, zp 128), so any
# externally pre-scaled input collapses embeddings (measured 2026-12-27:
# genuine .842-.872 vs impostor mean .870 under unit/[0,1] scaling).
# Route B w600k_mbf graph does NOT bake normalization: range255
# collapses (2026-12-28 probe: J 0.36-0.56, margin negative in both
# domains); ('RGB', 'm127.5') is separable (see recal_probe_w600k.py).
CONFIGS = [('RGB', 'range255'), ('BGR', 'range255'),
           ('RGB', 'm127.5'), ('BGR', 'm127.5'),
           ('RGB', 'unit'), ('BGR', 'unit')]


def gen_path(n):
    kind = 'side_gen' if n in SIDE else 'seated_gen'
    return os.path.join(UP, f'person_{n:02d}_{kind}.jpg')


def align112(img):
    """5-point similarity alignment; returns (face_or_None, reason)."""
    pts = ft.source_landmarks(img)
    if pts is None:
        return None, 'NO_MESH'
    if len(pts) < 474:
        return None, 'NO_IRIS'
    irises = sorted([pts[468], pts[473]], key=lambda p: p[0])
    mouth = sorted([pts[61], pts[291]], key=lambda p: p[0])
    src = np.array([irises[0], irises[1], pts[1], mouth[0], mouth[1]],
                   np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, TEMPLATE)
    if M is None:
        return None, 'BAD_AFFINE'
    return cv2.warpAffine(img, M, (112, 112)), 'OK'


def load_aligned(path):
    """Classify file state before meshing: missing/unreadable != NO_MESH."""
    if not os.path.exists(path):
        return None, 'FILE_MISSING'
    if os.path.getsize(path) == 0:
        return None, 'FILE_UNREADABLE(empty)'
    img = cv2.imread(path)
    if img is None:
        return None, 'FILE_UNREADABLE(imread)'
    return align112(img)


def _cpu_flags():
    # Telemetry only (ISA flags can shift int8 kernels between hosts):
    # recorded in the manifest, never claimed as identity proof. Under a
    # hypervisor/container /proc/cpuinfo flags may be masked or exposed
    # differently from what ORT's runtime CPUID dispatch actually selects;
    # flags therefore never guarantee kernel identity across environments.
    try:
        with open('/proc/cpuinfo') as fh:
            for line in fh:
                if line.startswith('flags'):
                    have = set(line.split(':', 1)[1].split())
                    want = ['avx2', 'avx512f', 'avx512bw', 'avx512vnni',
                            'amx_bf16', 'fma', 'sse4_2']
                    return sorted(f for f in want if f in have)
    except OSError:
        pass
    return ['unknown']


def cos(a, b):
    return float(a @ b)


class ArcFace:
    def __init__(self):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        self.sess = ort.InferenceSession(
            MODEL, sess_options=opts, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name
        info = {'onnxruntime': ort.__version__,
                'graph_optimization_level': int(opts.graph_optimization_level),
                'intra_op_threads': getattr(opts, 'intra_op_num_threads', None),
                'inter_op_threads': getattr(opts, 'inter_op_num_threads', None),
                'providers': list(self.sess.get_providers()),
                'inputs': [{'name': i.name,
                            'shape': [str(x) for x in i.shape],
                            'type': i.type} for i in self.sess.get_inputs()],
                'outputs': [{'name': o.name,
                             'shape': [str(x) for x in o.shape],
                             'type': o.type} for o in self.sess.get_outputs()],
                'opsets': 'unverified',
                'machine': platform.machine(),
                'cpu_flags': _cpu_flags(),
                'cpu_flags_note': ('host /proc flags only; under VM/container '
                                   'masking these do NOT guarantee ORT kernel '
                                   'dispatch — probe+tails on the actual '
                                   'execution host remain the arbiter')}
        print(f'[arc](calibrate) model manifest onnxruntime={info["onnxruntime"]} '
              f'graph_opt_level={info["graph_optimization_level"]} '
              f'providers={info["providers"]}')
        print('[arc](calibrate) model manifest note: providers list is the '
              'session configuration, not per-node placement proof; int8 '
              'semantics can still vary — probe+tails remain mandatory')
        print(f'[arc](calibrate) cpu telemetry flags={info["cpu_flags"]} '
              f'note: {info["cpu_flags_note"]}')
        if info['providers'] != ['CPUExecutionProvider']:
            print(f'[arc](calibrate) CONTRACT_MISMATCH providers={info["providers"]} '
                  '!= [CPUExecutionProvider] — silent EP fallback suspect; '
                  'aborting')
            sys.exit(2)
        # Manifest + contract assert: record opset/IO and abort on any
        # mismatch with the ONE target runtime contract, so a manually
        # supplied file cannot silently substitute a different
        # opset/input than the calibration assumes.
        try:
            import onnx
            proto = onnx.load(MODEL, load_external_data=False)
            opsets = {o.domain or 'ai.onnx': o.version
                      for o in proto.opset_import}
            info['opsets'] = opsets
            print(f'[arc](calibrate) model manifest opsets={opsets}')
            if opsets.get('ai.onnx') != EXPECT_OPSET:
                print(f'[arc](calibrate) CONTRACT_MISMATCH opset '
                      f'{opsets.get("ai.onnx")} != expected {EXPECT_OPSET} — aborting')
                sys.exit(2)
        except SystemExit:
            raise
        except Exception as e:
            print(f'[arc](calibrate) model manifest opset UNVERIFIABLE ({e}) '
                  '— contract check degraded to IO tensors only')
        for io in self.sess.get_inputs():
            print(f'[arc](calibrate) model manifest input {io.name} '
                  f'shape={io.shape} type={io.type}')
            if io.type != EXPECT_INPUT_TYPE or \
                    112 not in [d for d in io.shape if isinstance(d, int)]:
                print(f'[arc](calibrate) CONTRACT_MISMATCH input '
                      f'{io.name} type={io.type} shape={io.shape} '
                      f'(expected {EXPECT_INPUT_TYPE} with 112) — aborting')
                sys.exit(2)
        for oo in self.sess.get_outputs():
            print(f'[arc](calibrate) model manifest output {oo.name} '
                  f'shape={oo.shape} type={oo.type}')
        print('[arc](calibrate) CONTRACT_MATCH: opset/input/providers as expected '
              '(sha gate already pins exact bytes; node-level placement '
              'remains unproven — probe+tails mandatory)')
        self.manifest_info = info

    def embed_aligned(self, face_bgr, cfg):
        order, scaling = cfg
        img = (cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
               if order == 'RGB' else face_bgr)
        if scaling == 'range255':
            x = img.astype(np.float32)
        elif scaling == 'unit':
            x = img.astype(np.float32) / 255.0
        else:  # 'm127.5'
            x = (img.astype(np.float32) - 127.5) / 127.5
        x = np.transpose(x, (2, 0, 1))[None]
        e = self.sess.run(None, {self.inp: x})[0][0].astype(np.float64)
        return e / (np.linalg.norm(e) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scaling', default='range255',
                    choices=['range255', 'm127.5', 'unit'],
                    help='input scaling when --no-probe (channel order RGB); '
                         'range255 = raw [0,255] floats, graph-normalized')
    ap.add_argument('--no-probe', action='store_true',
                    help='skip preprocessing probe; use --scaling config')
    args = ap.parse_args()

    persons = [n for n in range(1, 13) if n != 9]  # p09: NO_PAIR (see docstring)
    run_id = (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
              + f'_{os.getpid()}')
    manifest = {'stage': 'init', 'run_id': run_id, 'model_path': MODEL,
                'expected_sha256': EXPECT_SHA, 'expected_size': EXPECT_SIZE,
                'scaling_arg': args.scaling, 'no_probe': bool(args.no_probe),
                'probe': [], 'chosen_cfg': None}

    def dump_manifest(stage, code):
        # Atomic, versioned by run_id: never overwrites a previous run;
        # tmp in same dir -> fsync -> os.replace (final file is either
        # absent or complete). Called on EVERY exit path after this
        # point, BLOCKED included (audit record of why it blocked).
        import json
        manifest['stage'] = stage; manifest['exit_code'] = code
        out = os.path.join(ROOT, 'faces_output',
                           f'arcface_calibration_manifest_{run_id}.json')
        tmp = out + f'.tmp{os.getpid()}'
        try:
            with open(tmp, 'w') as fh:
                json.dump(manifest, fh, indent=1, default=str)
                fh.flush(); os.fsync(fh.fileno())
            os.replace(tmp, out)
            try:
                dfd = os.open(os.path.dirname(out), os.O_RDONLY)
                os.fsync(dfd); os.close(dfd)
            except OSError:
                pass
            print(f'[arc](calibrate) run manifest -> {out}')
        except Exception as e:
            print(f'[arc](calibrate) manifest write FAILED ({e}) — '
                  'previous manifests untouched (atomic rename)')
            try: os.remove(tmp)
            except OSError: pass
    print('[arc](calibrate) p09 excluded: raw crop occluded, MESH_FAIL '
          '(circular if calibrated on her restored gen)')
    _u = len(persons) * (len(persons) - 1) // 2
    print(f'[arc](calibrate) genuine pairs (raw->operative gen): '
          f'{len(persons)} persons; impostor: {_u} unique identity pairs '
          f'= {len(persons) * (len(persons) - 1)} directed comparisons')

    # Alignment manifest FIRST (no weights needed): file state and mesh
    # classification per image, so dropouts are never silently merged.
    aligned_raw, aligned_gen = {}, {}
    reason_raw, reason_gen = {}, {}
    for n in range(1, 13):
        for store, reasons, p in (
                (aligned_raw, reason_raw,
                 os.path.join(UP, f'person_{n:02d}.png')),
                (aligned_gen, reason_gen, gen_path(n))):
            face, why = load_aligned(p)
            store[n] = face
            reasons[n] = why
    align_bad = [(f'p{n:02d} raw={reason_raw[n]} gen={reason_gen[n]}')
                 for n in persons
                 if reason_raw[n] != 'OK' or reason_gen[n] != 'OK']
    print(f'[arc](calibrate) alignment manifest: '
          f'{len(persons) - len(align_bad)}/{len(persons)} calibration '
          f'persons fully OK; problems: {align_bad if align_bad else "none"}')
    print(f'[arc](calibrate) p09 informational only (NO_PAIR, always '
          f'excluded): raw={reason_raw[9]} gen={reason_gen[9]} — a mesh '
          'here may lock onto a neighbour; never promote to a pair')
    manifest['alignment'] = {'problems': align_bad,
                             'p09_raw': reason_raw[9],
                             'p09_gen': reason_gen[9]}

    if not os.path.exists(MODEL):
        print(f'[arc](calibrate) BLOCKED: model missing at {MODEL}')
        print('[arc](calibrate) pinned model missing; '
              f'sha256 must equal {EXPECT_SHA[:16]}... '
              f'({EXPECT_SIZE} bytes) - see ROUTE_DECISION_2026-12-28.txt')
        dump_manifest('blocked_model_missing', 2)
        return 2
    size = os.path.getsize(MODEL)
    sha = hashlib.sha256(open(MODEL, 'rb').read()).hexdigest()
    if size != EXPECT_SIZE or sha != EXPECT_SHA:
        print(f'[arc](calibrate) PROVENANCE FAIL size={size} sha={sha[:16]}... '
              f'(expected {EXPECT_SIZE} / {EXPECT_SHA[:16]}...) — aborting')
        manifest['actual_size'] = size; manifest['actual_sha256'] = sha
        dump_manifest('provenance_fail', 2)
        return 2
    print('[arc](calibrate) provenance OK (sha256 == pinned EXPECT_SHA)')

    arc = ArcFace()
    manifest['model'] = arc.manifest_info
    manifest['sha256'] = sha; manifest['size'] = size

    # Preprocessing probe: choose (channel order, scaling) by measured
    # GENUINE/IMPOSTOR SEPARATION (Youden J over probe pairs, tie-break:
    # min_genuine - p95_impostor tail margin) — never assumed, and never
    # by genuine level alone: a collapsed embedding space (e.g. input
    # pre-scaled into a near-constant under the graph's internal
    # QuantizeLinear) INFLATES genuine cosines while impostors rise to
    # meet them (both measured 2026-12-27). Genuine-only scoring picked
    # exactly such a collapsed config; separation cannot.
    probe_persons = [n for n in persons
                     if aligned_raw[n] is not None
                     and aligned_gen[n] is not None]
    if args.no_probe or not probe_persons:
        cfg = ('RGB', args.scaling)
        print(f'[arc](calibrate) preprocessing forced: {cfg}')
        manifest['chosen_cfg'] = str(cfg)
    else:
        scored = []  # (sort_key_tuple, cand, j_raw, sep_margin)
        probe_rows = []
        for ci, cand in enumerate(CONFIGS):
            try:
                er = {n: arc.embed_aligned(aligned_raw[n], cand)
                      for n in probe_persons}
                eg = {n: arc.embed_aligned(aligned_gen[n], cand)
                      for n in probe_persons}
                g = np.array([cos(er[n], eg[n]) for n in probe_persons])
                im = np.array([cos(er[i], eg[j]) for i in probe_persons
                               for j in probe_persons if i != j])
            except Exception as e:
                probe_rows.append({'cfg': str(cand),
                                   'error': f'{type(e).__name__}: {e}'})
                print(f'[arc](calibrate) probe cfg={cand} FAILED '
                      f'{type(e).__name__}: {e}')
                continue
            grid = np.linspace(-1, 1, 401)
            j_raw = float(max((g >= t).mean() + (im < t).mean()
                              for t in grid)) if len(im) else 0.0
            sep_margin = float(g.min() - np.percentile(im, 95)) \
                if len(im) else float(g.min() + 1.0)
            scored.append(((-j_raw, -sep_margin, ci), cand, j_raw,
                           sep_margin))
            probe_rows.append({'cfg': str(cand), 'gen_min': float(g.min()),
                               'gen_median': float(np.median(g)),
                               'imp_mean': float(im.mean()) if len(im) else None,
                               'imp_p95': float(np.percentile(im, 95)) if len(im) else None,
                               'imp_max': float(im.max()) if len(im) else None,
                               'j_raw': j_raw, 'sep_margin': sep_margin,
                               'gen_vals': [float(x) for x in g]})
            print(f'[arc](calibrate) probe cfg={cand} genuine '
                  f'min={g.min():.3f} median={np.median(g):.3f} | '
                  f'impostor mean={im.mean():.3f} p95={np.percentile(im, 95):.3f} '
                  f'max={im.max():.3f} | J={j_raw - 1.0:.3f} '
                  f'sep_margin={sep_margin:.3f}')
        manifest['probe'] = probe_rows
        if not scored:
            print('[arc](calibrate) PROBE_NO_SIGNAL: every config raised — '
                  'abort before stats')
            dump_manifest('probe_no_signal', 3)
            return 3
        scored.sort(key=lambda s: s[0])
        cfg = scored[0][1]
        manifest['chosen_cfg'] = str(cfg)
        j_margin = scored[0][2] - (scored[1][2] if len(scored) > 1 else 0.0)
        manifest['probe_margin'] = float(j_margin)
        manifest['probe_sep_margin'] = float(scored[0][3])
        print(f'[arc](calibrate) preprocessing CHOSEN by probe: {cfg} '
              f'(J={scored[0][2] - 1.0:.3f}, sep_margin={scored[0][3]:.3f}; '
              f'inspect this table on first real-weights run)')
        if scored[0][2] < 1.5:
            print('[arc](calibrate) PROBE_NO_SIGNAL: best separation '
                  f'J={scored[0][2] - 1.0:.3f} < 0.5 under EVERY config — '
                  'embedding collapse; weights/template/preprocessing '
                  'mismatch suspect; aborting before stats. '
                  'This gate is mandatory, not advisory.')
            dump_manifest('probe_no_signal', 3)
            return 3
        if j_margin < 0.02 and len(scored) > 1 \
                and abs(scored[0][3] - scored[1][3]) < 0.02:
            print(f'[arc](calibrate) PROBE_AMBIGUOUS: top-2 J margin='
                  f'{j_margin:.3f} and sep_margin within 0.02 — best '
                  'config may be a coincidence on this pair set; human '
                  'confirmation required before trusting the threshold '
                  '(proceeding).')

    emb_raw, emb_gen = {}, {}
    for store_emb, store_al, tag in ((emb_raw, aligned_raw, 'raw'),
                                     (emb_gen, aligned_gen, 'gen')):
        for n, a in store_al.items():
            if a is None:
                store_emb[n] = None
                continue
            try:
                store_emb[n] = arc.embed_aligned(a, cfg)
            except Exception as e:
                store_emb[n] = None
                print(f'[arc](calibrate) p{n:02d} EMBED_EXCEPTION {tag} '
                      f'{type(e).__name__}: {e}')
    for n in range(1, 13):
        if emb_raw[n] is None and aligned_raw[n] is not None:
            print(f'[arc](calibrate) p{n:02d} NO_EMBED raw')
        if emb_gen[n] is None and aligned_gen[n] is not None:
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
            if reason_raw[n] != 'OK': rs.append(reason_raw[n])
            if reason_gen[n] != 'OK': rs.append(reason_gen[n])
            if aligned_raw[n] is not None and emb_raw[n] is None:
                rs.append('NO_EMBED_RAW')
            if aligned_gen[n] is not None and emb_gen[n] is None:
                rs.append('NO_EMBED_GEN')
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
              'inspect alignment manifest above before any threshold talk')
        dump_manifest('no_genuine_pairs', 3)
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
    manifest['symmetry'] = {'have': have, 'raw_only': raw_only,
                            'gen_only': gen_only, 'dropped': dropped,
                            'core_n': len(have)}
    manifest['stats'] = {'genuine_n': int(len(g)),
                         'genuine_min': float(g.min()),
                         'genuine_median': float(np.median(g)),
                         'impostor_n': int(len(im)),
                         'impostor_max': float(im.max()) if len(im) else None,
                         'tail_impostor_ge_genuine_min':
                             int((im >= g.min()).sum()) if len(im) else 0,
                         'tail_genuine_le_impostor_max':
                             int((g <= im.max()).sum()) if len(im) else 0}
    if len(have) <= 6:
        print(f'[arc](calibrate) SMALL_CORE: symmetric core n={len(have)} '
              '<= 6 — Youden/threshold on this core is noise-dominated; '
              f'threshold WITHHELD (dropped_from_core={dropped}; stats '
              'above are indicative only)')
        dump_manifest('small_core_threshold_withheld', 4)
        return 4
    if g.min() > im.max():
        thr = 0.5 * (g.min() + im.max())
        manifest['threshold'] = {'value': float(thr), 'kind': 'separable_gap'}
        print(f'[arc](calibrate) SEPARABLE: suggested threshold = {thr:.3f} '
              f'(gap {im.max():.3f}..{g.min():.3f}, FAR=FRR=0 on calibration set; '
              'still provisional until step-4 finals validation)')
    else:
        grid = np.linspace(-1, 1, 401)
        best = max(grid, key=lambda t: (g >= t).mean() + (im < t).mean())
        manifest['threshold'] = {'value': float(best), 'kind': 'youden_overlap_provisional'}
        print(f'[arc](calibrate) OVERLAP: best Youden threshold = {best:.3f} '
              f'FRR={(g < best).mean():.3f} FAR={(im >= best).mean():.3f} — '
              'PROVISIONAL ONLY: no manual adjustment over Youden J is '
              'applied by this harness; deterministic value stands until '
              'validated on an independent second sample (step-4 finals)')
    print('[arc](calibrate) keep dlib gate until step-4 quadrant agreement '
          'on final faces is reviewed (cosines not comparable)')
    dump_manifest('calibrated', 0)
    return 0


if __name__ == '__main__':
    sys.exit(main())
