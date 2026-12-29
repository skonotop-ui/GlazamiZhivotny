#!/usr/bin/env python3
"""GHOST reserve protocol — STAGE 0 probe ONLY (not integrated, fail-closed).

Variant-A reserve decision (defect-log 2026-12-28): a face swapper may be used
only as a fallback on a BUST image before bust_cutout/seating, only with
GHOST (Apache-2.0), only pasted back locked inside the face oval, and only
followed by the unchanged cutout/seater/polish + ArcFace+dlib gate.

This script deliberately does NOT perform any swap. It proves the weights
landing path and dumps the ONNX contract so the full preprocess chain
(detector + w600k_r50 embedding + arcface_converter_ghost + ghost generator,
per FaceFusion core.py) can be wired and tested only after real weights land.

Exit codes: 0 = contract recorded AND stage-0 complete (never reached in
stage0-only mode), 2 = weights absent (owner-download guidance printed),
3 = weights present but stage-0 stops here by design / contract mismatch.
"""
import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_MODEL = os.path.join(ROOT, 'skills', 'castle-inpaint-refine', 'models',
                             'ghost_1_256.onnx')
DOWNLOAD_URL = ('https://github.com/facefusion/facefusion-assets/releases/'
                'download/models-3.0.0/ghost_1_256.onnx')
SIBLINGS = [
    ('arcface_w600k_r50.onnx', 'models-3.0.0', 174388474,
     'buffalo_l recognition embedding (license: verify InsightFace terms at landing)'),
    ('arcface_converter_ghost.onnx', 'models-3.0.0', 20993559,
     'embedding-space converter for GHOST'),
    ('ghost_2_256.onnx', 'models-3.0.0', 738727769, 'ai-forever, Apache-2.0 (alt)'),
    ('ghost_3_256.onnx', 'models-3.0.0', 855514631, 'ai-forever, Apache-2.0 (alt)'),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description='GHOST reserve protocol stage-0 probe (no swap performed)')
    ap.add_argument('--model', default=DEFAULT_MODEL, help='path to ghost_*.onnx weights')
    args = ap.parse_args()

    if not os.path.exists(args.model):
        print(f'[ghost-probe] STAGE0 STOP: weights absent: {args.model}')
        print('[ghost-probe] Owner-download (browser, release-assets host is '
              'unreachable from the sandbox):')
        print(f'  main: {DOWNLOAD_URL}')
        print('        ghost_1_256.onnx, 514,902,950 bytes, ai-forever, Apache-2.0')
        for name, tag, size, note in SIBLINGS:
            print(f'  sibling: https://github.com/facefusion/facefusion-assets/'
                  f'releases/download/{tag}/{name} ({size} B, {note})')
        print('[ghost-probe] After landing: sha256sum the file, record it in '
              'the runbook, then re-run this probe.')
        return 2

    size = os.path.getsize(args.model)
    print(f'[ghost-probe] model={args.model} size={size} sha256={sha256(args.model)}')
    import onnxruntime as ort
    sess = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    in_dims = []
    for i in sess.get_inputs():
        print(f'[ghost-probe] IN {i.name} shape={i.shape} type={i.type}')
        in_dims += [d for d in i.shape if isinstance(d, int)]
    for o in sess.get_outputs():
        print(f'[ghost-probe] OUT {o.name} shape={o.shape} type={o.type}')
    try:
        import onnx
        m = onnx.load(args.model, load_external_data=False)
        print('[ghost-probe] opsets=', {oi.domain or 'ai.onnx': oi.version
                                        for oi in m.opset_import})
    except Exception as e:  # onnx pkg optional in probe env
        print(f'[ghost-probe] opsets=unverified ({type(e).__name__})')

    if 112 in in_dims and 256 not in in_dims:
        print('[ghost-probe] CONTRACT MISMATCH: 112-class inputs and no 256 dim — '
              'this does not look like a GHOST 256 generator (wrong file?). '
              'Stage-0 stops; do not wire a swap against this contract.')
        return 3
    print('[ghost-probe] STAGE0 ONLY: contract dumped. The full GHOST chain '
          '(detector landmarks -> w600k_r50 embedding -> converter_ghost -> '
          'generator at 256 with 2x tile upscale -> inverse warp -> locked '
          'in-oval paste -> unchanged cutout/seater/gate) is wired and tested '
          'only after the real weights land. See GHOST_RESERVE_PROTOCOL.txt.')
    return 3


if __name__ == '__main__':
    sys.exit(main())
