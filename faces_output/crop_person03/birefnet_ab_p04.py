#!/usr/bin/env python3
"""A/B for p04 bust cutout: current selfie_mask alpha vs BiRefNet alpha.

BiRefNet ONNX inference replicates danielgatis/rembg's BiRefNetGeneral
session exactly (normalize: PIL LANCZOS resize to 1024x1024, lookup-table
normalization with ImageNet mean/std divided by the image max — rembg's
quirk — sigmoid, stretch_probabilities with MIN_SUBJECT_PROBABILITY=0.1,
LANCZOS resize back). No rembg dependency; needs onnxruntime + PIL.

The BiRefNet alpha is then fed through the IDENTICAL downstream of
build_masterpiece.bust_cutout (monkeypatched ft.selfie_mask), so the
comparison is apples-to-apples with the canon pipeline. Also saves the
raw soft alpha composites for inspection bypassing the closing step.

Model weights (GitHub release assets; ~973 MB general / ~224 MB lite):
  general: https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx
           md5 7a35a0141cbbc80de11d9c9a28f52697
  lite:    https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx
           md5 4fab47adc4ff364be1713e97b7e66334
Place the file at /tmp/models_birefnet/ (or pass --model PATH) and run:
  PYTHONPATH=/tmp/pylibs:/tmp/idpkgs python3 \
    faces_output/crop_person03/birefnet_ab_p04.py
Note: in the Arena sandbox the release-assets host is blocked (curl 35);
download on a machine with normal GitHub access.
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, 'skills/castle-banquet-uploads/scripts')
import cv2
import numpy as np
from PIL import Image

import face_tools as ft
import build_masterpiece as bm

SRC = 'faces_input/new_20261226/person_04_regen1500.jpg'
CANDIDATES = [
    '/tmp/models_birefnet/BiRefNet-general-epoch_244.onnx',
    '/tmp/models_birefnet/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx',
]
MD5 = {
    'BiRefNet-general-epoch_244.onnx': '7a35a0141cbbc80de11d9c9a28f52697',
    'BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx': '4fab47adc4ff364be1713e97b7e66334',
}
MIN_SUBJECT_PROBABILITY = 0.1  # rembg sessions/base.py


def birefnet_alpha(im_bgr, model_path):
    import onnxruntime as ort
    h0, w0 = im_bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)).convert('RGB')
    im = pil.resize((1024, 1024), Image.Resampling.LANCZOS)
    pixels = np.asarray(im)
    levels = np.arange(256, dtype=np.float64) / max(pixels.max(), 1e-6)
    tensor = np.empty((1, 3, im.height, im.width), dtype=np.float32)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    for c in range(3):
        lookup = ((levels - mean[c]) / std[c]).astype(np.float32)
        tensor[0, c] = lookup[pixels[:, :, c]]
    sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    iname = sess.get_inputs()[0].name
    outs = sess.run(None, {iname: tensor})
    pred = 1 / (1 + np.exp(-outs[0][:, 0, :, :]))  # sigmoid, rembg-style
    ma, mi = float(pred.max()), float(pred.min())
    if not (mi >= 0 and ma < MIN_SUBJECT_PROBABILITY):
        pred = (pred - mi) / (ma - mi)  # stretch_probabilities
    mask = Image.fromarray((np.squeeze(pred) * 255).astype('uint8'), mode='L')
    mask = mask.resize((w0, h0), Image.Resampling.LANCZOS)
    return np.asarray(mask).astype(np.float32) / 255.0


def metrics(m, name):
    a = m.astype(np.float32) / 255.0
    m05 = (m > 127).astype(np.uint8)
    semi = float(np.mean((a > 0.05) & (a < 0.95)))
    dil15 = cv2.dilate(m05, np.ones((31, 31), np.uint8))
    dil3 = cv2.dilate(m05, np.ones((7, 7), np.uint8))
    outer = (dil15 > 0) & (dil3 == 0)
    ero15 = cv2.erode(m05, np.ones((31, 31), np.uint8))
    ero3 = cv2.erode(m05, np.ones((7, 7), np.uint8))
    inner = (ero3 > 0) & (ero15 == 0)
    print(f'{name}: semi_frac={semi:.4f} outer_halo_alpha={a[outer].mean():.4f} '
          f'inner_eaten={1 - a[inner].mean():.4f} fg_frac(>0.5)={np.mean(a > 0.5):.4f}')


def tile(im, title):
    s = np.full((34, im.shape[1], 3), 30, np.uint8)
    cv2.putText(s, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return np.vstack([s, im])


def composite(im, alpha):
    a = alpha[:, :, None].astype(np.float32)
    bg = np.full_like(im, 28)
    return np.clip(im * a + bg * (1 - a), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=None)
    ap.add_argument('--out-prefix', default='/tmp/cropwork/birefnet_p04')
    args = ap.parse_args()
    model = args.model or next((p for p in CANDIDATES if os.path.exists(p)), None)
    if model is None:
        print('BiRefNet ONNX not found. Expected one of:')
        for p in CANDIDATES:
            print(' ', p, 'md5', MD5[os.path.basename(p)])
        print('Download from https://github.com/danielgatis/rembg/releases/tag/v0.0.0')
        print('(in the Arena sandbox release-assets.githubusercontent.com is blocked: curl 35)')
        return 2
    want = MD5.get(os.path.basename(model))
    if want:
        got = hashlib.md5(open(model, 'rb').read()).hexdigest()
        print(f'model md5 {got} expected {want} match={got == want}')
        assert got == want
    im_full = cv2.imread(SRC)
    print('source', im_full.shape, 'model', model)
    alpha = birefnet_alpha(im_full, model)
    print(f'raw alpha range {alpha.min():.3f}..{alpha.max():.3f} mean={alpha.mean():.3f}')
    cv2.imwrite(args.out_prefix + '_alpha_raw.png', np.round(alpha * 255).astype(np.uint8))

    im0, m0 = bm.bust_cutout(4, side_dir=1)
    refined_u8 = np.round(alpha * 255).astype(np.uint8)
    orig = ft.selfie_mask
    ft.selfie_mask = lambda img: refined_u8
    try:
        im1, m1 = bm.bust_cutout(4, side_dir=1)
    finally:
        ft.selfie_mask = orig
    print('--- metrics on cutout alphas (identical downstream) ---')
    metrics(m0, 'selfie (current)')
    metrics(m1, 'BiRefNet')

    c0, c1 = composite(im0, m0.astype(np.float32) / 255), composite(im1, m1.astype(np.float32) / 255)
    H = max(c0.shape[0], c1.shape[0]); W = max(c0.shape[1], c1.shape[1])

    def pad(c):
        o = np.full((H, W, 3), 28, np.uint8)
        o[:c.shape[0], :c.shape[1]] = c
        return o

    sheet = np.hstack([tile(pad(c0), 'CURRENT selfie alpha'), tile(pad(c1), 'BiRefNet alpha')])
    cv2.imwrite(args.out_prefix + '_sheet_full.png', sheet)
    print('sheet', args.out_prefix + '_sheet_full.png', sheet.shape)
    # raw soft-alpha composite bypassing bust_cutout morphology (full source)
    raw_comp = composite(im_full, alpha)
    cv2.imwrite(args.out_prefix + '_raw_composite.png', raw_comp)
    print('raw composite saved')
    return 0


if __name__ == '__main__':
    sys.exit(main())
