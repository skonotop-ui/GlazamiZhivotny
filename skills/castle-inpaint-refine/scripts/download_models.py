#!/usr/bin/env python3
"""Download + verify the model weights for castle-inpaint-refine.

- LaMa ONNX (required): git clone the split-part repo from GitHub,
  concatenate, verify sha256 (refuses mismatch). Git-clone transport
  (codeload.github.com) works in restricted sandboxes where GitHub
  release-asset CDN (objects.githubusercontent.com) is blocked.
- buffalo_s ArcFace (optional): attempted via the release URL; if the
  CDN is blocked the script says so and continues —
  identity_embeddings.py falls back to MediaPipe geometry metrics
  (the operative embedding path is PyPI dlib wheels; see models/README).

Weights land in ../models/ (gitignored). Run from repo root:
  python3 skills/castle-inpaint-refine/scripts/download_models.py
"""
import hashlib, os, subprocess, sys, tempfile, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), 'models')
LAMA_NAME = 'lama_wfp16_dyn.onnx'
LAMA_SHA = '7bb5891e8b9a1628180d7ee5ca1278a9ea2729eee36ea67eb776af14fc1d53c2'
LAMA_REPO = 'https://github.com/vagenralexx/lama-onnx-fp16-dyn'
BUFFALO_URL = 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch_lama():
    dst = os.path.join(MODELS, LAMA_NAME)
    if os.path.exists(dst):
        if sha256(dst) == LAMA_SHA:
            print(f'[lama] present and sha256 OK: {dst}')
            return True
        print(f'[lama] present but sha256 MISMATCH — re-downloading: {dst}')
    os.makedirs(MODELS, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        repo = os.path.join(td, 'lama_repo')
        subprocess.run(['git', 'clone', '--depth', '1', LAMA_REPO, repo],
                       check=True, capture_output=True, text=True)
        parts = [os.path.join(repo, 'lama_wfp16_dyn.onnx.part00'),
                 os.path.join(repo, 'lama_wfp16_dyn.onnx.part01')]
        with open(dst, 'wb') as out:
            for p in parts:
                with open(p, 'rb') as f:
                    out.write(f.read())
    got = sha256(dst)
    if got != LAMA_SHA:
        print(f'[lama] REFUSED: sha256 {got} != expected {LAMA_SHA}', file=sys.stderr)
        os.remove(dst)
        return False
    size = os.path.getsize(dst)
    print(f'[lama] OK {size} bytes sha256 verified: {dst}')
    return True


def fetch_buffalo():
    dst_dir = os.path.join(MODELS, 'buffalo_s')
    if os.path.isdir(dst_dir):
        print(f'[buffalo_s] present: {dst_dir}')
        return True
    os.makedirs(MODELS, exist_ok=True)
    zpath = os.path.join(MODELS, 'buffalo_s.zip')
    try:
        urllib.request.urlretrieve(BUFFALO_URL, zpath)
    except Exception as e:  # release CDN blocked in restricted sandboxes
        print(f'[buffalo_s] download blocked/failed ({e.__class__.__name__}: {e}); '
              'identity_embeddings.py will use geometry metrics. In an unrestricted '
              'environment place buffalo_s/ here manually.')
        if os.path.exists(zpath):
            os.remove(zpath)
        return False
    with zipfile.ZipFile(zpath) as z:
        z.extractall(MODELS)
    os.remove(zpath)
    print(f'[buffalo_s] OK: {dst_dir}')
    return True


if __name__ == '__main__':
    ok_lama = fetch_lama()
    ok_buff = fetch_buffalo()
    print(f'[summary] lama={"OK" if ok_lama else "MISSING"} buffalo_s={"OK" if ok_buff else "optional-missing"}')
    sys.exit(0 if ok_lama else 1)
