#!/bin/sh
# Собирает audit/v313_bundle.zip — автономный пакет для независимой проверки.
# Архив не коммитится: он целиком собирается из отслеживаемых файлов.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
mkdir -p "$TMP/b/results_v31"
cp "$ROOT"/audit/pyramid_model_v31.py "$ROOT"/audit/verify_v31.py \
   "$ROOT"/audit/compare_versions.py "$ROOT"/audit/compare_manifest.py \
   "$ROOT"/audit/factorial_v31.py "$TMP/b/"
cp "$ROOT"/audit/results_v31/* "$TMP/b/results_v31/"
cp "$ROOT"/audit/REPRO.md "$TMP/b/REPRO.md"
( cd "$TMP/b" && sha256sum pyramid_model_v31.py verify_v31.py \
    compare_versions.py compare_manifest.py factorial_v31.py results_v31/* > SHA256SUMS )
python3 - "$TMP/b" "$ROOT/audit/v313_bundle.zip" <<'PY'
import os, sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(src):
        for f in sorted(files):
            p = os.path.join(root, f)
            info = zipfile.ZipInfo(os.path.relpath(p, src), (2026, 12, 7, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, open(p, "rb").read())
PY
rm -rf "$TMP"
sha256sum "$ROOT/audit/v313_bundle.zip"
