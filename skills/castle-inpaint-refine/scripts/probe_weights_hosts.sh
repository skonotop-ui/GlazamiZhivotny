#!/usr/bin/env bash
# Transport diagnostics for the weights fetch (UNBLOCK #1).
# LIMIT: HEAD probes show reachability only (e.g. 405 on the LFS batch
# endpoint, which expects POST). They do NOT prove the real
# git-lfs POST batch + object download will succeed once egress
# opens; that is tested only by the actual pull + sha gate.
# Integrity is decided ONLY by the harness sha256+size gate on the
# downloaded file; this probe exists so a blocked/substituted redirect
# host LOCALIZES HERE (status per hop, content-type, redirects)
# instead of surfacing later as an opaque sha failure.
set -u
for url in \
  "https://github.com/onnx/models" \
  "https://github.com/onnx/models.git/info/lfs/objects/batch" \
  "https://objects.githubusercontent.com" \
  "https://cdn-lfs.githubusercontent.com" \
  "https://huggingface.co" ; do
  echo "== $url"
  curl -sIL -m 15 -o /dev/null -w 'final_code=%{http_code} content_type=%{content_type} redirects=%{num_redirects} url_effective=%{url_effective}\n' "$url" \
    || echo "curl_failed_exit=$?"
done
echo "[probe] 000/failure above = egress blocked at that stage; sha256 gate on the final file remains the integrity decision."
