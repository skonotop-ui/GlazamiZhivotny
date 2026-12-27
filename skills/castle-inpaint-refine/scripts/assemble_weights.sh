#!/usr/bin/env bash
# Assemble ArcFace weights from user-delivered parts with sha gates.
#
# Protocol (pre-registered 2026-12-26, user audit):
#  - Manifest: sha256sum-format lines "HASH  FILENAME", one per part,
#    in concatenation order. Expected total size is fixed below.
#  - HARD ABORT WITH CLEANUP: any failure (missing/extra part,
#    per-part sha mismatch, size mismatch, assembled sha256 !=
#    publisher oid) removes the whole workdir and exits nonzero.
#    Assembly from an incomplete set is FORBIDDEN; the destination
#    file is written only after ALL checks pass (atomic move from
#    the workdir), so a stale partial tail can never survive an
#    abort or stick to the next attempt.
#  - User originals in the parts dir are never modified/deleted;
#    only the temporary assembly workdir is cleaned.
#
# Usage: assemble_weights.sh <parts_dir> <manifest.sha256> [dest]
set -u
EXPECTED_SHA=c625ca68a422418c48aa84f73341337e0a92b111f327909005d1eec07c95f936
EXPECTED_SIZE=65764892
PARTS_DIR="${1:-}"; MANIFEST="${2:-}"; DEST="${3:-}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
[ -z "$DEST" ] && DEST="$ROOT/skills/castle-inpaint-refine/models/arcfaceresnet100-11-int8.onnx"
WORK=""
fail(){ echo "[assemble] ABORT: $*"; [ -n "$WORK" ] && rm -rf "$WORK"; exit 1; }
[ -n "$PARTS_DIR" ] && [ -n "$MANIFEST" ] || fail "usage: assemble_weights.sh <parts_dir> <manifest.sha256> [dest]"
[ -d "$PARTS_DIR" ] || fail "parts dir absent: $PARTS_DIR"
[ -f "$MANIFEST" ] || fail "manifest absent: $MANIFEST"
# TTL sweep: remove stale OWN dirs (>24h) unless their recorded PID is
# alive (clock skew / long-running assembly in shared /tmp safe).
for _d in /tmp/weights_assembly.*; do
  _why=""; _pid=""
  [ -d "$_d" ] || continue
  [ -n "$(find "$_d" -maxdepth 0 -mmin +1440 2>/dev/null)" ] || continue
  if [ ! -f "$_d/pid" ]; then _why=NO_PIDFILE
  else
    _pid="$(cat "$_d/pid" 2>/dev/null || echo '')"
    [ -n "$_pid" ] || _why=PID_UNREADABLE
  fi
  if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
    echo "[assemble] sweep skip (live pid $_pid): $_d"; continue
  fi
  echo "[assemble] sweep remove (${_why:-DEAD_PID} pid=${_pid:-}): $_d"
  rm -rf "$_d" || echo "[assemble] WARN sweep remove failed: $_d" >&2
done
WORK="$(mktemp -d /tmp/weights_assembly.XXXXXX)"
echo "$$" > "$WORK/pid"
# Cleanup guard: preserve the original exit code; unique mktemp dir
# means even SIGKILL (untrappable) cannot collide with the next attempt.
trap 'rc=$?; if [ -n "${WORK:-}" ] && [ -d "$WORK" ]; then rm -rf "$WORK" || echo "[assemble] WARN cleanup failed: workdir $WORK still present (rc=$rc preserved)" >&2; fi; exit "$rc"' EXIT
echo "[assemble] workdir=$WORK dest=$DEST"
NMAN=$(grep -c . "$MANIFEST" || true)
NFILES=$(find "$PARTS_DIR" -maxdepth 1 -type f | wc -l)
[ "$NMAN" -eq "$NFILES" ] || fail "part count mismatch manifest=$NMAN files=$NFILES (incomplete or extra delivery)"
(cd "$PARTS_DIR" && sha256sum -c "$MANIFEST" --quiet) || fail "per-part sha256 verification failed"
: > "$WORK/assembled.bin"
while read -r _hash fname; do
  [ -n "$fname" ] || continue
  cat "$PARTS_DIR/$fname" >> "$WORK/assembled.bin" || fail "concat failed at $fname"
done < "$MANIFEST"
SIZE=$(stat -c%s "$WORK/assembled.bin")
[ "$SIZE" -eq "$EXPECTED_SIZE" ] || fail "assembled size $SIZE != expected $EXPECTED_SIZE"
SHA=$(sha256sum "$WORK/assembled.bin" | awk '{print $1}')
[ "$SHA" = "$EXPECTED_SHA" ] || fail "assembled sha256 $SHA != publisher oid (truncation/permutation/corruption)"
mkdir -p "$(dirname "$DEST")"
mv "$WORK/assembled.bin" "$DEST"
rm -rf "$WORK" || echo "[assemble] WARN cleanup failed after success: $WORK" >&2
echo "[assemble] OK sha256=$SHA -> $DEST"
