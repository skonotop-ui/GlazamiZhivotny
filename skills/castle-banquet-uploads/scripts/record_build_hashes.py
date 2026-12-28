#!/usr/bin/env python3
"""Append canon build hashes to the defect log — computed, never transcribed.

v29 (user audit): the v28 defect-log entry carried stale hashes from an
intermediate build (06440411.../cc288acd... vs the shipped blob
717c5b28.../8420e58e...). This recorder exists so log hashes always come
from sha256sum over the FINAL files after the last rebuild step.

Usage (repo root, AFTER the full chain + gates, before commit):
  python3 skills/castle-banquet-uploads/scripts/record_build_hashes.py \
      "v29 label text" diag_resid/v20/v29/v29_far_grade.txt \
      diag_resid/v20/v29/v29_dlib_1x.txt diag_resid/v20/v29/v29_dlib_2x.txt

Appends one section to skills/castle-inpaint-refine/references/defect-log.md
with the sha256 of both finals (recomputed here) and the gate output
file paths, then prints the hashes so the caller can verify the log line
against a fresh `sha256sum` run. Run it exactly once per build, after
the final byte of the finals is written; any rebuild invalidates it.
"""
import hashlib
import os
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LOG = os.path.join(ROOT, 'skills', 'castle-inpaint-refine', 'references',
                   'defect-log.md')
FINALS = [
    ('1x', os.path.join(ROOT, 'faces_output',
                        'masterpiece_hall_costumed.jpg')),
    ('2x', os.path.join(ROOT, 'faces_output',
                        'masterpiece_hall_costumed_2x.jpg')),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else 'canon build'
    gates = sys.argv[2:]
    hashes = {}
    for tag, path in FINALS:
        assert os.path.exists(path), path
        hashes[tag] = sha256(path)
    date = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    parts = [f"## {date} — {label}\n"]
    parts.append(
        f"- Canon hashes computed by record_build_hashes.py over the final "
        f"files after the last rebuild (verify: sha256sum "
        f"faces_output/masterpiece_hall_costumed*.jpg): "
        f"1x sha256 `{hashes['1x']}`, 2x sha256 `{hashes['2x']}`.\n")
    if gates:
        parts.append(
            "- Gate outputs saved in-repo (not log-only): "
            + ', '.join(f"`{g}`" for g in gates) + ".\n")
    with open(LOG, 'a') as f:
        f.write('\n' + ''.join(parts))
    print(f"[record] 1x {hashes['1x']}")
    print(f"[record] 2x {hashes['2x']}")
    print(f"[record] appended to {LOG}")


if __name__ == '__main__':
    main()
