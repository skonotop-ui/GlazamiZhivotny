#!/usr/bin/env python3
"""Deterministic p04 seat driver (rebuild chain, one scale per process).

seat_receding_hall parses OUT_SCALE from sys.argv[1] at import time, so this
driver REPLACES sys.argv with [prog, scale] BEFORE importing
p04_soft_candidate (which imports seat lazily inside run_seat). Usage:
  python3 rebuild_p04_seat.py <1|2> <out_path> [soft|prod]
soft = dispatch_soft_p04 (soft alpha for p04 only); prod = production
bust_cutout for all slots (control reseat). Always passes an explicit
out_path to seat_receding_hall.main — module default OUT (canon) is never
used. Prints sha256 of the result.
"""
import hashlib
import os
import sys

scale = sys.argv[1]
out_path = sys.argv[2]
soft = not (len(sys.argv) > 3 and sys.argv[3] == 'prod')
sys.argv = [sys.argv[0], scale]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import p04_soft_candidate as P  # noqa: E402

result = P.run_seat(os.path.abspath(out_path), use_soft=soft)
h = hashlib.sha256()
with open(result, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
print(f'[rebuild-seat] scale={scale} soft={soft} out={result}')
print(f'[rebuild-seat] sha256={h.hexdigest()}')
