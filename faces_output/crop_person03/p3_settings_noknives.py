#!/usr/bin/env python3
"""polish_settings run with FG_KNIVES emptied (P3 D1 knife removal).

Imports the production polish_settings module and clears its FG_KNIVES
global before calling main(), so the settings blend (incl. deterministic
grain) is bit-identical to production except the two drawn FG knives
(blade/handle/shadow/rivets) are absent — underlying pixels are the
chain's own pre-knife pixels, no inpainting guesswork.
Usage: p3_settings_noknives.py IN.jpg SCALE OUT.jpg
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'skills', 'castle-banquet-uploads', 'scripts'))
import polish_settings as ps  # noqa: E402

ps.FG_KNIVES = []
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], sys.argv[3]]
ps.main()
print('[noknives] FG_KNIVES emptied for this run')
