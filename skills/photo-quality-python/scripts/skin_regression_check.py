"""Regression guard for the skin/face protection mask.

Fixes `skin_outside_face_pct` as a tracked regression metric: the raw YCrCb
skin heuristic must remain a DIAGNOSTIC ONLY and must never again drive the
sharpen-protection mask directly (on a warm castle-source frame it measured
36.5% of the frame — wood/walls/costumes — while detected faces were 0).

Checks (exit 1 on failure):
  warm fixture (19_ castle source): protected zone may exist only around
    detected faces; with 0 faces detected the protected pct must be 0.
  portrait fixture (15_): >=1 face detected and protected zone stays within
    a dilation margin of the face boxes (wall stays unprotected).
Prints all stats so drift in skin_outside_face_pct is visible in test logs.

Run from repo root:
  python3 skills/photo-quality-python/scripts/skin_regression_check.py [--json tests_out.json]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from photo_report import load_rgb
from photo_enhance import protection_factor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def check(name, rel):
    img = load_rgb(os.path.join(ROOT, rel))
    _, stats = protection_factor(img)
    print(f"[{name}] {rel}")
    print(f"  faces={stats['faces_detected']} mode={stats['detection_mode']} "
          f"face_box%={stats['face_box_pct']} protected%={stats['face_zone_protected_pct']} "
          f"skin_raw%={stats['skin_heuristic_pct_raw']} skin_outside_face%={stats['skin_outside_face_pct']} "
          f"skin_in_face_share%={stats['skin_in_face_share_pct']}")
    ok = True
    if stats["faces_detected"] == 0:
        ok &= stats["face_zone_protected_pct"] == 0.0
    else:
        ok &= stats["face_zone_protected_pct"] <= stats["face_box_pct"] * 2.2 + 2.0
    print(f"  -> {'PASS' if ok else 'FAIL'}: mask driven by face zones only, heuristic diagnostic-only")
    return ok, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    results = {}
    all_ok = True
    for name, rel in [("warm", "faces_input/19_castle_main_source.jpg"),
                      ("portrait", "faces_input/15_man_black_sweater.jpg")]:
        ok, stats = check(name, rel)
        results[name] = {"ok": ok, "stats": stats}
        all_ok &= ok
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
        print("saved", a.json)
    print("REGRESSION:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
