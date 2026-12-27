#!/usr/bin/env python3
"""Regression tests for arcface_gate extraction guardrail + channel order.

Audit findings pinned here (2026-12-27):
1. roi_verdict fail-closed bounds: correct locks measured
   dist/eye_dist 0.48-0.63; observed neighbour locks were ~2.2x
   eye_dist (192px / 89.5px). Pure-logic tests, no model needed
   beyond importability of the gate module.
2. Channel-order sensitivity on a REAL crop with the REAL weights:
   the calibration probe picked ('BGR', 'range255') over RGB on a
   tail-margin tie-break at equal J=1.000 — a tie-break, not proof
   of channel superiority. What must NOT regress silently is the
   preprocessing itself: (a) BGR-vs-RGB embeddings of the same face
   must differ materially (measured cross-cos .960 p01 / .952 p02,
   i.e. the orders are distinguishable pipelines, not aliases);
   (b) genuine cosine under the calibrated cfg stays in its
   measured band (p01 BGR/range255 = 0.686, measured 2026-12-27 on
   ORT 1.19.2, this host); (c) an impostor anchor stays far below
   the 0.358 threshold (measured 0.046) — a collapse regression
   (e.g. pre-scaled input again) trips (b) and (c) immediately.

Real-weights tests are runtime-executed only (TEST_MODE=
runtime-executed, weights present, deps importable) and skip in
bare CI — never merged with skipped results.
"""
import importlib.util
import os
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import cv2  # noqa: F401
    import mediapipe  # noqa: F401
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

WEIGHTS = os.path.join(
    REPO, 'skills', 'castle-inpaint-refine', 'models',
    'arcfaceresnet100-11-int8.onnx')
RUN_REAL = HAVE_DEPS and os.path.exists(WEIGHTS) \
    and os.environ.get('TEST_MODE') == 'runtime-executed'

gate = None
if HAVE_DEPS:
    _spec = importlib.util.spec_from_file_location(
        'arcface_gate',
        os.path.join(REPO, 'skills', 'castle-inpaint-refine',
                     'scripts', 'arcface_gate.py'))
    gate = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(gate)


@unittest.skipUnless(HAVE_DEPS, 'needs cv2/mediapipe/onnxruntime/onnx')
class TestRoiVerdict(unittest.TestCase):
    def test_correct_lock_ok(self):
        # p02 measured: dist 50.4, eye 89.5, second 182.9
        self.assertEqual(gate.roi_verdict(50.4, 89.5, 182.9), 'OK')
        self.assertEqual(gate.roi_verdict(38.5, 79.9, None), 'OK')

    def test_neighbour_lock_low_conf(self):
        # observed wrong locks: 192px and 158px from slot centre
        self.assertEqual(gate.roi_verdict(192.0, 89.5, None),
                         'LOW_CONF_ROI')
        self.assertEqual(gate.roi_verdict(158.0, 69.8, None),
                         'LOW_CONF_ROI')

    def test_ratio_boundary(self):
        self.assertEqual(gate.roi_verdict(80.0, 80.0, None), 'OK')
        self.assertEqual(gate.roi_verdict(80.1, 80.0, None),
                         'LOW_CONF_ROI')

    def test_ambiguous_second_face(self):
        # second within dist + 0.5*eye -> AMBIGUOUS; beyond -> OK
        self.assertEqual(gate.roi_verdict(40.0, 80.0, 79.0), 'AMBIGUOUS')
        self.assertEqual(gate.roi_verdict(40.0, 80.0, 81.0), 'OK')

    def test_missing_measurements_fail_closed(self):
        self.assertEqual(gate.roi_verdict(None, 80.0), 'LOW_CONF_ROI')
        self.assertEqual(gate.roi_verdict(10.0, 0.0), 'LOW_CONF_ROI')
        self.assertEqual(gate.roi_verdict(10.0, None), 'LOW_CONF_ROI')


@unittest.skipUnless(RUN_REAL, 'real-weights channel test: needs deps + '
                     'weights + TEST_MODE=runtime-executed')
class TestChannelSensitivityReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = gate.cal
        cls.arc = cls.cal.ArcFace()
        cls.al = {}
        for n in (1, 2):
            raw, why = cls.cal.align112(
                cv2.imread(os.path.join(cls.cal.UP,
                                        f'person_{n:02d}.png')))
            assert raw is not None, (n, why)
            gen, why = cls.cal.align112(
                cv2.imread(cls.cal.gen_path(n)))
            assert gen is not None, (n, why)
            cls.al[n] = (raw, gen)

    def _emb(self, crop, order):
        return self.arc.embed_aligned(crop, (order, 'range255'))

    def test_channel_order_changes_embedding(self):
        raw1, _ = self.al[1]
        e_bgr = self._emb(raw1, 'BGR')
        e_rgb = self._emb(raw1, 'RGB')
        cross = float(e_bgr @ e_rgb)
        self.assertLess(cross, 0.999,
                        f'BGR/RGB embeddings aliased: cos={cross:.3f}')

    def test_genuine_band_and_impostor_anchor(self):
        raw1, gen1 = self.al[1]
        _, gen2 = self.al[2]
        g = self.cal.cos(self._emb(raw1, 'BGR'), self._emb(gen1, 'BGR'))
        self.assertTrue(0.636 <= g <= 0.736,
                        f'p01 genuine BGR/range255 = {g:.3f}, '
                        'measured anchor 0.686 ± 0.05')
        imp = self.cal.cos(self._emb(raw1, 'BGR'),
                           self._emb(gen2, 'BGR'))
        self.assertLess(imp, gate.THR_ARC,
                        f'impostor anchor {imp:.3f} >= THR_ARC '
                        f'{gate.THR_ARC}')


if __name__ == '__main__':
    unittest.main()
