#!/usr/bin/env python3
"""Regression tests for arcface_gate extraction guardrail + channel order.

Route B update (2026-12-28): real-weights anchors below are for the
pinned w600k_mbf model under cfg ('RGB', 'm127.5'), thr 0.376
(calibration run 20261228T225712Z_7695); Route A anchors (int8 model,
BGR/range255, thr 0.358) are superseded and not comparable.

Audit findings pinned here (2026-12-27):
1. roi_verdict fail-closed bounds: correct locks measured
   dist/eye_dist 0.48-0.63; observed neighbour locks were ~2.2x
   eye_dist (192px / 89.5px). Pure-logic tests, no model needed
   beyond importability of the gate module.
2. Channel-order sensitivity on a REAL crop with the REAL weights:
   the calibration probe picked ('RGB', 'm127.5') over BGR on a
   tail-margin tie-break at equal J=1.000 — a tie-break, not proof
   of channel superiority. What must NOT regress silently is the
   preprocessing itself: (a) BGR-vs-RGB embeddings of the same face
   must differ materially but stay related (measured cross-cos .949
   p01 (Route B probe, m127.5); two-sided band — a collapse regression drives
   cross-cos to ~1.0, measured unit-config impostor max was 1.000,
   and identical pipelines give exactly 1.0); (b) genuine cosine
   under the calibrated cfg stays in a WIDE band around its anchor
   (p01 RGB/m127.5 = 0.655 ± 0.10, measured 2026-12-27 on ORT
   1.19.2, this host — cross-host BLAS/int8-kernel variance is
   unmeasured, so a narrow band would false-red); (c) an impostor
   anchor stays far below the 0.376 threshold with a tight bound
   (measured 0.055, bound 0.20) — this is the load-bearing collapse
   tripwire: wrong scaling again would push impostors toward genuine levels
   (range255 impostor max .958 measured in the Route B probe).
   A zero_point/scale preprocessing break that preserved channel
   order would move (b) and (c); (a) alone would not catch it —
   which is why all three are asserted together.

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
    'w600k_mbf.onnx')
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

    def test_quad_label_blocked_ref(self):
        # p09: explicit BLOCKED state wins over any cosines/verdict
        self.assertEqual(
            gate.quad_label(9, 'OK', 0.9, 0.99), 'BLOCKED_NO_CLEAN_REF')
        self.assertEqual(
            gate.quad_label(9, 'LOW_CONF_ROI', None, None),
            'BLOCKED_NO_CLEAN_REF')

    def test_quad_label_verdict_override_and_quadrants(self):
        self.assertEqual(gate.quad_label(2, 'LOW_CONF_ROI', 0.7, 0.98),
                         'LOW_CONF_ROI')  # never A+ on rejected ROI
        self.assertEqual(gate.quad_label(2, 'AMBIGUOUS', 0.7, 0.98),
                         'AMBIGUOUS')
        self.assertEqual(gate.quad_label(1, 'OK', 0.678, 0.971), 'A+D+')
        self.assertEqual(gate.quad_label(1, 'OK', 0.2, 0.99), 'A-D+')
        self.assertEqual(gate.quad_label(1, 'OK', 0.7, None), 'A+D?')
        self.assertEqual(gate.quad_label(1, 'OK', None, None), 'A?D?')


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
        return self.arc.embed_aligned(crop, (order, 'm127.5'))

    def test_channel_order_changes_embedding(self):
        raw1, _ = self.al[1]
        e_bgr = self._emb(raw1, 'BGR')
        e_rgb = self._emb(raw1, 'RGB')
        cross = float(e_bgr @ e_rgb)
        # two-sided: aliasing (identical pipelines) -> 1.0; collapse
        # regression (both orders squashed to one direction) -> ~1.0;
        # healthy measured value 0.949 (p01, Route B)
        self.assertTrue(0.85 < cross < 0.999,
                        f'BGR/RGB cross-cos out of band: {cross:.3f}')

    def test_genuine_band_and_impostor_anchor(self):
        raw1, gen1 = self.al[1]
        _, gen2 = self.al[2]
        g = self.cal.cos(self._emb(raw1, 'RGB'), self._emb(gen1, 'RGB'))
        self.assertTrue(0.555 <= g <= 0.755,
                        f'p01 genuine RGB/m127.5 = {g:.3f}, '
                        'measured anchor 0.655 ± 0.10 (wide: cross-host '
                        'int8/BLAS variance unmeasured)')
        imp = self.cal.cos(self._emb(raw1, 'RGB'),
                           self._emb(gen2, 'RGB'))
        self.assertLess(imp, 0.20,
                        f'impostor anchor {imp:.3f} >= 0.20 '
                        f'(measured 0.055; collapse trips here first)')

    def test_roi_single_source_contract(self):
        # face_tools.roi_faces is the ONE enumeration/winner contract:
        # mesh_roi's winner and the gate's (dist, second) must be
        # faces[0] / faces[1] of that same list on a crowded crop —
        # a re-forked mirror in either place fails this behaviorally.
        final = cv2.imread(os.path.join(
            REPO, 'faces_output', 'masterpiece_hall_costumed_2x.jpg'))
        if final is None:
            self.skipTest('canon photo removed by owner (2026-12-29)')
        slotf = final.shape[1] / 1792.0
        s = next(x for x in gate.srh.SLOTS if x[0] == 2)
        _, _fcx, _fcy, _fh = s[0], s[1], s[2], s[3]
        fcx, fcy = int(_fcx * slotf), int(_fcy * slotf)
        half = int(_fh * slotf * 1.3)
        _x0, _y0 = max(0, fcx - half), max(0, fcy - half)
        crop = final[_y0:fcy + half, _x0:fcx + half]
        centre = (fcx - _x0, fcy - _y0)
        faces = self.cal.ft.roi_faces(crop, centre[0], centre[1],
                                      _fh * slotf)
        self.assertGreaterEqual(len(faces), 2)  # crowded p02 crop
        _pts, info = self.cal.ft.mesh_roi(crop, centre[0], centre[1],
                                          _fh * slotf)
        self.assertEqual(info[0], faces[0][0])
        self.assertTrue(bool((info[2] == faces[0][2]).all()))
        _al, _why, roi_info = gate.align112_at(crop, centre,
                                               _fh * slotf)
        self.assertEqual(roi_info[0], faces[0][0])
        self.assertEqual(roi_info[2], faces[1][0])


if __name__ == '__main__':
    unittest.main()
