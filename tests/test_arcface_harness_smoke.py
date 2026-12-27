"""Constructor smoke test for arcface_calibrate.ArcFace on a fake tiny ONNX graph.

Exercises the with-weights init path (session creation order, contract
asserts, embed_aligned) that BLOCKED-mode smoke cannot reach — the
v7 latent bug (self.sess referenced before assignment) lived exactly
there. SCOPE LIMIT: the fake graph is float plumbing only. It does NOT
exercise quantized nodes (QLinear*/scales/zero-points), borderline
alignment crops, or the real arcfaceresnet100-11-int8 output
semantics. "Exercised" means constructor+contract+embed plumbing —
never int8 readiness; probe table and genuine/impostor tails on the
real weights remain mandatory. Skipped honestly when cv2/mediapipe/onnxruntime/onnx are
unavailable (bare CI runner). The fake graph mirrors the pinned
contract: opset 11, float input [1,3,112,112], output [1,512].
This is a harness test only — it never touches canon finals.
"""
import importlib.util
import os
import tempfile
import unittest


def _deps_ok():
    return all(importlib.util.find_spec(m)
               for m in ('cv2', 'mediapipe', 'onnxruntime', 'onnx'))


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build_fake_onnx(path):
    import numpy as np
    import onnx
    from onnx import helper, TensorProto
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((147, 512)) * 0.05).astype(np.float32)
    b = rng.standard_normal((512,)).astype(np.float32) * 0.05
    inits = [helper.make_tensor('W', TensorProto.FLOAT, [147, 512],
                                W.tobytes(), raw=True),
             helper.make_tensor('B', TensorProto.FLOAT, [512],
                                b.tobytes(), raw=True)]
    nodes = [
        helper.make_node('AveragePool', ['X'], ['P'],
                         kernel_shape=[16, 16], strides=[16, 16]),
        helper.make_node('Flatten', ['P'], ['F'], axis=1),
        helper.make_node('Gemm', ['F', 'W', 'B'], ['Y']),
    ]
    graph = helper.make_graph(
        nodes, 'fake-harness-graph',
        [helper.make_tensor_value_info('X', TensorProto.FLOAT,
                                       [1, 3, 112, 112])],
        [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 512])],
        initializer=inits)
    model = helper.make_model(
        graph, producer_name='arcface-harness-smoke-test',
        opset_imports=[helper.make_opsetid('', 11)])
    onnx.save(model, path)


@unittest.skipUnless(_deps_ok(),
                     'needs cv2/mediapipe/onnxruntime/onnx (setup_env.sh)')
class TestArcFaceConstructorSmoke(unittest.TestCase):
    def setUp(self):
        # Reporting discipline (pre-registered): local runtime-executed
        # results must never be merged with CI skipUnless skips in
        # reports — this line is the marker to quote.
        print('[arcface-test] TEST_MODE=runtime-executed (deps present '
              'in this runner)')

    def test_constructor_contract_and_embed(self):
        import cv2
        import numpy as np
        harness_path = os.path.join(
            REPO, 'skills', 'castle-inpaint-refine', 'scripts',
            'arcface_calibrate.py')
        spec = importlib.util.spec_from_file_location(
            'arcface_calibrate', harness_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, 'fake.onnx')
            _build_fake_onnx(fake)
            mod.MODEL = fake
            arc = mod.ArcFace()  # exercises sess-init order + asserts
            self.assertEqual(arc.sess.get_providers(),
                             ['CPUExecutionProvider'])
            self.assertEqual(
                arc.manifest_info['providers'], ['CPUExecutionProvider'])
            self.assertEqual(arc.manifest_info['opsets'], {'ai.onnx': 11})

            img = cv2.imread(os.path.join(
                REPO, 'faces_input', 'new_20261226', 'person_06.png'))
            self.assertIsNotNone(img)
            face, why = mod.align112(img)
            self.assertEqual(why, 'OK')
            self.assertIsNotNone(face)
            e = arc.embed_aligned(face, ('RGB', 127.5, False))
            self.assertEqual(e.shape, (512,))
            self.assertTrue(np.all(np.isfinite(e)))


if __name__ == '__main__':
    unittest.main()
