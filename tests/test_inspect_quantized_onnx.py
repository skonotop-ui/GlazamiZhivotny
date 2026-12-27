"""Regression tests for tools/inspect_quantized_onnx.py pairing heuristics.

Synthetic tiny graphs only (no real weights needed):
 (a) int tensors WITHOUT any '*quantized*' substring and without scale/zp
     partners must NOT be dequantized against themselves (self-match via
     no-op str.replace candidates) — the c != name regression barrier.
 (b) scalar (shape ()) scale/zp tensors pair and dequantize correctly,
     and an unrelated *_zero_point decoy is never picked up as zp.
 (c) an empty (size==0) scale tensor is listed as EMPTY, not crashed on.
Skipped honestly when onnx/numpy are unavailable (bare CI runner).
"""
import contextlib
import importlib.util
import io
import os
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_inspector():
    path = os.path.join(REPO, 'tools', 'inspect_quantized_onnx.py')
    spec = importlib.util.spec_from_file_location('inspect_quantized_onnx', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save_graph(path, initializers):
    import onnx
    from onnx import helper, TensorProto
    graph = helper.make_graph(
        [helper.make_node('Identity', ['X'], ['Y'], name='id0')],
        'tiny-inspect-test',
        [helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 2])],
        initializer=initializers)
    model = helper.make_model(graph, producer_name='inspect-test',
                              opset_imports=[helper.make_opsetid('', 11)])
    onnx.save(model, path)


def _run_inspect(mod, path, dequant):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.inspect_onnx(path, dequantize_weights=dequant)
    return buf.getvalue()


def _dequant_section(out):
    return out.split('Dequantizing matching static initializers', 1)[1] \
        if 'Dequantizing matching static initializers' in out else ''


@unittest.skipUnless(all(__import__('importlib.util').util.find_spec(m)
                         for m in ('onnx', 'numpy')),
                     'needs onnx/numpy (setup_env.sh)')
class TestInspectQuantizedOnnx(unittest.TestCase):

    def test_no_self_match_without_quantized_substring(self):
        import numpy as np
        import onnx
        from onnx import helper, TensorProto
        mod = _load_inspector()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'noself.onnx')
            _save_graph(p, [
                helper.make_tensor('W_zero_point', TensorProto.UINT8, [], [128]),
                helper.make_tensor('raw_int', TensorProto.INT32, [2, 2],
                                   np.array([[1, 2], [3, 4]], dtype=np.int32).tobytes(),
                                   raw=True),
            ])
            out = _run_inspect(mod, p, dequant=True)
        sec = _dequant_section(out)
        self.assertIn('Dequantizing matching', out)
        self.assertNotIn('raw_int', sec)
        self.assertNotIn('W_zero_point:', sec)

    def test_scalar_pairing_and_decoy_zp_not_picked(self):
        import numpy as np
        import onnx
        from onnx import helper, TensorProto
        mod = _load_inspector()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'scalar.onnx')
            _save_graph(p, [
                helper.make_tensor('A_quantized', TensorProto.UINT8, [2, 2],
                                   np.array([[10, 20], [30, 40]], dtype=np.uint8).tobytes(),
                                   raw=True),
                helper.make_tensor('A_scale', TensorProto.FLOAT, [], [0.5]),
                helper.make_tensor('B_zero_point', TensorProto.UINT8, [], [7]),
            ])
            out = _run_inspect(mod, p, dequant=True)
        sec = _dequant_section(out)
        # scalar scale pairs; zp must be NONE (decoy B_zero_point not picked):
        # (q - 0) * 0.5 -> min=5 max=20
        self.assertIn('A_quantized [scale=A_scale, zp=NONE]', sec)
        self.assertIn('[min=5, max=20', sec)
        self.assertNotIn('B_zero_point:', sec)

    def test_empty_scale_listed_not_crashed(self):
        import onnx
        from onnx import helper, TensorProto
        mod = _load_inspector()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'empty.onnx')
            _save_graph(p, [
                helper.make_tensor('empty_scale', TensorProto.FLOAT, [0], b''),
            ])
            out = _run_inspect(mod, p, dequant=False)
        self.assertIn('EMPTY', out)


if __name__ == '__main__':
    unittest.main()
