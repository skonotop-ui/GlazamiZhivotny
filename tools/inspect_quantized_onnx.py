"""Static inspection of a quantized ONNX graph (added 2026-12-27).

Prints opset/node/initializer stats, scale & zero-point tensors, and a
QLinear/Quantize/Dequantize node sample; optionally best-effort
dequantizes static int initializers matched by naming heuristics.
STATIC GRAPH ONLY: this does not prove onnxruntime kernel placement
or int8 runtime semantics — the calibration probe table and
genuine/impostor tails on the run machine remain the arbiter.
"""

import argparse
from collections import Counter

import numpy as np
import onnx
from onnx import numpy_helper


def inspect_onnx(model_path: str, dequantize_weights: bool = False, top_k: int = 30) -> None:
    model = onnx.load(model_path, load_external_data=False)
    graph = model.graph

    # 1. Итоговая статистика по opset и типам узлов
    opsets = {(imp.domain or "ai.onnx"): imp.version for imp in model.opset_import}
    op_counts = Counter(f"{node.domain or 'ai.onnx'}:{node.op_type}" for node in graph.node)

    print(f"IR version: {model.ir_version} | Producer: {model.producer_name} {model.producer_version}")
    print(f"Opsets: {opsets}")
    print(f"Nodes: {len(graph.node)} | Initializers: {len(graph.initializer)}")
    print("\nTop operators:")
    for op, cnt in op_counts.most_common():
        print(f"  {op}: {cnt}")

    # 2. Сбор инициализаторов (веса, scale, zero_point)
    inits = {}
    for init in graph.initializer:
        try:
            arr = numpy_helper.to_array(init)
            inits[init.name] = arr
        except Exception as exc:
            print(f"  [WARN] Не удалось прочитать initializer {init.name}: {exc}")

    scales = {k: v for k, v in inits.items() if "scale" in k.lower()}
    zps = {k: v for k, v in inits.items() if "zero_point" in k.lower() or "zp" in k.lower()}

    print(f"\nScale tensors: {len(scales)} | Zero-point tensors: {len(zps)}")
    for name in list(scales.keys())[:top_k]:
        arr = scales[name]
        if arr.size:
            print(f"  SCALE {name}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6g}, max={arr.max():.6g}")
        else:
            print(f"  SCALE {name}: shape={arr.shape}, dtype={arr.dtype}, EMPTY")

    for name in list(zps.keys())[:top_k]:
        arr = zps[name]
        print(f"  ZP    {name}: shape={arr.shape}, dtype={arr.dtype}, unique={np.unique(arr)[:10]}")

    # 3. Связка QuantizeLinear / DequantizeLinear / QLinear* с параметрами
    print("\nQuantized / QLinear nodes sample:")
    shown = 0
    for node in graph.node:
        if node.op_type.startswith("QLinear") or node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            print(f"  {node.name or '<unnamed>'} [{node.op_type}] inputs={list(node.input)} -> outputs={list(node.output)}")
            shown += 1
            if shown >= top_k:
                break

    # 4. Опциональное деквантование статических весов по парам (q_name, scale_name, zp_name)
    if dequantize_weights:
        print("\nDequantizing matching static initializers (best-effort):")
        deq_count = 0
        for name, q_arr in inits.items():
            if q_arr.dtype not in (np.int8, np.uint8, np.int16, np.uint16, np.int32):
                continue

            # Типовые суффиксы для onnx.quantize / ORT QDQ
            candidates_scale = [
                name.replace("_quantized", "_scale"),
                name + "_scale",
                name.replace("quantized", "scale"),
            ]
            candidates_zp = [
                name.replace("_quantized", "_zero_point"),
                name + "_zero_point",
                name.replace("quantized", "zero_point"),
            ]

            scale_name = next((c for c in candidates_scale if c in inits and c != name), None)
            if scale_name is None:
                continue
            scale_arr = inits[scale_name]

            zp_name = next((c for c in candidates_zp if c in inits and c != name), None)
            zp_arr = inits[zp_name] if zp_name is not None else None
            zp_val = zp_arr.astype(np.float32) if zp_arr is not None else 0.0

            # Broadcast scale/zp по оси канала, если они не скалярные
            scale_f = scale_arr.astype(np.float32)
            if scale_f.ndim == 1 and q_arr.ndim >= 2 and scale_f.size == q_arr.shape[0]:
                shape = [q_arr.shape[0]] + [1] * (q_arr.ndim - 1)
                scale_f = scale_f.reshape(shape)
                if isinstance(zp_val, np.ndarray) and zp_val.size == q_arr.shape[0]:
                    zp_val = zp_val.reshape(shape)

            fp32 = (q_arr.astype(np.float32) - zp_val) * scale_f
            print(
                f"  {name} [scale={scale_name}, zp={zp_name or 'NONE'}]: {q_arr.dtype} {q_arr.shape} -> fp32 "
                f"[min={fp32.min():.5g}, max={fp32.max():.5g}, mean={fp32.mean():.5g}]"
            )
            deq_count += 1
            if deq_count >= top_k:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect quantized ONNX model")
    parser.add_argument("model", help="Path to .onnx file")
    parser.add_argument("--dequant", action="store_true", help="Dequantize matched static weights")
    parser.add_argument("--top-k", type=int, default=30, help="Max items to print per section")
    args = parser.parse_args()
    inspect_onnx(args.model, dequantize_weights=args.dequant, top_k=args.top_k)
