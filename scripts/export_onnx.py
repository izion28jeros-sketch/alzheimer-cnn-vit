"""
Convert the trained Keras model to ONNX so it can run in a web browser
(GitHub Pages prototype, using onnxruntime-web).

The converted model is checked against the original Keras model on the same
inputs, then split into parts under 40 MB (GitHub Pages friendly) with a
manifest that the web page reads.

Usage (run by .github/workflows/pages.yml):
  python scripts/export_onnx.py --keras models/cnn_vit_alzheimer.keras --out site/model --backend torch
"""

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def replace_erfc(onnx_path):
    """Rewrite Erfc(x) as 1 - Erf(x).

    The TensorFlow converter writes the GELU activation using an 'Erfc' node,
    which onnxruntime (and onnxruntime-web) cannot run. Erfc(x) = 1 - Erf(x)
    exactly, and 'Erf' is a standard ONNX operator.
    """
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(onnx_path)
    count = 0

    def fix(graph):
        nonlocal count
        nodes = []
        for node in graph.node:
            for attr in node.attribute:  # also fix sub-graphs (If / Loop bodies)
                if attr.type == onnx.AttributeProto.GRAPH:
                    fix(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for g in attr.graphs:
                        fix(g)
            if node.op_type == "Erfc" and node.domain in ("", "ai.onnx"):
                base = f"{node.name or 'erfc'}_{count}"
                erf_out, one = base + "_erf", base + "_one"
                nodes.append(helper.make_node("Erf", [node.input[0]], [erf_out], name=base + "_Erf"))
                nodes.append(helper.make_node(
                    "Constant", [], [one], name=base + "_One",
                    value=helper.make_tensor(base + "_one_value", TensorProto.FLOAT, [], [1.0])))
                nodes.append(helper.make_node("Sub", [one, erf_out], list(node.output), name=base + "_Sub"))
                count += 1
            else:
                nodes.append(node)
        del graph.node[:]
        graph.node.extend(nodes)

    fix(model.graph)
    if count:
        onnx.save(model, onnx_path)
    print(f"Replaced {count} Erfc node(s) with 1 - Erf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keras", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="torch", choices=["torch", "tensorflow", "jax"])
    ap.add_argument("--chunk_mb", type=int, default=40)
    args = ap.parse_args()

    os.environ["KERAS_BACKEND"] = args.backend
    sys.path.insert(0, ROOT)
    import numpy as np
    import keras
    import onnxruntime as ort

    from config import CLASS_LABELS, CLASS_NAMES, IMG_SIZE
    from model import load_trained_model

    print("Keras", keras.__version__, "backend", keras.backend.backend())
    model = load_trained_model(args.keras)
    model(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype="float32"))  # Keras needs one call before export
    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, "cnn_vit.onnx")
    model.export(onnx_path, format="onnx")
    print("Exported", onnx_path, round(os.path.getsize(onnx_path) / 1e6, 1), "MB")
    replace_erfc(onnx_path)

    # ---- parity check: ONNX vs Keras on the same inputs ----
    rng = np.random.default_rng(0)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    worst = 0.0
    for _ in range(4):
        x = rng.random((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        ref = np.asarray(model.predict(x, verbose=0))
        got = sess.run([out_name], {in_name: x})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
        assert ref.argmax() == got.argmax(), "ONNX and Keras disagree on the predicted class"
    print(f"Parity check passed: max |keras - onnx| = {worst:.2e}")
    assert worst < 1e-3, "ONNX output differs too much from Keras"

    # ---- split into parts for the web page ----
    data = open(onnx_path, "rb").read()
    chunk = args.chunk_mb * 1024 * 1024
    parts = []
    for i in range(0, len(data), chunk):
        name = f"cnn_vit.onnx.part{len(parts)}"
        with open(os.path.join(args.out, name), "wb") as fh:
            fh.write(data[i:i + chunk])
        parts.append(name)
    os.remove(onnx_path)
    manifest = {
        "parts": parts,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "input_name": in_name,
        "output_name": out_name,
        "input_shape": [1, IMG_SIZE, IMG_SIZE, 3],
        "input_range": [0.0, 1.0],
        "class_names": CLASS_NAMES,
        "class_labels": [CLASS_LABELS[c] for c in CLASS_NAMES],
        "max_abs_diff_vs_keras": worst,
        "keras_backend_used_for_export": args.backend,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("Wrote", len(parts), "parts and manifest.json")


if __name__ == "__main__":
    main()
