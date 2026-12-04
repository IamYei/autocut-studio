"""Export the official YAMNet weights as a batched ONNX log-mel classifier."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

WEIGHTS_SHA256 = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"
CLASS_IDS = (132, 0, 24, 61, 62, 64)  # Music, speech, singing, cheering, applause, crowd
STRIDES = (2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1)


def convert(weights: Path, output: Path) -> None:
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("The weights do not match the expected YAMNet file.")
    nodes, initializers = [], []
    current = "patches"

    def initializer(name: str, value: np.ndarray) -> str:
        initializers.append(numpy_helper.from_array(value.astype(np.float32), name))
        return name

    with h5py.File(weights) as data:
        for number, stride in enumerate(STRIDES, 1):
            operations = ("conv",) if number == 1 else ("depthwise_conv", "pointwise_conv")
            for operation in operations:
                name = f"layer{number}/{operation}"
                prefix = f"{name}/{name}"
                norm = f"{name}/bn/{name}/bn"
                depthwise = operation == "depthwise_conv"
                if depthwise:
                    kernel = data[f"{prefix}/depthwise_kernel:0"][:].transpose(2, 3, 0, 1)
                else:
                    kernel = data[f"{prefix}/kernel:0"][:].transpose(3, 2, 0, 1)
                scale = 1 / np.sqrt(data[f"{norm}/moving_variance:0"][:] + 1e-4)
                bias = data[f"{norm}/beta:0"][:] - data[f"{norm}/moving_mean:0"][:] * scale
                weight = initializer(f"{name}.weight", kernel * scale[:, None, None, None])
                bias = initializer(f"{name}.bias", bias)
                step = 1 if operation == "pointwise_conv" else stride
                activation = f"{name}.relu"
                nodes.extend([
                    helper.make_node("Conv", [current, weight, bias], [name], auto_pad="SAME_UPPER",
                                     strides=[step, step], group=len(kernel) if depthwise else 1),
                    helper.make_node("Relu", [name], [activation]),
                ])
                current = activation
        weight = initializer("logits.weight", data["logits/logits/kernel:0"][:][:, CLASS_IDS])
        bias = initializer("logits.bias", data["logits/logits/bias:0"][:][list(CLASS_IDS)])
    nodes.extend([
        helper.make_node("GlobalAveragePool", [current], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["embedding"]),
        helper.make_node("Gemm", ["embedding", weight, bias], ["logits"]),
        helper.make_node("Sigmoid", ["logits"], ["scores"]),
    ])
    graph = helper.make_graph(
        nodes, "YAMNetAudioEvidence", [helper.make_tensor_value_info("patches", TensorProto.FLOAT, ["batch", 1, 96, 64])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", len(CLASS_IDS)])], initializers,
    )
    model = helper.make_model(graph, producer_name="AutoCut", opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"source": "https://github.com/tensorflow/models/tree/master/research/audioset/yamnet",
                                   "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                                   "class_ids": ",".join(str(value) for value in CLASS_IDS)})
    onnx.checker.check_model(model)
    onnx.save_model(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Official yamnet.h5")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.weights, args.output)
