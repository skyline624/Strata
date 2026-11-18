"""Keep RMS normalization in FP32 on CUDA, as in the original Qwen model."""

from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import onnx
from onnx import TensorProto, helper


def repair_fp16(graph_path: Path) -> Path:
    target = graph_path.with_name(f"{graph_path.stem}.rms32-v1.onnx")
    if target.is_file() and target.stat().st_mtime_ns >= graph_path.stat().st_mtime_ns:
        return target

    model = onnx.load_model(graph_path, load_external_data=False)
    graph = model.graph
    nodes = list(graph.node)
    sources = {name: index for index, node in enumerate(nodes) for name in node.output}
    consumers = defaultdict(list)
    for index, node in enumerate(nodes):
        for name in set(node.input):
            consumers[name].append(index)

    replacements = {}
    removed = set()
    for index, mean in enumerate(nodes):
        if mean.op_type != "ReduceMean":
            continue
        square_index = sources.get(mean.input[0])
        if square_index is None or nodes[square_index].op_type != "Pow":
            continue

        chain = [square_index, index]
        for op_types in (("Add",), ("Sqrt",), ("Reciprocal", "Div"), ("Mul",)):
            downstream = consumers[nodes[chain[-1]].output[0]]
            if len(downstream) != 1 or nodes[downstream[0]].op_type not in op_types:
                break
            chain.append(downstream[0])
        if len(chain) != 6 or consumers[mean.input[0]] != [index]:
            raise ValueError(f"unexpected RMS normalization chain in {graph_path.name}")

        square, _, add, _, reciprocal, product = (nodes[i] for i in chain)
        source = square.input[0]
        if source not in product.input or (reciprocal.op_type == "Div" and nodes[chain[3]].output[0] != reciprocal.input[1]):
            raise ValueError(f"unexpected RMS normalization inputs in {graph_path.name}")
        epsilon = next(name for name in add.input if name != mean.output[0])
        tag = f"serveuria_rms32_{index}"
        x, eps, sq, variance, shifted, rms, result = (f"{tag}_{n}" for n in range(7))
        replacements[chain[-1]] = [
            helper.make_node("Cast", [source], [x], to=TensorProto.FLOAT),
            helper.make_node("Cast", [epsilon], [eps], to=TensorProto.FLOAT),
            helper.make_node("Mul", [x, x], [sq]),
            helper.make_node("ReduceMean", [sq, *mean.input[1:]], [variance], keepdims=1),
            helper.make_node("Add", [variance, eps], [shifted]),
            helper.make_node("Sqrt", [shifted], [rms]),
            helper.make_node("Div", [x, rms], [result]),
            helper.make_node("Cast", [result], list(product.output), to=TensorProto.FLOAT16),
        ]
        removed.update(chain[:-1])

    if not replacements:
        raise ValueError(f"no RMS normalization in {graph_path.name}")
    del graph.node[:]
    for i, node in enumerate(nodes):
        if i not in removed:
            graph.node.extend(replacements.get(i, [node]))

    with NamedTemporaryFile(dir=target.parent, prefix=target.name, suffix=".tmp", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        onnx.save_model(model, path)
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
    return target
