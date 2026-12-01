"""Append a one-hop decision head to the original frozen P97 diagnostic graph."""

import io
import itertools

import numpy as np
import onnx
import torch
from onnx import compose, helper, numpy_helper

from evaluation.head_export import session_for
from models.reversal_benefit import BenefitHead
from scripts.run_consistency_followup import registered
from scripts.run_longform_review import receipt


def append_head(original, head_path, output):
    graph = onnx.load(original)
    dim = graph.graph.input[-1].type.tensor_type.shape.dim[1].dim_value
    side = compose.add_prefix(onnx.load_model_from_string(head_path), "benefit/").graph
    rename_parent = {
        "state": "p100_base_state",
        "output": "p100_follow",
        "next_state": "p100_base_next",
    }
    rename_side = {
        "benefit/observed": "features",
        "benefit/condition": "condition",
        "benefit/proposal": "p100_follow",
        "benefit/memory": "p100_memory",
        "benefit/adjusted": "output",
        "benefit/updated": "p100_updated",
    }

    def rename(nodes, names):
        for node in nodes:
            for field in (node.input, node.output):
                for i, name in enumerate(field):
                    field[i] = names.get(name, name)

    rename(graph.graph.node, rename_parent)
    rename(side.node, rename_side)
    for name, value in (("zero", 0), ("dim", dim), ("end", dim + 130), ("axis", 1)):
        graph.graph.initializer.append(
            numpy_helper.from_array(np.array([value], np.int64), "p100_" + name)
        )
    for i, (start, end, name) in enumerate(
        (("zero", "dim", "p100_base_state"), ("dim", "end", "p100_memory"))
    ):
        graph.graph.node.insert(
            i,
            helper.make_node(
                "Slice", ["state", "p100_" + start, "p100_" + end, "p100_axis"], [name]
            ),
        )
    graph.graph.initializer.extend(side.initializer)
    graph.graph.node.extend(side.node)
    graph.graph.node.append(
        helper.make_node("Concat", ["p100_base_next", "p100_updated"], ["next_state"], axis=1)
    )
    for value in (graph.graph.input[-1], graph.graph.output[-1]):
        value.type.tensor_type.shape.dim[1].dim_value = dim + 130
    helper.set_model_props(
        graph,
        {
            **{v.key: v.value for v in graph.metadata_props},
            "soundex.study": "p100-one-sided-benefit",
        },
    )
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, output)
    return dim


def export(root, p97, seed, origin, arm, coefficients):
    dest = root / "graphs" / seed / arm / origin
    if (dest / "complete.json").is_file():
        from scripts.run_longform_review import checked_receipt

        checked_receipt(dest / "complete.json")
        return
    dest.mkdir(parents=True, exist_ok=True)
    src = p97 / "graphs" / seed / "spectral" / origin / "diagnostic.onnx"
    head = BenefitHead(coefficients, arm).eval()
    buf = io.BytesIO()
    inputs = (
        torch.full((2, 2, 1, 129), -40.0),
        torch.ones(2, 1, 3),
        torch.full((2, 2, 1, 129), -39.0),
        torch.ones(2, 130),
    )
    names = ["observed", "condition", "proposal", "memory", "adjusted", "updated"]
    torch.onnx.export(
        head,
        inputs,
        buf,
        input_names=names[:4],
        output_names=names[4:],
        dynamic_axes={n: {0: "channels"} for n in names},
        opset_version=17,
        dynamo=False,
    )
    path = dest / "diagnostic.onnx"
    dim = append_head(src, buf.getvalue(), path)
    parent, model = session_for(src), session_for(path)
    rng = np.random.default_rng(100)
    peak = 0.0
    for ch, rate in itertools.product((1, 2), (44100, 48000)):
        state = np.zeros((ch, dim + 130), np.float32)
        for i in range(8):
            if i == 5:
                state.fill(0)
            obs = rng.uniform(-105, -5, (ch, 2, 1, 129)).astype("f")
            obs[:, 1] = rng.uniform(-np.pi, np.pi, obs[:, 1].shape)
            if i == 2:
                obs[0, 0] = -200
            cond = np.tile(np.float32([rate / 48000, 0.75, i not in (0, 3)]), (ch, 1, 1))
            data = dict(
                features=obs,
                context=rng.random((ch, 1, 1538), dtype=np.float32),
                condition=cond,
                state=state,
            )
            follow, pstate = parent.run(None, {**data, "state": state[:, :dim].copy()})
            actual, state = model.run(None, data)
            wanted, memory = head(
                *(torch.from_numpy(v) for v in (obs, cond, follow, data["state"][:, dim:]))
            )
            np.testing.assert_array_equal(actual[:, 1], follow[:, 1])
            np.testing.assert_array_equal(state[:, :dim], pstate)
            np.testing.assert_array_equal(state[:, dim:], memory.numpy())
            np.testing.assert_allclose(actual[:, 0], wanted[:, 0].numpy(), atol=5e-5, rtol=1e-6)
            keep = wanted[:, 0].numpy() == follow[:, 0]
            np.testing.assert_array_equal(actual[:, 0][keep], follow[:, 0][keep])
            peak = max(peak, float(abs(actual[:, 0] - wanted[:, 0].numpy()).max()))
    registered(dict(max_db=peak, hops=32, follow_state_phase_exact=True), dest / "export.json")
    receipt([path, dest / "export.json"], dest / "complete.json")
