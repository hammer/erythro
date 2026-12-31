"""Exercise pinned-host AdamW moments on one device using a scanned Blood step."""

import json
from dataclasses import replace

import jax
import numpy as np
from jax._src.interpreters import mlir
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo

from check_numerics import sample
from host import Runtime, bytecode, emit, load_module


MOMENTS = (
    "mu/model.layers.mlp.down_proj.weight",
    "nu/model.layers.mlp.down_proj.weight",
)


def transfer(value, destination):
    marker = stablehlo.CustomCallOp(
        [value.type],
        [value],
        "annotate_device_placement",
        backend_config=ir.StringAttr.get(""),
        has_side_effect=True,
    )
    marker.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(
        {"_xla_buffer_placement": ir.StringAttr.get(destination)}
    )
    return marker


def offloaded(spec, runtime):
    """Preserve donation and mark matching input and result buffers as pinned."""
    if spec["mesh"]:
        raise ValueError("the experiment requires a single device")
    with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(spec["mlir"])
        main = ir.SymbolTable(module.operation)["main"]
        kind = ir.StringAttr.get("pinned_host")
        inputs = list(ir.ArrayAttr(main.attributes["arg_attrs"]))
        outputs = [ir.DictAttr.get({})] * len(spec["outputs"])
        ret = main.body.blocks[0].operations[-1]
        for name in MOMENTS:
            i = next(i for i, p in enumerate(spec["inputs"]) if p["name"] == name)
            j = next(j for j, p in enumerate(spec["outputs"]) if p["name"] == name)
            old = ir.DictAttr(inputs[i])
            if ir.IntegerAttr(old["tf.aliasing_output"]).value != j:
                raise ValueError(f"expected donation for {name}")
            inputs[i] = ir.DictAttr.get(
                {
                    "tf.aliasing_output": old["tf.aliasing_output"],
                    "mhlo.memory_kind": kind,
                }
            )
            outputs[j] = ir.DictAttr.get({"mhlo.memory_kind": kind})
            # Materialize the host operand on device before arithmetic. Otherwise
            # XLA can propagate host placement into other optimizer outputs.
            block = main.body.blocks[0]
            with ir.InsertionPoint.at_block_begin(block):
                arg = block.arguments[i]
                move = transfer(arg, "device")
                arg.replace_all_uses_except(move.result, move.operation)
            with ir.InsertionPoint(ret):
                ret.operands[j] = transfer(ret.operands[j], "pinned_host").result
        main.attributes["arg_attrs"] = ir.ArrayAttr.get(inputs)
        main.attributes["res_attrs"] = ir.ArrayAttr.get(outputs)
        if not module.operation.verify():
            raise ValueError("invalid offload module")
        fn = load_module(spec | {"mlir": bytecode(module)}, runtime, strict=True)

    def layouts(ports, shardings):
        return tuple(
            s.with_memory_kind("pinned_host") if p.name in MOMENTS else s
            for p, s in zip(ports, shardings, strict=True)
        )

    return replace(
        fn,
        input_layouts=layouts(fn.inputs, fn.input_layouts),
        output_layouts=layouts(fn.outputs, fn.output_layouts),
    )


def check():
    runtime = Runtime(jax.default_backend())
    config = dict(compute="fp32", donate=True, scan_layers=True, precision="HIGHEST")
    spec = json.loads(emit("train", json.dumps(config)))
    resident = load_module(spec, runtime, strict=True)
    pinned = offloaded(spec, runtime)
    expected = sample(resident)
    expected["step"] = np.asarray(7, np.float32)
    feed = {k: v.copy() for k, v in expected.items()}
    peak = 0.0
    for _ in range(3):
        reference = resident(expected)
        args = pinned.place(feed)
        for p, value in zip(pinned.inputs, args, strict=True):
            if (value.sharding.memory_kind == "pinned_host") != (p.name in MOMENTS):
                raise AssertionError(f"incorrect input placement for {p.name}")
        outputs = pinned.execute(args)
        actual = dict(zip((p.name for p in pinned.outputs), outputs, strict=True))
        jax.block_until_ready(actual)
        for p, value in zip(pinned.inputs, args, strict=True):
            if p.name in MOMENTS and not value.is_deleted():
                raise AssertionError(f"expected donated {p.name}")
        for key, value in actual.items():
            if (value.sharding.memory_kind == "pinned_host") != (key in MOMENTS):
                raise AssertionError(f"incorrect result placement for {key}")
            lhs, rhs = np.asarray(value), np.asarray(reference[key])
            np.testing.assert_allclose(
                lhs, rhs, rtol=1e-5, atol=1e-5, equal_nan=False, err_msg=key
            )
            peak = max(peak, float(np.max(abs(lhs - rhs))))
        expected = {k: reference.get(k, v) for k, v in expected.items()}
        feed = {k: actual.get(k, v) for k, v in feed.items()}
    print(
        json.dumps(
            dict(
                backend=runtime.backend,
                steps=3,
                max_abs=peak,
                outputs=len(actual),
                pinned_bytes=sum(actual[k].nbytes for k in MOMENTS),
                pinned_stats=str(pinned.compiled.get_compiled_memory_stats()),
                resident_stats=str(resident.compiled.get_compiled_memory_stats()),
            )
        )
    )


if __name__ == "__main__":
    check()
