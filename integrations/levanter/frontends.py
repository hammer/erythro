"""Measure frontend stages at full Belay shapes on CPU without allocating model weights."""

import argparse
import dataclasses
import json
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import jmp
import numpy as np
from jax._src.interpreters import mlir
from jaxlib.mlir import ir

import belay
from host import Runtime, bytecode, emit, load_module


def compile_ms(spec):
    start = perf_counter()
    exe = load_module(spec, Runtime())
    elapsed = (perf_counter() - start) * 1000
    return elapsed, belay.footprint(exe.compiled.get_compiled_memory_stats())["bytes"]


def measure_blood(config, compile_both, reverse):
    t0 = perf_counter()
    blob = emit("train", json.dumps(config))
    t1 = perf_counter()
    spec = json.loads(blob)
    t2 = perf_counter()
    with mlir.make_ir_context():
        module = ir.Module.parse(spec["mlir"])
        t3 = perf_counter()
        binary = bytecode(module)
        t4 = perf_counter()
        decoded = ir.Module.parse(binary)
        t5 = perf_counter()
        if not decoded.operation.verify():
            raise ValueError("invalid MLIR bytecode")
    result = dict(
        emit_ms=(t1 - t0) * 1000,
        decode_ms=(t2 - t1) * 1000,
        parse_ms=(t3 - t2) * 1000,
        ready_ms=(t3 - t0) * 1000,
        write_ms=(t4 - t3) * 1000,
        read_ms=(t5 - t4) * 1000,
        roundtrip_ms=(t5 - t0) * 1000,
        text_bytes=len(spec["mlir"].encode()),
        bytecode_bytes=len(binary),
    )
    if compile_both:
        binary_spec = spec | {"mlir": binary}
        variants = [("text", spec, t2), ("bytecode", binary_spec, t4)]
        for label, data, end in reversed(variants) if reverse else variants:
            duration, memory = compile_ms(data)
            result[label + "_compile_ms"] = duration
            result[label + "_total_ms"] = (end - t0) * 1000 + duration
            result[label + "_memory"] = memory
    return result


def measure_grug(model, batch, peak, compile_step):
    policy = jmp.Policy(jnp.float32, jnp.bfloat16, jnp.bfloat16)
    optimizer = belay.AdamConfig(learning_rate=peak).build(belay.STEPS)
    state = jax.eval_shape(
        lambda k: belay.train.initial_state(
            model, optimizer=optimizer, mp=policy, key=k
        ),
        jax.random.PRNGKey(0),
    )
    leaves, tree = jax.tree.flatten(state)
    t0 = perf_counter()
    step = belay.grug_step(optimizer, policy, 1, tree, False)
    trace = step.trace(leaves, batch)
    t1 = perf_counter()
    lowered = trace.lower()
    t2 = perf_counter()
    result = dict(
        trace_ms=(t1 - t0) * 1000, lower_ms=(t2 - t1) * 1000, ready_ms=(t2 - t0) * 1000
    )
    if compile_step:
        compiled = lowered.compile()
        t3 = perf_counter()
        result.update(
            total_ms=(t3 - t0) * 1000,
            memory=belay.footprint(compiled.memory_analysis())["bytes"],
        )
    result["text_bytes"] = len(lowered.as_text().encode())
    return result


def trial(mesh, model, batch, peak, compile_step, reverse):
    shape = dict(
        batch=belay.BATCH,
        length=model.max_seq_len,
        vocab=model.vocab_size,
        width=model.hidden_dim,
        hidden=model.intermediate_dim,
        layers=model.num_layers,
        heads=model.num_heads,
        kv_heads=model.num_kv_heads,
    )
    config = dict(
        model=shape, donate=True, qk_mult=model.qk_mult, optimizer=dict(lr=peak)
    )
    if mesh.size > 1:
        config.update(
            axes=[dict(name=k, size=v) for k, v in mesh.shape.items()], fsdp=True
        )
    names = ["grug", "unrolled", "scan"]
    results = {}
    for name in reversed(names) if reverse else names:
        if name == "grug":
            results[name] = measure_grug(model, batch, peak, compile_step)
        else:
            results[name] = measure_blood(
                config | {"scan_layers": name == "scan"}, compile_step, reverse
            )
    return results


def run(mesh, depths, repeats, compile_step):
    model = dataclasses.replace(
        belay.vanilla(), max_seq_len=4096, gpu_attention="reference"
    )
    peak = belay.launch.adamw_learning_rate(
        belay.train._compute_match_flops(model_config=belay.vanilla())
        * belay.BATCH
        * belay.STEPS
    )
    tokens = np.ones((belay.BATCH, model.max_seq_len), np.int32)
    batch = jax.block_until_ready(belay.batch_on_mesh(belay.example(tokens, 0), mesh))
    trial(mesh, model, batch, peak, False, False)
    records = {d: [] for d in depths}
    for i in range(repeats):
        for depth in reversed(depths) if i % 2 else depths:
            varied = dataclasses.replace(
                model, num_layers=depth, qk_mult=1 + (i + 1) / 64
            )
            row = trial(mesh, varied, batch, peak, compile_step, bool(i % 2))
            records[depth].append(row)
            belay.report(depth=depth, scale=varied.qk_mult, **row)
    for depth, rows in records.items():
        for name, fields in rows[0].items():
            stats = {k: round(median(r[name][k] for r in rows), 3) for k in fields}
            belay.report(median=name, layers=depth, n=repeats, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="+", type=int, default=[2, 6, 12, 24])
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="also compile both representations on CPU",
    )
    args = parser.parse_args()
    if (
        args.repeats < 1
        or min(args.layers) < 1
        or len(set(args.layers)) != len(args.layers)
    ):
        parser.error("use distinct positive depths and at least one repeat")
    if jax.default_backend() != "cpu":
        parser.error("use JAX_PLATFORMS=cpu for this frontend probe")
    with jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)):
        run(mesh, args.layers, args.repeats, args.compile)
