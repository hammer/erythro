"""Compile explicit Shardy input/output layouts on four logical CPU devices."""

import json
import re
from collections import Counter
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from jaxlib import xla_client
from levanter.models.llama_native import NativeLlamaConfig, NativeLlamaSharding

from comparisons import Errors, Feed, STRICT
from decoder import batch, native
from host import Port, emit


@dataclass(frozen=True)
class Partitioned:
    mesh: Mesh
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    compiled: xla_client.LoadedExecutable

    def layout(self, port: Port) -> NamedSharding:
        spec = PartitionSpec(*(axis or None for axis in port.axes))
        return NamedSharding(self.mesh, spec)

    def __call__(self, feed: Feed) -> dict[str, jax.Array]:
        if feed.keys() != {p.name for p in self.inputs}:
            raise ValueError("input names differ from module signature")
        args = []
        for port in self.inputs:
            port.check(feed[port.name])
            args.append(jax.device_put(feed[port.name], self.layout(port)))
        pieces = self.compiled.execute_sharded(args).disassemble_into_single_device_arrays()
        result = {}
        for port, shards in zip(self.outputs, pieces, strict=True):
            placement = self.layout(port)
            value = jax.make_array_from_single_device_arrays(tuple(port.shape), placement, shards)
            port.check(value)
            # A host gather could otherwise hide disagreement between replicas.
            for shard in value.addressable_shards:
                np.testing.assert_array_equal(np.asarray(shard.data), np.asarray(value)[shard.index])
            result[port.name] = value
        return result


def compile_mesh(name: str) -> Partitioned:
    spec = json.loads(emit(name))
    devices = jax.devices("cpu")
    n = len(devices)
    if n != np.prod(spec["mesh"]):
        raise ValueError("Set JAX_NUM_CPU_DEVICES=4 before starting Python")
    mesh = Mesh(
        np.asarray(devices).reshape(spec["mesh"]), ("data", "model"), axis_types=(AxisType.Explicit,) * 2
    )
    opt = xla_client.CompileOptions()
    opt.num_partitions = n
    opt.executable_build_options.num_partitions = n
    opt.executable_build_options.use_spmd_partitioning = True
    opt.executable_build_options.use_shardy_partitioner = True
    opt.env_option_overrides = list(STRICT.items())
    ids = np.asarray([d.id for d in devices], dtype=np.int32)
    opt.device_assignment = xla_client.DeviceAssignment.create(ids.reshape(1, n))
    program = devices[0].client.compile_and_load(spec["mlir"], devices, opt)
    hlo = program.hlo_modules()[0].to_string()
    ops = Counter(
        re.findall(r" (all-gather|all-reduce|all-to-all|reduce-scatter|collective-permute)(?:-start)?\(", hlo)
    )
    print(json.dumps(dict(test=name, collective_sites=ops)), flush=True)
    return Partitioned(
        mesh, tuple(Port(**p) for p in spec["inputs"]), tuple(Port(**p) for p in spec["outputs"]), program
    )


def embedding(layout: NativeLlamaSharding) -> None:
    fn = compile_mesh("mesh-embedding")
    cfg = NativeLlamaConfig(
        vocab_size=128,
        hidden_dim=32,
        intermediate_dim=8,
        num_layers=1,
        num_heads=4,
        num_kv_heads=4,
        head_dim=2,
        max_seq_len=16,
        tie_word_embeddings=True,
    )
    with jax.set_mesh(fn.mesh):
        model = jax.jit(lambda key: cfg.build(key=key, sharding=layout))(jax.random.PRNGKey(145))

        def reference(table, ids, cot):
            def forward(master):
                m = eqx.tree_at(lambda m: m.token_embeddings, model, master.astype(jnp.bfloat16))
                return m.embed_tokens(ids, sharding=layout)

            output, back = jax.vjp(forward, table)
            return output, back(cot)[0]

        oracle = jax.jit(
            reference, out_shardings=(layout.residual, layout.column_storage), compiler_options=STRICT
        )
        for spread in (11, 97):
            ids = (np.arange(64, dtype=np.int32) * (1 if spread == 11 else 7) % spread).reshape(4, 16)
            tokens = jax.device_put(ids, NamedSharding(fn.mesh, layout.tokens))
            cot = (
                np.random.default_rng(146).standard_normal((4, 16, 32), dtype=np.float32).astype(jnp.bfloat16)
            )
            incoming = jax.device_put(cot, NamedSharding(fn.mesh, layout.residual))
            ref, grad = oracle(model.token_embeddings, tokens, incoming)
            result = fn(dict(table=model.token_embeddings, tokens=tokens, cot=incoming))
            for key, value in [("output", ref), ("grad", grad)]:
                err = Errors()
                err.add(key, result[key], value)
                err.report(f"mesh-embedding/{spread}/{key}")


def decoder(layout: NativeLlamaSharding) -> None:
    fn = compile_mesh("mesh-llama")
    cfg = NativeLlamaConfig(
        vocab_size=32,
        hidden_dim=16,
        intermediate_dim=24,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=8,
        gradient_checkpointing=False,
    )
    metrics = {k: Errors() for k in ("logits", "loss", "mask", "grad")}
    with jax.set_mesh(fn.mesh):
        init = jax.jit(lambda key: cfg.build(key=key, sharding=layout))
        for seed in range(8):
            model = init(jax.random.key(seed))
            data = {
                k: jax.device_put(v, NamedSharding(fn.mesh, layout.tokens))
                for k, v in batch(300 + seed).items()
            }
            expected = native(model, data)
            actual = fn(model.to_state_dict() | data)
            if expected.keys() != actual.keys():
                raise KeyError("output name mismatch")
            for name, value in expected.items():
                key = name.split("/")[0]
                metrics[key].add(f"{seed}/{name}", actual[name], value)
        for key, err in metrics.items():
            err.report(f"mesh-llama/{key}")


if __name__ == "__main__":
    placement = NativeLlamaSharding(batch_axes=("data",), fsdp_axis="data", model_axis="model")
    with jax.default_matmul_precision("highest"):
        embedding(placement)
        decoder(placement)
