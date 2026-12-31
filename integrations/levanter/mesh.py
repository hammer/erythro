"""Compile explicit Shardy input/output layouts on four logical CPU devices."""

import argparse
import json
import re
from collections import Counter

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from levanter.models.llama_native import NativeLlamaConfig, NativeLlamaSharding

from comparisons import Errors, STRICT
from decoder import batch, native
from host import Executable, Runtime, jit


def check_replicas(outputs):
    for value in outputs.values():
        for shard in value.addressable_shards:
            np.testing.assert_array_equal(
                np.asarray(shard.data), np.asarray(value)[shard.index]
            )
    return outputs


def compile_mesh(name: str, runtime: Runtime) -> Executable:
    fn = jit(name, strict=True, runtime=runtime)
    hlo = fn.compiled.hlo_modules()[0].to_string()
    ops = Counter(
        re.findall(
            r" (all-gather|all-reduce|all-to-all|reduce-scatter|collective-permute)(?:-start)?\(",
            hlo,
        )
    )
    print(json.dumps(dict(test=name, collective_sites=ops)), flush=True)
    return fn


def embedding(layout: NativeLlamaSharding, runtime: Runtime) -> None:
    fn = compile_mesh("mesh-embedding", runtime)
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
        model = jax.jit(lambda key: cfg.build(key=key, sharding=layout))(
            jax.random.PRNGKey(145)
        )

        def reference(table, ids, cot):
            def forward(master):
                m = eqx.tree_at(
                    lambda m: m.token_embeddings, model, master.astype(jnp.bfloat16)
                )
                return m.embed_tokens(ids, sharding=layout)

            output, back = jax.vjp(forward, table)
            return output, back(cot)[0]

        oracle = jax.jit(
            reference,
            out_shardings=(layout.residual, layout.column_storage),
            compiler_options=STRICT,
        )
        for spread in (11, 97):
            ids = (
                np.arange(64, dtype=np.int32) * (1 if spread == 11 else 7) % spread
            ).reshape(4, 16)
            tokens = jax.device_put(ids, NamedSharding(fn.mesh, layout.tokens))
            cot = (
                np.random.default_rng(146)
                .standard_normal((4, 16, 32), dtype=np.float32)
                .astype(jnp.bfloat16)
            )
            incoming = jax.device_put(cot, NamedSharding(fn.mesh, layout.residual))
            ref, grad = oracle(model.token_embeddings, tokens, incoming)
            result = check_replicas(
                fn(dict(table=model.token_embeddings, tokens=tokens, cot=incoming))
            )
            for key, value in [("output", ref), ("grad", grad)]:
                err = Errors()
                err.add(key, result[key], value)
                err.report(f"mesh-embedding/{spread}/{key}")


def decoder(layout: NativeLlamaSharding, runtime: Runtime) -> None:
    fn = compile_mesh("mesh-llama", runtime)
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
            actual = check_replicas(fn(model.to_state_dict() | data))
            if expected.keys() != actual.keys():
                raise KeyError("output name mismatch")
            for name, value in expected.items():
                key = name.split("/")[0]
                metrics[key].add(f"{seed}/{name}", actual[name], value)
        for key, err in metrics.items():
            err.report(f"mesh-llama/{key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu")
    runtime = Runtime(backend=parser.parse_args().backend)
    placement = NativeLlamaSharding(
        batch_axes=("data",), fsdp_axis="data", model_axis="model"
    )
    with jax.default_matmul_precision("highest"):
        embedding(placement, runtime)
        decoder(placement, runtime)
