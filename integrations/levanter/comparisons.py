"""Pair each Blood workload with a native Marin oracle on the same CPU."""

import dataclasses
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from experiments.grug.moe_hero_ep.grugmuon_hero import _zeropower_via_newtonschulz_local
from experiments.post_training.mochi_levanter.objective import (
    PolicyConfig,
    policy_loss_sum,
)
from levanter.grug.attention import AttentionMask, reference_attention
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.llama_native import NativeLlamaConfig, NativeLlamaSharding
from levanter.models.snowball import SnowballConfig, SnowballMoEMLP

from host import jit

STRICT = {"xla_allow_excess_precision": False}
type Array = jax.Array | np.ndarray
type Feed = Mapping[str, Array]


@dataclass
class Errors:
    arrays: int = 0
    elements: int = 0
    different: int = 0
    outside: int = 0
    failed_arrays: int = 0
    max_abs: float = 0.0
    total_abs: float = 0.0
    worst: str = ""

    def add(self, name: str, got: Array, ref: Array) -> None:
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise TypeError(
                f"{name}: {got.shape}/{got.dtype} vs {ref.shape}/{ref.dtype}"
            )
        x, y = (np.asarray(t, dtype=np.float64) for t in (got, ref))
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ArithmeticError(f"nonfinite {name}")
        error = np.abs(x - y)
        tol = 1e-5 + 1e-5 * np.abs(y) if np.issubdtype(ref.dtype, np.inexact) else 0.0
        misses = int(np.sum(error > tol))
        self.arrays += 1
        self.elements += error.size
        self.different += int(np.count_nonzero(error))
        self.failed_arrays += int(misses > 0)
        self.outside += misses
        self.total_abs += float(error.sum())
        if error.max() > self.max_abs:
            self.max_abs = float(error.max())
            self.worst = name

    def compare(self, label: str, got: Feed, expected: Feed) -> None:
        if got.keys() != expected.keys():
            raise KeyError(got.keys() ^ expected.keys())
        for key, ref in expected.items():
            self.add(f"{label}/{key}", got[key], ref)

    def report(self, name: str, *, diagnostic: bool = False) -> None:
        record = dataclasses.asdict(self)
        record["mean_abs"] = record.pop("total_abs") / self.elements
        print(json.dumps({"test": name, **record}), flush=True)
        if not diagnostic and self.outside:
            raise AssertionError(
                f"{name}: {self.outside} outside tolerance, worst {self.worst}"
            )


def embedding() -> None:
    layout = NativeLlamaSharding()
    model = NativeLlamaConfig(
        vocab_size=128,
        hidden_dim=32,
        num_heads=4,
        num_kv_heads=4,
        head_dim=2,
        num_layers=1,
        intermediate_dim=8,
        max_seq_len=16,
        tie_word_embeddings=True,
    ).build(key=jax.random.PRNGKey(145), sharding=layout)
    tokens = (np.arange(64, dtype=np.int32) % 11).reshape(4, 16)
    cot = (
        np.random.default_rng(146)
        .standard_normal((4, 16, 32), dtype=np.float32)
        .astype(jnp.bfloat16)
    )

    def native(table, ids, incoming):
        def lookup(master):
            m = eqx.tree_at(
                lambda m: m.token_embeddings, model, master.astype(jnp.bfloat16)
            )
            return m.embed_tokens(ids, sharding=layout)

        y, pullback = jax.vjp(lookup, table)
        return {"output": y, "grad": pullback(incoming)[0]}

    ref = jax.jit(native, compiler_options=STRICT)(model.token_embeddings, tokens, cot)
    got = jit("embedding", strict=True)(
        {"table": model.token_embeddings, "tokens": tokens, "cot": cot}
    )
    errors = Errors()
    errors.compare("embedding", got, ref)
    errors.report("embedding-bf16")


def attention() -> None:
    shape = (2, 64, 4, 8)
    keys = jax.random.split(jax.random.key(3), 3)
    arrays = [
        jax.random.normal(key, shape if i == 0 else (2, 64, 2, 8))
        for i, key in enumerate(keys)
    ]
    segments = (jnp.arange(64)[None, :] >= jnp.array([[40], [24]])).astype(jnp.int32)
    mask = AttentionMask.causal(sliding_window=20).with_segment_ids(segments)
    cot = jax.random.normal(jax.random.key(9), shape)

    def native(q, k, v):
        y = reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
        return jnp.sum(y * cot), y

    def repeat(q, k, v):
        return native(q, jnp.repeat(k, 2, axis=2), jnp.repeat(v, 2, axis=2))

    for dtype in (jnp.float32, jnp.bfloat16):
        q, k, v = (a.astype(dtype) for a in arrays)
        name = "attention" if dtype == jnp.float32 else "attention-bf16"
        fn = jit(name, strict=True)
        got = fn(dict(q=q, k=k, v=v, segments=segments, cot=cot))

        def evaluate(f):
            (_, y), (dq, dk, dv) = jax.jit(
                jax.value_and_grad(f, (0, 1, 2), has_aux=True), compiler_options=STRICT
            )(q, k, v)
            return dict(output=y, dq=dq, dk=dk, dv=dv)

        ref = evaluate(native)
        for kind, result in [("blood", got), ("repeat-kv", evaluate(repeat))]:
            for key in ref:
                err = Errors()
                err.add(key, result[key], ref[key])
                err.report(f"{name}/{kind}/{key}", diagnostic=kind == "repeat-kv")


def snowball() -> None:
    cfg = SnowballConfig(
        hidden_dim=8,
        intermediate_dim=6,
        num_experts=4,
        num_experts_per_token=2,
        moe_implementation="scatter",
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        attention_implementation="reference",
        initializer_std=0.25,
    )
    fn = jit("snowball")

    def objective(m, x, cot):
        y, ids = m.with_routes(x)
        return jnp.sum(y * cot), (y, ids)

    oracle = jax.jit(jax.value_and_grad(objective, (0, 1), has_aux=True))
    cases = {
        "mixed": [0.1, 0.03, -0.5, 0.2],
        "skew": [20.0, 10.0, -10.0, -20.0],
        "ties": [0.0, 0.0, 0.0, 0.0],
    }
    with jax.set_mesh(compact_grug_mesh()):
        for case, bias in cases.items():
            outputs, routes, grads = Errors(), Errors(), Errors()
            for seed in range(8):
                m = SnowballMoEMLP.init(cfg, key=jax.random.key(42 + seed))
                router = jnp.zeros_like(m.router) if case == "ties" else m.router
                m = dataclasses.replace(m, router_bias=jnp.array(bias), router=router)
                x = jax.random.normal(jax.random.key(20 + seed), (1, 5, 8))
                cot = jax.random.normal(jax.random.key(100 + seed), x.shape)
                (_, (y, ids)), (dm, dx) = oracle(m, x, cot)
                feed = dict(
                    x=x[0],
                    router=m.router,
                    bias=m.router_bias,
                    up=m.expert_mlp.w_up,
                    gate=m.expert_mlp.w_gate,
                    down=m.expert_mlp.w_down,
                    cot=cot[0],
                )
                got = fn(feed)
                outputs.add(case, got.pop("output"), y[0])
                routes.add(case, got.pop("routes"), ids[0])
                grads.compare(
                    str(seed),
                    got,
                    dict(
                        dx=dx[0],
                        drouter=dm.router,
                        dgate=dm.expert_mlp.w_gate,
                        dup=dm.expert_mlp.w_up,
                        ddown=dm.expert_mlp.w_down,
                    ),
                )
            for metric, err in (
                ("output", outputs),
                ("routes", routes),
                ("gradients", grads),
            ):
                err.report(f"snowball/{case}/{metric}")


def policy() -> None:
    def f(current, old, behavior, advantage, mask):
        return policy_loss_sum(
            current,
            advantages=advantage,
            loss_mask=mask,
            rollout_logprobs=behavior,
            old_logprobs=old,
            correction_weights=None,
            config=PolicyConfig(temperature=1.0),
        )

    oracle = jax.jit(jax.value_and_grad(f))
    fn = jit("policy")
    rng = np.random.default_rng(74)
    errors = Errors()
    for i in range(128):
        current, old, behavior, advantage = rng.standard_normal(
            (4, 2, 8), dtype=np.float32
        )
        old[0] = -2
        current[0, :6] = [-1, -3, -2, -2, -1, -3]
        behavior[0] = -3
        advantage[0, :6] = [1, 1, 1, -1, -1, -1]
        mask = rng.choice([0.0, 0.5, 1.0], size=(2, 8)).astype(np.float32)
        mask[0, :6] = [1, 1, 0.5, 1, 1, 1]
        mask[1, -1] = 0
        if i == 0:
            mask.fill(0)
        for data in (current, old, behavior, advantage):
            data[mask == 0] = np.nan
        loss, g = oracle(current, old, behavior, advantage, mask)
        got = fn(
            dict(
                current=current,
                old=old,
                behavior=behavior,
                advantage=advantage,
                mask=mask,
            )
        )
        errors.compare(str(i), got, dict(loss=loss, grad=g))
    errors.report("policy")


def muon() -> None:
    native = jax.vmap(jax.vmap(_zeropower_via_newtonschulz_local))
    for name, shape in [("muon", (2, 3, 4, 8)), ("muon-tall", (2, 3, 8, 4))]:
        for strict in (True, False):
            oracle = jax.jit(native, compiler_options=STRICT if strict else {})
            fn = jit(name, strict=strict)
            err = Errors()
            for seed in range(7, 23):
                x = jax.random.normal(jax.random.key(seed), shape)
                if seed == 7:
                    x = x.at[1, 2].set(0.0)
                err.add(str(seed), fn({"x": x})["output"], oracle(x))
            err.report(f"{name}/{'strict' if strict else 'default'}")


def margin() -> None:
    def f(x, w, ids, weight):
        return fused_linear_softmax_cross_entropy_loss(x, w, ids, weight=weight)

    oracle = jax.jit(jax.value_and_grad(f, (0, 1)))
    fn = jit("margin")
    for offset in (0, 1024, 65536):
        x = jnp.ones((1, 1))
        w = jnp.array([[offset, offset - 12]], dtype=jnp.float32)
        ids, weight = jnp.array([0]), jnp.ones(1)
        loss, (dx, _) = oracle(x, w, ids, weight)
        got = fn(dict(x=x, w=w, ids=ids, weight=weight))
        print(
            json.dumps(
                dict(
                    test="margin",
                    offset=offset,
                    loss_native=float(loss),
                    dx_native=float(dx[0, 0]),
                    loss_blood=float(got["loss"]),
                    dx_blood=float(got["dx"][0, 0]),
                    exact_loss=math.log1p(math.exp(-12)),
                    exact_dx=-12 / (math.exp(12) + 1),
                )
            ),
            flush=True,
        )


def cpu_mesh():
    return jax.sharding.Mesh(
        np.asarray(jax.devices("cpu")[:1]),
        ("data",),
        axis_types=(jax.sharding.AxisType.Explicit,),
    )


if __name__ == "__main__":
    with jax.default_matmul_precision("highest"):
        with jax.set_mesh(cpu_mesh()):
            embedding()
        attention()
        snowball()
        policy()
        muon()
        margin()
