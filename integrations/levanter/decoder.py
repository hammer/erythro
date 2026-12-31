"""Reproduce the two-layer Levanter comparisons and the AdamW replay."""

import json

import equinox as eqx
import jax
import numpy as np
import optax
from levanter.data.text.examples import GrugLmExample
from levanter.models.llama_native import NativeLlamaConfig

from comparisons import Errors, Feed, cpu_mesh
from host import jit


def batch(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, 32, (2, 8), dtype=np.int32)
    tokens[0] = [10, 11, 12, 20, 21, 0, 0, 0]
    tokens[1, 0] = tokens[1, 1]
    segments = np.array(
        [[0, 0, 0, 1, 1, -1, -1, -1], [0, 0, 0, 0, 1, 1, 1, 1]], np.int32
    )
    weights = rng.choice([0.25, 0.5, 1.0], (2, 8)).astype(np.float32)
    return dict(tokens=tokens, segments=segments, weights=weights)


def build(seed: int, kv: int, *, upcast_attn: bool = False):
    cfg = NativeLlamaConfig(
        vocab_size=32,
        hidden_dim=16,
        intermediate_dim=24,
        num_layers=2,
        num_heads=4,
        num_kv_heads=kv,
        max_seq_len=8,
        gradient_checkpointing=False,
        upcast_attn=upcast_attn,
    )
    return cfg.build(key=jax.random.key(seed))


def pack(tokens, weights, segments):
    return jax.vmap(
        lambda t, w, s: GrugLmExample.causal(t, loss_weight=w, segment_ids=s)
    )(tokens, weights, segments)


def objective(m, inputs):
    b = pack(**inputs)
    return m.next_token_loss(b.tokens, b.loss_weight, mask=b.attn_mask)


@eqx.filter_jit
def native(model, inputs):
    loss, dm = eqx.filter_value_and_grad(objective)(model, inputs)
    b = pack(**inputs)
    logits = model.logits(b.tokens, mask=b.attn_mask)
    return {
        "loss": loss,
        "logits": logits,
        "mask": b.loss_weight,
        **{"grad/" + k: v for k, v in dm.to_state_dict().items()},
    }


def compare_initial(name: str, kv: int) -> None:
    fn = jit(name)
    logits, loss, grads, mask = Errors(), Errors(), Errors(), Errors()
    for seed in range(16):
        model = build(seed, kv)
        params = model.to_state_dict()
        b = batch(seed + 300)
        if seed == 0:
            b["weights"].fill(0)
        if seed == 1:
            b["weights"].fill(0)
            b["weights"][0, 0] = 0.25
        got = fn(params | b)
        expected = native(model, b)
        for label, metric in [("loss", loss), ("logits", logits), ("mask", mask)]:
            metric.add(str(seed), got[label], expected[label])
        expected_g = {k: v for k, v in expected.items() if k.startswith("grad/")}
        grads.compare(
            str(seed),
            {k: v for k, v in got.items() if k.startswith("grad/")},
            expected_g,
        )
        changed = {k: v.copy() for k, v in b.items()}
        changed["tokens"][0, :3] = [8, 2, 3]
        after = np.asarray(fn(params | changed)["logits"])
        before = np.asarray(got["logits"])
        np.testing.assert_array_equal(before[0, 3:5], after[0, 3:5])
        if np.array_equal(before[0, :3], after[0, :3]):
            raise AssertionError("perturbation had no effect")
    for label, metric in [
        ("loss", loss),
        ("logits", logits),
        ("mask", mask),
        ("grad", grads),
    ]:
        metric.report(f"{name}/{label}")


def relative(x, y) -> float:
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    norm = np.linalg.norm(b)
    if norm == 0:
        if np.any(a):
            raise ArithmeticError("expected an exactly zero tensor")
        return 0.0
    return float(np.linalg.norm(a - b) / norm)


def state(params: Feed, optimizer) -> dict:
    clock = np.array(optimizer[0].count, dtype=np.float32)
    return (
        dict(params)
        | {"step": clock}
        | {"mu/" + k: v for k, v in optimizer[0].mu.items()}
        | {"nu/" + k: v for k, v in optimizer[0].nu.items()}
    )


def rollout() -> None:
    model = build(42, 2)
    params = model.to_state_dict()
    optimizer = optax.adamw(1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01)
    opt = optimizer.init(params)
    initial = state(params, opt)
    current = initial
    evaluate, update, scan = jit("llama"), jit("adam"), jit("scan")

    @jax.jit
    def native_step(weights, opt_state, inputs):
        def value(p):
            return objective(model.from_state_dict(p), inputs)

        loss, g = jax.value_and_grad(value)(weights)
        updates, next_opt = optimizer.update(g, opt_state, weights)
        return loss, optax.apply_updates(weights, updates), next_opt

    dataset = batch(17)
    ref_losses, losses = [], []
    for i in range(26):
        subset = {k: current[k] for k in params}
        actual_loss = evaluate(subset | dataset)["loss"]
        previous = params
        ref, params, opt = native_step(params, opt, dataset)
        current = update(current | dataset)
        losses.append(float(actual_loss))
        ref_losses.append(float(ref))
        if i in (0, 5, 25):
            expected = state(params, opt)
            err = Errors()
            err.compare(str(i + 1), current, expected)
            err.report(f"training/{i + 1}/state")
            max_rel = max(relative(current[k], params[k]) for k in params)
            print(
                json.dumps(
                    dict(
                        test="drift",
                        step=i + 1,
                        max_param_rel_l2=max_rel,
                        loss=losses[-1],
                        ref=ref_losses[-1],
                    )
                ),
                flush=True,
            )
            if i == 0:
                update_rel = max(
                    relative(
                        np.asarray(current[k]) - np.asarray(previous[k]),
                        np.asarray(params[k]) - np.asarray(previous[k]),
                    )
                    for k in params
                )
                print(
                    json.dumps(dict(test="first-update", max_update_rel_l2=update_rel)),
                    flush=True,
                )
    print(
        json.dumps(
            dict(
                test="loss-trajectory",
                relative_l2=relative(losses[6:], ref_losses[6:]),
                max_abs=float(np.max(np.abs(np.subtract(losses[6:], ref_losses[6:])))),
            )
        ),
        flush=True,
    )
    stacked = {k: np.stack([v] * 26) for k, v in dataset.items()}
    got = scan(initial | stacked | {"enabled": np.ones(26, bool)})
    same = Errors()
    same.compare("fixed", got, current)
    same.report("scan/same-batch-vs-single-steps")

    # Vary rows, skip six batches with nonfinite weights, then resume in a second call.
    batches = [batch(500 + i) for i in range(26)]
    active = np.arange(26) % 5 != 0
    states = initial
    for enabled, b in zip(active, batches, strict=True):
        if enabled:
            states = update(states | b)
        else:
            b["weights"].fill(np.nan)
    stack = {k: np.stack([b[k] for b in batches]) for k in dataset}
    got = scan(initial | stack | {"enabled": active})
    split = scan(initial | stack | {"enabled": active & (np.arange(26) < 13)})
    resumed = scan(split | stack | {"enabled": active & (np.arange(26) >= 13)})
    for label, ref in [("varied-vs-single-steps", states), ("resume", resumed)]:
        err = Errors()
        err.compare(label, got, ref)
        err.report("scan/" + label)
    if float(got["step"]) != float(active.sum()):
        raise AssertionError("disabled updates consumed optimizer steps")


if __name__ == "__main__":
    with jax.set_mesh(cpu_mesh()), jax.default_matmul_precision("highest"):
        compare_initial("llama", 2)
        compare_initial("llama-mha", 4)
        rollout()
